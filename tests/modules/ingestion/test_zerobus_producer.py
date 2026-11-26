"""Unit tests for the non-blocking Databricks Zerobus gRPC producer and Delta fallback."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from pytest_mock import MockerFixture

from src.python.modules.ingestion.catalog_generator import generate_product_catalog, generate_user_personas
from src.python.modules.ingestion.zerobus_producer import (
    _create_zerobus_stream,
    publish_events_via_delta_fallback,
    publish_events_via_zerobus,
    stream_live_ecommerce_traffic,
)


@pytest.fixture()
def sample_event_batch() -> list[dict[str, Any]]:
    """Provide small batch of realistic Bronze event dicts."""
    return [
        {
            "event_id": f"evt-{i}",
            "user_id": "USR-00001",
            "product_id": f"PRD-00{i}",
            "event_type": "PRODUCT_CLICK",
            "event_timestamp_ms": 1764000000000 + i * 1000,
        }
        for i in range(1, 6)
    ]


def test_publish_events_via_zerobus_invokes_ack_callback_and_periodic_flush(
    sample_event_batch: list[dict[str, Any]],
    mocker: MockerFixture,
) -> None:
    """Verify non-blocking ingest_record_offset, AckCallback accounting, flush cadence, and stream close."""
    fake_stream = mocker.MagicMock()

    def _factory(_table: str, callback: Any) -> Any:
        def _ingest(record: dict[str, Any]) -> None:
            if record["event_id"] == "evt-5":
                callback.on_error(record["event_id"], "transient quota")
            else:
                callback.on_ack(record["event_id"])

        fake_stream.ingest_record_offset.side_effect = _ingest
        return fake_stream

    stats = publish_events_via_zerobus(
        events=sample_event_batch,
        target_table_fqn="recommender_dev.bronze.raw_user_events",
        flush_interval=2,
        stream_factory=_factory,
    )
    assert stats.enqueued_count == 5
    assert stats.acked_count == 4
    assert stats.error_count == 1
    assert fake_stream.flush.call_count == 3  # at 2, 4, and final flush
    fake_stream.close.assert_called_once()


def test_publish_events_via_zerobus_supports_legacy_ingest_record_and_sdk_factory(
    sample_event_batch: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
) -> None:
    """Verify fallback to legacy `ingest_record` and `_create_zerobus_stream` SDK wiring."""
    recorded: list[dict[str, Any]] = []
    flushed_count = [0]

    class _LegacyStream:
        def ingest_record(self, rec: dict[str, Any]) -> None:
            recorded.append(rec)

        def flush(self) -> None:
            flushed_count[0] += 1

    legacy_stream = _LegacyStream()
    stats = publish_events_via_zerobus(
        events=sample_event_batch[:2],
        target_table_fqn="recommender_dev.bronze.raw_user_events",
        flush_interval=0,
        stream_factory=lambda _tbl, _cb: legacy_stream,
    )
    assert stats.enqueued_count == 2
    assert stats.acked_count == 2
    assert len(recorded) == 2
    assert flushed_count[0] == 1

    fake_sdk_instance = mocker.MagicMock()
    fake_sdk_mod = SimpleNamespace(
        ZerobusSdk=mocker.MagicMock(return_value=fake_sdk_instance),
        TableProperties=mocker.MagicMock(return_value="tbl-props"),
        StreamConfigurationOptions=mocker.MagicMock(return_value="stream-opts"),
        RecordType=SimpleNamespace(JSON="JSON"),
    )
    mocker.patch("src.python.modules.ingestion.zerobus_producer.importlib.import_module", return_value=fake_sdk_mod)

    _create_zerobus_stream(
        target_table_fqn="recommender_prod.bronze.raw_user_events",
        server_endpoint="zerobus.example.local",
        workspace_url="https://workspace.example.local",
        client_id="sp-client-id",
        client_secret="mock-sp-secret",
        ack_callback="cb",
    )
    fake_sdk_instance.create_stream.assert_called_once_with(
        "sp-client-id", "mock-sp-secret", "tbl-props", "stream-opts"
    )


def test_publish_events_via_zerobus_requires_runtime_env_vars(
    sample_event_batch: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify missing OAuth/Zerobus runtime environment variables fail fast with clear error."""
    for env_key in (
        "ZEROBUS_SERVER_ENDPOINT",
        "DATABRICKS_HOST",
        "DATABRICKS_CLIENT_ID",
        "DATABRICKS_CLIENT_SECRET",
    ):
        monkeypatch.delenv(env_key, raising=False)

    with pytest.raises(ValueError, match="ZEROBUS_SERVER_ENDPOINT"):
        publish_events_via_zerobus(sample_event_batch, "recommender_dev.bronze.raw_user_events")


def test_publish_events_via_delta_fallback_writes_and_handles_empty(
    sample_event_batch: list[dict[str, Any]],
    mocker: MockerFixture,
) -> None:
    """Verify delta-direct fallback appends non-empty batches and short-circuits empty input."""
    fake_spark = mocker.MagicMock()
    empty_stats = publish_events_via_delta_fallback(fake_spark, [], "recommender_dev.bronze.raw_user_events")
    assert empty_stats.enqueued_count == 0
    fake_spark.createDataFrame.assert_not_called()

    stats = publish_events_via_delta_fallback(
        spark=fake_spark,
        events=sample_event_batch,
        target_table_fqn="recommender_dev.bronze.raw_user_events",
    )
    assert stats.mode == "delta-direct"
    assert stats.acked_count == 5
    fake_spark.createDataFrame.return_value.write.format.return_value.mode.return_value.saveAsTable.assert_called_once_with(
        "recommender_dev.bronze.raw_user_events"
    )


def test_stream_live_ecommerce_traffic_modes_and_validation(mocker: MockerFixture) -> None:
    """Verify stream_live_ecommerce_traffic handles delta-direct, missing spark validation, and zerobus dispatch."""
    products = generate_product_catalog()[:10]
    users = generate_user_personas(num_users=4, seed=7)
    mocker.patch("src.python.modules.ingestion.zerobus_producer.time.sleep")

    with pytest.raises(ValueError, match="spark session is required"):
        stream_live_ecommerce_traffic(
            users=users,
            products=products,
            target_table_fqn="recommender_dev.bronze.raw_user_events",
            events_per_second=2,
            duration_seconds=1,
            mode="delta-direct",
            spark=None,
        )

    fake_spark = mocker.MagicMock()
    delta_stats = stream_live_ecommerce_traffic(
        users=users,
        products=products,
        target_table_fqn="recommender_dev.bronze.raw_user_events",
        events_per_second=3,
        duration_seconds=1,
        mode="delta-direct",
        spark=fake_spark,
    )
    assert delta_stats.mode == "delta-direct"
    assert delta_stats.enqueued_count == 3

    pub_mock = mocker.patch("src.python.modules.ingestion.zerobus_producer.publish_events_via_zerobus")
    stream_live_ecommerce_traffic(
        users=users,
        products=products,
        target_table_fqn="recommender_dev.bronze.raw_user_events",
        events_per_second=2,
        duration_seconds=1,
        mode="zerobus",
    )
    pub_mock.assert_called_once()
