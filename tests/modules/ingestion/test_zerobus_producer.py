"""Unit tests for the non-blocking Databricks Zerobus gRPC producer and Delta fallback."""

from __future__ import annotations

from typing import Any

import pytest
from pytest_mock import MockerFixture

from src.python.modules.ingestion.zerobus_producer import (
    publish_events_via_delta_fallback,
    publish_events_via_zerobus,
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
    assert stats.acked_count == 5
    assert stats.error_count == 0
    assert fake_stream.flush.call_count == 3  # at 2, 4, and final flush
    fake_stream.close.assert_called_once()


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


def test_publish_events_via_delta_fallback_writes_via_spark(
    sample_event_batch: list[dict[str, Any]],
    mocker: MockerFixture,
) -> None:
    """Verify delta-direct fallback appends DataFrame into target Unity Catalog table."""
    fake_spark = mocker.MagicMock()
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
