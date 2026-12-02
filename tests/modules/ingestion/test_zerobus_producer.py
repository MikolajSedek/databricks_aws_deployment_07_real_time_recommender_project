"""Unit tests for the non-blocking Databricks Zerobus gRPC producer and Delta fallback."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from pytest_mock import MockerFixture

from src.python.modules.ingestion.catalog_generator import generate_product_catalog, generate_user_personas
from src.python.modules.ingestion.zerobus_producer import (
    DEFAULT_ZEROBUS_BATCH_DELAY_MS,
    ZerobusBatchPublishOptions,
    ZerobusBatchRunConfig,
    ZerobusClientOptions,
    ZerobusConnectionSettings,
    ZerobusTrafficOptions,
    _create_zerobus_stream,
    _TrackingAckCallback,
    publish_batches_via_zerobus,
    publish_events_via_delta_fallback,
    publish_events_via_zerobus,
    resolve_zerobus_settings,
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


def test_tracking_ack_callback_is_compatible_with_zerobus_sdk() -> None:
    """Verify _TrackingAckCallback subclasses zerobus.sdk.shared.AckCallback when SDK is installed."""
    from zerobus.sdk.shared import AckCallback, RecordType, StreamConfigurationOptions

    callback = _TrackingAckCallback()
    assert isinstance(callback, AckCallback)
    opts = StreamConfigurationOptions(record_type=RecordType.JSON, ack_callback=callback)
    assert opts is not None


def test_resolve_zerobus_settings_uses_databricks_sdk_and_secret_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify WorkspaceClient host/ID auto-discovery and Databricks Secret Scope OAuth lookup."""
    for env_key in (
        "ZEROBUS_SERVER_ENDPOINT",
        "ZEROBUS_REGION",
        "ZEROBUS_SECRET_SCOPE",
        "DATABRICKS_HOST",
        "DATABRICKS_WORKSPACE_URL",
        "DATABRICKS_CLIENT_ID",
        "DATABRICKS_CLIENT_SECRET",
    ):
        monkeypatch.delenv(env_key, raising=False)

    fake_ws = SimpleNamespace(
        config=SimpleNamespace(host="dbc-example.cloud.databricks.com"),
        get_workspace_id=lambda: 1234567890123456,
    )
    secrets = {
        ("recommender-zerobus-dev", "client_id"): "sp-app-id",
        ("recommender-zerobus-dev", "client_secret"): "mock-secret-val",  # pragma: allowlist secret
    }
    settings = resolve_zerobus_settings(
        ZerobusClientOptions(
            zerobus_region="eu-central-1",
            secret_scope="recommender-zerobus-dev",  # pragma: allowlist secret
            workspace_client=fake_ws,
            secret_reader=lambda scope, key: secrets[(scope, key)],
        )
    )
    assert settings.server_endpoint == "https://1234567890123456.zerobus.eu-central-1.cloud.databricks.com"
    assert settings.workspace_url == "https://dbc-example.cloud.databricks.com"
    assert settings.client_id == "sp-app-id"
    assert "mock-secret-val" not in repr(settings)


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
        client=ZerobusClientOptions(stream_factory=_factory),
    )
    assert stats.enqueued_count == 5
    assert stats.acked_count == 4
    assert stats.error_count == 1
    assert fake_stream.flush.call_count == 3  # at 2, 4, and final flush
    fake_stream.close.assert_called_once()


def test_publish_batches_via_zerobus_flushes_periodically_and_coalesces_chunks(
    sample_event_batch: list[dict[str, Any]],
    mocker: MockerFixture,
) -> None:
    """Verify publish_batches_via_zerobus coalesces chunks into ingest_records_offset and flushes per cadence."""
    fake_stream = mocker.MagicMock()
    wire_chunk_sizes: list[int] = []

    def _factory(_table: str, callback: Any) -> Any:
        def _ingest_batch(records: list[dict[str, Any]]) -> None:
            wire_chunk_sizes.append(len(records))
            for rec in records:
                callback.on_ack(rec["event_id"])

        fake_stream.ingest_records_offset.side_effect = _ingest_batch
        return fake_stream

    batches = [sample_event_batch[:2], sample_event_batch[2:4], sample_event_batch[4:]]
    stats = publish_batches_via_zerobus(
        batches=batches,
        target_table_fqn="recommender_dev.bronze.raw_user_events",
        publish=ZerobusBatchPublishOptions(flush_every_batches=2, ingest_chunk_size=10),
        client=ZerobusClientOptions(stream_factory=_factory),
    )
    assert stats.batches_published == 3
    assert stats.enqueued_count == 5
    assert stats.acked_count == 5
    assert stats.error_count == 0
    assert wire_chunk_sizes == [4, 1]  # Coalesced batches 1+2 before flush #1, then batch 3 before final flush
    assert fake_stream.flush.call_count == 2  # after batch 2 and final batch 3
    fake_stream.close.assert_called_once()


def test_publish_batches_via_zerobus_sleeps_5s_per_batch_by_default(
    sample_event_batch: list[dict[str, Any]],
    mocker: MockerFixture,
) -> None:
    """Verify 5-second batch delay default sleeps 5.0s after each batch and sends batches immediately."""
    assert DEFAULT_ZEROBUS_BATCH_DELAY_MS == 5_000
    assert ZerobusBatchRunConfig(num_batches=3).batch_delay_ms == 5_000

    fake_stream = mocker.MagicMock()
    wire_chunk_sizes: list[int] = []

    def _factory(_table: str, callback: Any) -> Any:
        def _ingest_batch(records: list[dict[str, Any]]) -> None:
            wire_chunk_sizes.append(len(records))
            for rec in records:
                callback.on_ack(rec["event_id"])

        fake_stream.ingest_records_offset.side_effect = _ingest_batch
        return fake_stream

    sleep_mock = mocker.patch("src.python.modules.ingestion.zerobus_producer.time.sleep")
    batches = [sample_event_batch[:2], sample_event_batch[2:4], sample_event_batch[4:]]
    stats = publish_batches_via_zerobus(
        batches=batches,
        target_table_fqn="recommender_dev.bronze.raw_user_events",
        publish=ZerobusBatchPublishOptions(
            batch_delay_ms=DEFAULT_ZEROBUS_BATCH_DELAY_MS,
            flush_every_batches=1,
            ingest_chunk_size=500,
        ),
        client=ZerobusClientOptions(stream_factory=_factory),
    )
    assert stats.batches_published == 3
    assert stats.enqueued_count == 5
    assert wire_chunk_sizes == [2, 2, 1]
    assert fake_stream.flush.call_count == 3
    assert sleep_mock.call_args_list == [mocker.call(5.0), mocker.call(5.0), mocker.call(5.0)]


def test_publish_events_via_zerobus_supports_legacy_ingest_record_and_sdk_factory(
    sample_event_batch: list[dict[str, Any]],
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
        client=ZerobusClientOptions(stream_factory=lambda _tbl, _cb: legacy_stream),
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
    mocker.patch("src.python.modules.ingestion.zerobus_client.importlib.import_module", return_value=fake_sdk_mod)

    _create_zerobus_stream(
        target_table_fqn="recommender_prod.bronze.raw_user_events",
        settings=ZerobusConnectionSettings(
            server_endpoint="zerobus.example.local",
            workspace_url="https://workspace.example.local",
            client_id="sp-client-id",
            client_secret="mock-sp-secret",  # pragma: allowlist secret
        ),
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
        "ZEROBUS_REGION",
        "ZEROBUS_SECRET_SCOPE",
        "DATABRICKS_HOST",
        "DATABRICKS_WORKSPACE_URL",
        "DATABRICKS_CLIENT_ID",
        "DATABRICKS_CLIENT_SECRET",
    ):
        monkeypatch.delenv(env_key, raising=False)

    with pytest.raises(ValueError, match="ZEROBUS_SERVER_ENDPOINT"):
        publish_events_via_zerobus(
            sample_event_batch,
            "recommender_dev.bronze.raw_user_events",
            client=ZerobusClientOptions(workspace_client=SimpleNamespace(config=SimpleNamespace(host=""))),
        )


def test_resolve_zerobus_settings_discovers_region_from_metastore_summary(
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
) -> None:
    """Verify Zerobus endpoint auto-discovery falls back to metastores.summary().region when region is omitted."""
    monkeypatch.delenv("ZEROBUS_SERVER_ENDPOINT", raising=False)
    monkeypatch.delenv("ZEROBUS_REGION", raising=False)
    monkeypatch.delenv("DATABRICKS_HOST", raising=False)
    monkeypatch.delenv("DATABRICKS_WORKSPACE_URL", raising=False)
    fake_client = mocker.MagicMock()
    fake_client.config.host = "https://dbc-example.cloud.databricks.com"
    fake_client.get_workspace_id.return_value = 1234567890123456
    fake_client.metastores.summary.return_value = SimpleNamespace(region="eu-central-1")

    settings = resolve_zerobus_settings(
        ZerobusClientOptions(
            secret_scope="recommender-zerobus-dev",  # pragma: allowlist secret
            workspace_client=fake_client,
            secret_reader=lambda _s, key: "sp-id" if key == "client_id" else "sp-secret",
        )
    )
    assert settings.server_endpoint == "https://1234567890123456.zerobus.eu-central-1.cloud.databricks.com"
    assert settings.workspace_url == "https://dbc-example.cloud.databricks.com"


def test_resolve_zerobus_settings_prefers_spark_workspace_url_over_shard_host(
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
) -> None:
    """Verify spark.databricks.workspaceUrl overrides shard-level WorkspaceClient().config.host."""
    for env_key in ("ZEROBUS_SERVER_ENDPOINT", "ZEROBUS_REGION", "DATABRICKS_HOST", "DATABRICKS_WORKSPACE_URL"):
        monkeypatch.delenv(env_key, raising=False)
    fake_client = mocker.MagicMock()
    fake_client.config.host = "https://region-shard.cloud.databricks.com"
    fake_client.get_workspace_id.return_value = 1234567890123456
    fake_client.metastores.summary.return_value = SimpleNamespace(region="eu-central-1")
    fake_spark = mocker.MagicMock()
    fake_spark.conf.get.return_value = "dbc-example-0001.cloud.databricks.com"

    settings = resolve_zerobus_settings(
        ZerobusClientOptions(
            secret_scope="recommender-zerobus-dev",  # pragma: allowlist secret
            workspace_client=fake_client,
            spark=fake_spark,
            secret_reader=lambda _s, key: "sp-id" if key == "client_id" else "sp-secret",
        )
    )
    assert settings.workspace_url == "https://dbc-example-0001.cloud.databricks.com"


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
    """Verify stream_live_ecommerce_traffic handles fixed num_batches, delta micro-batches, and zerobus."""
    products = generate_product_catalog()[:10]
    users = generate_user_personas(num_users=4, seed=7)
    mocker.patch("src.python.modules.ingestion.zerobus_traffic.time.sleep")

    with pytest.raises(ValueError, match="spark session is required"):
        stream_live_ecommerce_traffic(
            users=users,
            products=products,
            target_table_fqn="recommender_dev.bronze.raw_user_events",
            options=ZerobusTrafficOptions(
                events_per_second=2,
                duration_seconds=1,
                mode="delta-direct",
                client=ZerobusClientOptions(spark=None),
            ),
        )

    fake_spark = mocker.MagicMock()
    delta_stats = stream_live_ecommerce_traffic(
        users=users,
        products=products,
        target_table_fqn="recommender_dev.bronze.raw_user_events",
        options=ZerobusTrafficOptions(
            events_per_second=3,
            duration_seconds=1,
            mode="delta-direct",
            delta_batch_size=2,
            client=ZerobusClientOptions(spark=fake_spark),
        ),
    )
    assert delta_stats.mode == "delta-direct"
    assert delta_stats.enqueued_count == 3
    assert fake_spark.createDataFrame.call_count == 2  # 2 + 1 micro-batches

    batch_pub_mock = mocker.patch("src.python.modules.ingestion.zerobus_traffic.publish_batches_via_zerobus")
    stream_live_ecommerce_traffic(
        users=users,
        products=products,
        target_table_fqn="recommender_dev.bronze.raw_user_events",
        options=ZerobusTrafficOptions(
            mode="zerobus",
            batch_run=ZerobusBatchRunConfig(
                num_batches=4,
                batch_size=3,
                batch_delay_ms=10,
                flush_every_batches=2,
            ),
            client=ZerobusClientOptions(
                secret_scope="recommender-zerobus-dev",  # pragma: allowlist secret
            ),
        ),
    )
    batch_pub_mock.assert_called_once()
    assert batch_pub_mock.call_args.kwargs["publish"].total_batches == 4
    assert batch_pub_mock.call_args.kwargs["publish"].flush_every_batches == 2


def test_stream_live_ecommerce_traffic_runs_chunked_markov_rounds_and_rotates_stream(
    mocker: MockerFixture,
) -> None:
    """Verify multi-round Markov execution re-runs 10k-style chunks to total target and rotates aged streams."""
    products = generate_product_catalog()[:10]
    users = generate_user_personas(num_users=4, seed=11)
    opened_streams: list[Any] = []

    def _factory(_table: str, callback: Any) -> Any:
        stream = mocker.MagicMock()

        def _ingest_batch(records: list[dict[str, Any]]) -> None:
            for rec in records:
                callback.on_ack(rec["event_id"])

        stream.ingest_records_offset.side_effect = _ingest_batch
        opened_streams.append(stream)
        return stream

    stats = stream_live_ecommerce_traffic(
        users=users,
        products=products,
        target_table_fqn="recommender_dev.bronze.raw_user_events",
        options=ZerobusTrafficOptions(
            mode="zerobus",
            batch_run=ZerobusBatchRunConfig(
                num_batches=7,
                batches_per_round=3,
                batch_size=2,
                batch_delay_ms=0,
                flush_every_batches=3,
                ingest_chunk_size=4,
                stream_rotate_seconds=3600.0,
            ),
            client=ZerobusClientOptions(stream_factory=_factory),
        ),
    )
    assert stats.rounds_completed == 3  # 3 + 3 + 1 batches
    assert stats.batches_published == 7
    assert stats.enqueued_count == 14
    assert stats.acked_count == 14
    assert stats.error_count == 0
    assert len(opened_streams) == 1  # Stream reused across fast rounds
    assert opened_streams[0].flush.call_count == 3  # Flushed at end of each round
    opened_streams[0].close.assert_called_once()

    # Force stream rotation between rounds using tiny positive threshold and advancing monotonic clock
    opened_streams.clear()
    monotonic_ticks = iter([0.0, 0.0, 2.0, 2.0, 5.0, 5.0, 8.0, 8.0, 10.0])
    mocker.patch(
        "src.python.modules.ingestion.zerobus_traffic.time.monotonic",
        side_effect=lambda: next(monotonic_ticks, 10.0),
    )
    rotated_stats = stream_live_ecommerce_traffic(
        users=users,
        products=products,
        target_table_fqn="recommender_dev.bronze.raw_user_events",
        options=ZerobusTrafficOptions(
            mode="zerobus",
            batch_run=ZerobusBatchRunConfig(
                num_batches=4,
                batches_per_round=2,
                batch_size=2,
                batch_delay_ms=0,
                flush_every_batches=2,
                stream_rotate_seconds=1.0,
            ),
            client=ZerobusClientOptions(stream_factory=_factory),
        ),
    )
    assert rotated_stats.rounds_completed == 2
    assert len(opened_streams) == 2
    assert all(s.close.call_count == 1 for s in opened_streams)
