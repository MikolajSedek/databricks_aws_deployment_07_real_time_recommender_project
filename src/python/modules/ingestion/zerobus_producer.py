"""Non-blocking Databricks Zerobus Ingest gRPC producer with AckCallback and Delta fallback."""

from __future__ import annotations

import importlib
import logging
import os
import threading
import time
from collections.abc import Iterable
from typing import Any

from pydantic.dataclasses import dataclass

from src.python.modules.ingestion.event_simulator import iterate_live_session_events

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ZerobusPublishStats:
    """Immutable telemetry summary for a Zerobus publish batch or session."""

    enqueued_count: int
    acked_count: int
    error_count: int
    mode: str = "zerobus"


class _TrackingAckCallback:
    """Thread-safe Zerobus AckCallback tracking durable offsets and transient errors."""

    def __init__(self) -> None:
        """Initialize atomic counters for durable acknowledgments and errors."""
        self._lock = threading.Lock()
        self.acked_count = 0
        self.error_count = 0
        self.last_error: str | None = None

    def on_ack(self, offset: Any) -> None:
        """Record a durable Zerobus acknowledgment for the committed record offset."""
        _ = offset
        with self._lock:
            self.acked_count += 1

    def on_error(self, offset: Any, error_message: str) -> None:
        """Record a Zerobus delivery error for logging and telemetry."""
        with self._lock:
            self.error_count += 1
            self.last_error = f"offset={offset}: {error_message}"
        logger.warning("Zerobus AckCallback error at offset=%s: %s", offset, error_message)


def _create_zerobus_stream(
    target_table_fqn: str,
    server_endpoint: str,
    workspace_url: str,
    client_id: str,
    client_secret: str,
    ack_callback: Any,
) -> Any:
    """Instantiate a Databricks Zerobus SDK stream configured for JSON/Protobuf table ingestion."""
    sdk_mod = importlib.import_module("zerobus.sdk.sync")
    sdk = sdk_mod.ZerobusSdk(server_endpoint, workspace_url)
    table_properties = sdk_mod.TableProperties(target_table_fqn)
    stream_options = sdk_mod.StreamConfigurationOptions(
        record_type=sdk_mod.RecordType.JSON,
        ack_callback=ack_callback,
    )
    return sdk.create_stream(client_id, client_secret, table_properties, stream_options)


def publish_events_via_zerobus(
    events: Iterable[dict[str, Any]],
    target_table_fqn: str,
    flush_interval: int = 100,
    server_endpoint: str | None = None,
    workspace_url: str | None = None,
    stream_factory: Any | None = None,
) -> ZerobusPublishStats:
    """Stream interaction records non-blockingly over Zerobus gRPC using runtime OAuth env vars."""
    resolved_endpoint = server_endpoint or os.environ.get("ZEROBUS_SERVER_ENDPOINT", "")
    resolved_workspace = workspace_url or os.environ.get("DATABRICKS_HOST", "")
    client_id = os.environ.get("DATABRICKS_CLIENT_ID", "")
    client_secret = os.environ.get("DATABRICKS_CLIENT_SECRET", "")

    if stream_factory is None and not all((resolved_endpoint, resolved_workspace, client_id, client_secret)):
        raise ValueError(
            "Zerobus ingestion requires runtime environment variables: "
            "ZEROBUS_SERVER_ENDPOINT, DATABRICKS_HOST, DATABRICKS_CLIENT_ID, DATABRICKS_CLIENT_SECRET."
        )

    callback = _TrackingAckCallback()
    stream = (
        stream_factory(target_table_fqn, callback)
        if stream_factory is not None
        else _create_zerobus_stream(
            target_table_fqn=target_table_fqn,
            server_endpoint=resolved_endpoint,
            workspace_url=resolved_workspace,
            client_id=client_id,
            client_secret=client_secret,
            ack_callback=callback,
        )
    )

    enqueued = 0
    try:
        for record in events:
            if hasattr(stream, "ingest_record_offset"):
                stream.ingest_record_offset(record)
            else:
                stream.ingest_record(record)
            enqueued += 1
            if flush_interval > 0 and enqueued % flush_interval == 0:
                stream.flush()
        stream.flush()
    finally:
        if hasattr(stream, "close"):
            stream.close()

    return ZerobusPublishStats(
        enqueued_count=enqueued,
        acked_count=callback.acked_count if callback.acked_count > 0 else enqueued - callback.error_count,
        error_count=callback.error_count,
        mode="zerobus",
    )


def publish_events_via_delta_fallback(
    spark: Any,
    events: list[dict[str, Any]],
    target_table_fqn: str,
) -> ZerobusPublishStats:
    """Append a batch of simulated event dictionaries directly into a Unity Catalog Delta table."""
    if not events:
        return ZerobusPublishStats(enqueued_count=0, acked_count=0, error_count=0, mode="delta-direct")

    df = spark.createDataFrame(events)
    df.write.format("delta").mode("append").saveAsTable(target_table_fqn)
    return ZerobusPublishStats(
        enqueued_count=len(events),
        acked_count=len(events),
        error_count=0,
        mode="delta-direct",
    )


def stream_live_ecommerce_traffic(
    users: list[dict[str, Any]],
    products: list[dict[str, Any]],
    target_table_fqn: str,
    events_per_second: int = 25,
    duration_seconds: int = 300,
    mode: str = "zerobus",
    spark: Any | None = None,
    seed: int = 42,
) -> ZerobusPublishStats:
    """Generate and publish live realistic Markov-chain traffic at a controlled rate."""
    total_target = max(1, events_per_second * duration_seconds)
    event_iter = iterate_live_session_events(users=users, products=products, seed=seed)
    sleep_interval = 1.0 / float(max(1, events_per_second))

    def _paced_events() -> Iterable[dict[str, Any]]:
        """Yield simulated session events throttled to the configured EPS rate until deadline."""
        deadline = time.monotonic() + float(duration_seconds)
        for emitted, evt in enumerate(event_iter):
            if emitted >= total_target or time.monotonic() >= deadline:
                break
            yield evt
            if sleep_interval > 0:
                time.sleep(min(sleep_interval, 0.25))

    if mode == "delta-direct":
        if spark is None:
            raise ValueError("spark session is required when mode='delta-direct'.")
        batch = list(_paced_events())
        return publish_events_via_delta_fallback(spark=spark, events=batch, target_table_fqn=target_table_fqn)

    return publish_events_via_zerobus(
        events=_paced_events(),
        target_table_fqn=target_table_fqn,
        flush_interval=max(10, events_per_second * 2),
    )
