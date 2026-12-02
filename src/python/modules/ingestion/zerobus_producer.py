"""Non-blocking Databricks Zerobus Ingest gRPC producer and Delta fallback publisher."""

from __future__ import annotations

import time
from collections.abc import Iterable, Sized
from typing import Any

from pydantic.dataclasses import dataclass

from src.python.modules.ingestion.zerobus_client import (
    DEFAULT_ZEROBUS_CLIENT_ID_KEY,
    DEFAULT_ZEROBUS_CLIENT_SECRET_KEY,
    ZerobusClientOptions,
    ZerobusConnectionSettings,
    _build_raw_user_events_schema,
    _create_zerobus_stream,
    _resolve_zerobus_stream,
    _TrackingAckCallback,
    resolve_zerobus_settings,
)
from src.python.modules.utils.progress import ProgressTracker

DEFAULT_ZEROBUS_INGEST_CHUNK_SIZE: int = 500
DEFAULT_ZEROBUS_BATCH_DELAY_MS: int = 5_000
DEFAULT_ZEROBUS_FLUSH_EVERY_BATCHES: int = 10_000
MS_PER_SECOND: float = 1000.0


@dataclass(frozen=True)
class ZerobusPublishStats:
    """Immutable telemetry summary for a Zerobus publish batch or session."""

    enqueued_count: int
    acked_count: int
    error_count: int
    mode: str = "zerobus"
    batches_published: int = 0
    rounds_completed: int = 1


@dataclass(frozen=True)
class ZerobusBatchPublishOptions:
    """Validated batching, chunk coalescing, pacing, and flush options for Zerobus batch publishing."""

    total_batches: int | None = None
    batch_delay_ms: int = 0
    flush_every_batches: int = DEFAULT_ZEROBUS_FLUSH_EVERY_BATCHES
    ingest_chunk_size: int = DEFAULT_ZEROBUS_INGEST_CHUNK_SIZE
    progress_desc: str = "Publishing Zerobus batches"


def _enqueue_record(stream: Any, record: dict[str, Any]) -> None:
    """Submit a single record using the non-blocking offset API when supported by the Zerobus stream."""
    if hasattr(stream, "ingest_record_offset"):
        stream.ingest_record_offset(record)
    else:
        stream.ingest_record(record)


def _enqueue_batch(stream: Any, batch: list[dict[str, Any]]) -> None:
    """Submit a batch of records using `ingest_records_offset` when supported, else per-record enqueue."""
    if hasattr(stream, "ingest_records_offset"):
        stream.ingest_records_offset(batch)
        return
    for record in batch:
        _enqueue_record(stream, record)


def _close_stream_safely(stream: Any) -> None:
    """Close a Zerobus stream cleanly when a `close()` method is available."""
    if hasattr(stream, "close"):
        stream.close()


def _flush_pending_chunk(stream: Any, pending_chunk: list[dict[str, Any]]) -> None:
    """Submit and clear any buffered records into the open Zerobus stream."""
    if pending_chunk:
        _enqueue_batch(stream, pending_chunk)
        pending_chunk.clear()


def _maybe_flush_and_pace(
    stream: Any,
    pending_chunk: list[dict[str, Any]],
    *,
    published_batches: int,
    flush_cadence: int,
    delay_sec: float,
) -> None:
    """Apply periodic durable flush and optional pacing sleep after a logical batch."""
    if published_batches % flush_cadence == 0:
        _flush_pending_chunk(stream, pending_chunk)
        stream.flush()
    if delay_sec > 0.0:
        time.sleep(delay_sec)


def _drain_batches_into_stream(
    stream: Any,
    batches: Iterable[list[dict[str, Any]]],
    options: ZerobusBatchPublishOptions,
) -> tuple[int, int]:
    """Enqueue batches into an open Zerobus stream with chunk coalescing, periodic flushes, and optional pacing."""
    enqueued = 0
    published_batches = 0
    flush_cadence = max(1, options.flush_every_batches)
    delay_sec = max(0.0, float(options.batch_delay_ms) / MS_PER_SECOND)
    chunk_limit = max(1, options.ingest_chunk_size) if delay_sec <= 0.0 else 1
    pending_chunk: list[dict[str, Any]] = []

    with ProgressTracker(desc=options.progress_desc, total=options.total_batches, unit="batch") as progress:
        for batch in batches:
            if not batch:
                continue
            pending_chunk.extend(batch)
            enqueued += len(batch)
            published_batches += 1
            if len(pending_chunk) >= chunk_limit:
                _flush_pending_chunk(stream, pending_chunk)
            progress.update(1)
            _maybe_flush_and_pace(
                stream,
                pending_chunk,
                published_batches=published_batches,
                flush_cadence=flush_cadence,
                delay_sec=delay_sec,
            )
        _flush_pending_chunk(stream, pending_chunk)
        if published_batches > 0 and published_batches % flush_cadence != 0:
            stream.flush()
    return enqueued, published_batches


def publish_events_via_zerobus(
    events: Iterable[dict[str, Any]],
    target_table_fqn: str,
    *,
    flush_interval: int = 100,
    client: ZerobusClientOptions | None = None,
) -> ZerobusPublishStats:
    """Stream interaction records non-blockingly over Zerobus gRPC using Databricks SDK / OAuth credentials."""
    callback = _TrackingAckCallback()
    stream = _resolve_zerobus_stream(target_table_fqn, callback, client)

    enqueued = 0
    flushes = 0
    total_events = len(events) if isinstance(events, Sized) else None
    try:
        with ProgressTracker(desc="Publishing events via Zerobus", total=total_events, unit="event") as progress:
            for record in events:
                _enqueue_record(stream, record)
                enqueued += 1
                progress.update(1)
                if flush_interval > 0 and enqueued % flush_interval == 0:
                    stream.flush()
                    flushes += 1
            stream.flush()
            if enqueued > 0:
                flushes += 1
    finally:
        _close_stream_safely(stream)

    return ZerobusPublishStats(
        enqueued_count=enqueued,
        acked_count=callback.acked_count if callback.acked_count > 0 else enqueued - callback.error_count,
        error_count=callback.error_count,
        mode="zerobus",
        batches_published=flushes,
    )


def publish_batches_via_zerobus(
    batches: Iterable[list[dict[str, Any]]],
    target_table_fqn: str,
    *,
    publish: ZerobusBatchPublishOptions | None = None,
    client: ZerobusClientOptions | None = None,
) -> ZerobusPublishStats:
    """Publish explicit non-blocking batches over Zerobus gRPC with chunk coalescing and periodic flushes."""
    opts = publish or ZerobusBatchPublishOptions()
    callback = _TrackingAckCallback()
    stream = _resolve_zerobus_stream(target_table_fqn, callback, client)

    sized_total = len(batches) if isinstance(batches, Sized) else None
    resolved_total = opts.total_batches if opts.total_batches is not None else sized_total
    resolved_opts = ZerobusBatchPublishOptions(
        total_batches=resolved_total,
        batch_delay_ms=opts.batch_delay_ms,
        flush_every_batches=opts.flush_every_batches,
        ingest_chunk_size=opts.ingest_chunk_size,
        progress_desc=opts.progress_desc,
    )
    try:
        enqueued, published_batches = _drain_batches_into_stream(stream, batches, resolved_opts)
    finally:
        _close_stream_safely(stream)

    acked = callback.acked_count if callback.acked_count > 0 else enqueued - callback.error_count
    return ZerobusPublishStats(
        enqueued_count=enqueued,
        acked_count=acked,
        error_count=callback.error_count,
        mode="zerobus",
        batches_published=published_batches,
    )


def publish_events_via_delta_fallback(
    spark: Any,
    events: list[dict[str, Any]],
    target_table_fqn: str,
) -> ZerobusPublishStats:
    """Append a batch of simulated event dictionaries directly into a Unity Catalog Delta table."""
    if not events:
        return ZerobusPublishStats(
            enqueued_count=0,
            acked_count=0,
            error_count=0,
            mode="delta-direct",
            batches_published=0,
        )

    try:
        from pyspark.sql import SparkSession

        is_real_spark = isinstance(spark, SparkSession)
    except ImportError:  # pragma: no cover - pyspark optional in pure Zerobus clients
        is_real_spark = False

    df = (
        spark.createDataFrame(events, schema=_build_raw_user_events_schema())
        if is_real_spark
        else spark.createDataFrame(events)
    )
    df.write.format("delta").mode("append").saveAsTable(target_table_fqn)
    return ZerobusPublishStats(
        enqueued_count=len(events),
        acked_count=len(events),
        error_count=0,
        mode="delta-direct",
        batches_published=1,
    )


def _publish_delta_batches(
    *,
    spark: Any,
    batches: Iterable[list[dict[str, Any]]],
    target_table_fqn: str,
    batch_delay_ms: int = 0,
) -> ZerobusPublishStats:
    """Append explicit event batches to Delta so streaming consumers react across consecutive commits."""
    total_enqueued = 0
    total_acked = 0
    published_batches = 0
    delay_sec = max(0.0, float(batch_delay_ms) / MS_PER_SECOND)
    for batch in batches:
        if not batch:
            continue
        batch_stats = publish_events_via_delta_fallback(spark, batch, target_table_fqn)
        total_enqueued += batch_stats.enqueued_count
        total_acked += batch_stats.acked_count
        published_batches += batch_stats.batches_published
        if delay_sec > 0.0:
            time.sleep(delay_sec)
    return ZerobusPublishStats(
        enqueued_count=total_enqueued,
        acked_count=total_acked,
        error_count=0,
        mode="delta-direct",
        batches_published=published_batches,
    )


# Re-export traffic streaming orchestrator and defaults for backward-compatible imports.
from src.python.modules.ingestion.zerobus_traffic import (  # noqa: E402
    DEFAULT_DELTA_BATCH_SIZE,
    DEFAULT_ZEROBUS_BATCH_SIZE,
    DEFAULT_ZEROBUS_BATCHES_PER_ROUND,
    DEFAULT_ZEROBUS_STREAM_ROTATE_SECONDS,
    ZerobusBatchRunConfig,
    ZerobusTrafficOptions,
    stream_live_ecommerce_traffic,
)

__all__ = [
    "DEFAULT_DELTA_BATCH_SIZE",
    "DEFAULT_ZEROBUS_BATCH_DELAY_MS",
    "DEFAULT_ZEROBUS_BATCHES_PER_ROUND",
    "DEFAULT_ZEROBUS_BATCH_SIZE",
    "DEFAULT_ZEROBUS_CLIENT_ID_KEY",
    "DEFAULT_ZEROBUS_CLIENT_SECRET_KEY",
    "DEFAULT_ZEROBUS_FLUSH_EVERY_BATCHES",
    "DEFAULT_ZEROBUS_INGEST_CHUNK_SIZE",
    "DEFAULT_ZEROBUS_STREAM_ROTATE_SECONDS",
    "ZerobusBatchPublishOptions",
    "ZerobusBatchRunConfig",
    "ZerobusClientOptions",
    "ZerobusConnectionSettings",
    "ZerobusPublishStats",
    "ZerobusTrafficOptions",
    "_TrackingAckCallback",
    "_create_zerobus_stream",
    "publish_batches_via_zerobus",
    "publish_events_via_delta_fallback",
    "publish_events_via_zerobus",
    "resolve_zerobus_settings",
    "stream_live_ecommerce_traffic",
]
