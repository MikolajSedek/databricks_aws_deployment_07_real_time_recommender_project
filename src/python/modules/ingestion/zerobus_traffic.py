"""Live Markov-chain e-commerce traffic orchestration over Zerobus gRPC or Delta fallback."""

from __future__ import annotations

import dataclasses
import math
import time
from collections.abc import Callable, Iterable, Iterator
from typing import Any

from loguru import logger
from pydantic.dataclasses import dataclass

from src.python.modules.ingestion.event_simulator import iterate_live_session_events
from src.python.modules.ingestion.zerobus_client import (
    ZerobusClientOptions,
    _resolve_zerobus_stream,
    _TrackingAckCallback,
)
from src.python.modules.ingestion.zerobus_producer import (
    DEFAULT_ZEROBUS_BATCH_DELAY_MS,
    DEFAULT_ZEROBUS_FLUSH_EVERY_BATCHES,
    DEFAULT_ZEROBUS_INGEST_CHUNK_SIZE,
    ZerobusBatchPublishOptions,
    ZerobusPublishStats,
    _close_stream_safely,
    _drain_batches_into_stream,
    _publish_delta_batches,
    publish_batches_via_zerobus,
    publish_events_via_zerobus,
)

DEFAULT_ZEROBUS_BATCH_SIZE: int = 5
DEFAULT_ZEROBUS_BATCHES_PER_ROUND: int = 10_000
DEFAULT_ZEROBUS_STREAM_ROTATE_SECONDS: float = 1800.0  # Rotate stream at 30m (well before 3600s OAuth TTL)
DEFAULT_DELTA_BATCH_SIZE: int = 50
DEFAULT_PACING_SLEEP_CAP_SECONDS: float = 0.25
DEFAULT_FLUSH_MULTIPLIER: int = 2
MIN_ZEROBUS_FLUSH_INTERVAL: int = 10


@dataclass(frozen=True)
class ZerobusBatchRunConfig:
    """Validated configuration governing fixed-count and multi-round Markov Zerobus publishing."""

    num_batches: int
    batches_per_round: int = DEFAULT_ZEROBUS_BATCHES_PER_ROUND
    batch_size: int = DEFAULT_ZEROBUS_BATCH_SIZE
    batch_delay_ms: int = DEFAULT_ZEROBUS_BATCH_DELAY_MS
    flush_every_batches: int = DEFAULT_ZEROBUS_FLUSH_EVERY_BATCHES
    ingest_chunk_size: int = DEFAULT_ZEROBUS_INGEST_CHUNK_SIZE
    stream_rotate_seconds: float = DEFAULT_ZEROBUS_STREAM_ROTATE_SECONDS
    seed: int = 42


@dataclasses.dataclass(frozen=True)
class ZerobusTrafficOptions:
    """Bundled pacing, batch-run, mode, and client options for live e-commerce traffic streaming."""

    events_per_second: int = 25
    duration_seconds: int = 300
    mode: str = "zerobus"
    seed: int = 42
    delta_batch_size: int = DEFAULT_DELTA_BATCH_SIZE
    batch_run: ZerobusBatchRunConfig | None = None
    client: ZerobusClientOptions = dataclasses.field(default_factory=ZerobusClientOptions)


@dataclasses.dataclass(frozen=True)
class _TrafficCatalogTarget:
    """Users, products, and Unity Catalog target table shared across traffic streaming helpers."""

    users: list[dict[str, Any]]
    products: list[dict[str, Any]]
    target_table_fqn: str


def _chunk_events(events: Iterable[dict[str, Any]], batch_size: int) -> Iterator[list[dict[str, Any]]]:
    """Group an event iterable into fixed-size lists without buffering the entire stream."""
    resolved_size = max(1, batch_size)
    buffer: list[dict[str, Any]] = []
    for event in events:
        buffer.append(event)
        if len(buffer) >= resolved_size:
            yield buffer
            buffer = []
    if buffer:
        yield buffer


def _iter_fixed_count_batches(
    event_iter: Iterator[dict[str, Any]],
    *,
    num_batches: int,
    batch_size: int,
) -> Iterator[list[dict[str, Any]]]:
    """Yield exactly `num_batches` live event batches of size `batch_size` from the session generator."""
    resolved_size = max(1, batch_size)
    for _ in range(max(1, num_batches)):
        batch: list[dict[str, Any]] = []
        for _ in range(resolved_size):
            try:
                batch.append(next(event_iter))
            except StopIteration:
                break
        if not batch:
            break
        yield batch


def _iter_paced_events(
    event_iter: Iterator[dict[str, Any]],
    *,
    events_per_second: int,
    duration_seconds: int,
) -> Iterator[dict[str, Any]]:
    """Yield simulated session events throttled to the configured EPS rate until deadline."""
    total_target = max(1, events_per_second * duration_seconds)
    sleep_interval = 1.0 / float(max(1, events_per_second))
    deadline = time.monotonic() + float(duration_seconds)
    for emitted, evt in enumerate(event_iter):
        if emitted >= total_target or time.monotonic() >= deadline:
            break
        yield evt
        if sleep_interval > 0:
            time.sleep(min(sleep_interval, DEFAULT_PACING_SLEEP_CAP_SECONDS))


def _maybe_rotate_zerobus_stream(
    *,
    stream: Any,
    stream_opened_at: float,
    stream_rotate_seconds: float,
    opener: Callable[[], Any],
) -> tuple[Any, float]:
    """Reopen the Zerobus gRPC stream ahead of OAuth token TTL expiry while reusing it across fast rounds."""
    if stream_rotate_seconds <= 0.0 or (time.monotonic() - stream_opened_at) < stream_rotate_seconds:
        return stream, stream_opened_at
    logger.info("Rotating Zerobus gRPC stream after {:.0f}s to refresh OAuth token.", stream_rotate_seconds)
    _close_stream_safely(stream)
    return opener(), time.monotonic()


def _run_single_zerobus_round(
    stream: Any,
    target: _TrafficCatalogTarget,
    run_cfg: ZerobusBatchRunConfig,
    round_slice: tuple[int, int, int],
) -> tuple[int, int]:
    """Execute one fresh Markov-chain round of `round_batches` into the active Zerobus stream."""
    round_idx, total_rounds, round_batches = round_slice
    round_events = iterate_live_session_events(
        users=target.users, products=target.products, seed=run_cfg.seed + round_idx - 1
    )
    batch_iter = _iter_fixed_count_batches(round_events, num_batches=round_batches, batch_size=run_cfg.batch_size)
    publish_opts = ZerobusBatchPublishOptions(
        total_batches=round_batches,
        batch_delay_ms=run_cfg.batch_delay_ms,
        flush_every_batches=max(1, min(run_cfg.flush_every_batches, round_batches)),
        ingest_chunk_size=run_cfg.ingest_chunk_size,
        progress_desc=f"Zerobus round {round_idx}/{total_rounds}",
    )
    return _drain_batches_into_stream(stream, batch_iter, publish_opts)


def _stream_zerobus_in_rounds(
    target: _TrafficCatalogTarget,
    run_cfg: ZerobusBatchRunConfig,
    client: ZerobusClientOptions,
) -> ZerobusPublishStats:
    """Re-run bounded Markov-chain rounds (e.g. 10,000 batches/round) up to `run_cfg.num_batches` over Zerobus."""
    round_size = max(1, min(run_cfg.num_batches, run_cfg.batches_per_round))
    total_rounds = math.ceil(run_cfg.num_batches / round_size)
    callback = _TrackingAckCallback()

    def _open_stream() -> Any:
        return _resolve_zerobus_stream(target.target_table_fqn, callback, client)

    stream, stream_opened_at = _open_stream(), time.monotonic()
    started_at, total_enqueued, total_published, completed_rounds = stream_opened_at, 0, 0, 0
    try:
        for round_idx in range(1, total_rounds + 1):
            remaining = run_cfg.num_batches - total_published
            if remaining <= 0:
                break
            stream, stream_opened_at = _maybe_rotate_zerobus_stream(
                stream=stream,
                stream_opened_at=stream_opened_at,
                stream_rotate_seconds=run_cfg.stream_rotate_seconds,
                opener=_open_stream,
            )
            enqueued, published = _run_single_zerobus_round(
                stream, target, run_cfg, (round_idx, total_rounds, min(round_size, remaining))
            )
            total_enqueued, total_published, completed_rounds = (
                total_enqueued + enqueued,
                total_published + published,
                round_idx,
            )
            rate = total_published / max(1e-6, time.monotonic() - started_at)
            logger.info(
                "Completed Markov round {}/{}: batches={}/{} ({:.1f} batch/s, events={}, errors={})",
                round_idx,
                total_rounds,
                total_published,
                run_cfg.num_batches,
                rate,
                total_enqueued,
                callback.error_count,
            )
    finally:
        _close_stream_safely(stream)

    acked = callback.acked_count if callback.acked_count > 0 else total_enqueued - callback.error_count
    return ZerobusPublishStats(
        enqueued_count=total_enqueued,
        acked_count=acked,
        error_count=callback.error_count,
        mode="zerobus",
        batches_published=total_published,
        rounds_completed=completed_rounds,
    )


def _stream_fixed_batch_count(
    target: _TrafficCatalogTarget,
    run_cfg: ZerobusBatchRunConfig,
    options: ZerobusTrafficOptions,
) -> ZerobusPublishStats:
    """Publish a fixed number of live event batches via single-round or multi-round Markov execution."""
    if options.mode == "delta-direct":
        if options.client.spark is None:
            raise ValueError("spark session is required when mode='delta-direct'.")
        event_iter = iterate_live_session_events(users=target.users, products=target.products, seed=run_cfg.seed)
        batches = _iter_fixed_count_batches(event_iter, num_batches=run_cfg.num_batches, batch_size=run_cfg.batch_size)
        return _publish_delta_batches(
            spark=options.client.spark,
            batches=batches,
            target_table_fqn=target.target_table_fqn,
            batch_delay_ms=run_cfg.batch_delay_ms,
        )

    if run_cfg.batches_per_round > 0 and run_cfg.num_batches > run_cfg.batches_per_round:
        return _stream_zerobus_in_rounds(target, run_cfg, options.client)

    event_iter = iterate_live_session_events(users=target.users, products=target.products, seed=run_cfg.seed)
    batches = _iter_fixed_count_batches(event_iter, num_batches=run_cfg.num_batches, batch_size=run_cfg.batch_size)
    publish_opts = ZerobusBatchPublishOptions(
        total_batches=run_cfg.num_batches,
        batch_delay_ms=run_cfg.batch_delay_ms,
        flush_every_batches=run_cfg.flush_every_batches,
        ingest_chunk_size=run_cfg.ingest_chunk_size,
    )
    return publish_batches_via_zerobus(batches, target.target_table_fqn, publish=publish_opts, client=options.client)


def _stream_paced_traffic(
    target: _TrafficCatalogTarget,
    options: ZerobusTrafficOptions,
) -> ZerobusPublishStats:
    """Publish live Markov-chain traffic throttled to `events_per_second` for `duration_seconds`."""
    event_iter = iterate_live_session_events(users=target.users, products=target.products, seed=options.seed)
    paced = _iter_paced_events(
        event_iter,
        events_per_second=options.events_per_second,
        duration_seconds=options.duration_seconds,
    )
    if options.mode == "delta-direct":
        if options.client.spark is None:
            raise ValueError("spark session is required when mode='delta-direct'.")
        return _publish_delta_batches(
            spark=options.client.spark,
            batches=_chunk_events(paced, options.delta_batch_size),
            target_table_fqn=target.target_table_fqn,
        )
    flush_interval = max(MIN_ZEROBUS_FLUSH_INTERVAL, options.events_per_second * DEFAULT_FLUSH_MULTIPLIER)
    return publish_events_via_zerobus(
        paced, target.target_table_fqn, flush_interval=flush_interval, client=options.client
    )


def stream_live_ecommerce_traffic(
    users: list[dict[str, Any]],
    products: list[dict[str, Any]],
    target_table_fqn: str,
    *,
    options: ZerobusTrafficOptions | None = None,
) -> ZerobusPublishStats:
    """Generate and publish live realistic Markov-chain traffic by chunked rounds or controlled EPS duration."""
    opts = options or ZerobusTrafficOptions()
    target = _TrafficCatalogTarget(users=users, products=products, target_table_fqn=target_table_fqn)
    if opts.batch_run is not None and opts.batch_run.num_batches > 0:
        return _stream_fixed_batch_count(target, opts.batch_run, opts)
    return _stream_paced_traffic(target, opts)
