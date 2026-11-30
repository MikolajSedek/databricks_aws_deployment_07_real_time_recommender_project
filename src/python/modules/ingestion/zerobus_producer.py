"""Non-blocking Databricks Zerobus Ingest gRPC producer with Databricks SDK auth and Delta fallback."""

from __future__ import annotations

import importlib
import math
import os
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Sized
from typing import Any

from loguru import logger
from pydantic import Field
from pydantic.dataclasses import dataclass

from src.python.modules.ingestion.event_simulator import iterate_live_session_events
from src.python.modules.utils.progress import ProgressTracker

try:
    from zerobus.sdk.shared import AckCallback as _BaseAckCallback
except ImportError:  # pragma: no cover - optional dependency fallback
    _BaseAckCallback = object  # type: ignore[misc, assignment]

DEFAULT_ZEROBUS_CLIENT_ID_KEY: str = "client_id"
DEFAULT_ZEROBUS_CLIENT_SECRET_KEY: str = "client_secret"
DEFAULT_ZEROBUS_BATCH_SIZE: int = 5
DEFAULT_ZEROBUS_BATCHES_PER_ROUND: int = 10_000
DEFAULT_ZEROBUS_INGEST_CHUNK_SIZE: int = 500
DEFAULT_ZEROBUS_FLUSH_EVERY_BATCHES: int = 10_000
DEFAULT_ZEROBUS_STREAM_ROTATE_SECONDS: float = 1800.0  # Rotate stream at 30m (well before 3600s OAuth TTL)
DEFAULT_DELTA_BATCH_SIZE: int = 50
DEFAULT_PACING_SLEEP_CAP_SECONDS: float = 0.25
DEFAULT_FLUSH_MULTIPLIER: int = 2
MIN_ZEROBUS_FLUSH_INTERVAL: int = 10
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
class ZerobusConnectionSettings:
    """Validated runtime connection parameters for a Databricks Zerobus gRPC stream."""

    server_endpoint: str
    workspace_url: str
    client_id: str
    client_secret: str = Field(repr=False)


@dataclass(frozen=True)
class ZerobusBatchRunConfig:
    """Validated configuration governing fixed-count and multi-round Markov Zerobus publishing."""

    num_batches: int
    batches_per_round: int = DEFAULT_ZEROBUS_BATCHES_PER_ROUND
    batch_size: int = DEFAULT_ZEROBUS_BATCH_SIZE
    batch_delay_ms: int = 0
    flush_every_batches: int = DEFAULT_ZEROBUS_FLUSH_EVERY_BATCHES
    ingest_chunk_size: int = DEFAULT_ZEROBUS_INGEST_CHUNK_SIZE
    stream_rotate_seconds: float = DEFAULT_ZEROBUS_STREAM_ROTATE_SECONDS
    seed: int = 42


class _TrackingAckCallback(_BaseAckCallback):  # type: ignore[misc]
    """Thread-safe Zerobus AckCallback subclass tracking durable offsets and transient errors."""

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
        logger.warning("Zerobus AckCallback error at offset={}: {}", offset, error_message)


def _normalize_https_url(raw_url: str) -> str:
    """Ensure a Databricks workspace or Zerobus endpoint URL carries an explicit https:// scheme."""
    cleaned = raw_url.strip().rstrip("/")
    if not cleaned:
        return ""
    if cleaned.startswith(("https://", "http://")):
        return cleaned
    return f"https://{cleaned}"


def _build_raw_user_events_schema() -> Any:
    """Return the explicit Unity Catalog Bronze `raw_user_events` StructType schema."""
    from pyspark.sql import types as T

    return T.StructType(
        [
            T.StructField("event_id", T.StringType(), nullable=False),
            T.StructField("user_id", T.StringType(), nullable=False),
            T.StructField("session_id", T.StringType(), nullable=False),
            T.StructField("product_id", T.StringType(), nullable=False),
            T.StructField("category", T.StringType(), nullable=False),
            T.StructField("subcategory", T.StringType(), nullable=False),
            T.StructField("event_type", T.StringType(), nullable=False),
            T.StructField("search_query", T.StringType(), nullable=True),
            T.StructField("unit_price_usd", T.DoubleType(), nullable=False),
            T.StructField(
                "device",
                T.StructType(
                    [
                        T.StructField("channel", T.StringType(), nullable=True),
                        T.StructField("geo_country", T.StringType(), nullable=True),
                        T.StructField("triggered_by", T.StringType(), nullable=True),
                    ]
                ),
                nullable=True,
            ),
            T.StructField("event_timestamp_ms", T.LongType(), nullable=False),
            T.StructField("event_date", T.StringType(), nullable=False),
        ]
    )


def _get_workspace_client(workspace_client: Any | None = None) -> Any | None:
    """Return an injected or default Databricks SDK `WorkspaceClient`, failing softly when unconfigured."""
    if workspace_client is not None:
        return workspace_client
    try:
        from databricks.sdk import WorkspaceClient

        return WorkspaceClient()
    except Exception as exc:  # noqa: BLE001
        logger.debug("Databricks SDK WorkspaceClient auto-discovery unavailable: {}", exc)
        return None


def _discover_workspace_url_via_sdk(workspace_client: Any | None = None) -> str:
    """Resolve the Databricks workspace URL from Databricks SDK `WorkspaceClient().config.host`."""
    client = _get_workspace_client(workspace_client)
    if client is None:
        return ""
    host = getattr(getattr(client, "config", None), "host", "") or ""
    return _normalize_https_url(str(host))


def _discover_zerobus_endpoint_via_sdk(zerobus_region: str | None, workspace_client: Any | None = None) -> str:
    """Derive the Zerobus gRPC server endpoint from Databricks SDK workspace ID and AWS/cloud region."""
    region = (zerobus_region or os.environ.get("ZEROBUS_REGION", "")).strip()
    if not region:
        return ""
    client = _get_workspace_client(workspace_client)
    if client is None or not hasattr(client, "get_workspace_id"):
        return ""
    try:
        workspace_id = str(client.get_workspace_id()).strip()
    except Exception as exc:  # noqa: BLE001
        logger.debug("Unable to query workspace_id from Databricks SDK for Zerobus endpoint: {}", exc)
        return ""
    if not workspace_id:
        return ""
    return f"https://{workspace_id}.zerobus.{region}.cloud.databricks.com"


def _read_databricks_secret(
    secret_scope: str,
    secret_key: str,
    *,
    spark: Any | None = None,
    secret_reader: Callable[[str, str], str] | None = None,
) -> str:
    """Read a secret from a Databricks Secret Scope via injected reader or Databricks SDK runtime `dbutils`."""
    if secret_reader is not None:
        return str(secret_reader(secret_scope, secret_key) or "").strip()

    try:
        from databricks.sdk.runtime import dbutils as sdk_dbutils

        if sdk_dbutils is not None:
            return str(sdk_dbutils.secrets.get(scope=secret_scope, key=secret_key) or "").strip()
    except Exception as exc:  # noqa: BLE001
        logger.debug("databricks.sdk.runtime.dbutils unavailable for secret scope '{}': {}", secret_scope, exc)

    if spark is not None:
        try:
            from pyspark.dbutils import DBUtils

            return str(DBUtils(spark).secrets.get(scope=secret_scope, key=secret_key) or "").strip()
        except Exception as exc:  # noqa: BLE001
            logger.debug("pyspark.dbutils unavailable for secret scope '{}': {}", secret_scope, exc)
    return ""


def _resolve_oauth_credentials(
    *,
    secret_scope: str | None,
    client_id_key: str,
    client_secret_key: str,
    spark: Any | None,
    secret_reader: Callable[[str, str], str] | None,
) -> tuple[str, str]:
    """Resolve Service Principal OAuth client ID and secret from runtime env vars or Databricks Secret Scope."""
    client_id = os.environ.get("DATABRICKS_CLIENT_ID", "").strip()
    client_secret = os.environ.get("DATABRICKS_CLIENT_SECRET", "").strip()
    resolved_scope = (secret_scope or os.environ.get("ZEROBUS_SECRET_SCOPE", "")).strip()
    if resolved_scope and not client_id:
        client_id = _read_databricks_secret(resolved_scope, client_id_key, spark=spark, secret_reader=secret_reader)
    if resolved_scope and not client_secret:
        client_secret = _read_databricks_secret(
            resolved_scope, client_secret_key, spark=spark, secret_reader=secret_reader
        )
    return client_id, client_secret


def resolve_zerobus_settings(
    *,
    server_endpoint: str | None = None,
    workspace_url: str | None = None,
    zerobus_region: str | None = None,
    secret_scope: str | None = None,
    client_id_key: str = DEFAULT_ZEROBUS_CLIENT_ID_KEY,
    client_secret_key: str = DEFAULT_ZEROBUS_CLIENT_SECRET_KEY,
    spark: Any | None = None,
    workspace_client: Any | None = None,
    secret_reader: Callable[[str, str], str] | None = None,
) -> ZerobusConnectionSettings:
    """Resolve Zerobus endpoint, workspace URL, and OAuth credentials using env vars and Databricks SDK."""
    resolved_endpoint = _normalize_https_url(
        server_endpoint
        or os.environ.get("ZEROBUS_SERVER_ENDPOINT", "")
        or _discover_zerobus_endpoint_via_sdk(zerobus_region, workspace_client=workspace_client)
    )
    resolved_workspace = _normalize_https_url(
        workspace_url
        or os.environ.get("DATABRICKS_HOST", "")
        or os.environ.get("DATABRICKS_WORKSPACE_URL", "")
        or _discover_workspace_url_via_sdk(workspace_client=workspace_client)
    )
    client_id, client_secret = _resolve_oauth_credentials(
        secret_scope=secret_scope,
        client_id_key=client_id_key,
        client_secret_key=client_secret_key,
        spark=spark,
        secret_reader=secret_reader,
    )
    if not all((resolved_endpoint, resolved_workspace, client_id, client_secret)):
        raise ValueError(
            "Zerobus ingestion requires ZEROBUS_SERVER_ENDPOINT, DATABRICKS_HOST (or Databricks SDK config), "
            "and OAuth credentials via DATABRICKS_CLIENT_ID/DATABRICKS_CLIENT_SECRET or --secret-scope."
        )
    return ZerobusConnectionSettings(
        server_endpoint=resolved_endpoint,
        workspace_url=resolved_workspace,
        client_id=client_id,
        client_secret=client_secret,
    )


def _create_zerobus_stream(
    target_table_fqn: str,
    server_endpoint: str,
    workspace_url: str,
    client_id: str,
    client_secret: str,
    ack_callback: Any,
) -> Any:
    """Instantiate a Databricks Zerobus SDK stream configured for JSON table ingestion."""
    sdk_mod = importlib.import_module("zerobus.sdk.sync")
    sdk = sdk_mod.ZerobusSdk(server_endpoint, workspace_url)
    table_properties = sdk_mod.TableProperties(target_table_fqn)
    stream_options = sdk_mod.StreamConfigurationOptions(
        record_type=sdk_mod.RecordType.JSON,
        ack_callback=ack_callback,
    )
    return sdk.create_stream(client_id, client_secret, table_properties, stream_options)


def _resolve_zerobus_stream(
    *,
    target_table_fqn: str,
    server_endpoint: str | None,
    workspace_url: str | None,
    zerobus_region: str | None,
    secret_scope: str | None,
    client_id_key: str,
    client_secret_key: str,
    spark: Any | None,
    workspace_client: Any | None,
    secret_reader: Callable[[str, str], str] | None,
    stream_factory: Any | None,
    ack_callback: _TrackingAckCallback,
) -> Any:
    """Open a Zerobus stream via an injected factory or validated Databricks SDK / runtime settings."""
    if stream_factory is not None:
        return stream_factory(target_table_fqn, ack_callback)

    settings = resolve_zerobus_settings(
        server_endpoint=server_endpoint,
        workspace_url=workspace_url,
        zerobus_region=zerobus_region,
        secret_scope=secret_scope,
        client_id_key=client_id_key,
        client_secret_key=client_secret_key,
        spark=spark,
        workspace_client=workspace_client,
        secret_reader=secret_reader,
    )
    logger.info(
        "Opening Zerobus gRPC stream -> table='{}' endpoint='{}' workspace='{}'",
        target_table_fqn,
        settings.server_endpoint,
        settings.workspace_url,
    )
    return _create_zerobus_stream(
        target_table_fqn=target_table_fqn,
        server_endpoint=settings.server_endpoint,
        workspace_url=settings.workspace_url,
        client_id=settings.client_id,
        client_secret=settings.client_secret,
        ack_callback=ack_callback,
    )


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
    *,
    resolved_total: int | None,
    flush_cadence: int,
    delay_sec: float,
    ingest_chunk_size: int = DEFAULT_ZEROBUS_INGEST_CHUNK_SIZE,
    progress_desc: str = "Publishing Zerobus batches",
) -> tuple[int, int]:
    """Enqueue batches into an open Zerobus stream with chunk coalescing, periodic flushes, and optional pacing."""
    enqueued = 0
    published_batches = 0
    chunk_limit = max(1, ingest_chunk_size) if delay_sec <= 0.0 else 1
    pending_chunk: list[dict[str, Any]] = []

    with ProgressTracker(desc=progress_desc, total=resolved_total, unit="batch") as progress:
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
    flush_interval: int = 100,
    server_endpoint: str | None = None,
    workspace_url: str | None = None,
    stream_factory: Any | None = None,
    *,
    zerobus_region: str | None = None,
    secret_scope: str | None = None,
    client_id_key: str = DEFAULT_ZEROBUS_CLIENT_ID_KEY,
    client_secret_key: str = DEFAULT_ZEROBUS_CLIENT_SECRET_KEY,
    spark: Any | None = None,
    workspace_client: Any | None = None,
    secret_reader: Callable[[str, str], str] | None = None,
) -> ZerobusPublishStats:
    """Stream interaction records non-blockingly over Zerobus gRPC using Databricks SDK / OAuth credentials."""
    callback = _TrackingAckCallback()
    stream = _resolve_zerobus_stream(
        target_table_fqn=target_table_fqn,
        server_endpoint=server_endpoint,
        workspace_url=workspace_url,
        zerobus_region=zerobus_region,
        secret_scope=secret_scope,
        client_id_key=client_id_key,
        client_secret_key=client_secret_key,
        spark=spark,
        workspace_client=workspace_client,
        secret_reader=secret_reader,
        stream_factory=stream_factory,
        ack_callback=callback,
    )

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
    total_batches: int | None = None,
    batch_delay_ms: int = 0,
    flush_every_batches: int = DEFAULT_ZEROBUS_FLUSH_EVERY_BATCHES,
    ingest_chunk_size: int = DEFAULT_ZEROBUS_INGEST_CHUNK_SIZE,
    progress_desc: str = "Publishing Zerobus batches",
    server_endpoint: str | None = None,
    workspace_url: str | None = None,
    zerobus_region: str | None = None,
    secret_scope: str | None = None,
    client_id_key: str = DEFAULT_ZEROBUS_CLIENT_ID_KEY,
    client_secret_key: str = DEFAULT_ZEROBUS_CLIENT_SECRET_KEY,
    spark: Any | None = None,
    workspace_client: Any | None = None,
    secret_reader: Callable[[str, str], str] | None = None,
    stream_factory: Any | None = None,
) -> ZerobusPublishStats:
    """Publish explicit non-blocking batches over Zerobus gRPC with chunk coalescing and periodic flushes."""
    callback = _TrackingAckCallback()
    stream = _resolve_zerobus_stream(
        target_table_fqn=target_table_fqn,
        server_endpoint=server_endpoint,
        workspace_url=workspace_url,
        zerobus_region=zerobus_region,
        secret_scope=secret_scope,
        client_id_key=client_id_key,
        client_secret_key=client_secret_key,
        spark=spark,
        workspace_client=workspace_client,
        secret_reader=secret_reader,
        stream_factory=stream_factory,
        ack_callback=callback,
    )

    sized_total = len(batches) if isinstance(batches, Sized) else None
    resolved_total = total_batches if total_batches is not None else sized_total
    try:
        enqueued, published_batches = _drain_batches_into_stream(
            stream=stream,
            batches=batches,
            resolved_total=resolved_total,
            flush_cadence=max(1, flush_every_batches),
            delay_sec=max(0.0, float(batch_delay_ms) / MS_PER_SECOND),
            ingest_chunk_size=ingest_chunk_size,
            progress_desc=progress_desc,
        )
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
    users: list[dict[str, Any]],
    products: list[dict[str, Any]],
    run_cfg: ZerobusBatchRunConfig,
    *,
    round_idx: int,
    total_rounds: int,
    round_batches: int,
) -> tuple[int, int]:
    """Execute one fresh Markov-chain round of `round_batches` into the active Zerobus stream."""
    round_events = iterate_live_session_events(users=users, products=products, seed=run_cfg.seed + round_idx - 1)
    batch_iter = _iter_fixed_count_batches(round_events, num_batches=round_batches, batch_size=run_cfg.batch_size)
    return _drain_batches_into_stream(
        stream=stream,
        batches=batch_iter,
        resolved_total=round_batches,
        flush_cadence=max(1, min(run_cfg.flush_every_batches, round_batches)),
        delay_sec=max(0.0, float(run_cfg.batch_delay_ms) / MS_PER_SECOND),
        ingest_chunk_size=run_cfg.ingest_chunk_size,
        progress_desc=f"Zerobus round {round_idx}/{total_rounds}",
    )


def _stream_zerobus_in_rounds(
    users: list[dict[str, Any]],
    products: list[dict[str, Any]],
    target_table_fqn: str,
    run_cfg: ZerobusBatchRunConfig,
    *,
    spark: Any | None,
    zerobus_kwargs: dict[str, Any],
) -> ZerobusPublishStats:
    """Re-run bounded Markov-chain rounds (e.g. 10,000 batches/round) up to `run_cfg.num_batches` over Zerobus."""
    round_size = max(1, min(run_cfg.num_batches, run_cfg.batches_per_round))
    total_rounds = math.ceil(run_cfg.num_batches / round_size)
    callback = _TrackingAckCallback()

    def _open_stream() -> Any:
        return _resolve_zerobus_stream(
            target_table_fqn=target_table_fqn, spark=spark, ack_callback=callback, **zerobus_kwargs
        )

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
                stream,
                users,
                products,
                run_cfg,
                round_idx=round_idx,
                total_rounds=total_rounds,
                round_batches=min(round_size, remaining),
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
    users: list[dict[str, Any]],
    products: list[dict[str, Any]],
    target_table_fqn: str,
    run_cfg: ZerobusBatchRunConfig,
    *,
    mode: str,
    spark: Any | None,
    zerobus_kwargs: dict[str, Any],
) -> ZerobusPublishStats:
    """Publish a fixed number of live event batches via single-round or multi-round Markov execution."""
    if mode == "delta-direct":
        if spark is None:
            raise ValueError("spark session is required when mode='delta-direct'.")
        event_iter = iterate_live_session_events(users=users, products=products, seed=run_cfg.seed)
        batches = _iter_fixed_count_batches(event_iter, num_batches=run_cfg.num_batches, batch_size=run_cfg.batch_size)
        return _publish_delta_batches(
            spark=spark, batches=batches, target_table_fqn=target_table_fqn, batch_delay_ms=run_cfg.batch_delay_ms
        )

    if run_cfg.batches_per_round > 0 and run_cfg.num_batches > run_cfg.batches_per_round:
        return _stream_zerobus_in_rounds(
            users, products, target_table_fqn, run_cfg, spark=spark, zerobus_kwargs=zerobus_kwargs
        )

    event_iter = iterate_live_session_events(users=users, products=products, seed=run_cfg.seed)
    batches = _iter_fixed_count_batches(event_iter, num_batches=run_cfg.num_batches, batch_size=run_cfg.batch_size)
    return publish_batches_via_zerobus(
        batches=batches,
        target_table_fqn=target_table_fqn,
        total_batches=run_cfg.num_batches,
        batch_delay_ms=run_cfg.batch_delay_ms,
        flush_every_batches=run_cfg.flush_every_batches,
        ingest_chunk_size=run_cfg.ingest_chunk_size,
        spark=spark,
        **zerobus_kwargs,
    )


def _stream_paced_traffic(
    *,
    users: list[dict[str, Any]],
    products: list[dict[str, Any]],
    seed: int,
    target_table_fqn: str,
    mode: str,
    spark: Any | None,
    events_per_second: int,
    duration_seconds: int,
    delta_batch_size: int,
    zerobus_kwargs: dict[str, Any],
) -> ZerobusPublishStats:
    """Publish live Markov-chain traffic throttled to `events_per_second` for `duration_seconds`."""
    event_iter = iterate_live_session_events(users=users, products=products, seed=seed)
    paced = _iter_paced_events(event_iter, events_per_second=events_per_second, duration_seconds=duration_seconds)
    if mode == "delta-direct":
        if spark is None:
            raise ValueError("spark session is required when mode='delta-direct'.")
        return _publish_delta_batches(
            spark=spark, batches=_chunk_events(paced, delta_batch_size), target_table_fqn=target_table_fqn
        )
    return publish_events_via_zerobus(
        events=paced,
        target_table_fqn=target_table_fqn,
        flush_interval=max(MIN_ZEROBUS_FLUSH_INTERVAL, events_per_second * DEFAULT_FLUSH_MULTIPLIER),
        spark=spark,
        **zerobus_kwargs,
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
    *,
    num_batches: int | None = None,
    batches_per_round: int = DEFAULT_ZEROBUS_BATCHES_PER_ROUND,
    batch_size: int = DEFAULT_ZEROBUS_BATCH_SIZE,
    batch_delay_ms: int = 0,
    flush_every_batches: int = DEFAULT_ZEROBUS_FLUSH_EVERY_BATCHES,
    ingest_chunk_size: int = DEFAULT_ZEROBUS_INGEST_CHUNK_SIZE,
    stream_rotate_seconds: float = DEFAULT_ZEROBUS_STREAM_ROTATE_SECONDS,
    server_endpoint: str | None = None,
    workspace_url: str | None = None,
    zerobus_region: str | None = None,
    secret_scope: str | None = None,
    client_id_key: str = DEFAULT_ZEROBUS_CLIENT_ID_KEY,
    client_secret_key: str = DEFAULT_ZEROBUS_CLIENT_SECRET_KEY,
    delta_batch_size: int = DEFAULT_DELTA_BATCH_SIZE,
    workspace_client: Any | None = None,
    secret_reader: Callable[[str, str], str] | None = None,
    stream_factory: Any | None = None,
) -> ZerobusPublishStats:
    """Generate and publish live realistic Markov-chain traffic by chunked rounds or controlled EPS duration."""
    zerobus_kwargs: dict[str, Any] = {
        "server_endpoint": server_endpoint,
        "workspace_url": workspace_url,
        "zerobus_region": zerobus_region,
        "secret_scope": secret_scope,
        "client_id_key": client_id_key,
        "client_secret_key": client_secret_key,
        "workspace_client": workspace_client,
        "secret_reader": secret_reader,
        "stream_factory": stream_factory,
    }
    if num_batches is not None and num_batches > 0:
        run_cfg = ZerobusBatchRunConfig(
            num_batches=num_batches,
            batches_per_round=batches_per_round,
            batch_size=batch_size,
            batch_delay_ms=batch_delay_ms,
            flush_every_batches=flush_every_batches,
            ingest_chunk_size=ingest_chunk_size,
            stream_rotate_seconds=stream_rotate_seconds,
            seed=seed,
        )
        return _stream_fixed_batch_count(
            users, products, target_table_fqn, run_cfg, mode=mode, spark=spark, zerobus_kwargs=zerobus_kwargs
        )
    return _stream_paced_traffic(
        users=users,
        products=products,
        seed=seed,
        target_table_fqn=target_table_fqn,
        mode=mode,
        spark=spark,
        events_per_second=events_per_second,
        duration_seconds=duration_seconds,
        delta_batch_size=delta_batch_size,
        zerobus_kwargs=zerobus_kwargs,
    )
