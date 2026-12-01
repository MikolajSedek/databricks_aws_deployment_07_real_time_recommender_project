"""Structured Streaming metrics listener, trigger/watchdog helpers, and stream-static enrichment."""

from __future__ import annotations

import dataclasses
import threading
from typing import Any

from loguru import logger
from pyspark.sql import Column, DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.streaming import StreamingQueryListener

from src.python.modules.features.similarity_engineering import (
    compute_event_points_expr,
    compute_price_category_expr,
)
from src.python.modules.streaming.carousel_cascade import build_fallback_lookups_from_rows
from src.python.modules.streaming.lakebase_sink import (
    DEFAULT_LAKEBASE_DATABASE,
    DEFAULT_NATIVE_SINK_BATCH_INTERVAL,
    DEFAULT_NATIVE_SINK_BATCH_SIZE,
)
from src.python.modules.streaming.stateful_processor import FallbackLookupBundle
from src.python.modules.utils.config import RecommenderProjectConfig

SINK_MODE_NATIVE: str = "native"
SINK_MODE_FOREACHBATCH: str = "foreachbatch"
TRIGGER_MODE_PROCESSING_TIME: str = "processing_time"
TRIGGER_MODE_AVAILABLE_NOW: str = "available_now"
SUPPORTED_TRIGGER_MODES: frozenset[str] = frozenset({TRIGGER_MODE_PROCESSING_TIME, TRIGGER_MODE_AVAILABLE_NOW})
DEFAULT_CHECKPOINT_SUBDIR: str = "realtime_carousel_v2_native"
NO_DATA_MICROBATCHES_CONF_KEY: str = "spark.sql.streaming.noDataMicroBatches.enabled"
MAX_CONSECUTIVE_EMPTY_BATCHES_AVAILABLE_NOW: int = 2
WATCHDOG_POLL_INTERVAL_SECONDS: float = 1.0

_ENRICHED_STREAM_COLUMNS: tuple[str, ...] = (
    "event_id",
    "user_id",
    "product_id",
    "product_name",
    "brand",
    "product_description",
    "category",
    "subcategory",
    "target_gender",
    "target_age_group",
    "unit_price_usd",
    "price_category",
    "image_volume_path",
    "event_type",
    "event_points",
    "event_timestamp_ms",
    "event_timestamp",
    "top_30_candidates",
)


@dataclasses.dataclass(frozen=True)
class CarouselStreamOptions:
    """Sink mode, Lakebase target, trigger cadence, and checkpoint configuration for carousel streaming."""

    lakebase_endpoint_ref: str | None = None
    lakebase_host: str | None = None
    lakebase_database: str = DEFAULT_LAKEBASE_DATABASE
    sink_mode: str = SINK_MODE_NATIVE
    sink_batch_size: int = DEFAULT_NATIVE_SINK_BATCH_SIZE
    sink_batch_interval: str = DEFAULT_NATIVE_SINK_BATCH_INTERVAL
    sync_recent_events_table: bool = False
    checkpoint_subdir: str = DEFAULT_CHECKPOINT_SUBDIR
    fallback_refresh_seconds: int = 300
    trigger_mode: str = TRIGGER_MODE_PROCESSING_TIME
    trigger_seconds: int = 2
    attach_listener: bool = True
    max_cycles: int = 0

    @property
    def normalized_sink_mode(self) -> str:
        """Return normalized lowercase sink mode identifier."""
        return self.sink_mode.strip().lower()

    @property
    def normalized_trigger_mode(self) -> str:
        """Return normalized lowercase trigger mode identifier."""
        return self.trigger_mode.strip().lower()


class RecommenderStreamingMetricsListener(StreamingQueryListener):
    """Structured Streaming listener emitting per-micro-batch throughput, lag, and empty-batch tracking."""

    def __init__(self) -> None:
        """Initialize thread-safe empty-batch counters keyed by streaming query run ID."""
        super().__init__()
        self._lock = threading.Lock()
        self._consecutive_empty_by_run: dict[str, int] = {}

    def onQueryStarted(self, event: Any) -> None:
        """Log streaming query start metadata and reset its empty-batch counter."""
        run_id = str(getattr(event, "runId", ""))
        with self._lock:
            self._consecutive_empty_by_run[run_id] = 0
        logger.info("Streaming query started: name={} id={} run_id={}", event.name, event.id, event.runId)

    def onQueryProgress(self, event: Any) -> None:
        """Emit structured micro-batch progress metrics and update consecutive empty-batch state."""
        progress = event.progress
        num_rows = int(getattr(progress, "numInputRows", 0) or 0)
        run_id = str(getattr(progress, "runId", ""))
        with self._lock:
            self._consecutive_empty_by_run[run_id] = (
                0 if num_rows > 0 else self._consecutive_empty_by_run.get(run_id, 0) + 1
            )
        logger.info(
            "Streaming progress: name={} batch_id={} input_rows={} "
            "input_rps={:.2f} processed_rps={:.2f} duration_ms={}",
            getattr(progress, "name", "unknown"),
            getattr(progress, "batchId", -1),
            num_rows,
            float(getattr(progress, "inputRowsPerSecond", 0.0) or 0.0),
            float(getattr(progress, "processedRowsPerSecond", 0.0) or 0.0),
            getattr(progress, "batchDuration", 0),
        )

    def onQueryTerminated(self, event: Any) -> None:
        """Log query termination and escalate unexpected exceptions as errors."""
        run_id = str(getattr(event, "runId", ""))
        with self._lock:
            self._consecutive_empty_by_run.pop(run_id, None)
        if getattr(event, "exception", None):
            logger.error("Streaming query terminated with error: id={} exception={}", event.id, event.exception)
        else:
            logger.info("Streaming query terminated cleanly: id={}", event.id)

    def get_consecutive_empty_batches(self, run_id: str) -> int:
        """Return consecutive `input_rows == 0` micro-batches observed for the given query run ID."""
        with self._lock:
            return self._consecutive_empty_by_run.get(str(run_id), 0)


def apply_stream_trigger(writer: Any, *, trigger_mode: str, trigger_seconds: int) -> Any:
    """Attach either bounded `availableNow=True` (Serverless) or `processingTime` trigger to a stream writer."""
    normalized_trigger = trigger_mode.strip().lower()
    if normalized_trigger == TRIGGER_MODE_AVAILABLE_NOW:
        return writer.trigger(availableNow=True)
    if normalized_trigger == TRIGGER_MODE_PROCESSING_TIME:
        return writer.trigger(processingTime=f"{max(1, trigger_seconds)} seconds")
    raise ValueError(f"Unsupported trigger_mode '{trigger_mode}'. Expected one of {sorted(SUPPORTED_TRIGGER_MODES)}.")


def disable_no_data_microbatches(spark: SparkSession) -> bool:
    """Disable Spark no-data micro-batches so `availableNow` + `ProcessingTime` state terminates cleanly."""
    try:
        spark.conf.set(NO_DATA_MICROBATCHES_CONF_KEY, "false")
        logger.info("Configured {}=false for clean availableNow termination.", NO_DATA_MICROBATCHES_CONF_KEY)
        return True
    except Exception as exc:
        logger.warning(
            "Unable to set {}=false on this runtime ({}); empty-batch watchdog will enforce snapshot refresh.",
            NO_DATA_MICROBATCHES_CONF_KEY,
            exc,
        )
        return False


def attach_metrics_listener(spark: SparkSession) -> RecommenderStreamingMetricsListener | None:
    """Attach the structured streaming progress listener, tolerating runtimes that restrict Python listeners."""
    listener = RecommenderStreamingMetricsListener()
    try:
        spark.streams.addListener(listener)
        return listener
    except Exception as exc:
        logger.warning("Skipping StreamingQueryListener registration on this runtime: {}", exc)
        return None


def log_final_query_progress(query: Any) -> None:
    """Log final batch progress after query termination (useful for Serverless availableNow runs)."""
    progress = getattr(query, "lastProgress", None)
    if not isinstance(progress, dict):
        return
    logger.info(
        "Streaming final progress: name={} batch_id={} input_rows={} duration_ms={}",
        progress.get("name", "unknown"),
        progress.get("batchId", -1),
        progress.get("numInputRows", 0),
        progress.get("batchDuration", 0),
    )


def get_latest_delta_version(spark: SparkSession, table_fqn: str) -> int | None:
    """Return latest Delta commit version for `table_fqn`, or None if unavailable."""
    try:
        rows = spark.sql(f"DESCRIBE HISTORY {table_fqn} LIMIT 1").collect()
        if not rows:
            return None
        return int(rows[0]["version"])
    except Exception as exc:
        logger.debug("Could not query Delta history version for '{}': {}", table_fqn, exc)
        return None


def await_available_now_query(
    query: Any,
    listener: RecommenderStreamingMetricsListener | None,
    *,
    max_empty_batches: int = MAX_CONSECUTIVE_EMPTY_BATCHES_AVAILABLE_NOW,
    poll_interval_s: float = WATCHDOG_POLL_INTERVAL_SECONDS,
) -> None:
    """Wait for an `availableNow` query to finish, stopping cleanly if ProcessingTime loops empty batches."""
    run_id = str(getattr(query, "runId", ""))
    while getattr(query, "isActive", False):
        if query.awaitTermination(poll_interval_s):
            break
        empty_count = listener.get_consecutive_empty_batches(run_id) if listener is not None else 0
        if empty_count >= max_empty_batches:
            logger.info(
                "Stopping availableNow query run_id={} after {} consecutive empty batches to refresh Delta snapshot.",
                run_id,
                empty_count,
            )
            query.stop()
            break
    exc = query.exception() if hasattr(query, "exception") else None
    if exc is not None:
        raise exc


def _prepare_dim_products_projection(dim_products_df: DataFrame) -> DataFrame:
    """Normalize optional product merchandising columns and alias keys for 1:1 stream-static join."""
    default_cols: dict[str, Column] = {
        "product_name": F.col("product_id"),
        "brand": F.lit(""),
        "product_description": F.lit(""),
        "target_gender": F.lit("UNISEX"),
        "target_age_group": F.lit("ALL_ADULT"),
    }
    dim_extras: dict[str, Column] = {k: v for k, v in default_cols.items() if k not in dim_products_df.columns}
    if "price_category" not in dim_products_df.columns:
        dim_extras["price_category"] = (
            compute_price_category_expr(F.col("unit_price_usd").cast("double"))
            if "unit_price_usd" in dim_products_df.columns
            else F.lit("MID_RANGE")
        )

    prepared = dim_products_df.withColumns(dim_extras) if dim_extras else dim_products_df
    return prepared.select(
        F.col("product_id").alias("_p_product_id"),
        F.col("product_name").alias("_p_product_name"),
        F.col("brand").alias("_p_brand"),
        F.col("product_description").alias("_p_product_description"),
        F.col("category").alias("_p_category"),
        F.col("subcategory").alias("_p_subcategory"),
        F.col("target_gender").alias("_p_target_gender"),
        F.col("target_age_group").alias("_p_target_age_group"),
        F.col("unit_price_usd").alias("_p_unit_price_usd"),
        F.col("price_category").alias("_p_price_category"),
        F.col("image_volume_path").alias("_p_image_volume_path"),
    )


def _enriched_event_coalesce_exprs() -> dict[str, Column]:
    """Return coalesced product metadata and behavioral event-point expressions for joined stream rows."""
    return {
        "event_points": compute_event_points_expr(F.col("event_type")),
        "product_name": F.coalesce(F.col("_p_product_name"), F.col("product_id")),
        "brand": F.coalesce(F.col("_p_brand"), F.lit("")),
        "product_description": F.coalesce(F.col("_p_product_description"), F.lit("")),
        "category": F.coalesce(F.col("_p_category"), F.col("category")),
        "subcategory": F.coalesce(F.col("_p_subcategory"), F.col("subcategory")),
        "target_gender": F.coalesce(F.col("_p_target_gender"), F.lit("UNISEX")),
        "target_age_group": F.coalesce(F.col("_p_target_age_group"), F.lit("ALL_ADULT")),
        "unit_price_usd": F.coalesce(F.col("_p_unit_price_usd"), F.col("unit_price_usd")),
        "price_category": F.coalesce(F.col("_p_price_category"), F.lit("MID_RANGE")),
        "image_volume_path": F.coalesce(F.col("_p_image_volume_path"), F.lit("")),
    }


def build_enriched_event_stream(
    raw_events_stream_df: DataFrame,
    dim_products_df: DataFrame,
    p2p_packed_df: DataFrame,
    watermark_delay: str = "10 minutes",
) -> DataFrame:
    """Build shuffle-lean 1:1 stream-static join enriching raw events with product metadata & top-30 P2P array."""
    dim_proj = _prepare_dim_products_projection(dim_products_df)
    p2p_proj = p2p_packed_df.select(
        F.col("anchor_product_id").alias("_p2p_anchor_id"),
        F.col("top_30_candidates").alias("top_30_candidates"),
    )

    timestamped_stream = (
        raw_events_stream_df
        if "event_timestamp" in raw_events_stream_df.columns
        else raw_events_stream_df.withColumns(
            {"event_timestamp": F.timestamp_millis(F.col("event_timestamp_ms").cast("bigint"))}
        )
    )
    watermarked_stream = timestamped_stream.withWatermark("event_timestamp", watermark_delay)
    stream_with_products = watermarked_stream.join(
        dim_proj, watermarked_stream["product_id"] == dim_proj["_p_product_id"], how="left"
    )
    stream_with_candidates = stream_with_products.join(
        p2p_proj, stream_with_products["product_id"] == p2p_proj["_p2p_anchor_id"], how="left"
    )
    return stream_with_candidates.withColumns(_enriched_event_coalesce_exprs()).select(*_ENRICHED_STREAM_COLUMNS)


def load_fallback_lookup_bundle(spark: SparkSession, config: RecommenderProjectConfig) -> FallbackLookupBundle:
    """Read compact fallback similarity and bestseller tables into a broadcastable `FallbackLookupBundle`."""
    subcat_rows = [
        r.asDict(recursive=True)
        for r in spark.read.table(config.table_fqn(config.feature_schema, config.subcat_similarity_table)).collect()
    ]
    cat_rows = [
        r.asDict(recursive=True)
        for r in spark.read.table(config.table_fqn(config.feature_schema, config.cat_similarity_table)).collect()
    ]
    bs_rows = [
        r.asDict(recursive=True)
        for r in spark.read.table(config.table_fqn(config.feature_schema, config.bestsellers_table)).collect()
    ]
    subcat_lookup, cat_lookup, bs_lookup = build_fallback_lookups_from_rows(subcat_rows, cat_rows, bs_rows)
    logger.info(
        "Loaded broadcast fallback lookups: {} subcategories, {} categories, {} bestseller groups",
        len(subcat_lookup),
        len(cat_lookup),
        len(bs_lookup),
    )
    return FallbackLookupBundle(
        subcat_sim_lookup=subcat_lookup,
        cat_sim_lookup=cat_lookup,
        bestsellers_lookup=bs_lookup,
    )
