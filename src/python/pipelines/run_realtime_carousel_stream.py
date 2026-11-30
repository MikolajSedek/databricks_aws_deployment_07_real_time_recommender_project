"""Task 4 (Click CLI): Launch Structured Streaming transformWithState -> Native Lakebase Postgres sink."""

from __future__ import annotations

import threading
import time
from typing import Any

import click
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
    DEFAULT_LAKEBASE_RECENT_EVENTS_TABLE,
    DEFAULT_LAKEBASE_RECS_TABLE,
    DEFAULT_NATIVE_SINK_BATCH_INTERVAL,
    DEFAULT_NATIVE_SINK_BATCH_SIZE,
    LAKEBASE_NATIVE_SINK_FORMAT,
    build_native_lakebase_sink_options,
    project_carousel_stream_for_lakebase_sink,
    project_recent_events_for_lakebase_sink,
    upsert_batch_to_lakebase,
)
from src.python.modules.streaming.stateful_processor import (
    FallbackLookupBundle,
    apply_user_recommender_stateful_transform,
)
from src.python.modules.utils.config import RecommenderProjectConfig, resolve_default_catalog
from src.python.modules.utils.lakebase_auth import (
    DEFAULT_LAKEBASE_BRANCH_ID,
    DEFAULT_LAKEBASE_ENDPOINT_ID,
    LakebaseTokenProvider,
    resolve_lakebase_endpoint_ref,
    resolve_lakebase_host,
)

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


def _apply_stream_trigger(writer: Any, *, trigger_mode: str, trigger_seconds: int) -> Any:
    """Attach either bounded `availableNow=True` (Serverless) or `processingTime` trigger to a stream writer."""
    normalized_trigger = trigger_mode.strip().lower()
    if normalized_trigger == TRIGGER_MODE_AVAILABLE_NOW:
        return writer.trigger(availableNow=True)
    if normalized_trigger == TRIGGER_MODE_PROCESSING_TIME:
        return writer.trigger(processingTime=f"{max(1, trigger_seconds)} seconds")
    raise ValueError(
        f"Unsupported trigger_mode '{trigger_mode}'. Expected one of {sorted(SUPPORTED_TRIGGER_MODES)}."
    )


def _disable_no_data_microbatches(spark: SparkSession) -> bool:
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


def _attach_metrics_listener(spark: SparkSession) -> RecommenderStreamingMetricsListener | None:
    """Attach the structured streaming progress listener, tolerating runtimes that restrict Python listeners."""
    listener = RecommenderStreamingMetricsListener()
    try:
        spark.streams.addListener(listener)
        return listener
    except Exception as exc:
        logger.warning("Skipping StreamingQueryListener registration on this runtime: {}", exc)
        return None


def _log_final_query_progress(query: Any) -> None:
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


def _get_latest_delta_version(spark: SparkSession, table_fqn: str) -> int | None:
    """Return latest Delta commit version for `table_fqn`, or None if unavailable."""
    try:
        rows = spark.sql(f"DESCRIBE HISTORY {table_fqn} LIMIT 1").collect()
        if not rows:
            return None
        return int(rows[0]["version"])
    except Exception as exc:
        logger.debug("Could not query Delta history version for '{}': {}", table_fqn, exc)
        return None


def _await_available_now_query(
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


def _start_native_lakebase_writer(
    *,
    stream_df: DataFrame,
    query_name: str,
    checkpoint_location: str,
    trigger_mode: str,
    trigger_seconds: int,
    sink_options: dict[str, str],
) -> Any:
    """Start a Structured Streaming query targeting the native Lakebase `format('postgresql')` sink."""
    writer = (
        stream_df.writeStream.format(LAKEBASE_NATIVE_SINK_FORMAT)
        .queryName(query_name)
        .outputMode("update")
        .option("checkpointLocation", checkpoint_location)
    )
    writer = _apply_stream_trigger(writer, trigger_mode=trigger_mode, trigger_seconds=trigger_seconds)
    for opt_key, opt_val in sink_options.items():
        writer = writer.option(opt_key, opt_val)
    logger.info(
        "Starting native Lakebase sink query '{}' -> endpoint='{}' db='{}' table='{}' upsertkey='{}' "
        "batchsize={} batchinterval='{}' trigger_mode='{}' checkpoint='{}'",
        query_name,
        sink_options["endpoint"],
        sink_options["database"],
        sink_options["dbtable"],
        sink_options.get("upsertkey", ""),
        sink_options["batchsize"],
        sink_options["batchinterval"],
        trigger_mode,
        checkpoint_location,
    )
    return writer.start()


def _load_fallback_lookup_bundle(spark: SparkSession, config: RecommenderProjectConfig) -> FallbackLookupBundle:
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


def _build_stateful_carousel_stream(
    spark: SparkSession,
    config: RecommenderProjectConfig,
    *,
    fallback_refresh_seconds: int,
) -> DataFrame:
    """Read source/reference Unity Catalog tables and attach the stateful carousel processor."""
    raw_stream = spark.readStream.table(config.raw_events_fqn)
    dim_products = spark.read.table(config.dim_products_fqn)
    p2p_packed = spark.read.table(config.table_fqn(config.feature_schema, config.p2p_packed_table))
    initial_state_df = spark.read.table(config.table_fqn(config.silver_schema, config.initial_state_seed_view))

    fallback_bundle = _load_fallback_lookup_bundle(spark, config)
    enriched_stream = build_enriched_event_stream(raw_stream, dim_products, p2p_packed)
    return apply_user_recommender_stateful_transform(
        enriched_stream_df=enriched_stream,
        fallback_bundle=fallback_bundle,
        initial_state_df=initial_state_df,
        fallback_refresh_seconds=fallback_refresh_seconds,
    )


def _start_native_carousel_sinks(
    *,
    carousel_stream: DataFrame,
    config: RecommenderProjectConfig,
    lakebase_endpoint_ref: str | None,
    lakebase_database: str,
    sink_batch_size: int,
    sink_batch_interval: str,
    sync_recent_events_table: bool,
    checkpoint_location: str,
    trigger_mode: str,
    trigger_seconds: int,
) -> Any:
    """Start primary carousel and optional recent-events native Lakebase streaming sinks."""
    if not lakebase_endpoint_ref:
        raise ValueError(
            "Native Lakebase sink requires lakebase_endpoint_ref '<project-id>.<branch-id>.<endpoint-id>'."
        )
    recs_options = build_native_lakebase_sink_options(
        endpoint_ref=lakebase_endpoint_ref,
        database=lakebase_database,
        dbtable=DEFAULT_LAKEBASE_RECS_TABLE,
        upsert_key="user_id",
        batch_size=sink_batch_size,
        batch_interval=sink_batch_interval,
    )
    primary_query = _start_native_lakebase_writer(
        stream_df=project_carousel_stream_for_lakebase_sink(carousel_stream),
        query_name=f"realtime_carousel_native_lakebase_{config.catalog}",
        checkpoint_location=checkpoint_location,
        trigger_mode=trigger_mode,
        trigger_seconds=trigger_seconds,
        sink_options=recs_options,
    )
    if sync_recent_events_table:
        events_options = build_native_lakebase_sink_options(
            endpoint_ref=lakebase_endpoint_ref,
            database=lakebase_database,
            dbtable=DEFAULT_LAKEBASE_RECENT_EVENTS_TABLE,
            upsert_key="user_id,event_rank",
            batch_size=sink_batch_size,
            batch_interval=sink_batch_interval,
        )
        _start_native_lakebase_writer(
            stream_df=project_recent_events_for_lakebase_sink(carousel_stream),
            query_name=f"realtime_recent_events_native_lakebase_{config.catalog}",
            checkpoint_location=f"{checkpoint_location}_recent_events",
            trigger_mode=trigger_mode,
            trigger_seconds=trigger_seconds,
            sink_options=events_options,
        )
    return primary_query


def _start_foreachbatch_carousel_sink(
    *,
    carousel_stream: DataFrame,
    config: RecommenderProjectConfig,
    lakebase_host: str | None,
    lakebase_database: str,
    checkpoint_location: str,
    trigger_mode: str,
    trigger_seconds: int,
) -> Any:
    """Start the legacy psycopg `foreachBatch` fallback streaming query targeting Lakebase Postgres."""
    if not lakebase_host:
        raise ValueError("foreachBatch Lakebase sink requires lakebase_host.")
    token_provider = LakebaseTokenProvider()

    def _sink_batch(batch_df: DataFrame, batch_id: int) -> None:
        """Write one micro-batch of updated user carousels atomically into Lakebase Postgres."""
        logger.debug("Writing micro-batch {} via foreachBatch fallback to Lakebase Postgres...", batch_id)
        upsert_batch_to_lakebase(
            batch_df=batch_df,
            batch_id=batch_id,
            lakebase_host=lakebase_host,
            database_name=lakebase_database,
            token_provider=token_provider,
        )

    writer = (
        carousel_stream.writeStream.queryName(f"realtime_carousel_stream_{config.catalog}")
        .outputMode("update")
        .option("checkpointLocation", checkpoint_location)
    )
    return _apply_stream_trigger(writer, trigger_mode=trigger_mode, trigger_seconds=trigger_seconds).foreachBatch(
        _sink_batch
    ).start()


def _start_sink_for_mode(
    *,
    normalized_mode: str,
    carousel_stream: DataFrame,
    config: RecommenderProjectConfig,
    lakebase_endpoint_ref: str | None,
    lakebase_host: str | None,
    lakebase_database: str,
    sink_batch_size: int,
    sink_batch_interval: str,
    sync_recent_events_table: bool,
    checkpoint_location: str,
    trigger_mode: str,
    trigger_seconds: int,
) -> Any:
    """Dispatch stream writer startup to either native Lakebase or psycopg foreachBatch sink."""
    if normalized_mode == SINK_MODE_NATIVE:
        return _start_native_carousel_sinks(
            carousel_stream=carousel_stream,
            config=config,
            lakebase_endpoint_ref=lakebase_endpoint_ref,
            lakebase_database=lakebase_database,
            sink_batch_size=sink_batch_size,
            sink_batch_interval=sink_batch_interval,
            sync_recent_events_table=sync_recent_events_table,
            checkpoint_location=checkpoint_location,
            trigger_mode=trigger_mode,
            trigger_seconds=trigger_seconds,
        )
    return _start_foreachbatch_carousel_sink(
        carousel_stream=carousel_stream,
        config=config,
        lakebase_host=lakebase_host,
        lakebase_database=lakebase_database,
        checkpoint_location=checkpoint_location,
        trigger_mode=trigger_mode,
        trigger_seconds=trigger_seconds,
    )


def launch_realtime_carousel_stream(
    spark: SparkSession,
    config: RecommenderProjectConfig,
    *,
    lakebase_endpoint_ref: str | None = None,
    lakebase_host: str | None = None,
    lakebase_database: str = DEFAULT_LAKEBASE_DATABASE,
    sink_mode: str = SINK_MODE_NATIVE,
    sink_batch_size: int = DEFAULT_NATIVE_SINK_BATCH_SIZE,
    sink_batch_interval: str = DEFAULT_NATIVE_SINK_BATCH_INTERVAL,
    sync_recent_events_table: bool = False,
    checkpoint_subdir: str = DEFAULT_CHECKPOINT_SUBDIR,
    fallback_refresh_seconds: int = 300,
    trigger_mode: str = TRIGGER_MODE_PROCESSING_TIME,
    trigger_seconds: int = 2,
    attach_listener: bool = True,
) -> Any:
    """Launch Structured Streaming transformWithState topology writing updated user carousels to Lakebase."""
    normalized_mode = sink_mode.strip().lower()
    if normalized_mode not in {SINK_MODE_NATIVE, SINK_MODE_FOREACHBATCH}:
        raise ValueError(
            f"Unsupported sink_mode '{sink_mode}'. Expected '{SINK_MODE_NATIVE}' or '{SINK_MODE_FOREACHBATCH}'."
        )

    if trigger_mode.strip().lower() == TRIGGER_MODE_AVAILABLE_NOW:
        _disable_no_data_microbatches(spark)

    logger.info(
        "Launching real-time carousel stream for catalog '{}' (sink_mode={}, trigger_mode={}, "
        "endpoint={}, host={}, db={}, trigger={}s)",
        config.catalog,
        normalized_mode,
        trigger_mode,
        lakebase_endpoint_ref or "<unset>",
        lakebase_host or "<unset>",
        lakebase_database,
        trigger_seconds,
    )
    carousel_stream = _build_stateful_carousel_stream(
        spark, config, fallback_refresh_seconds=fallback_refresh_seconds
    )
    checkpoint_location = f"{config.checkpoints_volume_path.rstrip('/')}/{checkpoint_subdir}"
    if attach_listener:
        _attach_metrics_listener(spark)
    logger.info("Using checkpoint location: '{}'", checkpoint_location)
    return _start_sink_for_mode(
        normalized_mode=normalized_mode,
        carousel_stream=carousel_stream,
        config=config,
        lakebase_endpoint_ref=lakebase_endpoint_ref,
        lakebase_host=lakebase_host,
        lakebase_database=lakebase_database,
        sink_batch_size=sink_batch_size,
        sink_batch_interval=sink_batch_interval,
        sync_recent_events_table=sync_recent_events_table,
        checkpoint_location=checkpoint_location,
        trigger_mode=trigger_mode,
        trigger_seconds=trigger_seconds,
    )


def _run_warm_available_now_loop(
    *,
    spark: SparkSession,
    config: RecommenderProjectConfig,
    normalized_mode: str,
    resolved_endpoint: str | None,
    resolved_host: str | None,
    lakebase_database: str,
    sink_batch_size: int,
    sink_batch_interval: str,
    sync_recent_events_table: bool,
    checkpoint_subdir: str,
    trigger_seconds: int,
    max_cycles: int,
) -> None:
    """Continuously run `availableNow` cycles in one warm Serverless session whenever new Bronze commits arrive."""
    _disable_no_data_microbatches(spark)
    listener = _attach_metrics_listener(spark)
    carousel_stream = _build_stateful_carousel_stream(spark, config, fallback_refresh_seconds=300)
    checkpoint_location = f"{config.checkpoints_volume_path.rstrip('/')}/{checkpoint_subdir}"
    poll_sleep_s = max(1, trigger_seconds)
    last_processed_version: int | None = None
    cycle = 0

    while max_cycles <= 0 or cycle < max_cycles:
        observed_version = _get_latest_delta_version(spark, config.raw_events_fqn)
        if cycle > 0 and observed_version is not None and observed_version == last_processed_version:
            time.sleep(poll_sleep_s)
            continue

        cycle += 1
        logger.info(
            "Starting warm availableNow cycle {} (source='{}', delta_version={})",
            cycle,
            config.raw_events_fqn,
            observed_version,
        )
        query = _start_sink_for_mode(
            normalized_mode=normalized_mode,
            carousel_stream=carousel_stream,
            config=config,
            lakebase_endpoint_ref=resolved_endpoint,
            lakebase_host=resolved_host,
            lakebase_database=lakebase_database,
            sink_batch_size=sink_batch_size,
            sink_batch_interval=sink_batch_interval,
            sync_recent_events_table=sync_recent_events_table,
            checkpoint_location=checkpoint_location,
            trigger_mode=TRIGGER_MODE_AVAILABLE_NOW,
            trigger_seconds=trigger_seconds,
        )
        _await_available_now_query(query, listener)
        _log_final_query_progress(query)
        last_processed_version = observed_version
        if max_cycles <= 0 or cycle < max_cycles:
            time.sleep(poll_sleep_s)


def _execute_stream_cli(
    *,
    spark: SparkSession,
    config: RecommenderProjectConfig,
    normalized_mode: str,
    normalized_trigger: str,
    resolved_endpoint: str | None,
    resolved_host: str | None,
    lakebase_database: str,
    sink_batch_size: int,
    sink_batch_interval: str,
    sync_recent_events_table: bool,
    checkpoint_subdir: str,
    trigger_seconds: int,
    max_cycles: int,
) -> None:
    """Run either the warm Serverless availableNow polling loop or a continuous processingTime stream."""
    if normalized_trigger == TRIGGER_MODE_AVAILABLE_NOW:
        _run_warm_available_now_loop(
            spark=spark,
            config=config,
            normalized_mode=normalized_mode,
            resolved_endpoint=resolved_endpoint,
            resolved_host=resolved_host,
            lakebase_database=lakebase_database,
            sink_batch_size=sink_batch_size,
            sink_batch_interval=sink_batch_interval,
            sync_recent_events_table=sync_recent_events_table,
            checkpoint_subdir=checkpoint_subdir,
            trigger_seconds=trigger_seconds,
            max_cycles=max_cycles,
        )
        return

    query = launch_realtime_carousel_stream(
        spark=spark,
        config=config,
        lakebase_endpoint_ref=resolved_endpoint,
        lakebase_host=resolved_host,
        lakebase_database=lakebase_database,
        sink_mode=normalized_mode,
        sink_batch_size=sink_batch_size,
        sink_batch_interval=sink_batch_interval,
        sync_recent_events_table=sync_recent_events_table,
        checkpoint_subdir=checkpoint_subdir,
        trigger_mode=normalized_trigger,
        trigger_seconds=trigger_seconds,
    )
    query.awaitTermination()
    _log_final_query_progress(query)


def _resolve_cli_sink_connection(
    *,
    normalized_mode: str,
    lakebase_endpoint: str | None,
    lakebase_project_id: str | None,
    lakebase_branch_id: str,
    lakebase_endpoint_id: str,
    lakebase_host: str | None,
) -> tuple[str | None, str | None]:
    """Resolve and validate either a native Lakebase endpoint reference or foreachBatch hostname for CLI startup."""
    if normalized_mode == SINK_MODE_NATIVE:
        resolved_endpoint = resolve_lakebase_endpoint_ref(
            endpoint_ref=lakebase_endpoint,
            project_id=lakebase_project_id,
            branch_id=lakebase_branch_id,
            endpoint_id=lakebase_endpoint_id,
        )
        if not resolved_endpoint:
            raise click.ClickException(
                "Native Lakebase sink requires --lakebase-endpoint '<project>.<branch>.<endpoint>' "
                "or --lakebase-project-id / LAKEBASE_ENDPOINT_REF."
            )
        return resolved_endpoint, None

    resolved_host = resolve_lakebase_host(
        lakebase_host=lakebase_host,
        project_id=lakebase_project_id,
        branch_id=lakebase_branch_id,
    )
    if not resolved_host:
        raise click.ClickException("Lakebase host is required via --lakebase-host or PGHOST environment variable.")
    return None, resolved_host


@click.command()
@click.option("--catalog", default=resolve_default_catalog, show_default="RECOMMENDER_CATALOG or recommender_dev")
@click.option(
    "--trigger-mode",
    type=click.Choice([TRIGGER_MODE_PROCESSING_TIME, TRIGGER_MODE_AVAILABLE_NOW], case_sensitive=False),
    default=TRIGGER_MODE_PROCESSING_TIME,
    show_default=True,
    help="Streaming trigger: 'processing_time' for Classic continuous micro-batch; 'available_now' for Serverless.",
)
@click.option("--trigger-seconds", default=2, type=int, show_default=True)
@click.option(
    "--sink-mode",
    type=click.Choice([SINK_MODE_NATIVE, SINK_MODE_FOREACHBATCH], case_sensitive=False),
    default=SINK_MODE_NATIVE,
    show_default=True,
    help="Lakebase sink engine: 'native' uses format('postgresql'); 'foreachbatch' uses psycopg fallback.",
)
@click.option(
    "--lakebase-endpoint",
    default=None,
    type=str,
    help="Native Lakebase sink endpoint reference '<project-id>.<branch-id>.<endpoint-id>'.",
)
@click.option("--lakebase-project-id", default=None, type=str, help="Lakebase Autoscaling project ID.")
@click.option("--lakebase-branch-id", default=DEFAULT_LAKEBASE_BRANCH_ID, show_default=True)
@click.option("--lakebase-endpoint-id", default=DEFAULT_LAKEBASE_ENDPOINT_ID, show_default=True)
@click.option("--lakebase-host", default=None, type=str, help="Lakebase Postgres hostname (foreachbatch fallback).")
@click.option("--lakebase-database", default=DEFAULT_LAKEBASE_DATABASE, show_default=True)
@click.option("--sink-batch-size", default=DEFAULT_NATIVE_SINK_BATCH_SIZE, type=int, show_default=True)
@click.option("--sink-batch-interval", default=DEFAULT_NATIVE_SINK_BATCH_INTERVAL, type=str, show_default=True)
@click.option("--checkpoint-subdir", default=DEFAULT_CHECKPOINT_SUBDIR, type=str, show_default=True)
@click.option(
    "--sync-recent-events-table",
    is_flag=True,
    default=False,
    help="Also run a companion native Lakebase sink for normalized public.user_recent_events_20.",
)
@click.option(
    "--max-cycles",
    default=0,
    type=int,
    show_default=True,
    help="Maximum availableNow polling cycles in warm Serverless mode (0 = run continuously until stopped).",
)
def main(
    catalog: str,
    trigger_mode: str,
    trigger_seconds: int,
    sink_mode: str,
    lakebase_endpoint: str | None,
    lakebase_project_id: str | None,
    lakebase_branch_id: str,
    lakebase_endpoint_id: str,
    lakebase_host: str | None,
    lakebase_database: str,
    sink_batch_size: int,
    sink_batch_interval: str,
    checkpoint_subdir: str,
    sync_recent_events_table: bool,
    max_cycles: int,
) -> None:
    """Start continuous RocksDB transformWithState recommender streaming into Lakebase Postgres."""
    config = RecommenderProjectConfig(catalog=catalog)
    normalized_mode = sink_mode.strip().lower()
    normalized_trigger = trigger_mode.strip().lower()
    resolved_endpoint, resolved_host = _resolve_cli_sink_connection(
        normalized_mode=normalized_mode,
        lakebase_endpoint=lakebase_endpoint,
        lakebase_project_id=lakebase_project_id,
        lakebase_branch_id=lakebase_branch_id,
        lakebase_endpoint_id=lakebase_endpoint_id,
        lakebase_host=lakebase_host,
    )
    spark = SparkSession.getActiveSession() or SparkSession.builder.appName("realtime_carousel_stream").getOrCreate()
    logger.info(
        "Starting real-time carousel stream CLI (mode={}, trigger_mode={}, endpoint={}, host={}, catalog={})",
        normalized_mode,
        normalized_trigger,
        resolved_endpoint or "<n/a>",
        resolved_host or "<n/a>",
        catalog,
    )
    _execute_stream_cli(
        spark=spark,
        config=config,
        normalized_mode=normalized_mode,
        normalized_trigger=normalized_trigger,
        resolved_endpoint=resolved_endpoint,
        resolved_host=resolved_host,
        lakebase_database=lakebase_database,
        sink_batch_size=sink_batch_size,
        sink_batch_interval=sink_batch_interval,
        sync_recent_events_table=sync_recent_events_table,
        checkpoint_subdir=checkpoint_subdir,
        trigger_seconds=trigger_seconds,
        max_cycles=max_cycles,
    )


def entrypoint() -> None:
    """Safe entrypoint for Databricks python_wheel_task absorbing Click SystemExit(0)."""
    try:
        main(standalone_mode=False)
    except SystemExit as exc:
        if exc.code not in (0, None):
            raise


if __name__ == "__main__":
    main()
