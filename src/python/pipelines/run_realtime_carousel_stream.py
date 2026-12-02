"""Task 4 (Click CLI): Launch Structured Streaming transformWithState -> Native Lakebase Postgres sink."""

from __future__ import annotations

import dataclasses
import time
from typing import Any

import click
from loguru import logger
from pyspark.sql import DataFrame, SparkSession

from src.python.modules.streaming.carousel_stream_runtime import (
    DEFAULT_CHECKPOINT_SUBDIR,
    MAX_CONSECUTIVE_EMPTY_BATCHES_AVAILABLE_NOW,
    NO_DATA_MICROBATCHES_CONF_KEY,
    SINK_MODE_FOREACHBATCH,
    SINK_MODE_NATIVE,
    SUPPORTED_TRIGGER_MODES,
    TRIGGER_MODE_AVAILABLE_NOW,
    TRIGGER_MODE_PROCESSING_TIME,
    WATCHDOG_POLL_INTERVAL_SECONDS,
    CarouselStreamOptions,
    RecommenderStreamingMetricsListener,
    apply_stream_trigger,
    attach_metrics_listener,
    await_available_now_query,
    build_enriched_event_stream,
    disable_no_data_microbatches,
    get_latest_delta_version,
    load_fallback_lookup_bundle,
    log_final_query_progress,
)
from src.python.modules.streaming.lakebase_sink import (
    DEFAULT_LAKEBASE_DATABASE,
    DEFAULT_LAKEBASE_RECENT_EVENTS_TABLE,
    DEFAULT_LAKEBASE_RECS_TABLE,
    DEFAULT_NATIVE_SINK_BATCH_INTERVAL,
    DEFAULT_NATIVE_SINK_BATCH_SIZE,
    LAKEBASE_NATIVE_SINK_FORMAT,
    LakebaseConnectionSpec,
    NativeLakebaseSinkConfig,
    build_native_lakebase_sink_options,
    project_carousel_stream_for_lakebase_sink,
    project_recent_events_for_lakebase_sink,
    upsert_batch_to_lakebase,
)
from src.python.modules.streaming.stateful_processor import apply_user_recommender_stateful_transform
from src.python.modules.utils.config import RecommenderProjectConfig, resolve_default_catalog
from src.python.modules.utils.lakebase_auth import (
    DEFAULT_LAKEBASE_BRANCH_ID,
    DEFAULT_LAKEBASE_ENDPOINT_ID,
    LakebaseTokenProvider,
    ensure_active_sp_lakebase_role,
    resolve_lakebase_endpoint_ref,
    resolve_lakebase_host,
)

# Backward-compatible private aliases retained for unit tests and internal callers
_await_available_now_query = await_available_now_query
_get_latest_delta_version = get_latest_delta_version

__all__ = [
    "CarouselStreamOptions",
    "DEFAULT_CHECKPOINT_SUBDIR",
    "MAX_CONSECUTIVE_EMPTY_BATCHES_AVAILABLE_NOW",
    "NO_DATA_MICROBATCHES_CONF_KEY",
    "RecommenderStreamingMetricsListener",
    "SINK_MODE_FOREACHBATCH",
    "SINK_MODE_NATIVE",
    "SUPPORTED_TRIGGER_MODES",
    "TRIGGER_MODE_AVAILABLE_NOW",
    "TRIGGER_MODE_PROCESSING_TIME",
    "WATCHDOG_POLL_INTERVAL_SECONDS",
    "build_enriched_event_stream",
    "entrypoint",
    "launch_realtime_carousel_stream",
    "main",
]


@dataclasses.dataclass(frozen=True)
class _CliSinkConnectionSpec:
    """Raw CLI Lakebase endpoint/project/host flags used to resolve native vs foreachBatch targets."""

    normalized_mode: str
    lakebase_endpoint: str | None = None
    lakebase_project_id: str | None = None
    lakebase_branch_id: str = DEFAULT_LAKEBASE_BRANCH_ID
    lakebase_endpoint_id: str = DEFAULT_LAKEBASE_ENDPOINT_ID
    lakebase_host: str | None = None


def _start_native_lakebase_writer(
    stream_df: DataFrame,
    query_name: str,
    checkpoint_location: str,
    sink_options: dict[str, str],
    stream_options: CarouselStreamOptions,
) -> Any:
    """Start a Structured Streaming query targeting the native Lakebase `format('postgresql')` sink."""
    writer = (
        stream_df.writeStream.format(LAKEBASE_NATIVE_SINK_FORMAT)
        .queryName(query_name)
        .outputMode("update")
        .option("checkpointLocation", checkpoint_location)
    )
    writer = apply_stream_trigger(
        writer,
        trigger_mode=stream_options.trigger_mode,
        trigger_seconds=stream_options.trigger_seconds,
    )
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
        stream_options.trigger_mode,
        checkpoint_location,
    )
    return writer.start()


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

    fallback_bundle = load_fallback_lookup_bundle(spark, config)
    enriched_stream = build_enriched_event_stream(raw_stream, dim_products, p2p_packed)
    return apply_user_recommender_stateful_transform(
        enriched_stream_df=enriched_stream,
        fallback_bundle=fallback_bundle,
        initial_state_df=initial_state_df,
        fallback_refresh_seconds=fallback_refresh_seconds,
    )


def _start_native_carousel_sinks(
    carousel_stream: DataFrame,
    config: RecommenderProjectConfig,
    checkpoint_location: str,
    options: CarouselStreamOptions,
) -> Any:
    """Start primary carousel and optional recent-events native Lakebase streaming sinks."""
    if not options.lakebase_endpoint_ref:
        raise ValueError(
            "Native Lakebase sink requires lakebase_endpoint_ref '<project-id>.<branch-id>.<endpoint-id>'."
        )
    recs_options = build_native_lakebase_sink_options(
        NativeLakebaseSinkConfig(
            endpoint_ref=options.lakebase_endpoint_ref,
            database=options.lakebase_database,
            dbtable=DEFAULT_LAKEBASE_RECS_TABLE,
            upsert_key="user_id",
            batch_size=options.sink_batch_size,
            batch_interval=options.sink_batch_interval,
        )
    )
    primary_query = _start_native_lakebase_writer(
        stream_df=project_carousel_stream_for_lakebase_sink(carousel_stream),
        query_name=f"realtime_carousel_native_lakebase_{config.catalog}",
        checkpoint_location=checkpoint_location,
        sink_options=recs_options,
        stream_options=options,
    )
    if options.sync_recent_events_table:
        events_options = build_native_lakebase_sink_options(
            NativeLakebaseSinkConfig(
                endpoint_ref=options.lakebase_endpoint_ref,
                database=options.lakebase_database,
                dbtable=DEFAULT_LAKEBASE_RECENT_EVENTS_TABLE,
                upsert_key="user_id,event_rank",
                batch_size=options.sink_batch_size,
                batch_interval=options.sink_batch_interval,
            )
        )
        _start_native_lakebase_writer(
            stream_df=project_recent_events_for_lakebase_sink(carousel_stream),
            query_name=f"realtime_recent_events_native_lakebase_{config.catalog}",
            checkpoint_location=f"{checkpoint_location}_recent_events",
            sink_options=events_options,
            stream_options=options,
        )
    return primary_query


def _start_foreachbatch_carousel_sink(
    carousel_stream: DataFrame,
    config: RecommenderProjectConfig,
    checkpoint_location: str,
    options: CarouselStreamOptions,
) -> Any:
    """Start the legacy psycopg `foreachBatch` fallback streaming query targeting Lakebase Postgres."""
    if not options.lakebase_host:
        raise ValueError("foreachBatch Lakebase sink requires lakebase_host.")
    conn_spec = LakebaseConnectionSpec(
        lakebase_host=options.lakebase_host,
        database_name=options.lakebase_database,
        token_provider=LakebaseTokenProvider(endpoint_resource_name=options.lakebase_endpoint_ref),
    )

    def _sink_batch(batch_df: DataFrame, batch_id: int) -> None:
        """Write one micro-batch of updated user carousels atomically into Lakebase Postgres."""
        logger.debug("Writing micro-batch {} via foreachBatch fallback to Lakebase Postgres...", batch_id)
        upsert_batch_to_lakebase(batch_df=batch_df, batch_id=batch_id, conn_spec=conn_spec)

    writer = (
        carousel_stream.writeStream.queryName(f"realtime_carousel_stream_{config.catalog}")
        .outputMode("update")
        .option("checkpointLocation", checkpoint_location)
    )
    return (
        apply_stream_trigger(writer, trigger_mode=options.trigger_mode, trigger_seconds=options.trigger_seconds)
        .foreachBatch(_sink_batch)
        .start()
    )


def _start_sink_for_mode(
    carousel_stream: DataFrame,
    config: RecommenderProjectConfig,
    checkpoint_location: str,
    options: CarouselStreamOptions,
) -> Any:
    """Dispatch stream writer startup to either native Lakebase or psycopg foreachBatch sink."""
    if options.normalized_sink_mode == SINK_MODE_NATIVE:
        return _start_native_carousel_sinks(carousel_stream, config, checkpoint_location, options)
    return _start_foreachbatch_carousel_sink(carousel_stream, config, checkpoint_location, options)


def launch_realtime_carousel_stream(
    spark: SparkSession,
    config: RecommenderProjectConfig,
    options: CarouselStreamOptions | None = None,
) -> Any:
    """Launch Structured Streaming transformWithState topology writing updated user carousels to Lakebase."""
    opts = options or CarouselStreamOptions()
    normalized_mode = opts.normalized_sink_mode
    if normalized_mode not in {SINK_MODE_NATIVE, SINK_MODE_FOREACHBATCH}:
        raise ValueError(
            f"Unsupported sink_mode '{opts.sink_mode}'. Expected '{SINK_MODE_NATIVE}' or '{SINK_MODE_FOREACHBATCH}'."
        )

    if opts.normalized_trigger_mode == TRIGGER_MODE_AVAILABLE_NOW:
        disable_no_data_microbatches(spark)

    logger.info(
        "Launching real-time carousel stream for catalog '{}' (sink_mode={}, trigger_mode={}, "
        "endpoint={}, host={}, db={}, trigger={}s)",
        config.catalog,
        normalized_mode,
        opts.trigger_mode,
        opts.lakebase_endpoint_ref or "<unset>",
        opts.lakebase_host or "<unset>",
        opts.lakebase_database,
        opts.trigger_seconds,
    )
    carousel_stream = _build_stateful_carousel_stream(
        spark, config, fallback_refresh_seconds=opts.fallback_refresh_seconds
    )
    checkpoint_location = f"{config.checkpoints_volume_path.rstrip('/')}/{opts.checkpoint_subdir}"
    if opts.attach_listener:
        attach_metrics_listener(spark)
    logger.info("Using checkpoint location: '{}'", checkpoint_location)
    return _start_sink_for_mode(carousel_stream, config, checkpoint_location, opts)


def _run_warm_available_now_loop(
    spark: SparkSession,
    config: RecommenderProjectConfig,
    options: CarouselStreamOptions,
) -> None:
    """Continuously run `availableNow` cycles in one warm Spark session whenever new Bronze commits arrive."""
    disable_no_data_microbatches(spark)
    listener = attach_metrics_listener(spark)
    carousel_stream = _build_stateful_carousel_stream(
        spark, config, fallback_refresh_seconds=options.fallback_refresh_seconds
    )
    checkpoint_location = f"{config.checkpoints_volume_path.rstrip('/')}/{options.checkpoint_subdir}"
    cycle_opts = dataclasses.replace(options, trigger_mode=TRIGGER_MODE_AVAILABLE_NOW)
    poll_sleep_s = max(1, options.trigger_seconds)
    last_processed_version: int | None = None
    cycle = 0

    while options.max_cycles <= 0 or cycle < options.max_cycles:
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
        query = _start_sink_for_mode(carousel_stream, config, checkpoint_location, cycle_opts)
        _await_available_now_query(query, listener)
        log_final_query_progress(query)
        last_processed_version = observed_version
        if options.max_cycles <= 0 or cycle < options.max_cycles:
            time.sleep(poll_sleep_s)


def _execute_stream_cli(
    spark: SparkSession,
    config: RecommenderProjectConfig,
    options: CarouselStreamOptions,
) -> None:
    """Run either the warm availableNow polling loop (default) or a continuous processingTime stream."""
    if options.normalized_trigger_mode == TRIGGER_MODE_AVAILABLE_NOW:
        _run_warm_available_now_loop(spark, config, options)
        return

    query = launch_realtime_carousel_stream(spark=spark, config=config, options=options)
    query.awaitTermination()
    log_final_query_progress(query)


def _resolve_cli_sink_connection(spec: _CliSinkConnectionSpec) -> tuple[str | None, str | None]:
    """Resolve and validate either a native Lakebase endpoint reference or foreachBatch hostname for CLI startup."""
    if spec.normalized_mode == SINK_MODE_NATIVE:
        resolved_endpoint = resolve_lakebase_endpoint_ref(
            endpoint_ref=spec.lakebase_endpoint,
            project_id=spec.lakebase_project_id,
            branch_id=spec.lakebase_branch_id,
            endpoint_id=spec.lakebase_endpoint_id,
        )
        if not resolved_endpoint:
            raise click.ClickException(
                "Native Lakebase sink requires --lakebase-endpoint '<project>.<branch>.<endpoint>' "
                "or --lakebase-project-id / LAKEBASE_ENDPOINT_REF."
            )
        return resolved_endpoint, None

    resolved_host = resolve_lakebase_host(
        lakebase_host=spec.lakebase_host,
        project_id=spec.lakebase_project_id,
        branch_id=spec.lakebase_branch_id,
    )
    if not resolved_host:
        raise click.ClickException("Lakebase host is required via --lakebase-host or PGHOST environment variable.")
    return None, resolved_host


def _ensure_stream_sp_lakebase_role(
    resolved_endpoint: str | None,
    lakebase_project_id: str | None,
    lakebase_branch_id: str,
) -> None:
    """Idempotently ensure the active Service Principal has a Lakebase Postgres role before streaming."""
    parts = (resolved_endpoint or "").split(".")
    project_id = lakebase_project_id or (parts[0] if len(parts) == 3 else None)
    branch_id = parts[1] if len(parts) == 3 else lakebase_branch_id
    ensure_active_sp_lakebase_role(project_id=project_id, branch_id=branch_id)


@click.command()
@click.option("--catalog", default=resolve_default_catalog, show_default="RECOMMENDER_CATALOG or recommender_dev")
@click.option(
    "--trigger-mode",
    type=click.Choice([TRIGGER_MODE_AVAILABLE_NOW, TRIGGER_MODE_PROCESSING_TIME], case_sensitive=False),
    default=TRIGGER_MODE_AVAILABLE_NOW,
    show_default=True,
    help=(
        "Streaming trigger: 'available_now' for .trigger(availableNow=True) (default); "
        "'processing_time' for continuous micro-batch."
    ),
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
    help="Maximum availableNow polling cycles in warm available_now mode (0 = run continuously until stopped).",
)
def main(  # noqa: PLR0913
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
        _CliSinkConnectionSpec(
            normalized_mode=normalized_mode,
            lakebase_endpoint=lakebase_endpoint,
            lakebase_project_id=lakebase_project_id,
            lakebase_branch_id=lakebase_branch_id,
            lakebase_endpoint_id=lakebase_endpoint_id,
            lakebase_host=lakebase_host,
        )
    )
    _ensure_stream_sp_lakebase_role(resolved_endpoint, lakebase_project_id, lakebase_branch_id)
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
        options=CarouselStreamOptions(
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
            max_cycles=max_cycles,
        ),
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
