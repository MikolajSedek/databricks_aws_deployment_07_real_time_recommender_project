"""Task 4 (Click CLI): Launch Structured Streaming transformWithState -> Lakebase Postgres."""

from __future__ import annotations

import logging
import os
from typing import Any

import click
from pyspark.sql import Column, DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.streaming import StreamingQueryListener

from src.python.modules.features.similarity_engineering import (
    compute_event_points_expr,
    compute_price_category_expr,
)
from src.python.modules.streaming.carousel_cascade import build_fallback_lookups_from_rows
from src.python.modules.streaming.lakebase_sink import upsert_batch_to_lakebase
from src.python.modules.streaming.stateful_processor import (
    FallbackLookupBundle,
    apply_user_recommender_stateful_transform,
)
from src.python.modules.utils.config import RecommenderProjectConfig, resolve_default_catalog
from src.python.modules.utils.lakebase_auth import LakebaseTokenProvider

logger = logging.getLogger(__name__)


class RecommenderStreamingMetricsListener(StreamingQueryListener):
    """Structured Streaming listener emitting per-micro-batch throughput, lag, and termination logs."""

    def onQueryStarted(self, event: Any) -> None:
        """Log streaming query start metadata."""
        logger.info("Streaming query started: name=%s id=%s run_id=%s", event.name, event.id, event.runId)

    def onQueryProgress(self, event: Any) -> None:
        """Emit structured micro-batch progress metrics (input rows, throughput, batch duration)."""
        progress = event.progress
        logger.info(
            "Streaming progress: name=%s batch_id=%s input_rows=%s input_rps=%.2f processed_rps=%.2f duration_ms=%s",
            getattr(progress, "name", "unknown"),
            getattr(progress, "batchId", -1),
            getattr(progress, "numInputRows", 0),
            float(getattr(progress, "inputRowsPerSecond", 0.0) or 0.0),
            float(getattr(progress, "processedRowsPerSecond", 0.0) or 0.0),
            getattr(progress, "batchDuration", 0),
        )

    def onQueryTerminated(self, event: Any) -> None:
        """Log query termination and escalate unexpected exceptions as errors."""
        if getattr(event, "exception", None):
            logger.error("Streaming query terminated with error: id=%s exception=%s", event.id, event.exception)
        else:
            logger.info("Streaming query terminated cleanly: id=%s", event.id)


def build_enriched_event_stream(
    raw_events_stream_df: DataFrame,
    dim_products_df: DataFrame,
    p2p_packed_df: DataFrame,
    watermark_delay: str = "10 minutes",
) -> DataFrame:
    """Build shuffle-lean 1:1 stream-static join enriching raw events with product metadata & top-30 P2P array."""
    dim_extras: dict[str, Column] = {}
    if "brand" not in dim_products_df.columns:
        dim_extras["brand"] = F.lit("")
    if "target_gender" not in dim_products_df.columns:
        dim_extras["target_gender"] = F.lit("UNISEX")
    if "target_age_group" not in dim_products_df.columns:
        dim_extras["target_age_group"] = F.lit("ALL_ADULT")
    if "unit_price_usd" not in dim_products_df.columns:
        dim_extras["unit_price_usd"] = F.lit(0.0)
    normalized_dim = dim_products_df.withColumns(dim_extras) if dim_extras else dim_products_df
    if "price_category" not in normalized_dim.columns:
        normalized_dim = normalized_dim.withColumns(
            {"price_category": compute_price_category_expr(F.col("unit_price_usd").cast("double"))}
        )

    prod_slim = normalized_dim.select(
        "product_id",
        "product_name",
        "brand",
        "product_description",
        F.col("category").alias("dim_category"),
        F.col("subcategory").alias("dim_subcategory"),
        "target_gender",
        "target_age_group",
        F.col("unit_price_usd").cast("double").alias("dim_unit_price_usd"),
        "price_category",
        "image_volume_path",
    )
    packed_slim = p2p_packed_df.select(
        F.col("anchor_product_id").alias("product_id"),
        F.to_json(F.col("top_30_candidates")).alias("top_30_candidates"),
    )

    price_coalesce = (
        F.coalesce(F.col("unit_price_usd").cast("double"), F.col("dim_unit_price_usd"))
        if "unit_price_usd" in raw_events_stream_df.columns
        else F.col("dim_unit_price_usd")
    )

    # Palantir style guide: Step 1 - Project event timestamp and calculate points, then apply watermark
    watermarked_stream_df = raw_events_stream_df.withColumns(
        {
            "event_timestamp": F.timestamp_millis(F.col("event_timestamp_ms").cast("bigint")),
            "event_points": compute_event_points_expr(F.col("event_type")),
        }
    ).withWatermark("event_timestamp", watermark_delay)

    # Palantir style guide: Step 2 - Isolate enrichment joins with catalog metadata and candidate lookups
    enriched_stream_df = watermarked_stream_df.join(prod_slim, on="product_id", how="inner").join(
        packed_slim, on="product_id", how="left"
    )

    # Palantir style guide: Step 3 - Coalesce dimension attributes
    coalesced_stream_df = enriched_stream_df.withColumns(
        {
            "category": F.coalesce(F.col("dim_category"), F.col("category")),
            "subcategory": F.coalesce(F.col("dim_subcategory"), F.col("subcategory")),
            "unit_price_usd": price_coalesce,
        }
    )

    # Palantir style guide: Step 4 - Explicit schema projection contract
    return coalesced_stream_df.select(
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


def launch_realtime_carousel_stream(
    spark: SparkSession,
    config: RecommenderProjectConfig,
    *,
    lakebase_host: str,
    lakebase_database: str = "databricks_postgres",
    trigger_seconds: int = 2,
    fallback_refresh_seconds: int = 600,
    checkpoint_subdir: str = "carousel_v1",
) -> Any:
    """Start continuous RocksDB transformWithState recommender streaming into Lakebase Postgres.

    Driver `.collect()` calls for subcategory/category/bestseller fallback tables are strictly bounded
    by catalog cardinality (<= 20 subcategories, <= 6 categories, <= 360 SKUs).
    """
    raw_stream = spark.readStream.table(config.raw_events_fqn)
    dim_products = spark.read.table(config.dim_products_fqn)
    p2p_packed = spark.read.table(config.table_fqn(config.feature_schema, config.p2p_packed_table))
    initial_state_df = spark.read.table(config.table_fqn(config.silver_schema, config.initial_state_seed_view))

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

    enriched_stream = build_enriched_event_stream(raw_stream, dim_products, p2p_packed)
    carousel_stream = apply_user_recommender_stateful_transform(
        enriched_stream_df=enriched_stream,
        fallback_bundle=FallbackLookupBundle(
            subcat_sim_lookup=subcat_lookup,
            cat_sim_lookup=cat_lookup,
            bestsellers_lookup=bs_lookup,
        ),
        initial_state_df=initial_state_df,
        fallback_refresh_seconds=fallback_refresh_seconds,
    )

    token_provider = LakebaseTokenProvider()
    checkpoint_location = f"{config.checkpoints_volume_path.rstrip('/')}/{checkpoint_subdir}"
    spark.streams.addListener(RecommenderStreamingMetricsListener())

    def _sink_batch(batch_df: DataFrame, batch_id: int) -> None:
        """Write one micro-batch of updated user carousels atomically into Lakebase Postgres."""
        upsert_batch_to_lakebase(
            batch_df=batch_df,
            batch_id=batch_id,
            lakebase_host=lakebase_host,
            database_name=lakebase_database,
            token_provider=token_provider,
        )

    return (
        carousel_stream.writeStream.queryName(f"realtime_carousel_stream_{config.catalog}")
        .outputMode("update")
        .option("checkpointLocation", checkpoint_location)
        .trigger(processingTime=f"{max(1, trigger_seconds)} seconds")
        .foreachBatch(_sink_batch)
        .start()
    )


@click.command()
@click.option("--catalog", default=resolve_default_catalog, show_default="RECOMMENDER_CATALOG or recommender_dev")
@click.option("--trigger-seconds", default=2, type=int, show_default=True)
@click.option("--lakebase-host", default=None, type=str)
@click.option("--lakebase-database", default="databricks_postgres", show_default=True)
def main(catalog: str, trigger_seconds: int, lakebase_host: str | None, lakebase_database: str) -> None:
    """Start continuous RocksDB transformWithState recommender streaming into Lakebase Postgres."""
    config = RecommenderProjectConfig(catalog=catalog)
    resolved_host = lakebase_host or os.environ.get("PGHOST", "")
    if not resolved_host:
        raise click.ClickException("Lakebase host is required via --lakebase-host or PGHOST environment variable.")

    spark = SparkSession.getActiveSession() or SparkSession.builder.appName("realtime_carousel_stream").getOrCreate()
    query = launch_realtime_carousel_stream(
        spark=spark,
        config=config,
        lakebase_host=resolved_host,
        lakebase_database=lakebase_database,
        trigger_seconds=trigger_seconds,
    )
    query.awaitTermination()


if __name__ == "__main__":
    main()
