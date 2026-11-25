"""Task 4 (Click CLI): Launch Structured Streaming transformWithState -> Lakebase Postgres."""

from __future__ import annotations

import os
from typing import Any

import click
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from src.python.modules.features.similarity_engineering import compute_event_points_expr
from src.python.modules.streaming.lakebase_sink import upsert_batch_to_lakebase
from src.python.modules.streaming.stateful_processor import (
    FallbackLookupBundle,
    apply_user_recommender_stateful_transform,
)
from src.python.modules.utils.config import RecommenderProjectConfig
from src.python.modules.utils.lakebase_auth import LakebaseTokenProvider
from src.python.pipelines.train_similarity_and_ranker import build_fallback_lookups_from_rows


def build_enriched_event_stream(
    raw_events_stream_df: DataFrame,
    dim_products_df: DataFrame,
    p2p_packed_df: DataFrame,
    watermark_delay: str = "10 minutes",
) -> DataFrame:
    """Build shuffle-lean 1:1 stream-static join enriching raw events with product metadata & top-30 P2P array."""
    prod_slim = dim_products_df.select(
        "product_id",
        "product_name",
        "product_description",
        F.col("category").alias("dim_category"),
        F.col("subcategory").alias("dim_subcategory"),
        "image_volume_path",
    )
    packed_slim = p2p_packed_df.select(
        F.col("anchor_product_id").alias("product_id"),
        F.to_json(F.col("top_30_candidates")).alias("top_30_candidates"),
    )

    return (
        raw_events_stream_df.withColumns(
            {
                "event_timestamp": F.timestamp_millis(F.col("event_timestamp_ms").cast("bigint")),
                "event_points": compute_event_points_expr(F.col("event_type")),
            }
        )
        .withWatermark("event_timestamp", watermark_delay)
        .join(prod_slim, on="product_id", how="inner")
        .join(packed_slim, on="product_id", how="left")
        .withColumns(
            {
                "category": F.coalesce(F.col("dim_category"), F.col("category")),
                "subcategory": F.coalesce(F.col("dim_subcategory"), F.col("subcategory")),
            }
        )
        .select(
            "event_id",
            "user_id",
            "product_id",
            "product_name",
            "product_description",
            "category",
            "subcategory",
            "image_volume_path",
            "event_type",
            "event_points",
            "event_timestamp_ms",
            "event_timestamp",
            "top_30_candidates",
        )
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
    """Start continuous RocksDB transformWithState recommender streaming into Lakebase Postgres."""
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

    def _sink_batch(batch_df: DataFrame, batch_id: int) -> None:
        upsert_batch_to_lakebase(
            batch_df=batch_df,
            batch_id=batch_id,
            lakebase_host=lakebase_host,
            database_name=lakebase_database,
            token_provider=token_provider,
        )

    return (
        carousel_stream.writeStream.outputMode("update")
        .option("checkpointLocation", checkpoint_location)
        .trigger(processingTime=f"{max(1, trigger_seconds)} seconds")
        .foreachBatch(_sink_batch)
        .start()
    )


@click.command()
@click.option("--catalog", default="recommender_dev", show_default=True)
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
