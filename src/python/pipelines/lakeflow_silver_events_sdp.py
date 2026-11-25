"""Task 2 (Lakeflow Spark Declarative Pipeline): Silver deduped events & initial state seed MV."""

from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from src.python.modules.features.similarity_engineering import compute_event_points_expr
from src.python.modules.utils.config import EVENT_POINTS, RECENT_EVENTS_WINDOW_SIZE


def build_cleaned_silver_events_query(
    raw_events_df: DataFrame,
    dim_products_df: DataFrame,
    watermark_delay: str = "10 minutes",
) -> DataFrame:
    """Pure transform returning deduplicated Silver events enriched with base points and product metadata."""
    valid_event_types = list(EVENT_POINTS.keys())

    base_df = raw_events_df.filter(
        F.col("event_id").isNotNull()
        & F.col("user_id").isNotNull()
        & F.col("product_id").isNotNull()
        & F.col("event_type").isin(valid_event_types)
    ).withColumns(
        {
            "event_timestamp": F.timestamp_millis(F.col("event_timestamp_ms").cast("bigint")),
            "event_points": compute_event_points_expr(F.col("event_type")),
        }
    )

    deduped_df = (
        base_df.withWatermark("event_timestamp", watermark_delay).dropDuplicatesWithinWatermark(["event_id"])
        if base_df.isStreaming
        else base_df.dropDuplicates(["event_id"])
    )

    product_lookup = dim_products_df.select(
        "product_id",
        "product_name",
        "product_description",
        F.col("category").alias("dim_category"),
        F.col("subcategory").alias("dim_subcategory"),
        "target_gender",
        "target_age_group",
        "style_cluster",
        "image_volume_path",
    )

    return (
        deduped_df.join(product_lookup, on="product_id", how="inner")
        .withColumns(
            {
                "category": F.coalesce(F.col("dim_category"), F.col("category")),
                "subcategory": F.coalesce(F.col("dim_subcategory"), F.col("subcategory")),
            }
        )
        .select(
            "event_id",
            "user_id",
            "session_id",
            "product_id",
            "product_name",
            "product_description",
            "category",
            "subcategory",
            "target_gender",
            "target_age_group",
            "style_cluster",
            "image_volume_path",
            "event_type",
            "event_points",
            "search_query",
            "unit_price_usd",
            "device",
            "event_timestamp_ms",
            "event_timestamp",
            "event_date",
        )
    )


def build_user_initial_state_seed_query(silver_events_df: DataFrame) -> DataFrame:
    """Pure transform returning per-user 90d purchases, active cart/wishlist items, and last-20 events JSON."""
    max_ts_df = silver_events_df.agg(F.max("event_timestamp").alias("global_max_ts"))
    scoped = silver_events_df.crossJoin(max_ts_df)

    # Active cart/wishlist excludes items that were subsequently purchased
    purchased_90d = (
        scoped.filter(
            (F.col("event_type") == F.lit("PRODUCT_PURCHASED"))
            & (F.col("event_timestamp") >= F.expr("global_max_ts - INTERVAL 90 DAYS"))
        )
        .groupBy("user_id")
        .agg(F.collect_set("product_id").alias("purchased_90d_product_ids"))
    )

    latest_cart_state = (
        scoped.filter(
            F.col("event_type").isin("PRODUCT_ADDED_TO_CART", "PRODUCT_ADD_TO_WISHLIST", "PRODUCT_PURCHASED")
            & (F.col("event_timestamp") >= F.expr("global_max_ts - INTERVAL 30 DAYS"))
        )
        .withColumns(
            {
                "item_state_rank": F.row_number().over(
                    Window.partitionBy("user_id", "product_id").orderBy(F.col("event_timestamp_ms").desc())
                )
            }
        )
        .filter((F.col("item_state_rank") == F.lit(1)) & (F.col("event_type") != F.lit("PRODUCT_PURCHASED")))
        .groupBy("user_id")
        .agg(F.collect_set("product_id").alias("active_cart_wishlist_product_ids"))
    )

    recent_20_win = Window.partitionBy("user_id").orderBy(F.col("event_timestamp_ms").desc(), F.col("event_id").asc())
    recent_20 = (
        scoped.withColumns({"event_rank": F.row_number().over(recent_20_win)})
        .filter(F.col("event_rank") <= F.lit(RECENT_EVENTS_WINDOW_SIZE))
        .withColumns(
            {
                "event_struct": F.struct(
                    F.col("event_rank"),
                    F.col("event_id"),
                    F.col("product_id"),
                    F.col("product_name"),
                    F.col("product_description"),
                    F.col("category"),
                    F.col("subcategory"),
                    F.col("image_volume_path"),
                    F.col("event_type"),
                    F.col("event_points"),
                    F.col("event_timestamp_ms"),
                )
            }
        )
        .groupBy("user_id")
        .agg(
            F.max("event_timestamp_ms").alias("seed_ts_ms"),
            F.to_json(F.array_sort(F.collect_list("event_struct"))).alias("recent_events_20_json"),
        )
    )

    return (
        recent_20.join(purchased_90d, on="user_id", how="left")
        .join(latest_cart_state, on="user_id", how="left")
        .withColumns(
            {
                "purchased_90d_product_ids": F.coalesce(
                    F.col("purchased_90d_product_ids"), F.array().cast("array<string>")
                ),
                "active_cart_wishlist_product_ids": F.coalesce(
                    F.col("active_cart_wishlist_product_ids"), F.array().cast("array<string>")
                ),
            }
        )
        .select(
            "user_id",
            "seed_ts_ms",
            "purchased_90d_product_ids",
            "active_cart_wishlist_product_ids",
            "recent_events_20_json",
        )
    )


# Register Lakeflow Spark Declarative Pipeline datasets only when running inside Lakeflow SDP runtime.
try:
    from pyspark import pipelines as dp  # type: ignore[attr-defined]

    def _pipeline_catalog() -> str:
        active = SparkSession.getActiveSession()
        if active is None:
            return "recommender_dev"
        return str(active.conf.get("pipeline.catalog", "recommender_dev"))

    @dp.table(
        name="cleaned_user_events",
        comment="Watermark-deduplicated Silver e-commerce interaction events with behavioral points",
        cluster_by=["event_date", "user_id", "product_id"],
    )
    def cleaned_user_events() -> DataFrame:
        """Lakeflow SDP Streaming Table reading bronze raw_user_events and enriching with dim_products."""
        spark = SparkSession.getActiveSession()
        if spark is None:
            raise RuntimeError("Active SparkSession required for Lakeflow SDP execution.")
        cat = _pipeline_catalog()
        raw_stream = spark.readStream.table(f"{cat}.bronze.raw_user_events")
        dim_products = spark.read.table(f"{cat}.gold.dim_products")
        return build_cleaned_silver_events_query(raw_stream, dim_products)

    @dp.materialized_view(
        name="user_initial_state_seed",
        comment="Per-user 90d purchases, active cart/wishlist items, and last-20 events for cold-start hydration",
        cluster_by=["user_id"],
    )
    def user_initial_state_seed() -> DataFrame:
        """Lakeflow SDP Materialized View hydrating transformWithState initialState and Lakebase warm-seed."""
        spark = SparkSession.getActiveSession()
        if spark is None:
            raise RuntimeError("Active SparkSession required for Lakeflow SDP execution.")
        cat = _pipeline_catalog()
        return build_user_initial_state_seed_query(spark.read.table(f"{cat}.silver.cleaned_user_events"))

except Exception:  # pragma: no cover - local unit test import outside Lakeflow SDP runtime
    pass
