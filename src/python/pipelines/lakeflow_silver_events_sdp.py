"""Task 2 (Lakeflow Spark Declarative Pipeline): Silver deduped events, quarantine dead-letter & initial seed MV."""

from __future__ import annotations

from typing import Any

from pyspark.sql import Column, DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from src.python.modules.features.similarity_engineering import (
    compute_event_points_expr,
    compute_price_category_expr,
)
from src.python.modules.utils.config import EVENT_POINTS, RECENT_EVENTS_WINDOW_SIZE, resolve_default_catalog


def _ensure_product_merchandising_cols(dim_products_df: DataFrame) -> DataFrame:
    """Ensure `brand` and `price_category` exist on dim_products DataFrames."""
    extras: dict[str, Column] = {}
    if "brand" not in dim_products_df.columns:
        extras["brand"] = F.lit("")
    if "price_category" not in dim_products_df.columns:
        if "unit_price_usd" in dim_products_df.columns:
            extras["price_category"] = compute_price_category_expr(F.col("unit_price_usd").cast("double"))
        else:
            extras["price_category"] = F.lit("MID_RANGE")
    return dim_products_df.withColumns(extras) if extras else dim_products_df


def build_quarantined_events_query(
    raw_events_df: DataFrame,
    dim_products_df: DataFrame,
) -> DataFrame:
    """Pure transform routing malformed, invalid-enum, or unknown-SKU Bronze events to dead-letter quarantine."""
    valid_event_types = list(EVENT_POINTS.keys())
    known_products = dim_products_df.select(F.col("product_id").alias("_known_product_id")).distinct()

    reason_expr = (
        F.when(F.col("event_id").isNull(), F.lit("NULL_EVENT_ID"))
        .when(F.col("user_id").isNull(), F.lit("NULL_USER_ID"))
        .when(F.col("product_id").isNull(), F.lit("NULL_PRODUCT_ID"))
        .when(~F.col("event_type").isin(valid_event_types), F.lit("INVALID_EVENT_TYPE"))
        .when(F.col("_known_product_id").isNull(), F.lit("UNKNOWN_PRODUCT_ID"))
    )

    # Palantir style guide: Isolate join, flag derivation, filtering, and schema projection steps
    flagged_events_df = raw_events_df.join(
        known_products,
        raw_events_df["product_id"] == known_products["_known_product_id"],
        how="left",
    ).withColumns({"quarantine_reason": reason_expr})

    quarantined_events_df = flagged_events_df.filter(F.col("quarantine_reason").isNotNull())

    return quarantined_events_df.select(
        "event_id",
        "user_id",
        "product_id",
        "event_type",
        "event_timestamp_ms",
        "event_date",
        "quarantine_reason",
    )


def build_cleaned_silver_events_query(
    raw_events_df: DataFrame,
    dim_products_df: DataFrame,
    watermark_delay: str = "10 minutes",
) -> DataFrame:
    """Pure transform returning deduplicated Silver events enriched with base points and product metadata."""
    valid_event_types = list(EVENT_POINTS.keys())

    # Palantir style guide: Decompose complex filter into named Column predicates
    has_mandatory_keys = F.col("event_id").isNotNull() & F.col("user_id").isNotNull() & F.col("product_id").isNotNull()
    has_valid_event_type = F.col("event_type").isin(valid_event_types)
    valid_raw_events = raw_events_df.filter(has_mandatory_keys & has_valid_event_type)

    base_df = valid_raw_events.withColumns(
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

    normalized_products = dim_products_df.transform(_ensure_product_merchandising_cols)
    product_lookup = normalized_products.select(
        "product_id",
        "product_name",
        "brand",
        "product_description",
        F.col("category").alias("dim_category"),
        F.col("subcategory").alias("dim_subcategory"),
        "target_gender",
        "target_age_group",
        "style_cluster",
        "price_category",
        "image_volume_path",
    )

    # Palantir style guide: Isolate join enrichment and schema projection
    enriched_df = deduped_df.join(product_lookup, on="product_id", how="inner").withColumns(
        {
            "category": F.coalesce(F.col("dim_category"), F.col("category")),
            "subcategory": F.coalesce(F.col("dim_subcategory"), F.col("subcategory")),
        }
    )

    return enriched_df.select(
        "event_id",
        "user_id",
        "session_id",
        "product_id",
        "product_name",
        "brand",
        "product_description",
        "category",
        "subcategory",
        "target_gender",
        "target_age_group",
        "style_cluster",
        "price_category",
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


def build_user_initial_state_seed_query(silver_events_df: DataFrame) -> DataFrame:
    """Pure transform returning per-user 90d purchases, active cart/wishlist items, and last-20 events JSON."""
    max_ts_df = silver_events_df.agg(F.max("event_timestamp").alias("global_max_ts"))
    scoped = silver_events_df.crossJoin(F.broadcast(max_ts_df))

    # Active cart/wishlist excludes items that were subsequently purchased
    # Palantir style guide: Decompose filtering conditions into named Column expressions
    is_purchase = F.col("event_type") == F.lit("PRODUCT_PURCHASED")
    is_within_90d = F.col("event_timestamp") >= F.expr("global_max_ts - INTERVAL 90 DAYS")
    purchased_90d = (
        scoped.filter(is_purchase & is_within_90d)
        .groupBy("user_id")
        .agg(F.collect_set("product_id").alias("purchased_90d_product_ids"))
    )

    is_cart_action = F.col("event_type").isin("PRODUCT_ADDED_TO_CART", "PRODUCT_ADD_TO_WISHLIST", "PRODUCT_PURCHASED")
    is_within_30d = F.col("event_timestamp") >= F.expr("global_max_ts - INTERVAL 30 DAYS")
    cart_events = scoped.filter(is_cart_action & is_within_30d)

    item_state_win = Window.partitionBy("user_id", "product_id").orderBy(F.col("event_timestamp_ms").desc())
    ranked_cart_events = cart_events.withColumns({"item_state_rank": F.row_number().over(item_state_win)})

    is_latest_item_state = F.col("item_state_rank") == F.lit(1)
    is_unpurchased_item = F.col("event_type") != F.lit("PRODUCT_PURCHASED")
    latest_cart_state = (
        ranked_cart_events.filter(is_latest_item_state & is_unpurchased_item)
        .groupBy("user_id")
        .agg(F.collect_set("product_id").alias("active_cart_wishlist_product_ids"))
    )

    brand_col = F.col("brand") if "brand" in silver_events_df.columns else F.lit("")
    gender_col = F.col("target_gender") if "target_gender" in silver_events_df.columns else F.lit("UNISEX")
    age_col = F.col("target_age_group") if "target_age_group" in silver_events_df.columns else F.lit("ALL_ADULT")
    price_col = F.col("unit_price_usd").cast("double") if "unit_price_usd" in silver_events_df.columns else F.lit(0.0)
    price_cat_col = (
        F.col("price_category")
        if "price_category" in silver_events_df.columns
        else compute_price_category_expr(price_col)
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
                    brand_col.alias("brand"),
                    F.col("product_description"),
                    F.col("category"),
                    F.col("subcategory"),
                    gender_col.alias("target_gender"),
                    age_col.alias("target_age_group"),
                    price_col.alias("unit_price_usd"),
                    price_cat_col.alias("price_category"),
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

    # Palantir style guide: Isolate joins, coalesce derivations, and final select contract
    joined_user_state = recent_20.join(purchased_90d, on="user_id", how="left").join(
        latest_cart_state, on="user_id", how="left"
    )

    coalesced_user_state = joined_user_state.withColumns(
        {
            "purchased_90d_product_ids": F.coalesce(
                F.col("purchased_90d_product_ids"), F.array().cast("array<string>")
            ),
            "active_cart_wishlist_product_ids": F.coalesce(
                F.col("active_cart_wishlist_product_ids"), F.array().cast("array<string>")
            ),
        }
    )

    return coalesced_user_state.select(
        "user_id",
        "seed_ts_ms",
        "purchased_90d_product_ids",
        "active_cart_wishlist_product_ids",
        "recent_events_20_json",
    )


def _resolve_active_dp_module() -> Any:
    """Return `pyspark.pipelines` only when executing inside an active Lakeflow SDP graph context."""
    try:
        from pyspark import pipelines as dp_mod  # type: ignore[attr-defined]
    except ImportError:  # pragma: no cover - runtime without pyspark.pipelines
        return None

    try:
        from pyspark.errors.exceptions.base import PySparkRuntimeError
        from pyspark.pipelines.graph_element_registry import get_active_graph_element_registry
    except ImportError:  # pragma: no cover - Databricks Runtime custom SDP shim
        return dp_mod

    try:
        get_active_graph_element_registry()
    except PySparkRuntimeError as exc:
        if exc.getCondition() == "GRAPH_ELEMENT_DEFINED_OUTSIDE_OF_DECLARATIVE_PIPELINE":
            return None
        raise  # pragma: no cover - unexpected PySpark runtime error must surface
    return dp_mod  # pragma: no cover - active Lakeflow SDP graph registration context


# Register Lakeflow Spark Declarative Pipeline datasets only inside an active SDP pipeline context.
dp: Any = _resolve_active_dp_module()

if dp is not None:  # pragma: no cover - Lakeflow SDP runtime registration

    def _pipeline_catalog() -> str:
        """Resolve active Unity Catalog name from Spark pipeline configuration or environment."""
        active = SparkSession.getActiveSession()
        if active is None:
            return resolve_default_catalog()
        return str(active.conf.get("pipeline.catalog", resolve_default_catalog()))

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

    @dp.table(
        name="quarantined_user_events",
        comment="Dead-letter Silver Streaming Table capturing invalid or unknown-SKU Bronze events",
        cluster_by=["event_date", "quarantine_reason"],
    )
    def quarantined_user_events() -> DataFrame:
        """Lakeflow SDP dead-letter table capturing events rejected by schema, enum, or catalog-join rules."""
        spark = SparkSession.getActiveSession()
        if spark is None:
            raise RuntimeError("Active SparkSession required for Lakeflow SDP execution.")
        cat = _pipeline_catalog()
        raw_stream = spark.readStream.table(f"{cat}.bronze.raw_user_events")
        dim_products = spark.read.table(f"{cat}.gold.dim_products")
        return build_quarantined_events_query(raw_stream, dim_products)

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
