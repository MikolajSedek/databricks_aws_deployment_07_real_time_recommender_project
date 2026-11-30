"""Unit tests for RecommenderProjectConfig, price tiers, event point contracts, and UC/Lakebase DDLs."""

from __future__ import annotations

import pytest

from src.python.modules.utils.config import (
    CATALOG_NUM_SUBCATEGORIES,
    CATALOG_SKUS_PER_SUBCATEGORY,
    CATALOG_TOTAL_PRODUCTS,
    EVENT_POINTS,
    PRICE_CATEGORIES,
    RANKER_FEATURE_COLUMNS,
    VISUAL_EMBEDDING_ANN_THRESHOLD,
    VISUAL_EMBEDDING_DEFAULT_BACKEND,
    VISUAL_EMBEDDING_DEFAULT_MODEL,
    VISUAL_EMBEDDING_DEFAULT_REVISION,
    RecommenderProjectConfig,
    classify_price_category,
)
from src.python.modules.utils.metadata import (
    build_lakebase_serving_ddls,
    build_unity_catalog_bootstrap_ddls,
)


@pytest.fixture()
def default_config() -> RecommenderProjectConfig:
    """Provide default dev recommender configuration."""
    return RecommenderProjectConfig()


def test_default_config_fqns_and_catalog_constants(default_config: RecommenderProjectConfig) -> None:
    """Verify default Unity Catalog identifiers, 360-SKU sizing, pinned vision revision, and 15 ranker features."""
    assert CATALOG_NUM_SUBCATEGORIES == 20
    assert CATALOG_SKUS_PER_SUBCATEGORY == 18
    assert CATALOG_TOTAL_PRODUCTS == 360
    assert PRICE_CATEGORIES == ("BUDGET", "MID_RANGE", "PREMIUM", "LUXURY")
    assert len(RANKER_FEATURE_COLUMNS) == 15
    assert "visual_cosine_sim" in RANKER_FEATURE_COLUMNS
    assert VISUAL_EMBEDDING_DEFAULT_BACKEND == "siglip"
    assert VISUAL_EMBEDDING_DEFAULT_MODEL == "google/siglip-base-patch16-224"
    assert VISUAL_EMBEDDING_DEFAULT_REVISION == "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed"  # pragma: allowlist secret
    assert default_config.visual_embedding_model_revision == VISUAL_EMBEDDING_DEFAULT_REVISION
    assert VISUAL_EMBEDDING_ANN_THRESHOLD == 50_000
    assert default_config.raw_events_fqn == "recommender_dev.bronze.raw_user_events"
    assert default_config.dim_products_fqn == "recommender_dev.gold.dim_products"
    assert default_config.dim_users_fqn == "recommender_dev.gold.dim_users"
    assert default_config.image_embeddings_fqn == "recommender_dev.ml_features.product_image_embeddings"
    assert default_config.visual_similarity_fqn == "recommender_dev.ml_features.product_visual_similarity"
    assert default_config.product_images_volume_path == "/Volumes/recommender_dev/gold/product_images"
    assert default_config.checkpoints_volume_path == "/Volumes/recommender_dev/silver/streaming_checkpoints"
    assert default_config.ranker_model_fqn == "recommender_dev.ml_models.lgbm_product_similarity_ranker"


@pytest.mark.parametrize(
    ("unit_price_usd", "expected_tier"),
    [
        (14.0, "BUDGET"),
        (44.99, "BUDGET"),
        (45.0, "MID_RANGE"),
        (99.99, "MID_RANGE"),
        (100.0, "PREMIUM"),
        (199.99, "PREMIUM"),
        (200.0, "LUXURY"),
        (349.0, "LUXURY"),
    ],
    ids=[
        "budget_low",
        "budget_upper_bound",
        "mid_range_lower_bound",
        "mid_range_upper_bound",
        "premium_lower_bound",
        "premium_upper_bound",
        "luxury_lower_bound",
        "luxury_high",
    ],
)
def test_classify_price_category_boundaries(unit_price_usd: float, expected_tier: str) -> None:
    """Verify deterministic price category bucketing across all four thresholds."""
    assert classify_price_category(unit_price_usd) == expected_tier


@pytest.mark.parametrize(
    ("event_type", "expected_points"),
    [
        ("PRODUCT_PURCHASED", 100.0),
        ("PRODUCT_PURCHASE_STARTED", 80.0),
        ("PRODUCT_ADDED_TO_CART", 50.0),
        ("PRODUCT_ADD_TO_WISHLIST", 35.0),
        ("PRODUCT_CLICK", 15.0),
        ("PRODUCT_SEARCH", 5.0),
    ],
    ids=["purchased", "purchase_started", "cart", "wishlist", "click", "search"],
)
def test_event_point_weights_monotonic_contract(event_type: str, expected_points: float) -> None:
    """Verify behavioral event point weights match ARCHITECTURE.md intent hierarchy."""
    assert EVENT_POINTS[event_type] == expected_points


def test_build_unity_catalog_bootstrap_ddls_includes_product_properties_and_zerobus_grants(
    default_config: RecommenderProjectConfig,
) -> None:
    """Verify UC DDLs include S3 MANAGED LOCATION, product properties, visual tables, grants, and skip SDP tables."""
    ddls = build_unity_catalog_bootstrap_ddls(
        config=default_config,
        catalog_s3_location="s3://example-bucket/unity-catalog/recommender_dev",
        ingest_service_principal_id="sp-ingest-app-id",
        app_service_principal_id="sp-webui-app-id",
    )
    joined = "\n".join(ddls)
    assert "MANAGED LOCATION 's3://example-bucket/unity-catalog/recommender_dev'" in joined
    assert "CLUSTER BY (event_date, user_id)" in joined
    assert "brand STRING NOT NULL" in joined
    assert "price_category STRING NOT NULL" in joined
    assert "target_gender STRING NOT NULL" in joined
    assert "target_age_group STRING NOT NULL" in joined
    assert "unit_price_usd DOUBLE NOT NULL" in joined
    assert "product_description STRING NOT NULL" in joined
    assert "CREATE VOLUME IF NOT EXISTS recommender_dev.gold.product_images" in joined
    assert "CREATE TABLE IF NOT EXISTS recommender_dev.ml_features.product_image_embeddings" in joined
    assert "CREATE TABLE IF NOT EXISTS recommender_dev.ml_features.product_visual_similarity" in joined
    assert "CLUSTER BY (anchor_product_id, visual_rank)" in joined
    assert "GRANT SELECT, MODIFY ON TABLE recommender_dev.bronze.raw_user_events TO `sp-ingest-app-id`" in joined
    assert "GRANT USE SCHEMA, CREATE MODEL, EXECUTE ON SCHEMA recommender_dev.ml_models TO `sp-ingest-app-id`" in joined
    assert (
        "GRANT READ VOLUME, WRITE VOLUME ON VOLUME recommender_dev.silver.streaming_checkpoints TO `sp-ingest-app-id`"
        in joined
    )
    assert "GRANT READ VOLUME ON VOLUME recommender_dev.gold.product_images TO `sp-webui-app-id`" in joined
    # Lakeflow SDP owns silver.quarantined_user_events; bootstrap must not pre-create it as a plain Delta table
    assert "quarantined_user_events" not in joined


def test_build_lakebase_serving_ddls_creates_normalized_tables_with_product_properties() -> None:
    """Verify Lakebase Postgres DDLs create serving tables, recent_events_20 JSONB column, and live feed index."""
    ddls = build_lakebase_serving_ddls()
    joined = "\n".join(ddls)
    assert "CREATE TABLE IF NOT EXISTS public.user_realtime_recommendations" in joined
    assert "recent_events_20 JSONB NOT NULL DEFAULT '[]'::jsonb" in joined
    assert "ALTER TABLE public.user_realtime_recommendations" in joined
    assert "ADD COLUMN IF NOT EXISTS recent_events_20 JSONB NOT NULL DEFAULT '[]'::jsonb" in joined
    assert "idx_user_recs_updated_at" in joined
    assert "updated_at DESC" in joined
    assert "CREATE TABLE IF NOT EXISTS public.user_recent_events_20" in joined
    assert "PRIMARY KEY (user_id, event_rank)" in joined
    assert "brand TEXT NOT NULL" in joined
    assert "price_category TEXT NOT NULL" in joined
    assert "target_gender TEXT NOT NULL" in joined
    assert "target_age_group TEXT NOT NULL" in joined
    assert "unit_price_usd DOUBLE PRECISION NOT NULL" in joined
    assert "GRANT USAGE ON SCHEMA public TO PUBLIC" in joined
    assert "GRANT SELECT ON TABLE" in joined
