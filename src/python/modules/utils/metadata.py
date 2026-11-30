"""Unity Catalog and Lakebase Postgres DDL builders, explicit PySpark StructTypes, and schema metadata."""

from __future__ import annotations

from loguru import logger
from pyspark.sql import types as T

from src.python.modules.utils.config import RecommenderProjectConfig

DEFAULT_LAKEBASE_READER_ROLE: str = "PUBLIC"

_LAKEBASE_SERVING_TABLES: tuple[str, ...] = (
    "public.user_realtime_recommendations",
    "public.user_recent_events_20",
    "public.dim_users_online",
    "public.dim_products_online",
)


def build_dim_products_schema() -> T.StructType:
    """Return explicit StructType for `gold.dim_products` eliminating driver schema inference."""
    return T.StructType(
        [
            T.StructField("product_id", T.StringType(), nullable=False),
            T.StructField("product_name", T.StringType(), nullable=False),
            T.StructField("brand", T.StringType(), nullable=False),
            T.StructField("category", T.StringType(), nullable=False),
            T.StructField("subcategory", T.StringType(), nullable=False),
            T.StructField("target_gender", T.StringType(), nullable=False),
            T.StructField("target_age_group", T.StringType(), nullable=False),
            T.StructField("style_cluster", T.StringType(), nullable=False),
            T.StructField("unit_price_usd", T.DoubleType(), nullable=False),
            T.StructField("price_category", T.StringType(), nullable=False),
            T.StructField("color_palette_hex", T.StringType(), nullable=False),
            T.StructField("complementary_subcategories", T.ArrayType(T.StringType(), containsNull=False), False),
            T.StructField("product_description", T.StringType(), nullable=False),
            T.StructField("image_volume_path", T.StringType(), nullable=False),
            T.StructField("grid_batch_id", T.StringType(), nullable=False),
            T.StructField("created_at", T.TimestampType(), nullable=False),
        ]
    )


def build_dim_users_schema() -> T.StructType:
    """Return explicit StructType for `gold.dim_users` eliminating driver schema inference."""
    return T.StructType(
        [
            T.StructField("user_id", T.StringType(), nullable=False),
            T.StructField("gender", T.StringType(), nullable=False),
            T.StructField("age_group", T.StringType(), nullable=False),
            T.StructField("persona_segment", T.StringType(), nullable=False),
            T.StructField("budget_tier", T.StringType(), nullable=False),
            T.StructField("budget_multiplier", T.DoubleType(), nullable=False),
            T.StructField("primary_subcategories", T.ArrayType(T.StringType(), containsNull=False), False),
            T.StructField("complementary_subcategories", T.ArrayType(T.StringType(), containsNull=False), False),
            T.StructField("geo_country", T.StringType(), nullable=False),
            T.StructField("created_at", T.TimestampType(), nullable=False),
        ]
    )


def build_raw_events_schema() -> T.StructType:
    """Return explicit StructType for `bronze.raw_user_events` matching the Zerobus event contract."""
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


def _build_catalog_and_schema_ddls(
    config: RecommenderProjectConfig,
    catalog_s3_location: str | None = None,
) -> list[str]:
    """Build catalog and schema creation DDLs for the recommender Unity Catalog namespace."""
    managed_clause = f"MANAGED LOCATION '{catalog_s3_location}' " if catalog_s3_location else ""
    ddls = [
        f"CREATE CATALOG IF NOT EXISTS {config.catalog} {managed_clause}"
        "COMMENT 'Enterprise Real-Time E-Commerce Recommender Catalog (Project 07)'"
    ]
    schema_comments = (
        (config.bronze_schema, "Raw Zerobus gRPC and historical seed event tables"),
        (config.silver_schema, "Lakeflow cleansed events, quarantine dead-letter, and 90-day initial state seed views"),
        (config.gold_schema, "Conformed product/user dimensions and managed volume for AI studio product images"),
        (
            config.feature_schema,
            "Time-decayed behavioral similarities, visual image embeddings, visual similarity, and bestsellers",
        ),
        (config.model_schema, "MLflow 3 Registered LGBMRanker models (@Champion / @Challenger)"),
        (config.trace_schema, "Unity Catalog OpenTelemetry trace tables for MLflow 3 governance"),
    )
    ddls.extend(
        f"CREATE SCHEMA IF NOT EXISTS {config.catalog}.{schema_name} COMMENT '{comment}'"
        for schema_name, comment in schema_comments
    )
    return ddls


def _build_uc_volume_and_dimension_ddls(config: RecommenderProjectConfig) -> list[str]:
    """Build Unity Catalog managed volume DDLs and Gold dimension table DDLs."""
    return [
        (
            f"CREATE VOLUME IF NOT EXISTS {config.table_fqn(config.gold_schema, config.product_images_volume)} "
            "COMMENT 'Managed volume hosting 360 per-product 256x256 WebP studio thumbnails + SVG fallback'"
        ),
        (
            f"CREATE VOLUME IF NOT EXISTS {config.table_fqn(config.silver_schema, config.checkpoints_volume)} "
            "COMMENT 'Managed volume hosting RocksDB changelog checkpoints for Structured Streaming'"
        ),
        f"""
        CREATE TABLE IF NOT EXISTS {config.dim_products_fqn} (
            product_id STRING NOT NULL COMMENT 'Deterministic SKU identifier (PRD-001..PRD-360)',
            product_name STRING NOT NULL COMMENT 'Realistic e-commerce merchandising title',
            brand STRING NOT NULL COMMENT 'Product brand name (e.g., Velaire, Alder & Crown, ApexStride)',
            category STRING NOT NULL COMMENT 'Top-level department',
            subcategory STRING NOT NULL COMMENT 'Granular sub-department (20 subcategories x 18 SKUs)',
            target_gender STRING NOT NULL COMMENT 'Target gender (FEMALE, MALE, UNISEX, KIDS_GIRL, KIDS_BOY)',
            target_age_group STRING NOT NULL COMMENT 'Target age group (CHILD_0_12..ALL_ADULT)',
            style_cluster STRING NOT NULL COMMENT 'Latent style archetype',
            unit_price_usd DOUBLE NOT NULL COMMENT 'Retail unit price in USD',
            price_category STRING NOT NULL COMMENT 'Retail price tier (BUDGET, MID_RANGE, PREMIUM, LUXURY)',
            color_palette_hex STRING NOT NULL COMMENT 'Primary garment color hex code',
            complementary_subcategories ARRAY<STRING> NOT NULL COMMENT 'Curated cross-sell subcategories',
            product_description STRING NOT NULL COMMENT 'Short e-commerce merchandising description',
            image_volume_path STRING NOT NULL COMMENT 'UC Managed Volume path to 256x256 WebP thumbnail',
            grid_batch_id STRING NOT NULL COMMENT '3x3 Gemini contact sheet traceability slot',
            created_at TIMESTAMP NOT NULL COMMENT 'Catalog registration timestamp'
        )
        USING DELTA
        CLUSTER BY (category, subcategory, product_id)
        COMMENT 'Conformed 360-SKU e-commerce product dimension'
        """.strip(),
        f"""
        CREATE TABLE IF NOT EXISTS {config.dim_users_fqn} (
            user_id STRING NOT NULL COMMENT 'Deterministic user identifier (USR-00001..USR-02000)',
            gender STRING NOT NULL COMMENT 'User demographic gender',
            age_group STRING NOT NULL COMMENT 'User age cohort',
            persona_segment STRING NOT NULL COMMENT 'Latent shopping persona archetype',
            budget_tier STRING NOT NULL COMMENT 'LOW, MID, or HIGH spending sensitivity',
            budget_multiplier DOUBLE NOT NULL COMMENT 'Price sensitivity multiplier',
            primary_subcategories ARRAY<STRING> NOT NULL COMMENT '75% primary subcategory affinities',
            complementary_subcategories ARRAY<STRING> NOT NULL COMMENT '20% complementary cross-shop targets',
            geo_country STRING NOT NULL COMMENT 'Primary shopper geography',
            created_at TIMESTAMP NOT NULL COMMENT 'Synthetic user onboarding timestamp'
        )
        USING DELTA
        CLUSTER BY (persona_segment, user_id)
        COMMENT 'Conformed 2,000-user persona dimension'
        """.strip(),
    ]


def _build_uc_event_and_visual_table_ddls(config: RecommenderProjectConfig) -> list[str]:
    """Build Bronze raw events and ML visual embedding/similarity Unity Catalog Delta table DDLs."""
    return [
        f"""
        CREATE TABLE IF NOT EXISTS {config.raw_events_fqn} (
            event_id STRING NOT NULL COMMENT 'Deterministic UUID for idempotent deduplication',
            user_id STRING NOT NULL COMMENT 'Shopper identifier',
            session_id STRING NOT NULL COMMENT 'Shopping session identifier',
            product_id STRING NOT NULL COMMENT 'Interacted product SKU',
            category STRING NOT NULL COMMENT 'Product top-level category',
            subcategory STRING NOT NULL COMMENT 'Product subcategory',
            event_type STRING NOT NULL COMMENT 'Validated interaction enum string',
            search_query STRING COMMENT 'Optional search query text',
            unit_price_usd DOUBLE NOT NULL COMMENT 'Observed unit price at event time',
            device STRUCT<channel: STRING, geo_country: STRING, triggered_by: STRING>
                COMMENT 'Device and audit attribution context',
            event_timestamp_ms BIGINT NOT NULL COMMENT 'Epoch milliseconds timestamp',
            event_date STRING NOT NULL COMMENT 'YYYY-MM-DD date string for Liquid Clustering'
        )
        USING DELTA
        CLUSTER BY (event_date, user_id)
        COMMENT 'Bronze user interaction events populated via backfill and Zerobus gRPC Ingest'
        """.strip(),
        f"""
        CREATE TABLE IF NOT EXISTS {config.image_embeddings_fqn} (
            product_id STRING NOT NULL COMMENT 'Deterministic SKU identifier',
            image_sha256 STRING NOT NULL COMMENT 'SHA-256 content hash for zero-cost incremental re-runs',
            model_name STRING NOT NULL COMMENT 'Vision encoder model identifier',
            embedding_dim INT NOT NULL COMMENT '1D float vector dimensionality',
            embedding ARRAY<FLOAT> NOT NULL COMMENT 'L2-normalized 1D image feature vector',
            embedded_at TIMESTAMP NOT NULL COMMENT 'UTC timestamp when vector was computed'
        )
        USING DELTA
        CLUSTER BY (product_id)
        COMMENT 'SHA-256 cached L2-normalized 1D product image embeddings for visual similarity and cold-start'
        """.strip(),
        f"""
        CREATE TABLE IF NOT EXISTS {config.visual_similarity_fqn} (
            anchor_product_id STRING NOT NULL COMMENT 'Source product SKU',
            candidate_product_id STRING NOT NULL COMMENT 'Visually similar neighbor SKU',
            visual_cosine_sim DOUBLE NOT NULL COMMENT 'L2-normalized cosine similarity in [-1.0, 1.0]',
            visual_rank INT NOT NULL COMMENT '1-based visual neighbor rank per anchor product',
            retrieval_engine STRING NOT NULL COMMENT 'Exact/ANN backend used (faiss_flat_ip, faiss_hnsw_ip, numpy)',
            computed_at TIMESTAMP NOT NULL COMMENT 'UTC timestamp when similarity graph was materialized'
        )
        USING DELTA
        CLUSTER BY (anchor_product_id, visual_rank)
        COMMENT 'Top-K visual nearest neighbors feeding Feature #15 (visual_cosine_sim) and cold-start fallback'
        """.strip(),
    ]


def _build_service_principal_grant_ddls(
    config: RecommenderProjectConfig,
    ingest_service_principal_id: str | None,
) -> list[str]:
    """Build explicit Unity Catalog privilege grants for the Zerobus & pipeline execution Service Principal."""
    if not ingest_service_principal_id:
        return []
    sp = f"`{ingest_service_principal_id}`"
    images_vol = config.table_fqn(config.gold_schema, config.product_images_volume)
    ckpt_vol = config.table_fqn(config.silver_schema, config.checkpoints_volume)
    return [
        f"GRANT USE CATALOG ON CATALOG {config.catalog} TO {sp}",
        f"GRANT USE SCHEMA ON SCHEMA {config.catalog}.{config.bronze_schema} TO {sp}",
        f"GRANT CREATE TABLE, SELECT, MODIFY ON SCHEMA {config.catalog}.{config.bronze_schema} TO {sp}",
        f"GRANT SELECT, MODIFY ON TABLE {config.raw_events_fqn} TO {sp}",
        (
            f"GRANT USE SCHEMA, CREATE TABLE, CREATE MATERIALIZED VIEW, CREATE VOLUME, SELECT, MODIFY "
            f"ON SCHEMA {config.catalog}.{config.silver_schema} TO {sp}"
        ),
        f"GRANT READ VOLUME, WRITE VOLUME ON VOLUME {ckpt_vol} TO {sp}",
        (
            f"GRANT USE SCHEMA, CREATE TABLE, CREATE VOLUME, SELECT, MODIFY "
            f"ON SCHEMA {config.catalog}.{config.gold_schema} TO {sp}"
        ),
        f"GRANT READ VOLUME, WRITE VOLUME ON VOLUME {images_vol} TO {sp}",
        (
            f"GRANT USE SCHEMA, CREATE TABLE, SELECT, MODIFY "
            f"ON SCHEMA {config.catalog}.{config.feature_schema} TO {sp}"
        ),
        f"GRANT USE SCHEMA, CREATE MODEL, EXECUTE ON SCHEMA {config.catalog}.{config.model_schema} TO {sp}",
        (
            f"GRANT USE SCHEMA, CREATE TABLE, SELECT, MODIFY "
            f"ON SCHEMA {config.catalog}.{config.trace_schema} TO {sp}"
        ),
    ]


def _build_app_service_principal_grant_ddls(
    config: RecommenderProjectConfig,
    app_service_principal_id: str | None,
) -> list[str]:
    """Build least-privilege Unity Catalog grants for the workspace-private Databricks App Service Principal."""
    if not app_service_principal_id:
        return []
    sp = f"`{app_service_principal_id}`"
    images_vol = config.table_fqn(config.gold_schema, config.product_images_volume)
    return [
        f"GRANT USE CATALOG ON CATALOG {config.catalog} TO {sp}",
        f"GRANT USE SCHEMA ON SCHEMA {config.catalog}.{config.gold_schema} TO {sp}",
        f"GRANT READ VOLUME ON VOLUME {images_vol} TO {sp}",
        f"GRANT USE SCHEMA ON SCHEMA {config.catalog}.{config.bronze_schema} TO {sp}",
        f"GRANT SELECT, MODIFY ON TABLE {config.raw_events_fqn} TO {sp}",
    ]


def build_unity_catalog_bootstrap_ddls(
    config: RecommenderProjectConfig,
    catalog_s3_location: str | None = None,
    ingest_service_principal_id: str | None = None,
    app_service_principal_id: str | None = None,
) -> list[str]:
    """Build idempotent DDL statements provisioning catalog, schemas, volumes, Delta tables, and SP grants.

    Note: Silver Streaming Tables (`silver.cleaned_user_events`, `silver.quarantined_user_events`) and
    Materialized Views (`silver.user_initial_state_seed`) are owned exclusively by the Lakeflow Spark
    Declarative Pipeline (`lakeflow_silver_events_sdp.py`) and intentionally omitted here to prevent
    table-type collisions between regular Delta tables and SDP Streaming Tables.
    """
    ddls = [
        *_build_catalog_and_schema_ddls(config, catalog_s3_location=catalog_s3_location),
        *_build_uc_volume_and_dimension_ddls(config),
        *_build_uc_event_and_visual_table_ddls(config),
        *_build_service_principal_grant_ddls(config, ingest_service_principal_id),
        *_build_app_service_principal_grant_ddls(config, app_service_principal_id),
    ]
    logger.debug(
        "Built {} Unity Catalog bootstrap DDLs for catalog '{}' (pipeline_grants={}, app_grants={}).",
        len(ddls),
        config.catalog,
        bool(ingest_service_principal_id),
        bool(app_service_principal_id),
    )
    return ddls


def _build_lakebase_recommendation_ddls() -> list[str]:
    """Build Lakebase Postgres DDLs for realtime recommendations, recent events, and serving indexes."""
    return [
        """
        CREATE TABLE IF NOT EXISTS public.user_realtime_recommendations (
            user_id TEXT PRIMARY KEY,
            carousel_version BIGINT NOT NULL DEFAULT 1,
            last_trigger_event_id TEXT,
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            excluded_counts JSONB NOT NULL DEFAULT '{}'::jsonb,
            top_10_carousel JSONB NOT NULL DEFAULT '[]'::jsonb,
            recent_events_20 JSONB NOT NULL DEFAULT '[]'::jsonb
        )
        """.strip(),
        """
        ALTER TABLE public.user_realtime_recommendations
        ADD COLUMN IF NOT EXISTS recent_events_20 JSONB NOT NULL DEFAULT '[]'::jsonb
        """.strip(),
        """
        CREATE INDEX IF NOT EXISTS idx_user_recs_updated_at
        ON public.user_realtime_recommendations (updated_at DESC)
        """.strip(),
        """
        CREATE TABLE IF NOT EXISTS public.user_recent_events_20 (
            user_id TEXT NOT NULL,
            event_rank SMALLINT NOT NULL CHECK (event_rank >= 1 AND event_rank <= 20),
            event_id TEXT NOT NULL,
            product_id TEXT NOT NULL,
            product_name TEXT NOT NULL,
            brand TEXT NOT NULL DEFAULT '',
            product_description TEXT NOT NULL,
            category TEXT NOT NULL,
            subcategory TEXT NOT NULL,
            target_gender TEXT NOT NULL DEFAULT 'UNISEX',
            target_age_group TEXT NOT NULL DEFAULT 'ALL_ADULT',
            unit_price_usd DOUBLE PRECISION NOT NULL DEFAULT 0.0,
            price_category TEXT NOT NULL DEFAULT 'MID_RANGE',
            image_volume_path TEXT NOT NULL,
            event_type TEXT NOT NULL,
            event_points DOUBLE PRECISION NOT NULL,
            event_timestamp TIMESTAMPTZ NOT NULL,
            PRIMARY KEY (user_id, event_rank)
        )
        """.strip(),
        """
        CREATE INDEX IF NOT EXISTS idx_user_recent_events_user_ts
        ON public.user_recent_events_20 (user_id, event_timestamp DESC)
        """.strip(),
    ]


def _build_lakebase_dimension_ddls() -> list[str]:
    """Build Lakebase Postgres DDLs for online synced user and product dimension tables."""
    return [
        """
        CREATE TABLE IF NOT EXISTS public.dim_users_online (
            user_id TEXT PRIMARY KEY,
            gender TEXT NOT NULL,
            age_group TEXT NOT NULL,
            persona_segment TEXT NOT NULL,
            budget_tier TEXT NOT NULL
        )
        """.strip(),
        """
        CREATE TABLE IF NOT EXISTS public.dim_products_online (
            product_id TEXT PRIMARY KEY,
            product_name TEXT NOT NULL,
            brand TEXT NOT NULL,
            product_description TEXT NOT NULL,
            category TEXT NOT NULL,
            subcategory TEXT NOT NULL,
            target_gender TEXT NOT NULL,
            target_age_group TEXT NOT NULL,
            unit_price_usd DOUBLE PRECISION NOT NULL,
            price_category TEXT NOT NULL,
            color_palette_hex TEXT NOT NULL,
            image_volume_path TEXT NOT NULL
        )
        """.strip(),
    ]


def _build_lakebase_grant_ddls(reader_role: str | None = DEFAULT_LAKEBASE_READER_ROLE) -> list[str]:
    """Build Postgres 17 read grants so Databricks App roles can query serving tables owned by batch SPs."""
    if not reader_role or not reader_role.strip():
        return []
    role_ident = "PUBLIC" if reader_role.strip().upper() == "PUBLIC" else f'"{reader_role.strip()}"'
    tables_csv = ", ".join(_LAKEBASE_SERVING_TABLES)
    return [
        f"GRANT USAGE ON SCHEMA public TO {role_ident}",
        f"GRANT SELECT ON TABLE {tables_csv} TO {role_ident}",
    ]


def build_lakebase_serving_ddls(reader_role: str | None = DEFAULT_LAKEBASE_READER_ROLE) -> list[str]:
    """Build idempotent Lakebase Postgres DDLs for recommendations, recent events, synced dims, indexes, and grants."""
    ddls = [
        *_build_lakebase_recommendation_ddls(),
        *_build_lakebase_dimension_ddls(),
        *_build_lakebase_grant_ddls(reader_role=reader_role),
    ]
    logger.debug("Built {} Lakebase Postgres serving DDLs (reader_role={}).", len(ddls), reader_role)
    return ddls
