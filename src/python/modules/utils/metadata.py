"""Unity Catalog and Lakebase Postgres DDL builders and schema metadata registry."""

from __future__ import annotations

from src.python.modules.utils.config import RecommenderProjectConfig


def build_unity_catalog_bootstrap_ddls(
    config: RecommenderProjectConfig,
    catalog_s3_location: str | None = None,
    ingest_service_principal_id: str | None = None,
) -> list[str]:
    """Build idempotent DDL statements provisioning catalog, schemas, volumes, and clustered Delta tables."""
    ddls: list[str] = []

    if catalog_s3_location:
        ddls.append(
            f"CREATE CATALOG IF NOT EXISTS {config.catalog} "
            f"MANAGED LOCATION '{catalog_s3_location}' "
            f"COMMENT 'Enterprise Real-Time E-Commerce Recommender Catalog (Project 07)'"
        )
    else:
        ddls.append(
            f"CREATE CATALOG IF NOT EXISTS {config.catalog} "
            f"COMMENT 'Enterprise Real-Time E-Commerce Recommender Catalog (Project 07)'"
        )

    schema_comments = (
        (config.bronze_schema, "Raw Zerobus gRPC and historical seed event tables"),
        (config.silver_schema, "Lakeflow cleansed events, deduplicated streams, and 90-day initial state seed views"),
        (config.gold_schema, "Conformed product/user dimensions and managed volume for AI studio product images"),
        (
            config.feature_schema,
            "Time-decayed behavioral similarities, visual image embeddings, visual similarity, and bestsellers",
        ),
        (config.model_schema, "MLflow 3 Registered LGBMRanker models (@Champion / @Challenger)"),
        (config.trace_schema, "Unity Catalog OpenTelemetry trace tables for MLflow 3 governance"),
    )
    for schema_name, comment in schema_comments:
        ddls.append(f"CREATE SCHEMA IF NOT EXISTS {config.catalog}.{schema_name} COMMENT '{comment}'")

    ddls.extend(
        [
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
                category STRING NOT NULL COMMENT 'Top-level department',
                subcategory STRING NOT NULL COMMENT 'Granular sub-department (20 subcategories x 18 SKUs)',
                target_gender STRING NOT NULL COMMENT 'Target gender (FEMALE, MALE, UNISEX, KIDS_GIRL, KIDS_BOY)',
                target_age_group STRING NOT NULL COMMENT 'Target age cohort',
                style_cluster STRING NOT NULL COMMENT 'Latent style archetype',
                unit_price_usd DOUBLE NOT NULL COMMENT 'Retail unit price in USD',
                color_palette_hex STRING NOT NULL COMMENT 'Primary garment color hex code',
                complementary_subcategories ARRAY<STRING> NOT NULL COMMENT 'Curated cross-sell subcategories',
                product_description STRING NOT NULL COMMENT 'Rich merchandising description',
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
    )

    if ingest_service_principal_id:
        ddls.extend(
            [
                f"GRANT USE CATALOG ON CATALOG {config.catalog} TO `{ingest_service_principal_id}`",
                f"GRANT USE SCHEMA ON SCHEMA {config.catalog}.{config.bronze_schema} "
                f"TO `{ingest_service_principal_id}`",
                f"GRANT SELECT, MODIFY ON TABLE {config.raw_events_fqn} TO `{ingest_service_principal_id}`",
            ]
        )

    return ddls


def build_lakebase_serving_ddls() -> list[str]:
    """Build idempotent Lakebase Postgres DDLs for recommendations, recent events, synced dims, and indexes."""
    return [
        """
        CREATE TABLE IF NOT EXISTS public.user_realtime_recommendations (
            user_id TEXT PRIMARY KEY,
            carousel_version BIGINT NOT NULL DEFAULT 1,
            last_trigger_event_id TEXT,
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            excluded_counts JSONB NOT NULL DEFAULT '{}'::jsonb,
            top_10_carousel JSONB NOT NULL DEFAULT '[]'::jsonb
        )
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
            product_description TEXT NOT NULL,
            category TEXT NOT NULL,
            subcategory TEXT NOT NULL,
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
            product_description TEXT NOT NULL,
            category TEXT NOT NULL,
            subcategory TEXT NOT NULL,
            target_gender TEXT NOT NULL,
            target_age_group TEXT NOT NULL,
            unit_price_usd DOUBLE PRECISION NOT NULL,
            color_palette_hex TEXT NOT NULL,
            image_volume_path TEXT NOT NULL
        )
        """.strip(),
    ]
