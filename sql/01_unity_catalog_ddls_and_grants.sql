-- =============================================================================
-- Project 07: Enterprise Real-Time E-Commerce Recommender on Databricks AWS
-- Unity Catalog Idempotent DDLs & Least-Privilege Service Principal Grants
-- =============================================================================
-- Executable reference SQL matching `src/python/modules/utils/metadata.py`.
-- Replace `:catalog`, `:catalog_s3_location`, `:pipeline_sp_id`, and
-- `:app_sp_id` before executing in a Databricks SQL Warehouse or notebook.
--
-- IMPORTANT:
--   1. Zerobus Ingest requires an explicit external catalog MANAGED LOCATION
--      (never default serverless workspace storage).
--   2. Silver Streaming Tables (`silver.cleaned_user_events`,
--      `silver.quarantined_user_events`) and Materialized Views
--      (`silver.user_initial_state_seed`) are owned exclusively by the Lakeflow
--      Spark Declarative Pipeline (`recommender_silver_events_sdp`) and MUST NOT
--      be pre-created as regular Delta tables.
-- =============================================================================

-- 1. Catalog & Schemas
CREATE CATALOG IF NOT EXISTS identifier(:catalog)
MANAGED LOCATION :catalog_s3_location
COMMENT 'Enterprise Real-Time E-Commerce Recommender Catalog (Project 07)';

CREATE SCHEMA IF NOT EXISTS identifier(:catalog || '.bronze')
COMMENT 'Raw Zerobus gRPC and historical seed event tables';

CREATE SCHEMA IF NOT EXISTS identifier(:catalog || '.silver')
COMMENT 'Lakeflow cleansed events, quarantine dead-letter, and 90-day initial state seed views';

CREATE SCHEMA IF NOT EXISTS identifier(:catalog || '.gold')
COMMENT 'Conformed product/user dimensions and managed volume for AI studio product images';

CREATE SCHEMA IF NOT EXISTS identifier(:catalog || '.ml_features')
COMMENT 'Time-decayed behavioral similarities, visual image embeddings, visual similarity, and bestsellers';

CREATE SCHEMA IF NOT EXISTS identifier(:catalog || '.ml_models')
COMMENT 'MLflow 3 Registered LGBMRanker models (@Champion / @Challenger)';

CREATE SCHEMA IF NOT EXISTS identifier(:catalog || '.ml_traces')
COMMENT 'Unity Catalog OpenTelemetry trace tables for MLflow 3 governance';

-- 2. Managed Volumes
CREATE VOLUME IF NOT EXISTS identifier(:catalog || '.gold.product_images')
COMMENT 'Managed volume hosting 360 per-product 256x256 WebP studio thumbnails + SVG fallback';

CREATE VOLUME IF NOT EXISTS identifier(:catalog || '.silver.streaming_checkpoints')
COMMENT 'Managed volume hosting RocksDB changelog checkpoints for Structured Streaming';

-- 3. Bronze & Gold Managed Delta Tables
CREATE TABLE IF NOT EXISTS identifier(:catalog || '.bronze.raw_user_events') (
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
COMMENT 'Bronze user interaction events populated via backfill and Zerobus gRPC Ingest';

CREATE TABLE IF NOT EXISTS identifier(:catalog || '.gold.dim_products') (
    product_id STRING NOT NULL COMMENT 'Deterministic SKU identifier (PRD-001..PRD-360)',
    product_name STRING NOT NULL COMMENT 'Realistic e-commerce merchandising title',
    brand STRING NOT NULL COMMENT 'Product brand name',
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
COMMENT 'Conformed 360-SKU e-commerce product dimension';

CREATE TABLE IF NOT EXISTS identifier(:catalog || '.gold.dim_users') (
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
COMMENT 'Conformed 2,000-user persona dimension';

-- 4. ML Features Visual Embedding & Similarity Delta Tables
-- Note: Downstream behavioral feature tables (`product_to_product_similarity`,
-- `product_to_product_top30_packed`, `subcategory_to_subcategory_similarity`,
-- `category_to_category_similarity`, `category_subcategory_bestsellers`) are
-- materialized atomically by `train_similarity_and_ranker`.
CREATE TABLE IF NOT EXISTS identifier(:catalog || '.ml_features.product_image_embeddings') (
    product_id STRING NOT NULL COMMENT 'Deterministic SKU identifier',
    image_sha256 STRING NOT NULL COMMENT 'SHA-256 content hash for zero-cost incremental re-runs',
    model_name STRING NOT NULL COMMENT 'Vision encoder model identifier',
    embedding_dim INT NOT NULL COMMENT '1D float vector dimensionality (768 for SigLIP Base)',
    embedding ARRAY<FLOAT> NOT NULL COMMENT 'L2-normalized 1D image feature vector',
    embedded_at TIMESTAMP NOT NULL COMMENT 'UTC timestamp when vector was computed'
)
USING DELTA
CLUSTER BY (product_id)
COMMENT 'SHA-256 cached L2-normalized 1D product image embeddings for visual similarity and cold-start';

CREATE TABLE IF NOT EXISTS identifier(:catalog || '.ml_features.product_visual_similarity') (
    anchor_product_id STRING NOT NULL COMMENT 'Source product SKU',
    candidate_product_id STRING NOT NULL COMMENT 'Visually similar neighbor SKU',
    visual_cosine_sim DOUBLE NOT NULL COMMENT 'L2-normalized cosine similarity in [-1.0, 1.0]',
    visual_rank INT NOT NULL COMMENT '1-based visual neighbor rank per anchor product',
    retrieval_engine STRING NOT NULL COMMENT 'Exact/ANN backend used (faiss_flat_ip, faiss_hnsw_ip, numpy)',
    computed_at TIMESTAMP NOT NULL COMMENT 'UTC timestamp when similarity graph was materialized'
)
USING DELTA
CLUSTER BY (anchor_product_id, visual_rank)
COMMENT 'Top-K visual nearest neighbors feeding Feature #15 (visual_cosine_sim) and cold-start fallback';

-- =============================================================================
-- 5. Least-Privilege Grants: Pipeline & Zerobus Execution Service Principal
--    Replace `<pipeline_sp_client_id>` with `deploy_service_principal_id`.
--    NOTE: Never commit Service Principal client secrets to SQL or config files.
-- =============================================================================
-- GRANT USE CATALOG ON CATALOG <catalog> TO `<pipeline_sp_client_id>`;
-- GRANT USE SCHEMA, CREATE TABLE, SELECT, MODIFY ON SCHEMA <catalog>.bronze TO `<pipeline_sp_client_id>`;
-- GRANT SELECT, MODIFY ON TABLE <catalog>.bronze.raw_user_events TO `<pipeline_sp_client_id>`;
-- GRANT USE SCHEMA, CREATE TABLE, CREATE MATERIALIZED VIEW, CREATE VOLUME, SELECT, MODIFY
--     ON SCHEMA <catalog>.silver TO `<pipeline_sp_client_id>`;
-- GRANT READ VOLUME, WRITE VOLUME ON VOLUME <catalog>.silver.streaming_checkpoints TO `<pipeline_sp_client_id>`;
-- GRANT USE SCHEMA, CREATE TABLE, CREATE VOLUME, SELECT, MODIFY
--     ON SCHEMA <catalog>.gold TO `<pipeline_sp_client_id>`;
-- GRANT READ VOLUME, WRITE VOLUME ON VOLUME <catalog>.gold.product_images TO `<pipeline_sp_client_id>`;
-- GRANT USE SCHEMA, CREATE TABLE, SELECT, MODIFY ON SCHEMA <catalog>.ml_features TO `<pipeline_sp_client_id>`;
-- GRANT USE SCHEMA, CREATE MODEL, EXECUTE ON SCHEMA <catalog>.ml_models TO `<pipeline_sp_client_id>`;
-- GRANT USE SCHEMA, CREATE TABLE, SELECT, MODIFY ON SCHEMA <catalog>.ml_traces TO `<pipeline_sp_client_id>`;

-- =============================================================================
-- 6. Least-Privilege Grants: Databricks App Service Principal
--    Replace `<app_sp_client_id>` with the App's managed Service Principal ID.
-- =============================================================================
-- GRANT USE CATALOG ON CATALOG <catalog> TO `<app_sp_client_id>`;
-- GRANT USE SCHEMA ON SCHEMA <catalog>.gold TO `<app_sp_client_id>`;
-- GRANT READ VOLUME ON VOLUME <catalog>.gold.product_images TO `<app_sp_client_id>`;
-- GRANT USE SCHEMA ON SCHEMA <catalog>.bronze TO `<app_sp_client_id>`;
-- GRANT SELECT, MODIFY ON TABLE <catalog>.bronze.raw_user_events TO `<app_sp_client_id>`;
