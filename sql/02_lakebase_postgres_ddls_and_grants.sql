-- =============================================================================
-- Project 07: Enterprise Real-Time E-Commerce Recommender on Databricks AWS
-- Lakebase Postgres 17 Idempotent Serving DDLs, Indexes & Role Grants
-- =============================================================================
-- Executable reference SQL matching `build_lakebase_serving_ddls()` in
-- `src/python/modules/utils/metadata.py`. Executed automatically during
-- `train_similarity_and_ranker` warm-seeding and safe to re-run idempotently.
-- Target database: `databricks_postgres` (Lakebase project `recommender-oltp-<target>`).
-- =============================================================================

CREATE TABLE IF NOT EXISTS public.user_realtime_recommendations (
    user_id TEXT PRIMARY KEY,
    carousel_version BIGINT NOT NULL DEFAULT 1,
    last_trigger_event_id TEXT,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    excluded_counts JSONB NOT NULL DEFAULT '{}'::jsonb,
    top_10_carousel JSONB NOT NULL DEFAULT '[]'::jsonb,
    recent_events_20 JSONB NOT NULL DEFAULT '[]'::jsonb
);

ALTER TABLE public.user_realtime_recommendations
ADD COLUMN IF NOT EXISTS recent_events_20 JSONB NOT NULL DEFAULT '[]'::jsonb;

CREATE INDEX IF NOT EXISTS idx_user_recs_updated_at
ON public.user_realtime_recommendations (updated_at DESC);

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
);

CREATE INDEX IF NOT EXISTS idx_user_recent_events_user_ts
ON public.user_recent_events_20 (user_id, event_timestamp DESC);

CREATE TABLE IF NOT EXISTS public.dim_users_online (
    user_id TEXT PRIMARY KEY,
    gender TEXT NOT NULL,
    age_group TEXT NOT NULL,
    persona_segment TEXT NOT NULL,
    budget_tier TEXT NOT NULL
);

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
);

-- =============================================================================
-- Serving Role Grants (PostgreSQL 17)
-- Ensures the workspace-private Databricks App Service Principal (which has
-- CAN_CONNECT_AND_CREATE on the Lakebase database via databricks.yml) can read
-- serving tables created and owned by the batch/streaming Service Principal.
-- =============================================================================
GRANT USAGE ON SCHEMA public TO PUBLIC;
GRANT SELECT ON TABLE
    public.user_realtime_recommendations,
    public.user_recent_events_20,
    public.dim_users_online,
    public.dim_products_online
TO PUBLIC;
