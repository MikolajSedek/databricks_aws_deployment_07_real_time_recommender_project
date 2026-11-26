# Enterprise Real-Time E-Commerce Recommender System Architecture
## Zerobus Ingest, Visual Embeddings (SigLIP + Adaptive Exact/HNSW), MLflow 3 + LightGBM Learning-to-Rank, Lakeflow Spark Declarative Pipelines, Structured Streaming `transformWithState`, Lakebase Postgres & Databricks Apps (Dash WebUI) on AWS

---

> [!CAUTION]
> ### Mandatory Security Guardrails (Zero Secret Leakage & Workspace-Private App Access)
> - **Zero Plaintext Credentials**: Never commit or hardcode Databricks Service Principal secrets (`DATABRICKS_CLIENT_SECRET`), Personal Access Tokens (`DATABRICKS_TOKEN`, `dapi...`), AWS Secret Access Keys (`AWS_SECRET_ACCESS_KEY`), or Lakebase Postgres passwords (`PGPASSWORD`) in `databricks.yml`, `app.yaml`, `.mcp.json`, Python code, or notebooks.
> - **Runtime & `valueFrom` Injection Only**: All Zerobus OAuth tokens, Lakebase connection credentials, Databricks AI Gateway calls, and SQL Warehouse bindings must be injected dynamically at runtime via environment variables, Databricks Secret Scopes (`dbutils.secrets.get()`), or `app.yaml` `valueFrom` resource bindings.
> - **Workspace-Private Databricks App Only (No Public Access)**: The Databricks App WebUI **MUST NEVER** be publicly accessible. Access is strictly restricted to authenticated Databricks workspace users via Databricks' identity-aware OAuth 2.0 reverse proxy, explicit `CAN_USE` workspace ACLs in `databricks.yml`, and server-side Flask/Dash request header enforcement (`X-Forwarded-User` / `X-Forwarded-Email`).
> - **Service Principal Documentation**: Every Service Principal Application ID (`service_principal_name`, `DATABRICKS_CLIENT_ID`) referenced in `databricks.yml` or Terraform must carry an explicit comment explaining its operational role and stating that its secret is supplied externally.

---

## 1. Executive Summary & Architectural Vision

This document specifies the hardened, production-grade end-to-end architecture for **Project 07 (`07_real_time_recommender_project`)**: a real-time e-commerce personalization and recommendation platform built on **Databricks AWS**.

### Core Capabilities
1. **Rich 360-Product Taxonomic Catalog & AI Studio Thumbnails (Gemini 3×3 Grid Slicing + Managed Volume)**:
   - A standalone Unity Catalog catalog (`recommender_dev`) with an explicit AWS S3 `MANAGED LOCATION` (`s3://<bucket>/unity-catalog/recommender_dev`), hosting `dim_products` (**360 curated products across 8 categories and 20 subcategories — 18 SKUs per subcategory**), `dim_users` (2,000 persona-driven customers), and a Managed Volume (`/Volumes/recommender_dev/gold/product_images/`).
   - **Mandatory Canonical Product Properties**: Every product record across Unity Catalog (`dim_products`), ML feature tables (`product_to_product_top30_packed`, `category_subcategory_bestsellers`), Structured Streaming state, Lakebase Postgres (`dim_products_online`, `user_recent_events_20`, `user_realtime_recommendations`), and the Dash WebUI carries five standardized merchandising attributes:
     1. **Price (`unit_price_usd`)**: Retail unit price in USD (`$12.00` to `$349.00`).
     2. **Price Category (`price_category`)**: Deterministic price-tier classification derived from `unit_price_usd`: `BUDGET` (`< $45`), `MID_RANGE` (`$45–$99.99`), `PREMIUM` (`$100–$199.99`), and `LUXURY` (`>= $200`).
     3. **Gender & Age Categories (`target_gender`, `target_age_group`)**: Target demographic taxonomy (`FEMALE`, `MALE`, `UNISEX`, `KIDS_GIRL`, `KIDS_BOY` × `CHILD_0_12`, `TEEN_13_19`, `YOUNG_ADULT_20_34`, `ADULT_35_54`, `ALL_ADULT`).
     4. **Brand (`brand`)**: Curated label name (2 distinct realistic brands per subcategory across all 20 subcategories, e.g., `Velaire`, `Marlowe Atelier`, `Alder & Crown`, `VoltStride`).
     5. **Short Description (`product_description`)**: Concise single-sentence merchandising copy weaving together brand, price positioning, color/silhouette/material, target gender/age audience, and styling use case.
   - **Property-Driven Gemini AI Product Photography Workflow**: Generates all 360 crisp `256×256` WebP studio thumbnails via **40 numbered 3×3 catalog grids** using Gemini prompts enriched with each SKU's `brand`, `price_category`, `unit_price_usd`, `target_gender`, `target_age_group`, and `product_description`, sliced automatically with a local Pillow script (`slice_product_grids.py`) and uploaded in one command to the Unity Catalog Managed Volume (~4–5 MB total). Includes an automatic deterministic Pillow/SVG studio-card fallback so CI/CD and initial runs never block if any grid is missing.
2. **Maximally Realistic Latent-Factor E-Commerce Event Simulation (1-Month Historical Backfill + Live Zerobus Stream)**:
   - A demographic- and style-aware **Markov-chain session simulator** modeling realistic affinity matrices across gender, age cohort, life stage (e.g., parents buying children's apparel vs. teenagers buying streetwear, footwear buyers cross-shopping trousers/socks), price sensitivity, and brand affinity.
   - **Phase 1 (Batch Backfill)**: Populates a full 30-day historical baseline (~2.0M events, plus 90-day purchase history) directly into `recommender_dev.bronze.raw_user_events` with high-selectivity Delta **Liquid Clustering** (`CLUSTER BY (event_date, user_id)`).
   - **Phase 2 (Live Streaming Ingest)**: A Databricks Notebook (and CLI runner) producing live user clickstream events via the **Databricks Zerobus Ingest Python gRPC SDK** (`zerobus.sdk`) with a single root-message Protobuf `FileDescriptorSet` (`UserInteractionEvent`), `buf.validate` string-constrained enums, non-blocking `AckCallback` durability tracking (~150ms ack, ~5s Delta readiness), and downstream `event_id` idempotency deduplication.
3. **SHA-256 Cached Visual Image Embeddings (`SigLIP` / `OpenCLIP` / Optional AI Gateway) & Adaptive Exact/HNSW Similarity**:
   - Avoids leaving a Model Serving endpoint running 24/7 (or paying fixed 30-minute scale-to-zero cooldown penalties for 360 static thumbnails) by running **`google/siglip-base-patch16-224`** pinned to Hugging Face commit revision `7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed` (or UC Volume-staged offline weights with `local_files_only=True`, `open_clip` `ViT-B-32`, or an optional **Databricks AI Gateway External Model** such as AWS Bedrock Titan Multimodal Embeddings G1 with bounded retry/backoff and concurrency) directly inside a **Databricks Serverless Batch Job** (`compute-visual-embeddings`) for an **estimated <\$0.02 in inference compute per full catalog run and \$0.00/month idle** *(excluding Serverless container startup, `torch`/`transformers` wheel installation, and first-time weight download overhead unless weights are staged in a UC Volume)*.
   - Persists L2-normalized 1D vectors in `recommender_dev.ml_features.product_image_embeddings` keyed by `(product_id, image_sha256, model_name)` so unchanged catalogs require an **estimated 0 seconds of vision inference** (container startup still applies). Writes `product_visual_similarity` **before** `product_image_embeddings` after materializing merged vectors so any mid-run failure self-heals idempotently on retry without `overwriteSchema` clobbering Liquid Clustering.
   - Computes top-30 visual nearest neighbors (`recommender_dev.ml_features.product_visual_similarity`) via an adaptive engine: **exact inner product (`faiss.IndexFlatIP` / NumPy `E @ E.T`)** for $N < 50{,}000$ (**estimated <2 ms** and 100% recall on 360 SKUs), automatically switching to **`faiss.IndexHNSWFlat`** for $N \ge 50{,}000$ (or O(N) `np.partition`-based chunked exact inner product when FAISS is not installed).
   - Feeds `visual_cosine_sim` as **Feature #15** (time-invariant across all temporal folds) into Stage 2 `LGBMRanker`, logs `visual_pairs_available` and `visual_similarity_enabled` to MLflow, and augments sparse/zero-click **cold-start products** with visual Tier-1 candidates.
4. **MLflow 3 Batch Similarity & LightGBM Learning-to-Rank (`LGBMRanker`) Subproject**:
   - **Behavioral Points & Bounded Exponential Time Decay**: Weights user interactions by intent intensity (`PRODUCT_PURCHASED = 100`, `PRODUCT_PURCHASE_STARTED = 80`, `PRODUCT_ADDED_TO_CART = 50`, `PRODUCT_ADD_TO_WISHLIST = 35`, `PRODUCT_CLICK = 15`, `PRODUCT_SEARCH = 5`) multiplied by an exponential half-life decay with a hard minimum floor ($\lambda = 0.08$, floor $w_{\min} = 0.10$) so older preferences never vanish completely.
   - **Two-Stage Candidate Generation & Leak-Free Point-in-Time Learning-to-Rank**:
     - *Stage 1 (PySpark Functional Co-Occurrence, Visual Cold-Start Augmentation & Cosine/Lift Similarity)*: Computes decay-weighted Item-to-Item (`product_to_product_similarity` + pre-packed 1:1 `product_to_product_top30_packed` via a single-pass `full_outer` join), Subcategory-to-Subcategory (`subcategory_to_subcategory_similarity`), Category-to-Category (`category_to_category_similarity`), and Time-Decayed Bestsellers (`category_subcategory_bestsellers`).
     - *Stage 2 (MLflow 3 + Spark-Distributed Optuna + 15-Feature `LGBMRanker` LambdaRank)*: Trained across **three disjoint `[Feature Window -> Future Label Window]` temporal folds** (eliminating in-window co-occurrence leakage), optimizing `val_ndcg@10`, logged with `mlflow.pyfunc` + LightGBM Booster, `TreeSHAP` explainability artifacts, `visual_pairs_available` telemetry, Unity Catalog OpenTelemetry traces (`@mlflow.trace`), and governed via `@Champion` / `@Challenger` aliases in `recommender_dev.ml_models.lgbm_product_similarity_ranker`.
5. **Hybrid AWS Compute + Serverless Real-Time Streaming Recommender Engine**:
   - **Lakeflow Spark Declarative Pipelines (`pyspark.pipelines as dp`, Serverless)**: Deduplicates `event_id` within watermark, enforces data quality expectations (`@dp.expect_or_drop`), and maintains `user_initial_state_seed` for 90-day exclusions and historical timelines (including product `brand`, `price_category`, `target_gender`, `target_age_group`, and `unit_price_usd`).
   - **Structured Streaming `transformWithState` (`StatefulProcessor` on Fixed-Size AWS Classic Cluster + RocksDB Changelog Checkpointing)**: Performs a **1:1 shuffle-lean stream-static join** with `dim_products` and `product_to_product_top30_packed`, hot-reloads compact fallback/bestseller tables every 10 minutes without cluster restarts, enforces stateful per-user exclusion rules (**exclude last 30m interactions, active cart/wishlist items with 30d TTL, and last 90d purchases**), computes per-item **rank deltas (`NEW`, `▲+k`, `▼-k`)** and monotonic `carousel_version`, guarantees an exact **10-item ordered carousel**, and upserts atomically into **two normalized Lakebase Postgres tables** (`user_realtime_recommendations` + `user_recent_events_20`) inside a single multi-statement transaction with **45-minute OAuth token auto-refresh**.
   - **Warm-Seeded Day-Zero Experience**: Batch warm-seeds Lakebase for **all 2,000 users** from the 30-day backfill alongside `transformWithState(initialState=...)` so every random or searched user in the WebUI immediately displays 20 events and 10 recommendations before live traffic even begins.
6. **Private Workspace-Only Databricks Apps Real-Time WebUI (Production Gunicorn + Dash + `psycopg` v3 Pool)**:
   - Strictly private to **authenticated Databricks workspace users** (gated by Databricks SSO/OAuth proxy, explicit `CAN_USE` workspace group ACLs, and fail-closed `before_request` header verification), served via multi-worker **Gunicorn (`gunicorn app:server -w 2 --threads 4 -b 0.0.0.0:8000`)**.
   - Displays every product's **brand, price, price category badge, gender/age badges, and short description** on both the Last-20 Events Feed and the 10-Item Live Carousel.
   - Features **3 User View Modes** (`Live Most-Recently-Updated N Users`, `Random N Users` with Reshuffle, and `Pinned Specific Users` multi-select), **Smart Watermark Delta Polling** (`1s / 2s / 5s / Pause` with zero DOM flicker or scroll jump), **Inline Rank-Delta Badges (`NEW`, `▲+3`, `▼-2`) + pulsing `Updated Xs ago` card highlights**, and an optional dev-enabled **"Trigger Test Event" Action Bar** that fires a real Zerobus event for any displayed user so you can watch the full pipeline (`Zerobus -> Streaming -> Lakebase -> Dash UI`) react live in ~2–5 seconds.

---

## 2. End-to-End System Architecture Diagram

```mermaid
flowchart TB
    subgraph Ingest["1. Historical Batch Seed, AI Image Prep & Live Zerobus gRPC Ingestion"]
        SIM["Realistic Markov Session Simulator<br/>(Demographics, Style Personas, Complementary Cross-Shop)"]
        BATCH_SEED["30-Day + 90-Day Purchase Backfill (PySpark)<br/>(~2.0M Events | Realistic Diurnal & Persona Curves)"]
        ZB_PROD["Live Traffic Producer Notebook & CLI<br/>(zerobus.sdk gRPC + Protobuf FileDescriptorSet + AckCallback)"]
        IMG_PIPE["Gemini 3x3 Studio Grids (40 Images from Product Properties)<br/>-> Pillow Slicer (360 x 256x256 WebP + SVG Fallback -> databricks fs cp)"]
        VOL_IMG["UC Managed Volume: product_images<br/>(/Volumes/recommender_dev/gold/product_images/*.webp)"]
    end

    subgraph BronzeSilver["2. Unity Catalog Medallion Storage & Lakeflow SDP (Serverless)"]
        RAW_EVT["recommender_dev.bronze.raw_user_events<br/>(Managed Delta | CLUSTER BY (event_date, user_id))"]
        DIM_PROD["recommender_dev.gold.dim_products<br/>(360 SKUs | Brand, Price & Price Category, Gender/Age, Short Desc, Image URI)"]
        DIM_USER["recommender_dev.gold.dim_users<br/>(2,000 Users | Gender, Age Group, Life Stage, Style Persona)"]
        SDP_SIL["recommender_dev.silver.cleaned_user_events<br/>(Lakeflow @dp.table | event_id Dedup | DQX Expectations)"]
        INIT_SEED["recommender_dev.silver.user_initial_state_seed<br/>(Lakeflow @dp.materialized_view | 90d Purchases, Cart/Wishlist & Last 20 Events)"]
    end

    subgraph MLflowBatch["3. Visual Embeddings, MLflow 3 Batch Similarity, LGBMRanker & Lakebase Warm-Seed (Serverless)"]
        VIS_EMB["Incremental Visual Embeddings & Adaptive Exact/HNSW<br/>(Pinned SigLIP / UC Volume Weights / OpenCLIP / AI Gateway + SHA-256 Cache)<br/>-> product_visual_similarity (1st) & product_image_embeddings (2nd)"]
        DECAY["Point & Time-Decay Scoring Engine<br/>(Purchase=100..Search=5 | Exp Half-Life Decay + 0.10 Floor)"]
        COOC["PySpark Single-Pass Co-Occurrence, Cold-Start Visual Blend & Cosine/Lift Matrix<br/>(Disjoint Sliding Feature -> Future Label Folds)"]
        LGBM["Spark Optuna + MLflow 3 15-Feature LGBMRanker (LambdaRank)<br/>(Optimizing NDCG@10 | TreeSHAP | visual_pairs_available | UC OTel Traces | @Champion)"]
        SIM_P2P["recommender_dev.ml_features.product_to_product_similarity<br/>& product_to_product_top30_packed (1:1 ARRAY<STRUCT> w/ Brand, Price Tier, Gender/Age)"]
        SIM_FALLBACK["subcategory_to_subcategory_similarity,<br/>category_to_category_similarity & category_subcategory_bestsellers"]
        WARM_SEED["Batch Lakebase Warm-Seeder (All 2,000 Users)<br/>(Populates Initial Top-10 Carousels & Last-20 Events)"]
    end

    subgraph StreamEngine["4. Real-Time Stateful Recommender (Fixed-Size AWS Classic Cluster + RocksDB Changelog)"]
        STREAM_JOIN["1:1 Stream-Static Enriched Event Join<br/>(withWatermark 10m + dim_products + P2P Top-30 Packed Array)"]
        TWS["Structured Streaming transformWithState (StatefulProcessor)<br/>• initialState Hydration from user_initial_state_seed<br/>• 10m TTL Hot-Reload Cache for Subcat / Cat / Bestsellers<br/>• MapState: 30m Recent TTL + 30d Cart/Wishlist + 90d Purchases<br/>• ValueState: Last-20 Events + Previous Carousel Rank Map (Diff)<br/>• 4-Tier Cascade Deduplicated Top-10 Carousel + Rank Deltas"]
    end

    subgraph LakebaseOLTP["5. Databricks Lakebase Autoscaling Postgres (recommender-oltp-dev)"]
        LB_CAROUSEL["public.user_realtime_recommendations<br/>(PK: user_id | IDX: updated_at DESC | carousel_version | JSONB top_10_carousel)"]
        LB_EVENTS["public.user_recent_events_20<br/>(PK: user_id, event_rank 1..20 | Brand, Price, Price Category, Gender/Age)"]
        LB_SYNC_PROD["public.dim_products_online & public.dim_users_online<br/>(Lakebase Continuous Synced Tables from UC Delta)"]
    end

    subgraph DatabricksApp["6. Private Databricks Apps WebUI (Workspace Users Only | Gunicorn + Dash)"]
        OAUTH_PROXY["Databricks Workspace OAuth 2.0 / SSO Proxy<br/>(No Public Access | CAN_USE Workspace Group ACLs)"]
        DASH_UI["Gunicorn + Dash Real-Time Inspector (0.0.0.0:8000)<br/>• 3 Modes: Live Most-Active N / Random N / Pinned Specific Users<br/>• Smart Watermark Delta Polling (1s / 2s / 5s / Pause, Zero Flicker)<br/>• Brand, Price/Tier, Gender/Age, Short Desc, Rank-Delta Badges (NEW, ▲+k, ▼-k)<br/>• Optional Dev 'Trigger Test Event' Action Bar -> Zerobus"]
    end

    SIM --> BATCH_SEED --> RAW_EVT
    SIM --> ZB_PROD -->|"gRPC Protobuf (~150ms ack)"| RAW_EVT
    IMG_PIPE -->|"databricks fs cp (~5 MB)"| VOL_IMG --> DIM_PROD
    VOL_IMG & DIM_PROD --> VIS_EMB
    RAW_EVT --> SDP_SIL --> INIT_SEED
    SDP_SIL --> DECAY --> COOC
    VIS_EMB -->|"Feature #15 (visual_cosine_sim) & Cold-Start Pairs"| COOC
    COOC --> LGBM --> SIM_P2P
    DECAY --> SIM_FALLBACK
    INIT_SEED & SIM_P2P & SIM_FALLBACK --> WARM_SEED --> LB_CAROUSEL & LB_EVENTS

    RAW_EVT -->|"spark.readStream (Delta)"| STREAM_JOIN
    DIM_PROD & SIM_P2P -->|"1:1 Static Delta Snapshot Join"| STREAM_JOIN
    SIM_FALLBACK -.->|"10m TTL Hot-Reload"| TWS
    INIT_SEED -->|"transformWithState(initialState=...)"| TWS
    STREAM_JOIN --> TWS
    TWS -->|"Atomic Single-Tx Multi-Table Upsert (45m OAuth Refresh)"| LB_CAROUSEL & LB_EVENTS
    DIM_PROD & DIM_USER -->|"UC -> Lakebase Synced Tables"| LB_SYNC_PROD
    LB_CAROUSEL & LB_EVENTS & LB_SYNC_PROD -->|"Sub-10ms psycopg3 OAuth Pool"| DASH_UI
    VOL_IMG -->|"LRU + HTTP Cache-Control"| DASH_UI
    DASH_UI -.->|"Optional Dev Test Event (Zerobus gRPC)"| RAW_EVT
    OAUTH_PROXY -->|"Authenticated Workspace Users Only"| DASH_UI
```

---

## 3. AWS Compute, Runtime & Serverless Responsibility Matrix

> [!IMPORTANT]
> **Python Runtime Compatibility Across Serverless, Classic ML & Databricks Apps (`requires-python = ">=3.11"`)**:
> Databricks Apps runs **Python 3.11**, and Databricks Serverless Environment v4 / DBR 16.4 LTS runs **Python 3.11–3.12**. `pyproject.toml` MUST declare `requires-python = ">=3.11"` (never `>=3.14`) so wheel artifacts built in CI/CD install cleanly across local dev, Serverless Jobs, DBR 16.4 LTS Classic clusters, and Databricks Apps.

| Subsystem / Workload | Databricks AWS Compute Type | Rationale & Technical Justification |
| :--- | :--- | :--- |
| **Unity Catalog Storage (`recommender_dev`)** | **AWS S3 External Managed Location** (`MANAGED LOCATION 's3://...'`) | **Required by Zerobus Ingest**: Zerobus cannot write to default serverless workspace storage; the catalog must use an explicit customer-managed S3 storage root and IAM Storage Credential. |
| **Product Studio Thumbnails (360 × `256×256` WebP)** | **Gemini Image Generation (40 × 3×3 Grids from Product Properties) + Local Pillow Slicer $\rightarrow$ `databricks fs cp` to UC Volume** | Zero extra paid API billing (~4–5 MB uploaded once to `/Volumes/recommender_dev/gold/product_images/`), grounded in each SKU's `brand`, `price_category`, `unit_price_usd`, `target_gender`, `target_age_group`, and `product_description`, backed by deterministic Pillow/SVG fallback on Serverless for CI/dev resilience. |
| **Visual Product Embeddings & Similarity (`product_image_embeddings`, `product_visual_similarity`)** | **Databricks Serverless Job (Environment v4 — `recommender_vision_serverless_env`)** *(Optional: Databricks AI Gateway External Model)* | **Optimal for 360 static thumbnails**: Runs `google/siglip-base-patch16-224` pinned to HF revision `7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed` (or UC Volume-staged offline weights / `open_clip`) directly on Serverless CPU (**estimated ~15–40 s model inference, estimated <\$0.02 inference compute/run, \$0 idle**, excluding Serverless container cold-start, `torch`/`transformers` wheel installation, and uncached Hub weight download overhead). Uses `image_sha256` caching (**estimated 0 s vision inference** on unchanged catalogs) and `FAISS IndexFlatIP` (**estimated <2 ms** exact cosine; auto-HNSW for $N \ge 50\text{k}$). Avoids Model Serving 30-min scale-to-zero cooldown (estimated ~\$0.15–\$0.37/wake) or 24/7 idle bills (estimated \$204–\$536/mo). Optional **AI Gateway External Model** (e.g., AWS Bedrock Titan Multimodal G1, bounded retry/backoff + concurrency, estimated ~\$0.02/360 imgs, \$0 idle) supported via `--backend databricks_ai_gateway`. |
| **Live Event Ingestion (`raw_user_events`)** | **Databricks Zerobus Ingest (Serverless Endpoint)** | Zero-broker serverless gRPC ingestion directly into Unity Catalog Delta tables with WAL buffering (eliminating small files), ~150ms durability ack, and ~5s SQL readiness. |
| **1-Month Historical Backfill & Catalog Bootstrap** | **Databricks Serverless Job (Environment v4)** | Burst compute for populating `dim_products` (360 SKUs), `dim_users` (2,000 users), fallback visual cards, and ~2.0M historical events into Delta tables. |
| **Bronze-to-Silver Cleansing & Initial State Views** | **Lakeflow Spark Declarative Pipelines (Serverless)** | Uses `pyspark.pipelines as dp` (`@dp.table`, `@dp.materialized_view`) with Enzyme incrementalization, `dropDuplicatesWithinWatermark`, and automatic per-flow checkpointing. |
| **Batch Similarity + Optuna `LGBMRanker` + Lakebase Warm-Seed** | **Databricks Serverless Job (Environment v4 + Spark `mapInPandas`)** | Ephemeral serverless scaling for single-pass PySpark co-occurrence joins, visual cold-start augmentation, `mapInPandas` parallel Optuna HPO trials, TreeSHAP plotting, UC `@Champion` promotion, and initial 2,000-user Lakebase warm-seeding. |
| **Real-Time Stateful Carousel Streaming (`transformWithState`)** | **Fixed-Size AWS Classic Compute Cluster** (`i3.xlarge` / `m6id.xlarge`, DBR 16.4+ LTS, **Autoscaling Disabled**, **RocksDB + Changelog Checkpointing Enabled**) | **Required for Stateful Streaming**: Arbitrary stateful streaming (`StatefulProcessor` with 30m/30d/90d RocksDB state handles and 2-second micro-batches) requires fixed-size classic AWS compute with NVMe instance storage (`i3`/`m6id`) so executor churn never triggers RocksDB state-partition reassignment stalls, while RocksDB changelog checkpointing keeps checkpoint commits `<200ms`. |
| **Online Serving Store (`recommender-oltp-dev`)** | **Databricks Lakebase Postgres (Serverless Autoscaling Tier)** | Serverless Postgres (0.5 to 4.0 Capacity Units, scale-to-zero enabled after 15m idle) supporting sub-10ms multi-table transactions, `updated_at DESC` indexing for live feed mode, and `postgres_synced_tables`. |
| **Operational WebUI (`recommender-webui-app`)** | **Databricks Apps (Serverless Runtime — Workspace-Private Only)** | Managed serverless container (2 vCPU, 6 GB RAM) behind Databricks Workspace OAuth 2.0 / SSO proxy, running multi-worker **Gunicorn** (`gunicorn app:server -w 2 --threads 4 -b 0.0.0.0:8000`) with `psycopg[binary,pool]>=3.2` and `valueFrom: "database"`. |

---

## 4. Unity Catalog 3-Level Namespace & Data Model (`recommender_dev`)

### 4.1 Prerequisites: Catalog Managed Location & Service Principal Grants
```sql
-- 1. Catalog with explicit AWS S3 Managed Location (Mandatory for Zerobus Ingest)
CREATE CATALOG IF NOT EXISTS recommender_dev
MANAGED LOCATION 's3://${var.uc_catalog_s3_bucket}/unity-catalog/recommender_dev'
COMMENT 'Enterprise Real-Time E-Commerce Recommender Catalog (Project 07)';

-- 2. Medallion & MLOps Schemas
CREATE SCHEMA IF NOT EXISTS recommender_dev.bronze COMMENT 'Raw Zerobus gRPC and historical seed event tables';
CREATE SCHEMA IF NOT EXISTS recommender_dev.silver COMMENT 'Lakeflow cleansed events, deduplicated streams, and 90-day initial state seed views';
CREATE SCHEMA IF NOT EXISTS recommender_dev.gold COMMENT 'Conformed product/user dimensions and managed volume for AI studio product images';
CREATE SCHEMA IF NOT EXISTS recommender_dev.ml_features COMMENT 'Time-decayed behavioral similarities, visual image embeddings, visual similarity, and bestsellers';
CREATE SCHEMA IF NOT EXISTS recommender_dev.ml_models COMMENT 'MLflow 3 Registered LGBMRanker models (@Champion / @Challenger)';
CREATE SCHEMA IF NOT EXISTS recommender_dev.ml_traces COMMENT 'Unity Catalog OpenTelemetry trace tables for MLflow 3 governance';

-- 3. Managed Volumes for Studio Product Images & Streaming Checkpoints
CREATE VOLUME IF NOT EXISTS recommender_dev.gold.product_images
COMMENT 'Managed volume hosting 360 per-product 256x256 WebP studio thumbnails (sliced from Gemini 3x3 grids) + SVG fallback';

CREATE VOLUME IF NOT EXISTS recommender_dev.silver.streaming_checkpoints
COMMENT 'Managed volume hosting RocksDB changelog checkpoints for Structured Streaming transformWithState';

-- 4. Visual Embedding & Visual Similarity Feature Tables
CREATE TABLE IF NOT EXISTS recommender_dev.ml_features.product_image_embeddings (
    product_id STRING NOT NULL COMMENT 'Deterministic SKU identifier',
    image_sha256 STRING NOT NULL COMMENT 'SHA-256 content hash for zero-cost incremental re-runs',
    model_name STRING NOT NULL COMMENT 'Vision encoder model identifier',
    embedding_dim INT NOT NULL COMMENT '1D float vector dimensionality',
    embedding ARRAY<FLOAT> NOT NULL COMMENT 'L2-normalized 1D image feature vector',
    embedded_at TIMESTAMP NOT NULL COMMENT 'UTC timestamp when vector was computed'
)
USING DELTA
CLUSTER BY (product_id);

CREATE TABLE IF NOT EXISTS recommender_dev.ml_features.product_visual_similarity (
    anchor_product_id STRING NOT NULL COMMENT 'Source product SKU',
    candidate_product_id STRING NOT NULL COMMENT 'Visually similar neighbor SKU',
    visual_cosine_sim DOUBLE NOT NULL COMMENT 'L2-normalized cosine similarity in [-1.0, 1.0]',
    visual_rank INT NOT NULL COMMENT '1-based visual neighbor rank per anchor product',
    retrieval_engine STRING NOT NULL COMMENT 'Exact/ANN backend used (faiss_flat_ip, faiss_hnsw_ip, numpy_exact_ip, numpy_chunked_ip)',
    computed_at TIMESTAMP NOT NULL COMMENT 'UTC timestamp when similarity graph was materialized'
)
USING DELTA
CLUSTER BY (anchor_product_id, visual_rank);

-- 5. Explicit Zerobus Service Principal Grants (Inherited ALL PRIVILEGES is not sufficient for Zerobus)
GRANT USE CATALOG ON CATALOG recommender_dev TO `${var.ingest_service_principal_id}`;
GRANT USE SCHEMA ON SCHEMA recommender_dev.bronze TO `${var.ingest_service_principal_id}`;
GRANT SELECT, MODIFY ON TABLE recommender_dev.bronze.raw_user_events TO `${var.ingest_service_principal_id}`;
```

### 4.2 Complete Table, View, Volume & Model Inventory

| Layer | Unity Catalog / Lakebase Object | Type | Clustering / Primary Key & Indexes | Description |
| :--- | :--- | :--- | :--- | :--- |
| **Gold Dimension** | `recommender_dev.gold.dim_products` | Managed Delta | `CLUSTER BY (category, subcategory, product_id)` | **360 products** (8 categories, 20 subcategories × 18 SKUs) with `brand`, `unit_price_usd`, `price_category` (`BUDGET`/`MID_RANGE`/`PREMIUM`/`LUXURY`), `target_gender`, `target_age_group`, `style_cluster`, `product_description`, and Volume image path. |
| **Gold Dimension** | `recommender_dev.gold.dim_users` | Managed Delta | `CLUSTER BY (persona_segment, user_id)` | **2,000 synthetic users** with realistic demographic attributes, taste vectors, and budget multipliers. |
| **Gold Volume** | `/Volumes/recommender_dev/gold/product_images/` | Managed Volume | `<product_id>.webp` (fallback `<product_id>.svg`) | **360 crisp `256×256` WebP** studio thumbnails sliced from 40 property-driven Gemini `3×3` grids (~4–5 MB total). |
| **Bronze Events** | `recommender_dev.bronze.raw_user_events` | Managed Delta | `CLUSTER BY (event_date, user_id)` | Target table for 30d/90d batch backfill and live Zerobus gRPC stream (`user_id` placed second instead of low-cardinality `event_type` for optimal file skipping). |
| **Silver Events** | `recommender_dev.silver.cleaned_user_events` | Lakeflow `@dp.table` | `CLUSTER BY (event_date, user_id, product_id)` | Watermark-deduplicated (`event_id`) events enriched with `event_timestamp` (`TIMESTAMP`), base `event_points`, and product taxonomy/merchandising attributes (`brand`, `price_category`, `target_gender`, `target_age_group`, `unit_price_usd`). |
| **Silver Seed** | `recommender_dev.silver.user_initial_state_seed` | Lakeflow `@dp.materialized_view` | `CLUSTER BY (user_id)` | Per-user pre-aggregated 90d purchased product IDs, active cart/wishlist product IDs, and last-20 enriched event structs (including brand, price, price category, gender/age) for `transformWithState(initialState=...)` and Lakebase warm-seeding. |
| **ML Features** | `recommender_dev.ml_features.product_image_embeddings` | Managed Delta | `CLUSTER BY (product_id)` | SHA-256 incrementally cached L2-normalized 1D float32 image vectors (`SigLIP` / `OpenCLIP` / optional AI Gateway). |
| **ML Features** | `recommender_dev.ml_features.product_visual_similarity` | Managed Delta | `CLUSTER BY (anchor_product_id, visual_rank)` | Top-30 visually similar neighbors per product computed via exact `FAISS IndexFlatIP` (<50k SKUs) or `IndexHNSWFlat` ($\ge$50k SKUs), or O(N) `np.partition` NumPy exact fallback. |
| **ML Features** | `recommender_dev.ml_features.product_to_product_similarity` | Managed Delta | `CLUSTER BY (anchor_product_id, rank_order)` | Normalized top-30 similar products per anchor item scored by Behavioral Co-Occurrence + Visual Similarity + `@Champion` `LGBMRanker` (for SQL analytics & inspection). |
| **ML Features** | `recommender_dev.ml_features.product_to_product_top30_packed` | Managed Delta | `CLUSTER BY (anchor_product_id)` | **1 row per `anchor_product_id`** containing `top_30_candidates ARRAY<STRUCT<...>>` (including `brand`, `price_category`, `target_gender`, `target_age_group`, `unit_price_usd`, `product_description`, and `visual_cosine_sim`) for zero-explosion 1:1 stream-static joins. |
| **ML Features** | `recommender_dev.ml_features.subcategory_to_subcategory_similarity` | Managed Delta | `CLUSTER BY (anchor_subcategory, rank_order)` | Decayed cross-subcategory transition probabilities and cosine similarity scores. |
| **ML Features** | `recommender_dev.ml_features.category_to_category_similarity` | Managed Delta | `CLUSTER BY (anchor_category, rank_order)` | Macro category-to-category affinity matrix with demographic compatibility guards. |
| **ML Features** | `recommender_dev.ml_features.category_subcategory_bestsellers` | Managed Delta | `CLUSTER BY (category, subcategory, subcategory_rank)` | Time-decayed behavioral point bestsellers ranked per subcategory, category, and global cohort, carrying full merchandising properties (`brand`, `price_category`, `target_gender`, `target_age_group`, `unit_price_usd`, `product_description`). |
| **ML Models** | `recommender_dev.ml_models.lgbm_product_similarity_ranker` | MLflow 3 `LoggedModel` | Aliases: `@Champion`, `@Challenger`, `@PreviousChampion` | 15-feature LightGBM LambdaRank (`LGBMRanker`) pairwise candidate re-ranker optimizing `NDCG@10`. |
| **Lakebase OLTP** | `public.user_realtime_recommendations` | Lakebase Postgres Table | `PRIMARY KEY (user_id)`, `INDEX (updated_at DESC)` | Live 10-item ordered carousel (`JSONB` carrying `brand`, `unit_price_usd`, `price_category`, `target_gender`, `target_age_group`, `product_description`, `rank_delta`, `is_new`), monotonic `carousel_version`, `last_trigger_event_id`, active exclusion counts (`JSONB`), and `updated_at`. |
| **Lakebase OLTP** | `public.user_recent_events_20` | Lakebase Postgres Table | `PRIMARY KEY (user_id, event_rank)` | Normalized rolling top-20 most recent events per user (`event_rank` `1..20`), carrying `brand`, `target_gender`, `target_age_group`, `unit_price_usd`, `price_category`, and `product_description`, updated in the same transaction as `user_realtime_recommendations`. |
| **Lakebase Sync** | `public.dim_products_online` / `public.dim_users_online` | Lakebase Synced Tables | `PRIMARY KEY (product_id)` / `(user_id)` | Continuous Unity Catalog Delta $\rightarrow$ Lakebase Postgres synced tables (including `brand`, `price_category`, `target_gender`, `target_age_group`, `unit_price_usd`, `product_description`) for sub-10ms WebUI filters. |

---

## 5. Realistic 360-Product Taxonomy & Gemini 3×3 Grid Image Pipeline

### 5.1 Catalog Sizing, Brands, Price Tiers & Taxonomy (360 Products = 20 Subcategories × 18 SKUs)
Sizing the catalog at **360 products** achieves the optimal balance between **ML co-occurrence density** (rich signal across ~2.0M historical events), **carousel resilience under exclusions** (18 SKUs per subcategory guarantees abundant Tier 1/2/3 candidates even after 30m/cart/wishlist/90d filtering), **fast exact visual similarity retrieval** (`360 × 768` matrix is ~1.1 MB), and **structured AI studio photography** (**40 × 3×3 grids** = 2 grids per subcategory, one grid per curated brand):

- **Deterministic Price Category Tiers (`classify_price_category`)**:
  - `BUDGET`: `unit_price_usd < $45.00`
  - `MID_RANGE`: `$45.00 <= unit_price_usd < $100.00`
  - `PREMIUM`: `$100.00 <= unit_price_usd < $200.00`
  - `LUXURY`: `unit_price_usd >= $200.00`

| # | Top-Level Category (`category`) | Subcategories (`subcategory` — 18 SKUs each) | Curated Brands (2 per Subcategory) | Target Gender / Age Cohort |
| :-: | :--- | :--- | :--- | :--- |
| 1 | `Women_Footwear` | `Women_Boots`, `Women_Heels_Flats` | `Velaire` / `Marlowe Atelier`; `Sorelle Studio` / `Celeste & Co` | `FEMALE` / `ADULT_35_54`, `YOUNG_ADULT_20_34` (`WOMEN_FASHION_PROFESSIONAL`) |
| 2 | `Women_Apparel` | `Women_Tailored_Trousers`, `Women_Blouses_Tops`, `Women_Dresses` | `Marlowe Atelier` / `Atelier Nord`; `Lumina Silk` / `Sorelle Studio`; `Velaire` / `Celeste & Co` | `FEMALE` / `ADULT_35_54`, `YOUNG_ADULT_20_34` (`WOMEN_FASHION_PROFESSIONAL`) |
| 3 | `Men_Footwear` | `Men_Dress_Shoes`, `Men_Sneakers` | `Alder & Crown` / `Bramwell Craft`; `Northline` / `Verve Court` | `MALE` / `ADULT_35_54`, `YOUNG_ADULT_20_34` (`MEN_SMART_CASUAL_FOOTWEAR`) |
| 4 | `Men_Apparel` | `Men_Chinos_Trousers`, `Men_Denim_Jeans`, `Men_Casual_Shirts` | `Bramwell Craft` / `Harbor & Loom`; `Ironloom Denim` / `Northline`; `Harbor & Loom` / `Alder & Crown` | `MALE` / `ADULT_35_54`, `YOUNG_ADULT_20_34`, `ALL_ADULT` (`MEN_SMART_CASUAL_FOOTWEAR`) |
| 5 | `Kids_Baby` | `Toddler_Rompers`, `Kids_Sneakers`, `Kids_Jackets`, `Kids_Trousers_Leggings` | `MiniSprout` / `Pebble & Cub`; `HopStep Kids` / `Pebble & Cub`; `TimberTot` / `MiniSprout`; `Pebble & Cub` / `HopStep Kids` | `KIDS_GIRL` / `KIDS_BOY` / `CHILD_0_12` (`PARENTS_KIDS_APPAREL`) |
| 6 | `Youth_Streetwear` | `Teen_Graphic_Hoodies`, `Teen_Cargo_Pants`, `Skate_High_Top_Sneakers` | `Kinetix Street` / `Volt District`; `Volt District` / `DriftLab`; `DriftLab` / `Kinetix Street` | `UNISEX` / `TEEN_13_19` (`TEEN_YOUTH_STREETWEAR`) |
| 7 | `Activewear` | `Running_Shoes`, `Performance_Leggings_Shorts`, `Athletic_Compression_Socks` | `ApexStride` / `AeroPulse`; `AeroPulse` / `FormFlex`; `ApexStride` / `FormFlex` | `UNISEX` / `FEMALE` / `ALL_ADULT`, `YOUNG_ADULT_20_34` (`ATHLETIC_FITNESS_RUNNER`) |
| 8 | `Accessories` | *(Integrated complementary leather belts, handbags & caps mapped across cohorts via `complementary_subcategories`)* | Cross-Cohort Brand Pairings | Cross-Cohort Outfit Complements |

*(Exact count: **20 subcategories × 18 products = 360 products** = **40 × 3×3 image grids**.)*

### 5.2 Product Table Schema (`recommender_dev.gold.dim_products`)

| Column Name | Data Type | Nullable | Description |
| :--- | :--- | :--- | :--- |
| `product_id` | `STRING` | `False` | Deterministic SKU identifier (`PRD-001` through `PRD-360`). |
| `product_name` | `STRING` | `False` | Brand-prefixed merchandising title (e.g., `"Velaire Chestnut Italian Calfskin Chelsea Ankle Boots"`). |
| `brand` | `STRING` | `False` | Curated brand / label name (2 distinct brands per subcategory across 20 subcategories). |
| `category` | `STRING` | `False` | Top-level department (`Women_Footwear`, `Men_Apparel`, `Kids_Baby`, `Youth_Streetwear`, `Activewear`, etc.). |
| `subcategory` | `STRING` | `False` | Granular sub-department (20 distinct subcategories, 18 SKUs each). |
| `target_gender` | `STRING` | `False` | Target gender category (`FEMALE`, `MALE`, `UNISEX`, `KIDS_GIRL`, `KIDS_BOY`). |
| `target_age_group` | `STRING` | `False` | Target age category (`CHILD_0_12`, `TEEN_13_19`, `YOUNG_ADULT_20_34`, `ADULT_35_54`, `ALL_ADULT`). |
| `style_cluster` | `STRING` | `False` | Latent style archetype (`FORMAL_TAILORED`, `CASUAL_EVERYDAY`, `ATHLETIC_PERFORMANCE`, `YOUTH_STREETWEAR`, `KIDS_PLAYWEAR`). |
| `unit_price_usd` | `DOUBLE` | `False` | Retail unit price in USD (`$12.00` to `$349.00`). |
| `price_category` | `STRING` | `False` | Price category tier (`BUDGET` < \$45, `MID_RANGE` < \$100, `PREMIUM` < \$200, `LUXURY` >= \$200). |
| `color_palette_hex` | `STRING` | `False` | Primary garment color hex code used for catalog filtering and SVG fallback styling. |
| `complementary_subcategories` | `ARRAY<STRING>` | `False` | Curated cross-sell subcategories (e.g., `Men_Dress_Shoes` $\rightarrow$ `['Men_Chinos_Trousers', 'Men_Casual_Shirts']`). |
| `product_description` | `STRING` | `False` | Concise 1-sentence short description detailing brand, price positioning, color/silhouette/material, gender/age audience, and styling use case. |
| `image_volume_path` | `STRING` | `False` | Governed UC Managed Volume path: `/Volumes/recommender_dev/gold/product_images/<product_id>.webp`. |
| `grid_batch_id` | `STRING` | `False` | Traceability identifier linking the SKU to its 3×3 contact sheet and tile slot (e.g., `grid_01_women_boots_a:r1c2`). |
| `created_at` | `TIMESTAMP` | `False` | Catalog registration timestamp. |

### 5.3 Property-Driven Gemini 3×3 Grid Workflow + UC Managed Volume Upload
Rather than generating 360 isolated images one-by-one, the project automates a **property-driven 3×3 catalog contact-sheet pipeline** using Gemini:

1. **Step 1 — Generate Deterministic Catalog & 40 Property-Enriched Prompts (`scripts/generate_catalog_prompts.py`)**:
   - Emits the canonical 360-SKU catalog manifest (`assets/catalog_manifest.json`, `schema_version = "1.1"`) and generates `assets/gemini_grid_prompts.md` containing **40 ready-to-run prompts** (2 grids per subcategory, 1 brand per grid, 9 SKUs per grid).
   - Each prompt incorporates every item's **`brand`**, **`price_category`** (with visual finish cues), **`unit_price_usd`**, **`target_gender`**, **`target_age_group`**, and **`product_description`**, while strictly forbidding text/logos/watermarks/price tags/borders/grid lines:
     > *"A clean 3x3 e-commerce studio catalog grid on a pure solid white (#FFFFFF) background with even margins, strictly aligned 3 columns by 3 rows, and NO borders, NO grid lines, NO text, NO numbers, NO brand labels, NO watermarks, and NO price tags anywhere in the image. Collection styling: Velaire Women Boots for women (adults (35-54)), price positioning \$115-\$200 (PREMIUM). Row 1: (1) Velaire Chestnut Italian Calfskin Chelsea Ankle Boots [PREMIUM, \$115, refined boutique tailoring and rich material texture] — Velaire premium chestnut chelsea ankle boots crafted in italian calfskin for women (adults (35-54)), built for polished autumn-to-winter office and evening styling. ... Crisp studio lighting, centered isolated garments or footwear pairs on pure white, subtle soft natural contact shadow strictly beneath each product."*
2. **Step 2 — Generate All 40 Grids with Gemini**:
   - Generate all 40 square 3×3 grids from the exact prompts in `assets/catalog_manifest.json` and save each image into `assets/raw_grids/<grid_sheet_name>.png` (`grid_01_women_boots_a.png` .. `grid_40_athletic_compression_socks_b.png`).
3. **Step 3 — Automated Pillow Slicing & WebP Optimization (`scripts/slice_product_grids.py`)**:
   - Reads each `assets/raw_grids/<grid_sheet_name>.png`, crops the 9 tiles using a 3% inner inset margin (preventing edge bleed), auto-centers each product on a clean `#FFFFFF` square canvas, resizes to **`256×256` WebP** (`quality=85`, `~10–15 KB/file`, **~4–5 MB total** for all 360 SKUs), and writes `assets/sliced_thumbnails/<product_id>.webp`.
   - For any grid not yet generated locally (e.g., during isolated CI runs), the script automatically renders a crisp **deterministic Pillow/SVG studio fallback card** carrying the product's brand, price, price category, and gender/age metadata so all 360 thumbnails exist without blocking.
4. **Step 4 — Single-Command Upload to Unity Catalog Managed Volume (~10 seconds)**:
   ```bash
   databricks fs cp --recursive ./assets/sliced_thumbnails/ dbfs:/Volumes/recommender_dev/gold/product_images/ --profile dev
   ```
   > **Ordering Note for Visual Embeddings**: Upload the 360 real `.webp` studio thumbnails *before* running `compute-visual-embeddings` (the pipeline intentionally ignores `.svg` placeholder cards so visual similarity vectors only encode real studio product photography).

---

## 6. Maximally Realistic User Behavior & Event Simulation Engine

### 6.1 Demographic & Taste Persona Archetypes (`recommender_dev.gold.dim_users`)
Every synthetic user ($N = 2,000$) is assigned a **Structured Persona Vector** governing which products they search, click, cart, and purchase:

| Persona Segment (`persona_segment`) | Demographic Profile | Primary Subcategory Affinities (75% Weight) | Complementary Cross-Shop Rules (20% Weight) | Exploratory Noise (5%) |
| :--- | :--- | :--- | :--- | :--- |
| **`WOMEN_FASHION_PROFESSIONAL`** | Female, Age 25–49, Mid/High Budget | `Women_Heels_Flats`, `Women_Boots`, `Women_Blouses_Tops`, `Women_Dresses` | Buying `Women_Boots` or `Women_Heels_Flats` triggers `Women_Tailored_Trousers`, `Women_Blouses_Tops`, `Women_Dresses` | Activewear (`Running_Shoes`) |
| **`MEN_SMART_CASUAL_FOOTWEAR`** | Male, Age 24–54, Mid/High Budget | `Men_Sneakers`, `Men_Dress_Shoes`, `Men_Casual_Shirts` | Buying `Men_Dress_Shoes` or `Men_Sneakers` triggers `Men_Chinos_Trousers`, `Men_Denim_Jeans`, `Men_Casual_Shirts` | Activewear (`Running_Shoes`) |
| **`PARENTS_KIDS_APPAREL`** | Female/Male, Age 28–44, Family Stage | `Toddler_Rompers`, `Kids_Sneakers`, `Kids_Jackets`, `Kids_Trousers_Leggings` | Cross-shops strictly across `Kids_Baby` subcategories (`Kids_Sneakers` $\leftrightarrow$ `Kids_Trousers_Leggings` $\leftrightarrow$ `Kids_Jackets`); never mixes with `Teen_Streetwear` | Adult basic essentials |
| **`TEEN_YOUTH_STREETWEAR`** | Female/Male/Unisex, Age 13–19 | `Teen_Graphic_Hoodies`, `Teen_Cargo_Pants`, `Skate_High_Top_Sneakers` | Buying `Skate_High_Top_Sneakers` triggers `Teen_Cargo_Pants`, `Teen_Graphic_Hoodies` | `Running_Shoes`, `Men_Sneakers` |
| **`ATHLETIC_FITNESS_RUNNER`** | Female/Male, Age 18–45 | `Running_Shoes`, `Performance_Leggings_Shorts`, `Athletic_Compression_Socks` | Buying `Running_Shoes` triggers `Athletic_Compression_Socks`, `Performance_Leggings_Shorts` | `Men_Sneakers`, `Teen_Graphic_Hoodies` |

### 6.2 Session Markov Chain & Funnel Progression
Within each simulated shopping session (both during the **30-day historical batch backfill** and the **live Zerobus gRPC stream**):
1. **Session Anchor Selection**: The user enters with a latent intent sampled from their persona's primary affinity distribution (or a complementary cross-sell category if they completed a purchase in the last 14 days—e.g., a user who bought shoes 2 days ago starts a session browsing trousers).
2. **Funnel State Transitions**:
   $$\texttt{PRODUCT\_SEARCH} \xrightarrow{0.68} \texttt{PRODUCT\_CLICK} \xrightarrow{0.32} \texttt{PRODUCT\_ADD\_TO\_WISHLIST} \text{ or } \texttt{PRODUCT\_ADDED\_TO\_CART} \xrightarrow{0.45} \texttt{PRODUCT\_PURCHASE\_STARTED} \xrightarrow{0.72} \texttt{PRODUCT\_PURCHASED}$$
3. **Within-Session Co-Viewing**: During the same session, a user typically compares 2–5 items within the *same* subcategory (building strong Item-to-Item substitutable similarity) and adds 1–2 items from a *complementary* subcategory (building cross-subcategory outfit similarity, such as shoes $\rightarrow$ trousers).

### 6.3 1-Month Historical Backfill (`bootstrap_catalog_and_backfill.py`)
- Executed **first** before starting any streaming or ML training jobs.
- Generates **30 full days of full-funnel historical traffic** ($t \in [\text{NOW} - 30\text{d}, \text{NOW}]$), plus a **90-day historical purchase seed** ($t \in [\text{NOW} - 90\text{d}, \text{NOW} - 30\text{d}]$) so the 90-day purchased-item exclusion filter has realistic multi-month purchase history on day one.
- Writes directly to `recommender_dev.bronze.raw_user_events` with `CLUSTER BY (event_date, user_id)` and runs `OPTIMIZE recommender_dev.bronze.raw_user_events` so downstream batch ML and streaming checkpoints start from compacted Delta files.

### 6.4 Live Zerobus Ingest Architecture & At-Least-Once Idempotency
Following the **Golden Rules of Zerobus Ingest**:
- **Single Root-Message Protobuf (`src/proto/recommender_events.proto`)**:
  All nested sub-messages (`DeviceContext`) and enums (`EventType`) are declared inside a single root `message UserInteractionEvent`, and the wire field `event_type` is typed as `string` constrained via `buf.validate` so Unity Catalog Delta stores readable string literals:
  ```protobuf
  syntax = "proto3";
  package recommender.v1;

  import "buf/validate/validate.proto";

  message UserInteractionEvent {
    enum EventType {
      EVENT_TYPE_UNSPECIFIED = 0;
      PRODUCT_SEARCH = 1;
      PRODUCT_CLICK = 2;
      PRODUCT_ADD_TO_WISHLIST = 3;
      PRODUCT_ADDED_TO_CART = 4;
      PRODUCT_PURCHASE_STARTED = 5;
      PRODUCT_PURCHASED = 6;
    }

    message DeviceContext {
      string channel = 1;       // WEB_DESKTOP, MOBILE_IOS, MOBILE_ANDROID, WEBUI_TEST_TRIGGER
      string geo_country = 2;   // US, UK, DE, PL, FR
      string triggered_by = 3;  // Empty for simulator; Databricks X-Forwarded-Email for WebUI test trigger
    }

    string event_id = 1;        // Deterministic UUIDv7 for idempotent deduplication
    string user_id = 2;
    string session_id = 3;
    string product_id = 4;
    string category = 5;
    string subcategory = 6;

    string event_type = 7 [(buf.validate.field).string = {
      in: [
        "PRODUCT_SEARCH",
        "PRODUCT_CLICK",
        "PRODUCT_ADD_TO_WISHLIST",
        "PRODUCT_ADDED_TO_CART",
        "PRODUCT_PURCHASE_STARTED",
        "PRODUCT_PURCHASED"
      ]
    }];

    string search_query = 8;
    double unit_price_usd = 9;
    DeviceContext device = 10;
    int64 event_timestamp_ms = 11; // Converted downstream via timestamp_millis(event_timestamp_ms)
    string event_date = 12;        // YYYY-MM-DD for Liquid Clustering
  }
  ```
- **At-Least-Once Deduplication Guardrail**: Because gRPC network retries before `AckCallback.on_ack` can deliver a duplicate `event_id`, Lakeflow Silver applies `.withWatermark("event_timestamp", "10 minutes").dropDuplicatesWithinWatermark(["event_id"])` and `UserRecommenderStatefulProcessor` checks `event_id` against the user's rolling event ring buffer so behavioral points are never double-counted.

---

## 7. MLflow 3 Subproject: Visual Embeddings, Behavioral Points, Time Decay, Item Similarity & LightGBM Learning-to-Rank

### 7.1 Behavioral Event Points & Bounded Exponential Time Decay
Every user interaction $(u, i, e, t)$ is assigned an explicit **Base Intent Point Score** $P(e)$ and a **Bounded Exponential Time-Decay Weight** $w(\Delta t)$:

| Event Type (`event_type`) | Base Points $P(e)$ | Intent Tier | Behavioral Rationale |
| :--- | :---: | :--- | :--- |
| `PRODUCT_PURCHASED` | **100.0** | Transactional Conversion | Highest commitment signal; triggers complementary cross-sell & 90-day self-exclusion. |
| `PRODUCT_PURCHASE_STARTED` | **80.0** | High-Intent Checkout | Strong purchase intent; user reached checkout/payment step. |
| `PRODUCT_ADDED_TO_CART` | **50.0** | Active Basket Consideration | Explicit basket addition; excluded from carousel while in cart, high co-occurrence weight. |
| `PRODUCT_ADD_TO_WISHLIST` | **35.0** | Curated Bookmarking | Strong explicit style/product affinity; excluded from carousel while on wishlist. |
| `PRODUCT_CLICK` | **15.0** | Product Detail View | Active product inspection; primary driver of session-level Item-to-Item similarity. |
| `PRODUCT_SEARCH` | **5.0** | Discovery / Keyword Match | Weakest implicit signal; informs broad subcategory exploration. |

#### Bounded Exponential Half-Life Time Decay Formula
Let $\Delta t = \max\left(0, \frac{t_{\text{ref}} - t_{\text{event}}}{86400}\right)$ be the fractional age of the event in days relative to the fold's reference cutoff $t_{\text{ref}}$. With decay rate $\lambda = 0.08\text{ day}^{-1}$ (half-life $t_{1/2} = \frac{\ln 2}{0.08} \approx 8.66\text{ days}$: $\Delta t = 0 \Rightarrow 1.00$, $\Delta t = 1 \Rightarrow 0.923$, $\Delta t = 3 \Rightarrow 0.787$, $\Delta t = 7 \Rightarrow 0.571$, $\Delta t = 14 \Rightarrow 0.326$) and **minimum floor cap** $w_{\min} = 0.10$:

$$w(\Delta t) = \max\left(w_{\min},\; \exp(-\lambda \cdot \Delta t)\right) = \max\left(0.10,\; e^{-0.08 \cdot \Delta t}\right)$$

The **Decayed Event Score** and log-saturated **User-Product Affinity Score** (preventing click-spam dominance) are:

$$S(u, i, e, t) = P(e) \cdot w(\Delta t), \qquad A(u, i) = \sum_{(e, t) \in \mathcal{E}_{u, i}} S(u, i, e, t), \qquad \tilde{A}(u, i) = \ln\left(1 + A(u, i)\right)$$

### 7.2 Visual Product Image Embeddings & Adaptive Exact/HNSW Similarity (`compute_visual_embeddings.py`)
Implemented in `src/python/modules/features/visual_embeddings.py` and orchestrated via the Serverless task `compute_visual_embeddings` (running in parallel with `refresh_silver_sdp` inside `recommender_batch_bootstrap_and_train`, and independently via `recommender_refresh_visual_embeddings`):

1. **Why Serverless Batch CPU Beats Always-On Model Serving for 360 Thumbnails (Reproducibility & Egress Hardening)**:
   - Databricks Foundation Model APIs (pay-per-token) currently host text-only embedding endpoints. Hosting a custom `SigLIP` / `CLIP` Model Serving endpoint incurs a fixed 30-minute scale-to-zero cooldown (estimated ~\$0.15 on `CPU Small`, ~\$0.37 on `GPU_SMALL` T4 per wake-up) or an estimated \$204–\$536/month if left idle 24/7.
   - Running **`google/siglip-base-patch16-224`** (`768-d`, default) pinned to Hugging Face revision **`7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed`** (`--model-revision`) or **`open_clip` `ViT-B-32`** (`512-d`) directly on **Serverless Job CPU** encodes all 360 × `256×256` WebP files in an **estimated ~15–40 seconds of model inference (estimated <\$0.02 inference compute/run, \$0.00/month idle)** *(note: end-to-end Serverless wall-clock time and cost also include container startup, upper-bounded `torch<3.0` / `transformers<5.0` / `faiss-cpu<2.0` wheel installation, and uncached Hugging Face weight download overhead)*.
   - **Zero-Egress UC Volume Staging**: In locked-down AWS VPCs without outbound Hugging Face Hub access, stage the pinned weights once inside a Unity Catalog Volume (e.g., `/Volumes/recommender_dev/ml_models/siglip_base_patch16_224`) and pass `--model-name <volume_path>`. `SiglipImageEncoder` auto-detects a local directory and enforces `local_files_only=True`.
   - **Governed AI Gateway Alternative**: For teams preferring zero PyTorch job dependencies, `--backend databricks_ai_gateway` routes images through a governed External Model endpoint (e.g., **AWS Bedrock Titan Multimodal Embeddings G1**, estimated ~\$0.02/360 images, \$0 idle) using runtime `WorkspaceClient()` OAuth authentication with **bounded exponential backoff + jitter** on transient 429/5xx/network errors and bounded `ThreadPoolExecutor` concurrency preserving input order.
2. **SHA-256 Incremental Change Detection, Driver Materialization & Safe Write Order (`product_image_embeddings`)**:
   - Before invoking inference, `identify_stale_product_images()` hashes every raster file (`.webp`/`.png`/`.jpg`, ignoring `.svg` placeholders) with `SHA-256` and compares `(product_id, image_sha256, model_name)` against `recommender_dev.ml_features.product_image_embeddings` read via shared `read_optional_table()` (which narrows `AnalysisException` strictly to `REQUIRES_SINGLE_PART_NAMESPACE` with a `loguru` warning, re-raising `PERMISSION_DENIED` or missing-catalog errors).
   - Unchanged catalog images are preserved verbatim via pure PySpark `merge_cached_and_new_embeddings()`, requiring an **estimated 0 seconds of vision inference** on unchanged daily runs.
   - Merged embedding vectors are materialized before overwrite (preventing lazy self-read/overwrite hazards), `product_visual_similarity` is written **first** and `product_image_embeddings` **second** (so any failure between writes self-heals on retry), and `_write_feature_table` omits `overwriteSchema` so Delta Liquid Clustering (`CLUSTER BY`) is preserved.
3. **Adaptive Exact vs. HNSW ANN Retrieval (`product_visual_similarity`)**:
   - All 1D vectors are safely L2-normalized (`||v||_2 = 1`) so inner product equals exact cosine similarity: $\text{VisualCosineSim}(i, j) = \hat{v}_i^\top \hat{v}_j \in [-1, 1]$.
   - For $N < 50{,}000$ (including our 360-SKU catalog where the embedding matrix is ~1.1 MB), `compute_visual_neighbors()` uses **`faiss.IndexFlatIP`** (or exact NumPy `E @ E.T`, `numpy_exact_ip`) — completing in an **estimated <2 milliseconds with 100% exact recall** (avoiding the recall degradation and shuffle overhead of PySpark `BucketedRandomProjectionLSH`).
   - For $N \ge 50{,}000$, the exact same interface automatically switches to **`faiss.IndexHNSWFlat(..., faiss.METRIC_INNER_PRODUCT)`** (`faiss_hnsw_ip`), or an $O(N)$ `np.partition`-based chunked exact inner product (`numpy_chunked_ip`) with deterministic `candidate_product_id ASC` tie-breaking when FAISS is not installed.
4. **Cold-Start Candidate Augmentation, Time-Invariant Feature #15 & Design Caveat**:
   - In `build_product_to_product_candidates()`, `visual_cosine_sim` is merged via a single-pass `full_outer` join with behavioral co-occurrence pairs as **Feature #15** (`0.0` fallback when images are not yet uploaded).
   - Any cold-start SKU with fewer than `5` behavioral co-occurrence pairs automatically inherits its top visual neighbors from `product_visual_similarity` so brand-new catalog additions immediately participate in Tier-1 `product_to_product_top30_packed` recommendations.
   - **Time-Invariance & Cold-Start Ranker Caveat**: Because visual embeddings depend strictly on static product photography rather than future user interactions, `visual_cosine_sim` introduces no temporal target leakage across the three disjoint ranking folds. Note, however, that purely visual cold-start candidates carry `0.0` for behavioral features and predominantly receive label `0` in historical label windows, which naturally limits how aggressively the supervised ranker promotes pure cold-start items until initial click/cart signal accrues; Stage-1 `visual_cosine_sim` weighting (`0.10`) and cold-start candidate injection ensure these items still enter the scored pool.

### 7.3 Governed Similarity, Packed Serving & Bestseller Tables (`recommender_dev.ml_features`)

All tables are engineered via pure functional PySpark (`Tier 1 Column -> Column` + `Tier 2 DataFrame -> DataFrame` composed via `.transform()` and single-projection `.withColumns({...})` in `src/python/modules/features/similarity_engineering.py`):

1. **`category_subcategory_bestsellers`**:
   - Computes Bayesian-smoothed, time-decayed behavioral point popularity per product:
     $$\text{BestsellerScore}(i) = \frac{\sum_u A(u, i) + m \cdot \bar{A}_{\text{subcat}}}{\text{distinct\_users}(i) + m} \cdot \ln\left(1 + \text{total\_decayed\_points}(i)\right)$$
   - Projects dense ranks at three levels (`subcategory_rank`, `category_rank`, `global_gender_age_rank`) alongside `brand`, `price_category`, `target_gender`, `target_age_group`, `unit_price_usd`, and `product_description`.
2. **`product_to_product_similarity` & `product_to_product_top30_packed`**:
   - Pairs items $(i, j)$ co-interacted within the same session ($1.5\times$ boost) or within a 14-day user window ($1.0\times$), augmented via a **single-pass `full_outer` join + window count** (avoiding redundant multi-pass self-join evaluation on Serverless without `.cache()`) with visual neighbors for cold-start SKUs, computing **Decayed Weighted Cosine Similarity**, **Popularity-Debiased Lift**, **Forward Sequential Transition Probability** $P(j \mid i)$, and **Visual Cosine Similarity** (`visual_cosine_sim`):
     $$\text{CosineSim}(i, j) = \frac{\sum_{u} \tilde{A}(u, i) \cdot \tilde{A}(u, j)}{\sqrt{\sum_u \tilde{A}(u, i)^2} \cdot \sqrt{\sum_u \tilde{A}(u, j)^2}}, \qquad \text{Lift}(i, j) = \frac{P(i, j)}{P(i) \cdot P(j)}$$
   - Retains top-50 candidates per anchor $i$ for Stage 2 `LGBMRanker` scoring, then writes **both**:
     - `product_to_product_similarity`: Normalized top-30 rows `(anchor_product_id, candidate_product_id, rank_order, lgbm_rank_score, visual_cosine_sim, ...)` for SQL analytics and debugging.
     - `product_to_product_top30_packed`: Denormalized **1-row-per-anchor** `(anchor_product_id, top_30_candidates ARRAY<STRUCT<...>>)` carrying `brand`, `price_category`, `target_gender`, `target_age_group`, `unit_price_usd`, `product_description`, and `visual_cosine_sim` so the Structured Streaming join stays strictly `1:1` with zero shuffle row multiplication.
3. **`subcategory_to_subcategory_similarity`**:
   - Aggregates cross-subcategory transitions $(s_a \rightarrow s_b)$ weighted by decayed points and conditional probability $P(s_b \mid s_a)$ (e.g., `Men_Dress_Shoes` $\rightarrow$ `Men_Chinos_Trousers`).
4. **`category_to_category_similarity`**:
   - Macro department affinity matrix $(c_a \rightarrow c_b)$ guarded by `target_gender` and `target_age_group` compatibility.

### 7.4 Stage 2: Leak-Free Sliding Point-in-Time `LGBMRanker` + MLflow 3 Governance
Inspired by **[Project 06 (`databricks_aws_deployment_06_mlflow_experiment_project`)](https://github.com/MikolajSedek/databricks_aws_deployment_06_mlflow_experiment_project)**, Stage 2 trains a **LightGBM LambdaRank (`lightgbm.LGBMRanker`, `objective="lambdarank"`, `metric="ndcg"`)** model:

- **Three Disjoint `[Feature Window -> Future Label Window]` Temporal Folds (Zero In-Window Leakage)**:
  To prevent co-occurrence features from containing the target future conversions they are trying to predict, features and graded relevance labels (`0..4`) are computed across strictly separated chronological windows:
  - **Train Fold**: Features $[T - 30\text{d}, T - 14\text{d}]$ ($t_{\text{ref}} = T - 14\text{d}$) $\longrightarrow$ Future Labels $[T - 14\text{d}, T - 9\text{d}]$
  - **Validation Fold (Optuna HPO & Early Stopping)**: Features $[T - 25\text{d}, T - 9\text{d}]$ ($t_{\text{ref}} = T - 9\text{d}$) $\longrightarrow$ Future Labels $[T - 9\text{d}, T - 4\text{d}]$
  - **Holdout Test Fold (`@Champion` Gate)**: Features $[T - 20\text{d}, T - 4\text{d}]$ ($t_{\text{ref}} = T - 4\text{d}$) $\longrightarrow$ Untouched Future Labels $[T - 4\text{d}, T]$
  - **Live Production Scoring**: After retraining the winning hyperparameters on `Train + Val` and passing the Holdout Test `NDCG@10` gate, the `@Champion` model scores full-window features $[T - 30\text{d}, T]$ ($t_{\text{ref}} = T$) to materialize `product_to_product_similarity` and `product_to_product_top30_packed`.
- **Graded Relevance Target (`0..4`) per `(anchor_product_id, fold_id)` Query Group**:
  - `4`: Candidate $j$ purchased within 24h after user interacted with anchor $i$ in the label window
  - `3`: Candidate $j$ added to cart / checkout started within 24h after anchor $i$
  - `2`: Candidate $j$ added to wishlist or clicked $\ge 2$ times after anchor $i$
  - `1`: Candidate $j$ clicked once after anchor $i$
  - `0`: Candidate $j$ co-occurred in feature window but received zero subsequent engagement in label window
- **15 Pairwise, Contextual & Visual Features**:
  1. `cooccurrence_cosine_sim` · 2. `cooccurrence_lift_ratio` · 3. `sequential_transition_prob` · 4. `same_session_co_rate` · 5. `candidate_decayed_bestseller_score` · 6. `candidate_conversion_velocity_7d_30d` · 7. `price_ratio_candidate_to_anchor` · 8. `abs_log_price_diff` · 9. `same_subcategory_flag` · 10. `same_category_flag` · 11. `complementary_subcategory_flag` · 12. `subcategory_similarity_score` · 13. `same_gender_target_flag` · 14. `same_age_style_cluster_score` · **15. `visual_cosine_sim`**.
- **MLflow 3 Governance, Spark `mapInPandas` Optuna, Visual Telemetry & TreeSHAP**:
  - `mlflow.set_registry_uri("databricks-uc")`, `mlflow.lightgbm.autolog(log_models=False, silent=True)` during HPO trials, depth-1 single-feature leakage stump check across all 15 features, `visual_pairs_available` MLflow metric & `visual_similarity_enabled` run tag (making SVG-only fallback runs immediately visible in experiment comparisons), `ProductSimilarityRankerPyFunc` wrapper, `shap.TreeExplainer` artifacts, UC OpenTelemetry traces (`@mlflow.trace`), and movable aliases (`@Champion`, `@PreviousChampion`, `@Challenger`).

---

## 8. Real-Time Streaming Recommender Engine (`transformWithState` $\rightarrow$ Lakebase)

### 8.1 Shuffle-Lean Streaming Topology, Hot-Reload Cache & 4-Tier Cascade

```mermaid
sequenceDiagram
    autonumber
    participant ZB as Zerobus gRPC / Bronze Delta
    participant SJ as 1:1 Stream-Static Join (Delta Snapshot)
    participant TWS as RocksDB StatefulProcessor (transformWithState)
    participant LB as Lakebase Postgres (recommender-oltp-dev)
    participant UI as Private Databricks App (Gunicorn + Dash)

    Note over TWS,LB: Startup / Batch Warm-Seed: Lakebase pre-seeded for all 2,000 users<br/>& RocksDB pre-hydrated via transformWithState(initialState=user_initial_state_seed)
    UI-->>ZB: Optional Dev 'Trigger Test Event' (Click/Cart/Purchase via Zerobus)
    ZB->>SJ: New Event (event_id, user_id, product_id, event_type, event_timestamp_ms)
    SJ->>SJ: Convert timestamp_millis + Watermark (10m)<br/>1:1 Join dim_products + product_to_product_top30_packed
    SJ->>TWS: Route single compact enriched row by groupBy("user_id")
    Note over TWS: • Dedup event_id against Last-20 Ring Buffer<br/>• Refresh 10m TTL worker cache (Subcat/Cat/Bestsellers <250KB)<br/>• Update RocksDB MapStates: 30m Recent, 30d Cart/Wishlist, 90d Purchased
    TWS->>TWS: 4-Tier Cascade (P2P -> Subcat -> Cat -> Demographic Global) -> Top 10
    TWS->>TWS: Diff new Top-10 against previous_carousel_ranks ValueState:<br/>Compute is_new & rank_delta (+k / -k / 0) + increment carousel_version
    TWS->>LB: Single-Tx Multi-Table Upsert (45m Auto-Refreshed OAuth Token):<br/>1) UPSERT user_realtime_recommendations (carousel_version, updated_at, top_10_carousel)<br/>2) UNNEST UPSERT user_recent_events_20 (ranks 1..20 w/ Brand, Price, Tier, Gender/Age)
    UI->>LB: Smart Watermark Poll (1s/2s/5s): check (user_id, carousel_version)
    LB-->>UI: Return Changed Users Only -> Pulse Highlight + Render NEW / ▲+k / ▼-k Badges
```

### 8.2 PySpark `StatefulProcessor` Engineering & RocksDB Tuning
1. **1:1 Shuffle-Lean Enrichment + Zero-Restart Hot-Reloading**:
   - Joining only `dim_products` and `product_to_product_top30_packed` (`1 row per product_id`) before `groupBy("user_id")` guarantees **zero row multiplication across the shuffle** and automatically picks up newly committed Delta snapshots of `product_to_product_top30_packed` on every micro-batch.
   - Inside `UserRecommenderStatefulProcessor`, a lightweight worker-level cache reloads the 360-row `category_subcategory_bestsellers`, `subcategory_to_subcategory_similarity`, and `category_to_category_similarity` lookup tables every **10 minutes**, enabling daily batch `@Champion` promotions with **zero streaming cluster restarts**.
2. **RocksDB State Store & Changelog Checkpointing**:
   - Enables `RocksDBStateStoreProvider` plus `spark.sql.streaming.stateStore.rocksdb.changelogCheckpointing.enabled = true` on persistent UC Volume checkpoints (`/Volumes/recommender_dev/silver/streaming_checkpoints/carousel_v1`), committing fast incremental state deltas instead of full SST file uploads.
3. **Bounded Per-User RocksDB State Handles & Cold-Start `initialState` Hydration**:
   - Pre-hydrated on fresh checkpoints via `.transformWithState(..., initialState=initial_state_df)` from `recommender_dev.silver.user_initial_state_seed`:
     - `recent_interactions_30m` (`MapState[product_id -> last_event_ts_ms]`, `ttlDurationMs = 30 * 60 * 1000`): Excludes any product interacted with in the **last 30 minutes**.
     - `active_cart_wishlist` (`MapState[product_id -> status_str]`, `ttlDurationMs = 30 * 24 * 3600 * 1000`): Excludes unpurchased cart/wishlist items (evicted immediately upon `PRODUCT_PURCHASED`, or after 30 days of abandonment to bound RocksDB state).
     - `purchased_90d` (`MapState[product_id -> purchase_ts_ms]`, `ttlDurationMs = 90 * 24 * 3600 * 1000`): Excludes any product bought in the **last 90 days**.
     - `recent_events_20` (`ValueState[list[EventRecord]]`): Maintains the user's deduplicated **last 20 enriched events** (`event_rank` `1..20`, carrying `brand`, `price_category`, `target_gender`, `target_age_group`, `unit_price_usd`, and `product_description`).
     - `previous_carousel_meta` (`ValueState[CarouselVersionState]`): Stores `{carousel_version: int, prev_ranks: dict[product_id, int]}` so on every new recommendation batch, the processor increments `carousel_version` and attaches deterministic **`is_new: bool`** and **`rank_delta: int | None`** (`prev_rank - new_rank`, e.g., moved from `#6` $\rightarrow$ `#2` yields `+4`) alongside every product's merchandising metadata (`brand`, `unit_price_usd`, `price_category`, `target_gender`, `target_age_group`, `product_description`) in `top_10_carousel` JSONB—making rank-change badges 100% consistent across browser reloads and Gunicorn workers.
4. **Dynamic Multi-Event Blending & Strict 10-Item Carousel Guarantee**:
   - Blends candidates across the user's last 5 session interactions weighted by $\text{event\_points} \times 0.85^k$, applying a $0.3\times$ same-subcategory dampening and $1.8\times$ complementary-subcategory boost immediately after `PRODUCT_PURCHASED`, and cascades through **Tier 1 (`P2P_LGBM`) $\rightarrow$ Tier 2 (`SUBCAT_SIM_BESTSELLER`) $\rightarrow$ Tier 3 (`CAT_SIM_BESTSELLER`) $\rightarrow$ Tier 4 (`DEMOGRAPHIC_GLOBAL_BESTSELLER`)** to always emit **10 unique products in rank order `1..10`**.

### 8.3 Atomic Two-Table Transaction & 45-Minute OAuth Token Refresh in Lakebase Sink
- **Warm-Start Batch Seeding**: At the end of `train_similarity_and_ranker.py`, `seed_lakebase_initial_state()` bulk-loads initial top-10 carousels (`carousel_version = 1`) and last-20 events for **all 2,000 users** into Lakebase so random/searched users in the Dash WebUI are 100% populated on launch.
- **Multi-Table Transactional Consistency & Live Feed Indexing**:
  - `public.user_realtime_recommendations` carries `PRIMARY KEY (user_id)` and `CREATE INDEX idx_user_recs_updated_at ON public.user_realtime_recommendations (updated_at DESC);` so Mode 1 (`Live Most-Recently-Updated N Users`) returns the top $N$ most active shoppers in `<2ms`.
  - Each streaming `foreachBatch` (triggered every `2 seconds`) executes an atomic single-transaction batch write per partition using `psycopg` v3:
    1. `INSERT INTO public.user_realtime_recommendations (...) VALUES ... ON CONFLICT (user_id) DO UPDATE SET ...`
    2. `INSERT INTO public.user_recent_events_20 (user_id, event_rank, ..., brand, target_gender, target_age_group, unit_price_usd, price_category, ...) SELECT * FROM UNNEST(...) ON CONFLICT (user_id, event_rank) DO UPDATE SET ...`
  - Because both tables commit in the **same PostgreSQL transaction**, the Dash WebUI never observes a new event in `user_recent_events_20` before `user_realtime_recommendations` reflects that exact event.
- **Automatic OAuth Token Refresh (`45m` TTL)**: `LakebaseTokenProvider` wraps `WorkspaceClient().config.authenticate()`, caching tokens for 45 minutes and minting fresh bearer tokens transparently across multi-day streaming runs.

---

## 9. Databricks Apps WebUI Architecture (Production Gunicorn + Dash + Lakebase Postgres)

### 9.1 Real-Time Change Visualization, Controls & Interactive Event Testing
Deployed via **Gunicorn (`gunicorn app:server -w 2 --threads 4 -b 0.0.0.0:8000`)** with **Dash (`dash>=2.18.1`)**, **Dash Bootstrap Components (`dash-bootstrap-components`)**, and **`psycopg[binary,pool]>=3.2`**:

1. **Top Control Bar (3 User View Modes + Smart Polling Controls)**:
   - **Authenticated Workspace User Pill**: Displays the signed-in Databricks workspace user (`X-Forwarded-Email`).
   - **User View Mode Selector (`dbc.RadioItems` / segmented toggle)**:
     1. **`Live Active Feed` (Default for Real-Time Demos)**: Automatically queries the **$N$ most recently updated users** via `ORDER BY updated_at DESC LIMIT %s` (`idx_user_recs_updated_at`), guaranteeing that the screen continuously surfaces shoppers whose carousels just mutated.
     2. **`Random N Users`**: Displays $N$ randomly sampled users with a **"Reshuffle Random Users"** button (pinned in `dcc.Store` during polling so users don't jump away while you inspect them).
     3. **`Pinned Specific Users`**: Multi-select searchable `dcc.Dropdown(multi=True)` populated from `public.dim_users_online` allowing selection of any specific user(s) by `user_id` or demographic persona (e.g., `"USR-00142 | Female 28-34 | Women Fashion Professional"`).
   - **User Count Selector Dropdown (`dcc.Dropdown`)**: Choose `5`, `10` (default), `20`, or `50` users (applies to Live Active Feed and Random modes).
   - **Smart Poll Cadence Dropdown (`dcc.Dropdown` controlling `dcc.Interval`)**: Select **`1s`**, **`2s` (default)**, **`5s`**, or **`Paused`**, plus a manual **"Refresh Now"** button and a live status dot showing last sync timestamp.

2. **Smart Watermark Delta Polling (Zero Flicker & Zero Scroll Jump)**:
   - Client-side `dcc.Store(id="user-version-watermarks")` maintains `{user_id: carousel_version}` for all currently displayed user cards.
   - On every `dcc.Interval` tick, the backend executes an ultra-fast watermark check (`SELECT user_id, carousel_version, updated_at FROM public.user_realtime_recommendations ...`, `<2ms`).
   - **If no displayed user's `carousel_version` changed** (and view mode/user list is unchanged), the callback returns **`dash.no_update`**—preventing unnecessary DOM re-renders and preserving horizontal/vertical scroll positions.
   - **When one or more users update**, only the changed user cards receive the CSS pulse highlight class (`card-just-updated` with a smooth 4-second emerald border glow and a live **"Updated 2s ago"** badge).

3. **Per-User Split Inspection Card with Full Product Properties & Inline Rank-Delta Badges**:
   - **Header Banner**: User ID, demographic badges (`Gender`, `Age Group`, `Persona Segment`, `Budget Tier`), `carousel_version` counter, **"Updated Xs ago"** freshness badge (pulsing green when updated within the last 10 seconds), and an **"Active Exclusions Applied"** pill (`30m recent: k | Cart/Wishlist: m | 90d bought: p`).
   - **Left/Top Panel — Last 20 User Events Feed**:
     - Queried from `public.user_recent_events_20 WHERE user_id = ANY(%s) ORDER BY user_id, event_rank ASC`.
     - Displays product thumbnail, **brand**, product name, **price & price category badge**, **gender/age badges**, short description tooltip, category/subcategory, timestamp, color-coded `event_type` badge, and `+points` badge; event `#1` gets a subtle `"LATEST TRIGGER"` pill when newly arrived.
   - **Right/Bottom Panel — Live 10-Item Recommended Product Carousel**:
     - Queried from `public.user_realtime_recommendations WHERE user_id = ANY(%s)`.
     - Displays **10 ordered recommendation cards (`Rank #1` $\rightarrow$ `Rank #10`)** in a responsive horizontal carousel.
     - **Inline Real-Time Change Badges on Each Card**:
       - **`NEW`** *(bright emerald pill)*: Product newly entered the user's top-10 carousel on this update (`is_new == true`).
       - **`▲ +N`** *(teal pill)*: Product climbed $N$ positions (`rank_delta > 0`).
       - **`▼ -N`** *(amber pill)*: Product dropped $N$ positions (`rank_delta < 0`).
       - *(Unchanged positions `rank_delta == 0` render cleanly with no clutter badge so the eye immediately locks onto what moved.)*
     - Each card also displays: Rank `#1..#10`, studio thumbnail, **brand**, product name, subcategory, **price (`\$XX.XX`) & price category pill (`BUDGET` / `MID_RANGE` / `PREMIUM` / `LUXURY`)**, **gender / age cohort pill**, **short description**, ranking score, and provenance badge (`Tier 1: Item2Item LGBM`, `Tier 2: Subcategory Bestseller`, `Tier 3: Category Bestseller`, `Tier 4: Demographic Bestseller`).

4. **Optional Interactive "Trigger Test Event" Action Bar (`ENABLE_TEST_EVENT_TRIGGER`, Enabled in `dev`, Disabled in `prod`)**:
   - Embedded as a collapsible toolbar at the bottom of each user card (visible only when `ENABLE_TEST_EVENT_TRIGGER=true`).
   - Lets an authenticated workspace user pick any product (showing `product_id | brand | product_name ($XX.XX, price_category)`) and click one of four instant action buttons: **`Click (+15)`**, **`Wishlist (+35)`**, **`Add to Cart (+50)`**, or **`Purchase (+100)`**.
   - Dispatches a real `UserInteractionEvent` directly through the **Zerobus Ingest Python SDK** into `recommender_dev.bronze.raw_user_events` (stamped with `device.channel = "WEBUI_TEST_TRIGGER"` and `device.triggered_by = X-Forwarded-Email`).
   - Records the dispatch timestamp in `dcc.Store` and displays a live round-trip status pill on the card:
     - *Stage 1*: `"Sent to Zerobus (ack 140ms) — waiting for Structured Streaming..."`
     - *Stage 2*: `"Carousel v14 -> v15 updated in 2.6s! Purchased item excluded & complementary items promoted."`

5. **Immutable Browser & In-Memory Image Caching**:
   - `/api/product-image/<product_id>` resolves `.webp` (with `.svg` fallback) from `/Volumes/recommender_dev/gold/product_images/` through a thread-safe LRU byte cache and emits `Cache-Control: private, max-age=86400, immutable` + `ETag`, ensuring zero redundant image downloads during `1s–2s` live polling.

### 9.2 Workspace-Only Access Control & Private Authentication Guardrails (Zero Public Exposure)

Access to the Databricks App is **strictly private to authenticated Databricks workspace users** across **four defense-in-depth layers**:

1. **Databricks Apps Identity-Aware OAuth 2.0 / SSO Reverse Proxy (Platform Layer)**:
   - Hosted behind the workspace's managed OAuth 2.0 / SSO reverse proxy (`https://<app-name>-<workspace-id>.aws.databricksapps.com`), automatically inheriting **AWS PrivateLink** and **Workspace IP Access Lists**.
2. **Explicit Workspace-Only App ACLs in `databricks.yml` (Governance Layer)**:
   ```yaml
   resources:
     apps:
       recommender_webui_app:
         name: "recommender-webui-${bundle.target}"
         description: "Workspace-private Dash WebUI for real-time recommender inspection (Databricks workspace users only)"
         source_code_path: "./src/apps/recommender_webui"
         permissions:
           # Strictly scoped to authenticated Databricks workspace users (override with narrower group in prod)
           - level: "CAN_USE"
             group_name: "users"
           # Databricks Service Principal Application ID used for automated headless bundle deployment and app lifecycle management.
           # NOTE: The client secret must NEVER be placed in code or config; provide via DATABRICKS_CLIENT_SECRET environment variable.
           - level: "CAN_MANAGE"
             service_principal_name: "${var.deploy_service_principal_id}"
   ```
3. **In-App Flask/Dash Request Guardrail (`before_request` Identity Enforcement)**:
   - With `REQUIRE_DATABRICKS_USER_AUTH=true` in `app.yaml`, `@server.before_request` verifies `X-Forwarded-Email` / `X-Forwarded-User` on every route except `/healthz`, returning `HTTP 401 Unauthorized` if absent.
4. **Least-Privilege Backend Execution, Scoped Test-Event Trigger & Private Lakebase Isolation**:
   - **Private Lakebase Only**: Keeps the Lakebase PostgREST Data API disabled, connects over TLS (`sslmode="require"`) via a 45-minute OAuth token-refreshing `psycopg_pool.ConnectionPool`, and sets `SELECT set_config('app.user', %s, true)` per transaction.
   - **Environment-Gated Write Scope**:
     - The app Service Principal always holds strictly **read-only `SELECT`** on Lakebase serving tables and **`READ VOLUME`** on `recommender_dev.gold.product_images`.
     - In **`prod`** (`ENABLE_TEST_EVENT_TRIGGER=false`), the app is **100% read-only** with zero write grants anywhere in Unity Catalog.
     - In **`dev`** (`ENABLE_TEST_EVENT_TRIGGER=true`), the app Service Principal receives strictly scoped `SELECT, MODIFY` on `recommender_dev.bronze.raw_user_events` only (no access to Silver/Gold/ML tables) to emit Zerobus test events, protected by per-user rate limiting (max 10 test events/minute per `X-Forwarded-Email`) and full audit attribution (`device.triggered_by`).

---

## 10. Summary of Architectural Hardening & Engineering Best Practices

1. **Standardized 5-Property Product Contract End-to-End**: Every product carries `unit_price_usd`, `price_category`, `target_gender`/`target_age_group`, `brand`, and `product_description` across `dim_products`, Gemini studio image generation, ML feature tables, streaming state, Lakebase Postgres, and Dash WebUI cards.
2. **Disjoint Sliding Point-in-Time `LGBMRanker` Splits**: Eliminates in-window co-occurrence target leakage across Train, Validation, and Holdout Test ranking folds, with `visual_pairs_available` and `visual_similarity_enabled` logged to MLflow.
3. **1:1 Packed Array Stream-Static Join + Single-Pass Candidate Join + 10m TTL Hot-Reload**: Prevents 50× shuffle row explosion prior to `transformWithState`, collapses candidate co-occurrence and visual augmentation into a single `full_outer` pass (no `.cache()`), and enables zero-downtime `@Champion` similarity refreshes.
4. **Day-Zero Lakebase Warm-Seeding + `transformWithState(initialState=...)`**: Ensures all 2,000 users have populated 20-event histories, 90-day exclusions, and 10-item carousels immediately before live traffic starts.
5. **Multi-Table Single-Transaction Upserts (`UNNEST`) + `updated_at DESC` Live Feed Index**: Preserves clean normalized `user_recent_events_20` rows alongside `user_realtime_recommendations` with zero torn UI reads and `<2ms` Live Active Feed queries.
6. **Deterministic Server-Computed Rank Deltas (`NEW`, `▲+k`, `▼-k`) + Smart Watermark Delta Polling**: Computes rank movements once inside `StatefulProcessor` with monotonic `carousel_version`, enabling zero-flicker `1s/2s/5s` Dash polling, scroll preservation, and instant visual change highlights.
7. **45-Minute OAuth Token Auto-Refresh (`LakebaseTokenProvider`)**: Prevents 60-minute OAuth token expiration crashes in both multi-day Spark streaming jobs and long-lived Dash `psycopg` connection pools.
8. **Zerobus `event_id` Idempotency + Environment-Gated Interactive Test Trigger**: Deduplicates at-least-once gRPC retries, clusters Bronze events by `(event_date, user_id)`, and lets authenticated workspace users fire live audited Zerobus test events in `dev` while remaining 100% read-only in `prod`.
9. **Hardened Visual Embeddings & Adaptive Exact/HNSW Retrieval**: Uses pinned Hugging Face revisions (`7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed`) or UC Volume-staged offline weights (`local_files_only=True`), upper-bounded vision dependencies, bounded AI Gateway retry/backoff + concurrency, narrow `REQUIRES_SINGLE_PART_NAMESPACE` fallback via shared `read_optional_table()`, Liquid-Clustering-safe writes (similarity-first, cache-second, materialized before overwrite, no `overwriteSchema`), O(N) `np.partition` NumPy exact fallback, and estimated <\$0.02 inference compute / \$0 idle on Serverless CPU.

---

## 11. Repository & Module Structure

```text
07_real_time_recommender_project/
├── ARCHITECTURE.md                              # Complete end-to-end architecture specification (this document)
├── GEMINI.md                                    # Project guardrails, zero-secret-leakage rules & engineering standards
├── README.md                                    # Quickstart, DAB deployment guide, and architecture overview
├── databricks.yml                               # Databricks Asset Bundle (Jobs, pinned SigLIP Vision Task, Lakeflow Pipeline, Private Dash App)
├── pyproject.toml                               # Package metadata (requires-python >=3.11), upper-bounded vision extras, CLI entrypoints & pytest markers
├── assets/
│   ├── catalog_manifest.json                    # Deterministic 360-SKU catalog (brand, price/tier, gender/age, short desc) & 40-grid mapping
│   ├── gemini_grid_prompts.md                   # 40 property-driven 3x3 Gemini prompts (2 grids per subcategory)
│   ├── raw_grids/                               # Local folder for generated Gemini 3x3 PNG contact sheets (.gitignored)
│   └── sliced_thumbnails/                       # Output 360 x 256x256 WebP thumbnails ready for `databricks fs cp` (.gitignored)
├── scripts/
│   ├── generate_catalog_prompts.py              # Generates catalog_manifest.json + 40 property-enriched Gemini 3x3 prompts
│   ├── slice_product_grids.py                   # Pillow 3x3 grid slicer -> 256x256 WebP + deterministic SVG fallback
│   └── upload_images_to_volume.py               # Uploads sliced thumbnails to /Volumes/recommender_dev/gold/product_images/
├── src/
│   ├── proto/
│   │   └── recommender_events.proto             # Single root-message Zerobus Protobuf schema with buf.validate string enums
│   ├── apps/
│   │   └── recommender_webui/
│   │       ├── app.yaml                         # Databricks Apps manifest (gunicorn app:server -w 2 --threads 4 -b 0.0.0.0:8000)
│   │       ├── requirements.txt                 # App dependencies (dash-bootstrap-components, psycopg[binary,pool]>=3.2, gunicorn)
│   │       ├── assets/
│   │       │   └── realtime.css                 # Smooth pulse highlight animation (.card-just-updated) & rank-delta badge styling
│   │       ├── app.py                           # Private Dash UI: 3 view modes, watermark delta polling, product metadata, rank deltas & dev trigger bar
│   │       ├── auth.py                          # Fail-closed Flask before_request Databricks workspace user header verifier
│   │       ├── backend.py                       # 45m OAuth-refreshing psycopg3 pool, 2-table reader, Zerobus dev trigger & ETag image cache
│   │       └── models.py                        # Pydantic contracts for UserProfile, UserEventCard, CarouselRecommendation & RankDelta
│   └── python/
│       ├── modules/
│       │   ├── utils/
│       │   │   ├── config.py                    # Immutable RecommenderProjectConfig, price tiers, event weights, decay & pinned vision revision
│       │   │   ├── lakebase_auth.py             # Shared 45-minute TTL OAuth token refresh provider for Spark & Dash
│       │   │   ├── metadata.py                  # Unity Catalog DDL builders (incl. brand/price_category & visual tables) & Lakebase Postgres DDL
│       │   │   └── spark_utils.py               # Shared read_optional_table helper narrowing REQUIRES_SINGLE_PART_NAMESPACE only
│       │   ├── ingestion/
│       │   │   ├── catalog_generator.py         # Realistic 360-SKU catalog (brand, price/tier, gender/age, short desc), 2000 users & Gemini prompts
│       │   │   ├── image_grid_slicer.py         # Pure Pillow 3x3 contact-sheet slicer, center-cropper & WebP optimizer
│       │   │   ├── event_simulator.py           # Demographic/style Markov-chain session simulator (30d batch + live stream)
│       │   │   └── zerobus_producer.py          # Non-blocking Zerobus gRPC producer with AckCallback & Delta fallback
│       │   ├── features/
│       │   │   ├── visual_embeddings.py         # SHA-256 cached encoders (pinned SigLIP/UC Volume/OpenCLIP/retry AI Gateway) & Exact/HNSW/O(N) NumPy
│       │   │   └── similarity_engineering.py    # Pure functional PySpark time-decay scoring, single-pass visual/cooc join, P2P (+packed) & Bestsellers
│       │   ├── training/
│       │   │   ├── ranker_datasets.py           # Disjoint sliding [Feature -> Label] folds (15 features), graded relevance & leakage guard
│       │   │   ├── spark_optuna_ranker.py       # Spark mapInPandas Ask-and-Tell Optuna HPO for LightGBM LGBMRanker
│       │   │   └── lgbm_similarity_experiment.py# MLflow 3 LGBMRanker training, visual telemetry, PyFunc wrapper, TreeSHAP & @Champion governance
│       │   ├── evaluation/
│       │   │   ├── model_governance.py          # NDCG@10 / MAP@10 holdout gating & UC @Champion/@Challenger alias promotion
│       │   │   ├── shap_explainability.py       # TreeSHAP attributions and beeswarm/bar/waterfall artifact logging
│       │   │   └── uc_tracing.py                # Unity Catalog OpenTelemetry trace binding (@mlflow.trace)
│       │   └── streaming/
│       │       ├── carousel_cascade.py          # Pure 4-tier candidate cascade, rank-delta diffing & 30m/cart/wishlist/90d exclusions
│       │       ├── stateful_processor.py        # PySpark StatefulProcessor (initialState, 10m TTL cache, RocksDB MapState/ValueState)
│       │       └── lakebase_sink.py             # Atomic 2-table single-tx psycopg3 upsert sink + batch 2,000-user warm-seeder
│       └── pipelines/
│           ├── bootstrap_catalog_and_backfill.py# Task 1 (CLI): Create catalog/tables, sync Volume images, seed 30d + 90d events
│           ├── lakeflow_silver_events_sdp.py    # Task 2A (Lakeflow SDP): @dp.table deduped events & user_initial_state_seed MV
│           ├── compute_visual_embeddings.py     # Task 2B (CLI): SHA-256 cached SigLIP/OpenCLIP/AI Gateway embeddings & Exact/HNSW ANN
│           ├── train_similarity_and_ranker.py   # Task 3 (CLI): Compute similarities, train 15-feature @Champion LGBMRanker & warm-seed Lakebase
│           ├── run_realtime_carousel_stream.py  # Task 4 (CLI): Launch Structured Streaming transformWithState -> Lakebase
│           └── run_zerobus_traffic_producer.py  # Task 5 (CLI / Notebook entry): Stream live Markov user events via Zerobus
├── notebooks/
│   └── 01_live_zerobus_traffic_producer.py      # Interactive Databricks Notebook producing live Zerobus e-commerce traffic
└── tests/                                       # 1:1 mirror of src/python/modules + pipelines + apps with pytest fixtures & mocker
```
