# Enterprise Real-Time E-Commerce Recommender on Databricks AWS

[![Databricks](https://img.shields.io/badge/Databricks-Asset_Bundles_(DAB)-FF3621?logo=databricks)](https://docs.databricks.com/dev-tools/bundles/index.html)
[![MLflow 3](https://img.shields.io/badge/MLflow-3.x_%2B_LightGBM-0194E2?logo=mlflow)](https://docs.databricks.com/aws/en/mlflow/)
[![Lakebase](https://img.shields.io/badge/Lakebase-Postgres_17_Autoscaling-336791?logo=postgresql)](https://docs.databricks.com/aws/en/oltp/projects/)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python)](https://www.python.org/)
[![GitHub Actions](https://img.shields.io/badge/CI%2FCD-GitHub_Actions-2088FF?logo=github-actions)](.github/workflows/README.md)

An end-to-end, production-grade real-time e-commerce recommendation platform on **Databricks AWS** combining brokerless **Databricks Zerobus Ingest (gRPC/Protobuf)**, **Lakeflow Spark Declarative Pipelines**, **SigLIP Visual Product Embeddings**, **MLflow 3 + LightGBM Learning-to-Rank (`LGBMRanker`)**, **Classic AWS Fleet Structured Streaming `transformWithState` (DBR 18 LTS + RocksDB)** with the **native Databricks Lakebase Postgres sink**, and a **workspace-private Dash WebUI** hosted on **Databricks Apps**.

For full design specifications and trade-offs, see **[ARCHITECTURE.md](ARCHITECTURE.md)**.

---

## 1. Current Architecture & Verified Capabilities

```mermaid
flowchart LR
    Prod["Zerobus Traffic Producer<br/>(AWS Fleet md-fleet.xlarge, Auto-AZ<br/>1,000 Rounds x 10k Batches = 10M)"] -->|"Zerobus Ingest (~150ms ack)"| Bronze["UC Managed Delta<br/>bronze.raw_user_events"]
    Bronze --> SDP["Lakeflow Silver SDP<br/>(mgd-fleet.xlarge Auto-AZ:<br/>Dedupe, Quarantine, 90d Seed)"]
    Catalog["360-SKU Catalog +<br/>Gemini 3x3 Studio WebP<br/>(UC Volume)"] --> Visual["SigLIP Visual Embeddings<br/>(mgd-fleet.xlarge Auto-AZ:<br/>768-dim, SHA-256 Cache + ANN)"]
    SDP --> Train["MLflow 3 + LGBMRanker<br/>(mgd-fleet.xlarge Auto-AZ:<br/>15 Features, Optuna, @Champion)"]
    Visual --> Train
    Train -->|"Top-30 Packed Similarity +<br/>Fallbacks + Warm-Seed (5432)"| Lakebase["Lakebase Autoscaling<br/>Postgres 17 (5-min Scale-to-Zero)"]
    Bronze -->|"DBR 18 LTS (mgd-fleet.2xlarge x3)<br/>transformWithState + RocksDB<br/>Warm availableNow Loop"| Stream["Real-Time Stateful<br/>Carousel Stream"]
    Train -.->|"Top-30 Packed & Fallbacks"| Stream
    Stream -->|"Native format='postgresql'<br/>Transactional Upsert (5432)"| Lakebase
    Lakebase --> WebUI["Workspace-Private Dash WebUI<br/>(Databricks Apps, Gunicorn)"]
```

### Key Platform Highlights (Verified Live on AWS `dev`)
- **360-SKU Merchandising Catalog & Gemini Studio Thumbnails**: 20 subcategories (18 SKUs each) with full metadata (`unit_price_usd`, `price_category`, `target_gender`, `target_age_group`, `brand`, `product_description`) and 360 `256x256` `.webp` + `.svg` thumbnails (plus precomputed `product_image_embeddings.csv`) stored in Unity Catalog Managed Volume `gold.product_images`.
- **High-Throughput Databricks Zerobus Ingest (gRPC / Protobuf)**: Non-blocking `ZerobusSdk.create_stream()` running on a lightweight AWS Fleet single-node cluster (`md-fleet.xlarge`, Auto-AZ) for repeated **`10,000`-batch Markov-chain rounds** (`1,000` rounds = `10,000,000` batches / `50,000,000` events) with **`5s` pacing per batch** (`traffic_producer_batch_delay_ms = 5000`), per-batch durable flush (`traffic_producer_flush_every_batches = 1`, or `500`-event wire chunk coalescing when `batch_delay_ms = 0`), automatic workspace/metastore region discovery, and 30-minute gRPC stream rotation ahead of OAuth M2M token expiry (credentials resolved exclusively via Databricks SDK & Secret Scope `recommender-zerobus-<target>`).
- **Lakeflow Spark Declarative Pipelines (`pyspark.pipelines`)**: Watermark-deduplicated `silver.cleaned_user_events`, malformed-record isolation in `silver.quarantined_user_events`, and 90-day initial state seeding in `silver.user_initial_state_seed` on single-node `mgd-fleet.xlarge` (Graviton NVMe, Auto-AZ).
- **Visual Product Embeddings & Adaptive Exact/HNSW Retrieval**: 768-dimensional SigLIP embeddings with `image_sha256` incremental caching (`ml_features.product_image_embeddings`) and cosine similarity (`ml_features.product_visual_similarity`) feeding **Feature #15 (`visual_cosine_sim`)**.
- **MLflow 3 + `LGBMRanker` (`@Champion`)**: 15-feature LambdaRank model with Optuna HPO on AWS Graviton Fleet compute (`mgd-fleet.xlarge`, Auto-AZ), automatic parent workspace folder creation & UC OpenTelemetry tracing (`ml_traces`), TreeSHAP feature importance, holdout NDCG@10 & MAP@10 gating, `ModelSignature`, Unity Catalog Model Registry governance (`ml_models.lgbm_product_similarity_ranker@Champion`), and Lakebase Postgres warm-seeding over spoke VPC port `5432`.
- **Classic AWS Fleet Structured Streaming `transformWithState` -> Native Lakebase Sink**: DBR 18 LTS (`18.x-scala2.13`) with `mgd-fleet.xlarge` On-Demand driver + 3 `mgd-fleet.2xlarge` Graviton NVMe workers (`SPOT_WITH_FALLBACK` in `dev`, `ON_DEMAND` in `staging`/`prod`, Auto-AZ, RocksDB changelog checkpointing, warm `Trigger.AvailableNow()` polling loop by default with optional `--trigger-mode processing_time`), 4-tier recommendation cascade, 30m/cart/wishlist/90d exclusions, rank-delta badges (`NEW`, `+k`, `-k`), and native `format("postgresql")` Lakebase upserts over port `5432`.
- **Workspace-Private Databricks Apps WebUI (Gunicorn + Dash + Bootstrap)**: Strictly accessible to authenticated Databricks workspace users (`CAN_USE` scoped to `app_viewer_group`), featuring 3 user modes (`Live Active Feed`, `Random N Users`, `Pinned Specific Users`), smart watermark delta polling (`1s/2s/5s/Pause`), and dev-gated live test event dispatch.
- **Cost-Efficient AWS Graviton Fleet & Scale-to-Zero Defaults**: All job and pipeline clusters use AWS Fleet instance types (`mgd-fleet.xlarge`, `md-fleet.xlarge`, `mgd-fleet.2xlarge`) with `aws_attributes.zone_id: "auto"` (Auto-AZ) and `SPOT_WITH_FALLBACK` on multi-node workers (`first_on_demand: 1`), `recommender_realtime_carousel_stream` defaults to `PAUSED` in `dev` (`streaming_pause_status`), Lakebase Postgres autoscaling suspends after `300s` idle (`1 CU`), and all batch jobs use `max_retries: 0`.

---

## 2. Permissions, Security & DDL Inventory

Every required Unity Catalog DDL, Lakebase Postgres DDL, Databricks Secret Scope ACL, and Databricks Asset Bundle resource permission is codified in this repository:

| Layer | Source of Truth | What It Provisions & Grants |
|:---|:---|:---|
| **Unity Catalog Schemas, Tables & Grants** | [`src/python/modules/utils/metadata.py`](src/python/modules/utils/metadata.py) & [`sql/01_unity_catalog_ddls_and_grants.sql`](sql/01_unity_catalog_ddls_and_grants.sql) | Provisions all 6 schemas (`bronze`, `silver`, `gold`, `ml_features`, `ml_models`, `ml_traces`), Delta tables (Liquid Clustering, Change Data Feed), and explicit `USE CATALOG`, `USE SCHEMA`, `SELECT`, `MODIFY`, `CREATE TABLE`, `CREATE MODEL`, `READ VOLUME`, and `WRITE VOLUME` grants for both the deployment/Zerobus Service Principal and optional Databricks App Service Principal. |
| **Lakebase Postgres 17 Roles, DDLs & Grants** | [`src/python/modules/utils/lakebase_auth.py`](src/python/modules/utils/lakebase_auth.py), [`src/python/modules/utils/metadata.py`](src/python/modules/utils/metadata.py) & [`sql/02_lakebase_postgres_ddls_and_grants.sql`](sql/02_lakebase_postgres_ddls_and_grants.sql) | Idempotently provisions the Lakebase `SERVICE_PRINCIPAL` OAuth role (`LAKEBASE_OAUTH_V1`, `DATABRICKS_SUPERUSER`) for the deployment Service Principal during `bootstrap_catalog_and_backfill`, `train_similarity_and_ranker`, `run_realtime_carousel_stream`, and CI/CD ([`dpl-03-deploy.yml`](.github/workflows/dpl-03-deploy.yml)); creates `user_realtime_recommendations`, `user_recent_events_20`, `dim_users_online`, and `dim_products_online`, indexes, and Postgres 17 `GRANT USAGE ON SCHEMA public` + `GRANT SELECT ON TABLE ... TO PUBLIC` so the managed Databricks App Service Principal can query serving tables immediately. |
| **Zerobus OAuth Secret Scope** | [`scripts/provision_zerobus_secret_scope.py`](scripts/provision_zerobus_secret_scope.py) | Idempotently creates Databricks Secret Scope `recommender-zerobus-<target>`, stores `client_id` + `client_secret` (from environment variable or in-memory Databricks SDK OAuth minting — never written to disk or printed), and grants `READ` ACL to the Zerobus Service Principal. |
| **DAB Resource Permissions & App Bindings** | [`databricks.yml`](databricks.yml) | Declaratively binds `CAN_MANAGE` (`deploy_service_principal_id`) and `CAN_VIEW` (`app_viewer_group`) on the Lakeflow SDP pipeline and all 4 jobs; binds `CAN_USE` + Lakebase `CAN_CONNECT_AND_CREATE`, Volume `READ_VOLUME`, and Bronze `MODIFY` resources on `recommender_webui_app`. |

> [!IMPORTANT]
> **Zero Secret Leakage Guardrail**: Never commit plaintext Databricks OAuth secrets, PAT tokens, or AWS keys to any file. Pass credentials strictly via environment variables (`DATABRICKS_CLIENT_SECRET`, `ZEROBUS_CLIENT_SECRET`), GitHub Environment Secrets, or Databricks Secret Scopes.

---

## 3. Required User-Provided Configuration (IDs, URLs, Warehouse & Secrets)

This repository intentionally contains **zero hardcoded Service Principal IDs, Workspace URLs, SQL Warehouse IDs, Lakebase hostnames, AWS account IDs, or credentials**. Before validating, deploying, or running workflows, supply your workspace-specific values via environment variables (`BUNDLE_VAR_*`), CLI flags (`--var`), Databricks CLI profiles, Databricks Secret Scopes, or GitHub Environment Secrets.

### 3.1 Mandatory Values (Must Be Provided by the User)

| Setting | How to Provide | Purpose | Example / Format |
|:---|:---|:---|:---|
| **Databricks Workspace URL** | `databricks auth login --host ... --profile dev` (local) or GitHub Secret `DATABRICKS_HOST` (CI/CD) | Target AWS Databricks workspace host for CLI, bundle deploy, and Zerobus | `https://dbc-xxxxxxxx-xxxx.cloud.databricks.com` |
| **Deployment Service Principal Application UUID** | `export BUNDLE_VAR_deploy_service_principal_id="<uuid>"` or `--var="deploy_service_principal_id=<uuid>"` (CI: `DEPLOY_SERVICE_PRINCIPAL_ID` or `DATABRICKS_CLIENT_ID`) | **Required by `databricks.yml`** (no hardcoded default or name lookup). Used for job `run_as`, `CAN_MANAGE` permissions, UC grants, Lakebase SP Postgres role, and Zerobus ingest | `00000000-0000-0000-0000-000000000000` |
| **Service Principal OAuth M2M Client Secret** | `export ZEROBUS_CLIENT_SECRET="<secret>"` (or `--mint-new-secret` in Step 3); GitHub Secret `DATABRICKS_CLIENT_SECRET` (CI/CD) | Authenticates Zerobus Ingest (stored in Secret Scope `recommender-zerobus-<target>`) and headless CI/CD. **Never commit to any file** | Provided via env var / secret scope only |
| **Target Unity Catalog Name** | `BUNDLE_VAR_catalog` (defaults: `data_engineering_dev` in `dev`, `recommender_staging` in `staging`, `recommender_prod` in `prod`) | Existing Unity Catalog with an explicit **AWS S3 `MANAGED LOCATION`** (required by Zerobus Ingest). If creating from scratch via SQL, also provide `:catalog_s3_location` (`s3://<your-bucket>/...`) | `data_engineering_dev` / `<your-catalog>` |
| **Workspace Viewer Group** | `BUNDLE_VAR_app_viewer_group` (defaults: `users` in `dev`, `recommender_staging_users` in `staging`, `recommender_ops_users` in `prod`) | Databricks workspace group granted `CAN_USE` on `recommender-webui-<target>` and `CAN_VIEW` on jobs/SDP | `users` or `<your-workspace-group>` |

### 3.2 Optional / Auto-Discovered Overrides

These values default to `""` in [`databricks.yml`](databricks.yml) and are **auto-discovered at runtime via Databricks SDK** when omitted. Set them explicitly in `staging`/`prod` or restricted workspaces:

| Setting | How to Provide | Auto-Discovery Fallback | Example / Format |
|:---|:---|:---|:---|
| **Serverless SQL Warehouse ID** | `BUNDLE_VAR_trace_warehouse_id` (CI: `TRACE_WAREHOUSE_ID`) | `WorkspaceClient().warehouses.list()` picks a Serverless SQL Warehouse for MLflow 3 UC OpenTelemetry traces (`ml_traces`) | `0123456789abcdef` |
| **Zerobus Ingest gRPC Endpoint URL** | `BUNDLE_VAR_zerobus_server_endpoint` (CI: `ZEROBUS_SERVER_ENDPOINT`) | Composed from `WorkspaceClient().get_workspace_id()` + metastore AWS region | `https://<workspace-id>.zerobus.<aws-region>.cloud.databricks.com` |
| **AWS Region (Zerobus)** | `BUNDLE_VAR_zerobus_region` | Auto-discovered from `WorkspaceClient().metastores.summary().region` | `us-east-1`, `eu-central-1` |
| **Lakebase Postgres Hostname** | `BUNDLE_VAR_lakebase_host` (CI: `LAKEBASE_HOST`) | Auto-discovered from deployed Lakebase project `recommender-oltp-<target>` (`production` / `primary`) | `ep-<id>.database.<aws-region>.cloud.databricks.com` |
| **Databricks Account UUID** | GitHub Secret `DATABRICKS_ACCOUNT_ID` | Optional locally; recommended in CI/CD for account-level Lakebase/SP APIs | `<databricks-account-uuid>` |
| **Databricks App Managed SP ID** | `:app_sp_id` in [`sql/01_unity_catalog_ddls_and_grants.sql`](sql/01_unity_catalog_ddls_and_grants.sql) | Auto-created by Databricks Apps on first deploy and bound via `databricks.yml` `resources` | `<app-managed-sp-uuid>` |

### 3.3 Quick-Start Shell Template (Local Deployment)

```bash
# Required: authenticate Databricks CLI profile to your workspace URL
databricks auth login --host https://<your-workspace-host> --profile dev

# Required: supply your deployment Service Principal Application UUID
export BUNDLE_VAR_deploy_service_principal_id="<your-deploy-sp-application-uuid>"

# Optional overrides (omit to use defaults / runtime SDK auto-discovery)
# export BUNDLE_VAR_catalog="<your-uc-catalog-with-s3-managed-location>"
# export BUNDLE_VAR_trace_warehouse_id="<your-serverless-sql-warehouse-id>"
# export BUNDLE_VAR_zerobus_region="<your-aws-region>"
# export BUNDLE_VAR_zerobus_server_endpoint="https://<workspace-id>.zerobus.<aws-region>.cloud.databricks.com"
# export BUNDLE_VAR_lakebase_host="<your-lakebase-endpoint-hostname>"
# export BUNDLE_VAR_app_viewer_group="<your-workspace-group>"
```

---

## 4. Step-by-Step Deployment Guide

### Step 0 — Prerequisites

1. **Databricks Workspace on AWS** with Unity Catalog enabled and an existing target catalog configured with an explicit **AWS S3 `MANAGED LOCATION`** (required by Databricks Zerobus Ingest; e.g., `data_engineering_dev` in `dev`).
2. **AWS Hub-and-Spoke Networking with Egress Firewall** *(required if your Databricks AWS workspace uses a Hub-and-Spoke VPC topology with an egress firewall such as AWS Network Firewall)*:
   - **Allow outbound TCP port `5432` egress** (spoke VPC Security Group, NACL, and Hub firewall rules) so classic job and Structured Streaming clusters can write to Databricks Lakebase Postgres.
   - **Add the following wildcard FQDNs to your firewall FQDN whitelist** (replacing `<your-region>` with your AWS region, e.g., `eu-central-1` or `us-east-1`):
     ```json
     [
       ".database.<your-region>.cloud.databricks.com",
       ".zerobus.<your-region>.cloud.databricks.com"
     ]
     ```
     - `".database.<your-region>.cloud.databricks.com"` — enables Lakebase Postgres 17 connections (warm-seeding and native Structured Streaming sink).
     - `".zerobus.<your-region>.cloud.databricks.com"` — enables Databricks Zerobus gRPC Ingest traffic from the producer job and WebUI test-event trigger.
3. **Databricks Service Principal** (OAuth M2M Application UUID supplied via `BUNDLE_VAR_deploy_service_principal_id`) assigned to the workspace with catalog/schema privileges (or bootstrap grants applied by a metastore/catalog admin using [`sql/01_unity_catalog_ddls_and_grants.sql`](sql/01_unity_catalog_ddls_and_grants.sql)).
4. **Local Toolchain**:
   - Python `>= 3.11` (recommended `3.12`) and [`uv`](https://docs.astral.sh/uv/)
   - Eclipse Temurin **JDK 17** (for running local PySpark unit tests)
   - Modern **Databricks CLI** (`>= 0.240`) authenticated with a named profile (e.g. `dev`):
     ```bash
     databricks auth login --host https://<your-workspace-host> --profile dev
     ```

### Step 1 — Local Setup & Optional Asset Regeneration

```bash
# Install locked dependencies (add --extra vision only if running local SigLIP/FAISS inference)
uv sync --frozen --extra app --extra dev

# Verify code quality & tests before deploying
uv run pre-commit run --all-files
uv run pytest -v -n 4 --dist=loadgroup tests/
```

*(Optional — only needed if regenerating the 360-SKU studio thumbnails from scratch; pre-sliced thumbnails and precomputed embeddings CSV are already bundled under `assets/`.)*

```bash
uv run python scripts/generate_catalog_prompts.py
uv run python scripts/slice_product_grids.py
```

After `databricks bundle deploy` creates the `gold.product_images` Managed Volume, upload the bundled 360 `.webp`/`.svg` thumbnails and precomputed embeddings CSV explicitly to your target catalog's volume (replace `<your-catalog>` with your target catalog, e.g. `data_engineering_dev`, as the script's fallback default is `recommender_dev`):

```bash
uv run python scripts/upload_images_to_volume.py \
  --profile dev \
  --volume-path /Volumes/<your-catalog>/gold/product_images \
  --embeddings-csv assets/product_image_embeddings.csv
```

### Step 2 — Provision Unity Catalog Baseline Grants (First-Time / Greenfield Only)

If the deployment Service Principal does not yet have catalog-level permissions on your target catalog, run [`sql/01_unity_catalog_ddls_and_grants.sql`](sql/01_unity_catalog_ddls_and_grants.sql) once as a Catalog Owner / Workspace Admin (replacing `<CATALOG>`, `<DEPLOY_SERVICE_PRINCIPAL_ID>`, and optionally `<APP_SERVICE_PRINCIPAL_ID>`).

> **Greenfield note for `recommender_webui_app`**: `databricks.yml` binds `<catalog>.bronze.raw_user_events` as a Unity Catalog Table resource on `recommender_webui_app`. On a brand-new workspace where `bronze.raw_user_events` does not yet exist, either pre-create it with [`sql/01_unity_catalog_ddls_and_grants.sql`](sql/01_unity_catalog_ddls_and_grants.sql) before Step 4, **or** deploy the bundle (which provisions Lakebase, Volumes, SDP, and all 4 jobs), run `recommender_batch_bootstrap_and_train` once, and then re-run `databricks bundle deploy --target dev --profile dev` to create `recommender_webui_app`.

### Step 3 — Provision the Zerobus Databricks Secret Scope

Run the Databricks SDK provisioning script once per target environment (stores `client_id` and `client_secret` in `recommender-zerobus-<target>` and grants `READ` ACL to the Service Principal):

```bash
# Option A: Use an existing SP OAuth secret from your shell environment
export ZEROBUS_CLIENT_SECRET="<your-sp-oauth-secret>"
uv run python scripts/provision_zerobus_secret_scope.py \
  --profile dev \
  --scope recommender-zerobus-dev \
  --service-principal-id "<deploy-service-principal-id>"

# Option B: Mint a fresh OAuth M2M secret in-memory via Databricks SDK (never echoed to stdout)
uv run python scripts/provision_zerobus_secret_scope.py \
  --profile dev \
  --scope recommender-zerobus-dev \
  --service-principal-id "<deploy-service-principal-id>" \
  --mint-new-secret
```

### Step 4 — Validate & Deploy the Databricks Asset Bundle

```bash
# Required: provide your Service Principal Application UUID (no hardcoded SP ID in databricks.yml)
export BUNDLE_VAR_deploy_service_principal_id="<your-deploy-sp-application-uuid>"

# Optional: override runtime-discovered IDs/hosts if needed (see Section 3.2)
# export BUNDLE_VAR_trace_warehouse_id="<your-sql-warehouse-id>"
# export BUNDLE_VAR_zerobus_region="<your-aws-region>"
# export BUNDLE_VAR_zerobus_server_endpoint="https://<workspace-id>.zerobus.<region>.cloud.databricks.com"
# export BUNDLE_VAR_lakebase_host="<your-lakebase-endpoint-host>"

# Validate bundle manifest, variables, wheel packaging, and permissions
databricks bundle validate --target dev --profile dev

# Build the Python wheel and deploy Lakebase, UC Volumes, SDP, all 4 jobs, and App definition
databricks bundle deploy --target dev --profile dev
```

> **Lakebase Postgres Role Provisioning**: When a human admin deploys `recommender-oltp-<target>`, Lakebase auto-creates a Postgres role for the deployer while the jobs run as `deploy_service_principal_id`. `bootstrap_catalog_and_backfill`, `train_similarity_and_ranker`, `run_realtime_carousel_stream`, and CI/CD ([`dpl-03-deploy.yml`](.github/workflows/dpl-03-deploy.yml)) automatically check and create the missing `SERVICE_PRINCIPAL` (`LAKEBASE_OAUTH_V1`, `DATABRICKS_SUPERUSER`) role idempotently. If the job Service Principal lacks Lakebase project admin privileges in a restricted workspace, create the role once as a workspace admin:
> ```bash
> databricks postgres create-role projects/recommender-oltp-dev/branches/production \
>   --role-id deploy-service-principal --replace-existing --profile dev \
>   --json '{"spec": {"identity_type": "SERVICE_PRINCIPAL", "postgres_role": "<deploy-service-principal-id>", "auth_method": "LAKEBASE_OAUTH_V1", "membership_roles": ["DATABRICKS_SUPERUSER"]}}'
> ```

### Step 5 — Deploy Databricks App Source Code

```bash
databricks bundle run recommender_webui_app --target dev --profile dev
# Or deploy source directly via Databricks CLI:
databricks apps deploy recommender-webui-dev \
  --source-code-path ./src/apps/recommender_webui \
  --profile dev
```

*(Note: After the first App deployment creates the managed App Service Principal, grant it `SELECT` on Lakebase serving tables automatically via `train_similarity_and_ranker` or [`sql/02_lakebase_postgres_ddls_and_grants.sql`](sql/02_lakebase_postgres_ddls_and_grants.sql).)*

---

## 5. Exact Sequence of Jobs to Run

Execute the deployed workflows in the exact order below for a clean greenfield or refresh run:

| Order | Resource / Job Key | Purpose & Internal Task Sequence | Command (`dev`) |
|:---:|:---|:---|:---|
| **1** | `recommender_batch_bootstrap_and_train` | **End-to-End Batch Bootstrap & Training DAG** (runs 4 tasks automatically):<br>1a. `bootstrap_catalog_and_backfill`: Creates UC schemas/tables, ensures Lakebase Postgres SP role, syncs 360 thumbnails to Volume, grants Zerobus SP permissions, backfills 30d/90d historical events.<br>1b. `refresh_silver_sdp` (parallel): Executes Lakeflow SDP `recommender_silver_events_sdp` (`cleaned_user_events`, `quarantined_user_events`, `user_initial_state_seed`).<br>1c. `compute_visual_embeddings` (parallel): Loads SHA-256 cached 768-dim SigLIP embeddings & builds `product_visual_similarity`.<br>1d. `train_similarity_and_ranker`: Builds decayed similarity & bestseller tables, trains 15-feature MLflow 3 `LGBMRanker`, promotes `@Champion`, creates Lakebase serving tables/grants, and warm-seeds Lakebase Postgres. | `databricks bundle run recommender_batch_bootstrap_and_train --target dev --profile dev` |
| **2** *(Optional)* | `recommender_refresh_visual_embeddings` | **On-Demand Visual Refresh** (run only when product imagery changes without retraining the full batch workflow). | `databricks bundle run recommender_refresh_visual_embeddings --target dev --profile dev` |
| **3** | `recommender_realtime_carousel_stream` | **Start Continuous Stateful Streaming (`RocksDB -> Native Lakebase Sink`)**: Unpause in `dev` (since `dev` defaults to `PAUSED` to save cost) so it listens for incoming Zerobus events and updates `user_realtime_recommendations` & `user_recent_events_20` in real time. | `databricks bundle deploy --target dev --profile dev --var="streaming_pause_status=UNPAUSED"` *(or trigger/unpause from Jobs UI)* |
| **4** | `recommender_traffic_producer` | **Run On-Demand Zerobus Live Traffic Producer**: Runs repeated **`10,000`-batch Markov-chain rounds** (`1,000` rounds = `10,000,000` batches / `50,000,000` events) with a **`5s` sleep per batch** (`traffic_producer_batch_delay_ms = 5000`), per-batch durable flush (`traffic_producer_flush_every_batches = 1`), and automatic 30m OAuth stream rotation. | `databricks bundle run recommender_traffic_producer --target dev --profile dev` |
| **5** | `recommender-webui-dev` *(Databricks App)* | **Start & Open Workspace-Private Dash WebUI**: Inspect live active users, carousel rank-delta badges (`NEW`, `+k`, `-k`), product thumbnails, and Lakebase serving latency. | `databricks apps start recommender-webui-dev --profile dev` |
| **6** *(Cost Control)* | **Scale-to-Zero Shutdown** | **Pause Streaming & Stop Idle Compute** once testing/demo is complete so `dev` consumes \$0 idle compute (Lakebase auto-suspends after `300s`). | See Section 6 below |

### Quick Smoke-Test Override for Traffic Producer

To run a fast 1-round (`10,000`-batch / `50,000`-event) live verification instead of the default 1,000-round (`10,000,000`-batch) soak test:

```bash
databricks bundle deploy --target dev --profile dev --var="traffic_producer_num_batches=10000"
databricks bundle run recommender_traffic_producer --target dev --profile dev

# Restore the 10,000,000-batch (1,000 x 10,000 rounds) default afterward:
databricks bundle deploy --target dev --profile dev
```

---

## 6. Scale-to-Zero & Cost-Saving Operations (`dev`)

When finished observing live traffic in `dev`, shut down active compute cleanly:

```bash
# 1. Re-apply dev default (streaming_pause_status: PAUSED) to stop continuous streaming
databricks bundle deploy --target dev --profile dev

# 2. Stop the Databricks App compute (prevents idle app runtime charges)
databricks apps stop recommender-webui-dev --profile dev

# 3. Stop the Serverless SQL Warehouse if started
databricks warehouses stop <your-sql-warehouse-id> --profile dev

# 4. Lakebase Postgres autoscaling (1 CU) automatically suspends to zero after 300s idle.
```

---

## 7. CI/CD GitHub Actions Pipelines (`dev` Only)

GitHub Actions automation lives in [`.github/workflows/`](.github/workflows/README.md) and deploys **strictly to the `dev` environment**:

- **[`deploy-dev.yml`](.github/workflows/deploy-dev.yml)**: Runs pre-commit/security/complexity checks ([`dpl-01-precommit.yml`](.github/workflows/dpl-01-precommit.yml)) and parallel PySpark/MLflow/WebUI unit tests ([`dpl-02-test.yml`](.github/workflows/dpl-02-test.yml), $\ge 85\%$ branch coverage) on **every branch** (pushes, pull requests to `main`, and manual dispatches), and performs gated `dev` bundle validation & deployment ([`dpl-03-deploy.yml`](.github/workflows/dpl-03-deploy.yml)) **only on `main`**.

See **[`.github/workflows/README.md`](.github/workflows/README.md)** for workflow diagrams, required GitHub `dev` Environment Secrets (`DATABRICKS_HOST`, `DATABRICKS_CLIENT_ID`, `DATABRICKS_CLIENT_SECRET`), and optional Environment Variables (`DEPLOY_SERVICE_PRINCIPAL_ID`, `ZEROBUS_SERVER_ENDPOINT`, `TRACE_WAREHOUSE_ID`, `LAKEBASE_HOST`, `STREAMING_PAUSE_STATUS`).

---

## 8. Repository Structure

```text
07_real_time_recommender_project/
├── databricks.yml                           # Databricks Asset Bundle (Lakebase, Volumes, SDP, 4 Jobs, App, Permissions)
├── pyproject.toml                           # Python >=3.11 packaging, wheel entrypoints, Ruff/Mypy/Pytest config
├── sql/
│   ├── 01_unity_catalog_ddls_and_grants.sql # Reference UC schemas, Delta tables, and least-privilege GRANTs
│   └── 02_lakebase_postgres_ddls_and_grants.sql # Reference Lakebase Postgres 17 serving tables, indexes & PUBLIC read GRANTs
├── scripts/
│   ├── provision_zerobus_secret_scope.py    # Idempotent Databricks SDK Secret Scope + OAuth ACL provisioner
│   ├── generate_catalog_prompts.py          # 360-SKU catalog & 40 Gemini 3x3 grid prompt generator
│   ├── slice_product_grids.py               # 3x3 PNG grid slicer -> 256x256 WebP + SVG fallback
│   └── upload_images_to_volume.py           # UC Managed Volume image uploader
├── src/
│   ├── python/modules/                      # Pure functional PySpark, Zerobus, SigLIP, MLflow 3, Lakebase modules
│   ├── python/pipelines/                    # Wheel entrypoint scripts (bootstrap, SDP, visual, train, producer, stream)
│   └── apps/recommender_webui/              # Standalone workspace-private Dash + Gunicorn Databricks App
├── tests/                                   # Mirrored Pytest suites (unit, PySpark, MLflow, streaming, WebUI)
└── .github/workflows/                       # Dev-only CI/CD GitHub Actions pipelines + workflows README
```
