---
name: databricks-genie-code-cli
description: "Authoritative skill for using Genie Code CLI (genie) to inspect and verify Databricks deployment results, assert data and pipeline completeness, validate Unity Catalog tables and models, check Databricks Apps and serving endpoints, and automate post-deployment verification on Windows, macOS, and Linux."
compatibility: "Databricks CLI (>= 1.0.0), Genie Code CLI (genie >= 0.5.1), Windows PowerShell, Unity Catalog, Databricks Asset Bundles"
metadata:
  version: "1.0.0"
category: "CI/CD, Monitoring & Quality Assurance"
tags:
  - genie-code-cli
  - genie
  - deployment-verification
  - completeness-check
  - unity-catalog
  - databricks-apps
  - data-quality
  - windows-cli
---

# Genie Code CLI (`genie`) — Deployment Verification & Completeness Checking

This skill provides comprehensive instructions for installing, configuring, and leveraging **Genie Code CLI** (`genie`) as a terminal-native coding agent to inspect Databricks deployment results, verify pipeline execution health, and assert data completeness across Unity Catalog tables, Feature Stores, MLflow models, and Databricks Apps.

---

## 1. Overview & Architecture

### What is Genie Code CLI?
**Genie Code CLI** (`genie`) is a terminal-based AI coding assistant tuned specifically for data and AI workloads on Databricks. Unlike general-purpose agents, it is preconfigured to:
1. **Access Local Project Files**: Read, edit, and lint files in your local project workspace (such as `databricks.yml`, Python pipelines, SQL DDLs, and Dash/FastAPI code).
2. **Query Unity Catalog via Genie**: Automatically discover, explore, and query tables, schemas, and metric views using Databricks Genie One without requiring manual schema browsing or ad-hoc discovery queries.
3. **Run Governed Workspace Operations**: Execute Databricks CLI commands under your own Databricks OAuth User-to-Machine (U2M) identity (`databricks auth login`), adhering strictly to Unity Catalog permissions and row/column access policies.
4. **Zero Separate Model Subscription**: Uses Databricks-provided foundation models billed to your Databricks account through Unity Gateway (`system.billing.usage` with `usage_metadata.genie.surface = 'GENIE_CODE_CLI'`).

### Dual-Agent Architecture
```
┌─────────────────────────────────────────────────────────────┐
│                 Local Terminal / IDE                        │
│                                                             │
│   ┌─────────────────────────────────────────────────────┐   │
│   │              Genie Code CLI (`genie`)               │   │
│   │  - Reads local repo (`databricks.yml`, code, tests) │   │
│   │  - Guided by `AGENTS.md` project instructions       │   │
│   │  - Manages session history & conversation state     │   │
│   └──────────────────────┬──────────────────────────────┘   │
│                          │                                  │
│        Local Commands    │ Databricks CLI & Genie Engine    │
│        & File Edits      │ (OAuth U2M via Databricks Profile)│
└──────────────────────────┼──────────────────────────────────┘
                           ▼
┌─────────────────────────────────────────────────────────────┐
│               Databricks Intelligence Platform              │
│                                                             │
│   ┌──────────────────────┐      ┌────────────────────────┐  │
│   │   Unity Catalog      │      │   Compute & Serving    │  │
│   │  - Bronze / Silver   │      │  - Lakeflow Pipelines  │  │
│   │  - Gold / DWH Tables │      │  - Model Serving       │  │
│   │  - Feature Tables    │      │  - Databricks Apps     │  │
│   │  - MLflow 3 Models   │      │  - Lakebase Postgres   │  │
│   └──────────────────────┘      └────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

---

## 2. Installation & Setup

### Prerequisites
- **Databricks CLI (>= 1.0.0)** installed and authenticated.
- **Unity Catalog** enabled on the target workspace.
- **Partner-powered AI features** enabled for both the Databricks account and workspace.
- An authenticated Databricks CLI profile (`databricks auth login --profile <profile-name>`).

### Installation on Windows (PowerShell)
On Windows (Windows 10/11, Windows Terminal, PowerShell 7+, or IDE terminals like PyCharm/VS Code/Cursor):

```powershell
powershell -ExecutionPolicy Bypass -c "irm https://github.com/databricks/genie-code-cli/releases/latest/download/install.ps1 | iex"
```

### Installation on macOS / Linux
```bash
curl -fsSL https://github.com/databricks/genie-code-cli/releases/latest/download/install.sh | bash
```

### Verification
```powershell
genie --version
```

### Windows Isolation & Execution Containers (MXC)
On Windows 11 devices, Genie Code CLI (version 0.5.1+) uses **Microsoft Execution Containers (MXC)** by default to isolate local commands without requiring administrator privileges. If MXC is restricted by enterprise group policies or network configurations, it falls back to the Windows Sandbox or read-only mode.

To configure or disable MXC preference, edit `%USERPROFILE%\.genie\config.toml`:
```toml
[features]
prefer_mxc = false
```

### Starting Genie Code CLI
Navigate to your project root and start the interactive terminal session:
```powershell
cd C:\Users\username\PycharmProjects\my-project
genie
```
When prompted:
1. Select your configured Databricks CLI profile (e.g. `DEFAULT` or `recommender_dev`).
2. Confirm that you trust the contents of the workspace directory.

---

## 3. Project Instructions via `AGENTS.md`

Genie Code CLI automatically reads `AGENTS.md` located at the root of your project directory when launching. Use this file to define your deployment environment contracts, catalog namespaces, expected row counts, primary keys, and verification checklists.

### Recommended `AGENTS.md` Structure for Deployment Verification
```markdown
# Project Instructions for Genie Code CLI

## Target Environment
- Active Catalog: `recommender_dev`
- Schemas: `bronze`, `silver`, `gold`, `ml_features`, `ml_models`, `ml_traces`
- Databricks Asset Bundle: `recommender_dev`

## Expected Data Invariants (Completeness Baseline)
- `dim_products`: Exactly 360 rows, 20 subcategories (18 SKUs each), zero null `product_id`.
- `dim_users`: Exactly 2,000 persona rows, zero null `user_id`.
- `product_image_embeddings`: Exactly 360 rows, embedding dimension = 768 (or 128 for fallback), zero null vectors.
- `product_to_product_similarity`: Exactly 30 candidate pairs per anchor SKU (10,800 rows total).
- `product_to_product_top30_packed`: Exactly 360 rows, each with an array of 30 packed candidate structs.
- `cleaned_user_events`: Zero invalid timestamps, zero negative unit prices, valid `event_type` enum.

## Model Governance Invariants
- Registered Model: `recommender_dev.ml_models.lgbm_product_similarity_ranker`
- Required Active Alias: `@Champion`
- Acceptance Gate: Holdout NDCG@10 >= 0.45, MAP@10 >= 0.35.

## Deployment Assets
- Lakeflow Pipeline: `recommender_silver_events_sdp`
- Training Workflow: `train_similarity_and_ranker`
- Databricks App: `recommender_webui` (state must be RUNNING)
```

---

## 4. Checking Deployment Results with Genie Code CLI

Once deployed (e.g. via `databricks bundle deploy -t dev` or CI/CD pipelines), start `genie` in the terminal to inspect and verify the deployment state using conversational prompts.

### 4.1. Verifying Databricks Asset Bundle (DAB) Resources
Prompt Genie Code CLI to verify the existence and state of all bundle-declared resources:

> **User Prompt to Genie**:
> *"Check if all resources declared in `databricks.yml` were successfully deployed to the `recommender_dev` target. List the IDs and states of the jobs, pipelines, and apps."*

Genie Code CLI will execute `databricks bundle summary` or inspect workspace resource endpoints and report:
- Active Job IDs and next scheduled runs.
- Lakeflow Spark Declarative Pipeline IDs and health status.
- Registered Databricks Apps endpoints and deployment status.

### 4.2. Verifying Lakeflow Spark Declarative Pipelines (SDP)
Check the runtime status, cluster assignment, and latest execution of your streaming/batch pipelines:

> **User Prompt to Genie**:
> *"Show me the status of the Lakeflow pipeline `recommender_silver_events_sdp`. What was the outcome of the latest update? Did any tables fail to materialize?"*

Genie queries the pipeline event log via Databricks CLI / Genie One:
- Confirms state: `COMPLETED` / `RUNNING`.
- Inspects table update records for `quarantined_user_events`, `cleaned_user_events`, and `user_initial_state_seed`.
- Summarizes any schema validation errors or compute initialization warnings.

### 4.3. Verifying Databricks Apps Operational Serving
Check whether your deployed web UI or API backend is healthy and bound to the required resources:

> **User Prompt to Genie**:
> *"Is the Databricks App `recommender_webui` currently in RUNNING state? Check if its SQL warehouse and Lakebase database resource bindings resolved without errors."*

Genie calls `databricks apps get recommender_webui` to verify:
- `status.state`: `RUNNING`
- `active_deployment.deployment_id`: non-empty
- `active_deployment.status`: `SUCCEEDED`
- Application URL accessibility.

### 4.4. Verifying Unity Catalog Model Registry & Governance Aliases
Verify model registration, schema signature, and champion/challenger promotions:

> **User Prompt to Genie**:
> *"Inspect the registered model `recommender_dev.ml_models.lgbm_product_similarity_ranker`. Which model version is currently assigned the `@Champion` alias? Does it have a valid ModelSignature and input example?"*

Genie inspects Unity Catalog model metadata:
- Checks version tagged `@Champion`.
- Confirms holdout metrics: `val_ndcg_at_10`, `test_ndcg_at_10`, `test_map_at_10`.
- Validates the 15-column input feature schema.

---

## 5. Verifying Results Completeness & Data Quality

Deployment is incomplete until the data tables contain expected volumes, adhere to schemas, and satisfy relational integrity. Genie Code CLI excels at validating data completeness directly against Unity Catalog.

### 5.1. Table Row Count & Partition Completeness
Assert that tables populated during bootstrap and backfill meet the expected baseline counts:

> **User Prompt to Genie**:
> *"Verify the row counts across `recommender_dev.gold.dim_products`, `dim_users`, `ml_features.product_image_embeddings`, and `ml_features.product_to_product_similarity`. Are there any missing SKUs or subcategories?"*

Genie translates this into optimized SQL and executes it via Genie One:
```sql
SELECT 
    'dim_products' AS table_name, COUNT(*) AS row_count, 360 AS expected_count
FROM recommender_dev.gold.dim_products
UNION ALL
SELECT 
    'dim_users', COUNT(*), 2000
FROM recommender_dev.gold.dim_users
UNION ALL
SELECT 
    'product_image_embeddings', COUNT(*), 360
FROM recommender_dev.ml_features.product_image_embeddings
UNION ALL
SELECT 
    'product_to_product_similarity', COUNT(*), 10800
FROM recommender_dev.ml_features.product_to_product_similarity;
```

### 5.2. Quarantine & Dead-Letter Completeness
Ensure that malformed records were properly segregated into Silver quarantine without pipeline interruption:

> **User Prompt to Genie**:
> *"Check `recommender_dev.silver.quarantined_user_events`. How many records were quarantined, and what are the top error reasons? Did any valid product IDs end up in quarantine?"*

Genie verifies:
- Error code breakdown (`UNKNOWN_SKU`, `NEGATIVE_PRICE`, `CORRUPTED_JSON`).
- Confirms zero false-positive quarantine events for legitimate SKUs (`PRD-001` through `PRD-360`).

### 5.3. Feature Store & Embedding Completeness
Verify vector dimensions, normalization, and absence of nulls in Feature Store tables:

> **User Prompt to Genie**:
> *"Verify data integrity in `recommender_dev.ml_features.product_image_embeddings`: Check that embedding_dim is 768 for all rows, there are no null embeddings, and the image_sha256 matches all 360 products."*

Genie validates:
- `ARRAY_SIZE(embedding)` consistency across all 360 rows.
- Zero null or zero-magnitude vectors.
- Exact 1:1 join coverage against `dim_products`.

### 5.4. Top-30 Packed Candidate Completeness
Verify Stage-1 and Stage-2 candidate list packing for online serving:

> **User Prompt to Genie**:
> *"Verify `recommender_dev.ml_features.product_to_product_top30_packed`. Does every product have exactly 30 packed candidate items? Are all candidates sorted in descending order of score?"*

Genie checks:
- `CARDINALITY(top30_candidates) = 30` for all 360 rows.
- Scores monotonically decreasing within each packed array.

### 5.5. Real-Time Stream & Watermark Completeness
Verify that the streaming cascade is maintaining fresh recommendations and user event watermarks:

> **User Prompt to Genie**:
> *"Check Lakebase tables `user_realtime_recommendations` and `user_recent_events_20`. What is the latest updated_at timestamp? Are any users missing their 10-item carousel?"*

Genie connects or inspects synced tables:
- Confirms 10 recommendations per user with non-null rank deltas.
- Checks event count distribution in the rolling 20-event buffer.

---

## 6. Connecting MCP Servers in Genie Code CLI

You can extend Genie Code CLI with external Model Context Protocol (MCP) servers to give it specialized tool capabilities during verification.

### Connecting Databricks Managed Genie One MCP
To give Genie Code CLI access to the full managed Genie One tool:

1. Obtain a temporary access token:
   ```bash
   export DATABRICKS_MCP_TOKEN=$(databricks auth token --profile <profile-name> | jq -r .access_token)
   ```
2. Connect the MCP server:
   ```bash
   genie mcp add genie_one \
     --url "https://<workspace-host>/ai-gateway/mcp-services/system.ai.genie_one_mcp" \
     --bearer-token-env-var DATABRICKS_MCP_TOKEN
   ```
3. Verify connection:
   Launch `genie` and run `/mcp` inside the interactive session.

### Connecting MLflow 3 MCP Server (`mlflow-mcp`)
To enable Genie Code CLI to inspect MLflow 3 experiment traces and span trees:

```bash
genie mcp add mlflow-mcp -- uv run mlflow mcp run
```

> [!CAUTION]
> **Strict Prohibition on Credential Leakage**: Never write plaintext tokens or secrets into command line arguments or configuration files. Always pass environment variable names using `--bearer-token-env-var`.

---

## 7. Session Control & Essential Commands

### In-Session Slash Commands
While running `genie`, use these built-in slash commands:

| Command | Description |
| :--- | :--- |
| `/resume` | List and resume a previous conversation session. |
| `/mcp` | List all connected MCP servers and inspect their active tools. |
| `/import` | Import settings, skills, and configurations from Cursor or Claude Code. |
| `/help` | Display interactive help, keyboard shortcuts, and agent capabilities. |

### Terminal CLI Commands

| Command | Description |
| :--- | :--- |
| `genie` | Start a new Genie Code CLI conversation in the current directory. |
| `genie resume` | Choose and resume a previous conversation from an interactive picker. |
| `genie resume --last` | Immediately resume the most recent conversation session. |
| `genie update` | Check for and install the latest version of Genie Code CLI. |
| `genie mcp add <name> ...` | Add a local or remote MCP server to Genie Code CLI. |

---

## 8. Complete Post-Deployment Verification Playbook

Follow this standard procedure to verify any deployment:

```powershell
# Step 1: Open project directory in PowerShell / Windows Terminal
cd C:\Users\username\PycharmProjects\07_real_time_recommender_project

# Step 2: Validate and deploy Databricks Asset Bundle
databricks bundle validate -t dev
databricks bundle deploy -t dev

# Step 3: Launch Genie Code CLI
genie
```

### Verification Dialogue Sequence
Once `genie` starts, run through these prompts:

1. **Verify Infrastructure & Assets**:
   > *"Run a pre-flight deployment check on bundle `recommender_dev`. Confirm that jobs, pipelines, and the `recommender_webui` app exist in the workspace and report their status."*

2. **Trigger & Monitor Pipeline**:
   > *"Trigger an update on pipeline `recommender_silver_events_sdp` and monitor until complete. Report any failed flows or expectation violations."*

3. **Verify Data Completeness**:
   > *"Run a completeness audit on catalog `recommender_dev`: check row counts in `dim_products` (expected: 360), `dim_users` (expected: 2000), `product_image_embeddings` (expected: 360 with dim 768), and `product_to_product_similarity` (expected: 10800). Summarize any discrepancy."*

4. **Verify Model Promotion**:
   > *"Check `recommender_dev.ml_models.lgbm_product_similarity_ranker`. Verify that the `@Champion` alias is assigned to the latest version and that its holdout NDCG@10 meets the 0.45 gate."*

5. **Verify Databricks App Health**:
   > *"Query the health endpoint of Databricks App `recommender_webui`. Confirm that it can read live recommendations from Lakebase and load product thumbnails from `/Volumes/recommender_dev/gold/product_images`."*
