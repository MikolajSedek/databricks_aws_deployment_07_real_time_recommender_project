# Deployment Verification Checklist for Genie Code CLI

Use this checklist during interactive `genie` sessions to systematically certify a deployment.

---

## Phase 1: Pre-Flight & Workspace Checks
- [ ] Active CLI profile authenticated with valid OAuth U2M token (`databricks auth token`).
- [ ] Bundle manifests pass validation (`databricks bundle validate -t <target>`).
- [ ] Target Unity Catalog and schemas exist and service principal / user has `USE CATALOG` and `USE SCHEMA`.
- [ ] Volumes created: `/Volumes/<catalog>/gold/product_images` and `/Volumes/<catalog>/silver/streaming_checkpoints`.

---

## Phase 2: Pipeline & Workflow Execution
- [ ] Bootstrap pipeline `bootstrap_catalog_and_backfill` ran with exit code 0.
- [ ] Lakeflow pipeline `recommender_silver_events_sdp` started without schema mismatch.
- [ ] Training workflow `train_similarity_and_ranker` completed Optuna HPO trials.
- [ ] Model candidate registered and promoted to `@Champion` in Unity Catalog.

---

## Phase 3: Data Completeness Audits
- [ ] **Catalog Dimensions**: `SELECT COUNT(*) FROM <catalog>.gold.dim_products` equals expected 360 rows.
- [ ] **Personas**: `SELECT COUNT(*) FROM <catalog>.gold.dim_users` equals expected 2,000 rows.
- [ ] **Image Cache**: `SELECT COUNT(*) FROM <catalog>.ml_features.product_image_embeddings` equals 360 rows.
- [ ] **Visual Similarity**: `SELECT COUNT(*) FROM <catalog>.ml_features.product_visual_similarity` equals 10,800 rows (30 per SKU).
- [ ] **P2P Candidates**: `SELECT COUNT(*) FROM <catalog>.ml_features.product_to_product_similarity` equals 10,800 rows.
- [ ] **Packed Serving Table**: `SELECT COUNT(*) FROM <catalog>.ml_features.product_to_product_top30_packed` equals 360 rows with non-empty candidate arrays.
- [ ] **Quarantine Check**: `SELECT COUNT(*) FROM <catalog>.silver.quarantined_user_events` reviewed for abnormal spikes.

---

## Phase 4: Operational Serving Verification
- [ ] Databricks App `recommender_webui` in `RUNNING` state.
- [ ] Lakebase Postgres database online with synced tables populated.
- [ ] Point-in-time point lookups (`fetch_user_snapshots`) returning 10-item carousels in <5ms.
- [ ] Zerobus event test dispatch endpoint successfully acknowledged (`ack_ms < 50ms`).
