# Project Instructions for Genie Code CLI (`AGENTS.md`)

This file guides Genie Code CLI (`genie`) when inspecting and verifying deployment results and data completeness for the Databricks Lakehouse Recommender project.

---

## 1. Environment & Target Catalogs
- **Active Workspace Profile**: Use Databricks CLI profile matching `RECOMMENDER_PROFILE` (default `DEFAULT`).
- **Unity Catalog Name**: `recommender_dev` (dev), `recommender_staging` (staging), `recommender_prod` (prod).
- **Target Schemas**:
  - `bronze`: Ingested streaming events (`raw_user_events`).
  - `silver`: Cleaned events (`cleaned_user_events`), quarantine (`quarantined_user_events`), seeds (`user_initial_state_seed`).
  - `gold`: Dimension tables (`dim_products`, `dim_users`).
  - `ml_features`: Feature Store tables (`product_image_embeddings`, `product_visual_similarity`, `product_to_product_similarity`, `product_to_product_top30_packed`, `category_subcategory_bestsellers`).
  - `ml_models`: Model Registry (`lgbm_product_similarity_ranker`).
  - `ml_traces`: OpenTelemetry span tables.

---

## 2. Completeness Verification Contracts

When asked to verify completeness, assert the following invariants:

| Object FQN | Expected Cardinality | Key Integrity Assertions |
| :--- | :--- | :--- |
| `gold.dim_products` | Exactly 360 rows | Exactly 20 subcategories (18 SKUs each). Zero null `product_id`, `product_name`, or `category`. Non-empty `image_volume_path`. |
| `gold.dim_users` | Exactly 2,000 rows | Zero null `user_id`, valid `gender` and `age_group` distributions. |
| `ml_features.product_image_embeddings` | Exactly 360 rows | `embedding_dim` is 768 (or 128 for fallback). Zero null `embedding` arrays. Hex SHA-256 length == 64. |
| `ml_features.product_to_product_similarity` | Exactly 10,800 rows | Exactly 30 candidate rows per anchor `product_id`. `visual_cosine_sim` between -1.0 and 1.0. |
| `ml_features.product_to_product_top30_packed` | Exactly 360 rows | Each row contains an array of 30 packed candidate structs sorted by score descending. |
| `ml_features.category_subcategory_bestsellers` | Exactly 360 rows | Ranked 1..18 within each subcategory. Non-negative `bestseller_score`. |

---

## 3. Deployment Health Checks

1. **Databricks Asset Bundle (DAB)**:
   - Command: `databricks bundle validate -t dev` must report `Validation OK`.
   - Command: `databricks bundle summary -t dev` must list jobs, pipelines, and apps without orphan resources.
2. **Lakeflow Declarative Pipeline (`recommender_silver_events_sdp`)**:
   - Status must be `RUNNING` or `COMPLETED`.
   - Quarantine table (`silver.quarantined_user_events`) must have 0 false-positive quarantine events for known catalog SKUs.
3. **MLflow 3 Model Governance**:
   - Model `recommender_dev.ml_models.lgbm_product_similarity_ranker` must have active alias `@Champion`.
   - Holdout evaluation: `val_ndcg_at_10 >= 0.45` and `test_map_at_10 >= 0.35`.
4. **Databricks App (`recommender_webui`)**:
   - Status must be `RUNNING`.
   - App must successfully respond to HTTP health checks on `/` or `/api/health`.
