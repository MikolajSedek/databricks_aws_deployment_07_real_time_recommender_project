# Enterprise Real-Time E-Commerce Recommender on Databricks AWS

An end-to-end real-time recommendation platform built on **Databricks AWS** combining:
- **360-SKU Merchandising Catalog & Gemini Studio Thumbnails**: Deterministic 20-subcategory catalog where every product defines **price (`unit_price_usd`)**, **price category (`BUDGET` / `MID_RANGE` / `PREMIUM` / `LUXURY`)**, **gender & age categories (`target_gender`, `target_age_group`)**, **brand (`brand`)**, and a concise **short description (`product_description`)**, driving 40 Gemini 3×3 studio photography grids sliced into 360 `256×256` WebP thumbnails.
- **Databricks Zerobus Ingest (gRPC / Protobuf)** for brokerless real-time user event ingestion into Unity Catalog Managed Delta tables (`recommender_dev.bronze.raw_user_events`).
- **Lakeflow Spark Declarative Pipelines (`pyspark.pipelines`)** for watermark-deduplicated Silver events and 90-day initial state seeding.
- **Visual Product Embeddings & Adaptive Exact/HNSW Similarity (`SigLIP` pinned revision / UC Volume offline weights / `OpenCLIP` / optional AI Gateway with bounded retry & concurrency)** running on Serverless CPU with `image_sha256` incremental caching (*estimated* <\$0.02 inference compute/run, \$0 idle; excludes Serverless cold-start/install overhead) and `FAISS IndexFlatIP` / `IndexHNSWFlat` / $O(N)$ `np.partition` NumPy exact retrieval, powering **Feature #15 (`visual_cosine_sim`)** and cold-start candidate augmentation.
- **MLflow 3 + LightGBM Learning-to-Rank (`LGBMRanker`) + Spark Optuna + TreeSHAP** for time-decayed behavioral point similarity matrices (`product_to_product`, `subcategory_to_subcategory`, `category_to_category`, `category_subcategory_bestsellers`) with `visual_pairs_available` run telemetry and `@Champion` / `@Challenger` Unity Catalog Model Registry governance.
- **Structured Streaming `transformWithState` (`StatefulProcessor` + RocksDB)** on fixed-size AWS NVMe classic compute for 4-tier fallback carousel ranking, stateful 30m/cart/wishlist/90d exclusions, rank-delta tracking, and atomic multi-table upserts into **Databricks Lakebase Postgres**.
- **Workspace-Private Databricks Apps WebUI (Gunicorn + Dash + Bootstrap)** displaying full product metadata (brand, price, price category, gender/age, short description) across 3 user view modes (`Live Active Feed`, `Random N Users`, `Pinned Specific Users`), Smart Watermark Delta Polling (`1s/2s/5s/Pause`), inline rank-delta badges (`NEW`, `▲+k`, `▼-k`), and dev-gated live Zerobus test event triggers.

---

## Architecture Documentation

See **[ARCHITECTURE.md](ARCHITECTURE.md)** for the complete technical specification, diagrams, AWS compute/serverless matrix, 360-SKU property-driven Gemini 3×3 grid image pipeline, SHA-256 cached visual embeddings & adaptive Exact/HNSW similarity, MLflow 3 `LGBMRanker` point-in-time folds, RocksDB `transformWithState` design, and workspace-only security guardrails.

---

## Project Status

End-to-end modules, property-driven Gemini 3×3 studio catalog grids & 360 WebP thumbnails, visual embedding & similarity pipeline, MLflow 3 `LGBMRanker` training, Lakeflow SDP, Structured Streaming `transformWithState`, Lakebase serving, Dash WebUI, DAB workflows, and mirrored `pytest` suites are implemented and verified against [ARCHITECTURE.md](ARCHITECTURE.md).

---

## Quickstart Commands

```bash
# Install dependencies (Python >= 3.11; add --extra vision for local SigLIP/FAISS inference)
uv sync --extra app --extra dev

# Generate 360-SKU catalog manifest & 40 property-enriched Gemini 3x3 grid prompts
uv run python scripts/generate_catalog_prompts.py

# Slice Gemini 3x3 PNG grids -> 256x256 WebP thumbnails (with SVG fallback)
uv run python scripts/slice_product_grids.py

# Upload thumbnails to Unity Catalog Managed Volume
uv run python scripts/upload_images_to_volume.py --profile dev

# Run tests & quality checks
uv run pytest -v
uv run ruff check src/python src/apps tests scripts
uv run black --check --line-length=120 src/python src/apps tests scripts
uv run mypy src/python tests scripts

# Validate, deploy & run Databricks Asset Bundle workflows
databricks bundle validate --target dev
databricks bundle deploy --target dev
databricks bundle run recommender_batch_bootstrap_and_train --target dev
databricks bundle run recommender_refresh_visual_embeddings --target dev
```
