# Code Review Summary — Visual Embeddings & Adaptive Exact/HNSW ANN Integration

**Scope:** every file added or changed for the visual embedding / ANN similarity work.

| Area | Files |
|---|---|
| Source | `src/python/modules/features/visual_embeddings.py`, `src/python/pipelines/compute_visual_embeddings.py`, `src/python/modules/features/similarity_engineering.py`, `src/python/modules/training/ranker_datasets.py`, `src/python/pipelines/train_similarity_and_ranker.py`, `src/python/modules/utils/config.py`, `src/python/modules/utils/metadata.py` |
| Config | `databricks.yml`, `pyproject.toml` |
| Docs | `ARCHITECTURE.md`, `README.md` |
| Tests | `tests/modules/features/test_visual_embeddings.py`, plus updates to the config/metadata, similarity, ranker-dataset, SHAP and pipeline-entrypoint tests |

**Review method:** re-read the code, then re-ran the full suite with real `pytest-cov`. No source code was changed during this review; all findings below are open.

---

## 1. Verification results (re-run during this review)

| Check | Result |
|---|---|
| `pytest` (full suite, `-n 4 --dist=loadgroup`) | **84 / 84 passed** |
| `ruff check`, `black --check --line-length=120`, `mypy` (58 files) | Pass |
| `bandit -ll -ii` | Pass. 4 Low findings (B311 x3, B110 x1), all in files this work did not touch |
| `interrogate` | 97.3% docstring coverage (threshold 95%) |
| `yamllint databricks.yml` | Pass |
| `detect-secrets` on every new or changed file | 0 findings |
| **Real code coverage** (`pytest-cov`) | **85% total** |

> [!IMPORTANT]
> **Correction to my earlier report.** The "97.3%" I quoted came from `interrogate`, which measures *docstring* coverage. It is not test coverage. Real line coverage was not measured before this review.

Real coverage of the touched modules:

| Module | Cover | Uncovered lines |
|---|---|---|
| `visual_embeddings.py` | **80%** | 189-222 (`SiglipImageEncoder` load/encode), 245-277 (`OpenClipImageEncoder`), 286, 298-299, 306, 310, 327, 332, 432, 436, 518 |
| `compute_visual_embeddings.py` | 86% | 55-56, 63-66, 173-174, 213-236 (`_write_feature_table`, persistence, CLI `main`) |
| `similarity_engineering.py` | 99% | 412 |
| `ranker_datasets.py` | 95% | 44, 152-153, 248 |
| `train_similarity_and_ranker.py` | **54%** | 139-217: the whole `run_train_similarity_and_ranker` orchestrator, including the new `visual_sim_df` wiring |
| `config.py` / `metadata.py` | 100% / 94% | 23 |

---

## 2. Findings

Severity: **High** = fix before a production run, **Medium** = fix soon, **Low** = hardening or nice to have.

### Medium

**M1. The `AnalysisException` handler in `_read_optional_table` is too broad.**
- Files: `compute_visual_embeddings.py` and `train_similarity_and_ranker.py` (duplicated helper).
- I added it to make the local-Spark test pass, because the local `spark_catalog` rejects 3-part names. It swallows every `AnalysisException`, including real ones such as `PERMISSION_DENIED` or a missing catalog.
- In `compute_visual_embeddings` this silently causes a full re-embed.
- In `train_similarity_and_ranker` it silently trains **without** `visual_cosine_sim`. Feature #15 becomes constant 0.0 in training while a different feature set may be expected downstream.
- Fix: narrow the catch to the `REQUIRES_SINGLE_PART_NAMESPACE` error class (or inject `existing_embeddings_df` in tests), log a `loguru` warning on fallback, and move the helper into one shared module.

**M2. The training orchestrator's visual wiring has no test.**
- `run_train_similarity_and_ranker` (lines 139-217) is uncovered, so nothing proves `visual_sim_df` reaches `build_disjoint_ranking_folds` and `build_product_to_product_candidates` at the pipeline level.
- The module-level tests pass `visual_sim_df` directly. The pipeline glue is unverified.
- Fix: add a pipeline test with `mocker` patches on the fold builder and ranker, asserting `visual_sim_df` is forwarded, including the `None` case.

**M3. Real FAISS and the real SigLIP / OpenCLIP encoders are never exercised.**
- FAISS tests use a fake index (`mocker`), and `encode_images` / `_ensure_loaded` for SigLIP and OpenCLIP are uncovered (80% module coverage).
- Index-construction and search semantics (`IndexHNSWFlat(dim, M, METRIC_INNER_PRODUCT)`, `efSearch`) and HF API shapes are therefore unverified.
- `SiglipImageEncoder` calls `model.get_image_features(...)`. Newer `transformers` major versions have changed the return types of the `get_*_features` methods. The dependency `transformers>=4.46.0` has no upper bound.
- Fix:
  - add a `@pytest.mark.skipif` smoke test that runs when `faiss` is installed, comparing `IndexFlatIP` output with the NumPy path on random vectors;
  - mock `torch` / `transformers` via `mocker.patch("importlib.import_module")` to cover the loaders;
  - pin an upper bound on `transformers` and `torch` in the `vision` extra and in `databricks.yml`.

**M4. The Hugging Face weight download at runtime is a deployment risk.**
- `SiglipImageEncoder` calls `from_pretrained(<model id>)` on Serverless. That needs outbound access to the Hub, uses an unpinned revision, and is not reproducible.
- Under restricted egress policies it will fail at job time.
- Fix: pin `revision=` and stage the weights once in a UC Volume (`from_pretrained(<volume path>)`), or use the `databricks_ai_gateway` backend in locked-down workspaces.

### Low

**L1. The NumPy "chunked" fallback does not actually scale.**
- Visual neighbors: `numpy_chunked_ip` (N >= `ann_threshold`).
- It builds a Python list of N candidates per anchor and sorts it (O(N² log N) in interpreted Python).
- It works for 360 SKUs, but at the 50k threshold it would take hours.
- Fix: use `np.argpartition` per chunk (O(N) per row), then sort only the top-K. Rename or document the engine honestly.

**L2. `behavioral_pairs` is re-used three times in one Spark plan.**
- It feeds the count, the anti-join and the union in `build_product_to_product_candidates`, so the self-join is evaluated multiple times.
- `cache()` / `persist()` is not available on Serverless.
- Fix: restructure so the anti-join and counts derive from a single materialized stage, or write an intermediate Delta table and re-read it.

**L3. The AI Gateway encoder has no retry, backoff or batching.**
- `DatabricksAIGatewayImageEncoder.encode_images` makes one sequential `serving_endpoints.query` per image.
- It is fine for 360 images, but a transient 429/503 aborts the whole run.
- Fix: add bounded retry with jitter, and optionally a thread pool with a concurrency cap.

**L4. Clustering retention on overwrite is unverified.**
- `_write_feature_table` uses `mode("overwrite")` plus `overwriteSchema=true` on tables defined with `CLUSTER BY`.
- Confirm in a real workspace that Liquid Clustering survives, or drop `overwriteSchema`. Other writers in the repo do not use it.

**L5. The two output tables are written non-atomically.**
- `product_image_embeddings` is overwritten first, then `product_visual_similarity`.
- A failure in between leaves them inconsistent until the next run. The job is idempotent, so a re-run self-heals.
- Optionally write the similarity table first from the in-memory result, or document this behavior.

**L6. The train pipeline reads the embeddings table lazily.**
- `merged_embeddings_df` is derived from `existing_df`, which is lazily read from the same Delta table that is then overwritten.
- Delta's snapshot isolation makes this work, but it is a subtle pattern. Consider materializing before the write.

**L7. Design caveat for cold-start augmentation.**
- Visual-only candidates have all behavioral features at 0 and almost always get label 0, so the ranker learns that visual similarity alone is a weak positive.
- That is acceptable, but it limits how much the ranker can lift cold-start items.
- The "100% leakage-free" statement in `ranker_datasets.py` is accurate only in the sense that image features are time-invariant. It is not a statistical guarantee. Soften the wording.

**L8. Default behavior with SVG-only thumbnails.**
- Until WebP rasters are uploaded, `product_visual_similarity` is empty and `visual_cosine_sim` is constant 0.0.
- LightGBM tolerates this. A log warning already exists. Consider surfacing the count in the MLflow run as a tag or metric (`visual_pairs_available`).

**L9. Documentation figures are estimates, not measurements.**
- `ARCHITECTURE.md` quotes "<2 ms", "<$0.02 / full run" and "0 s on unchanged catalogs".
- No timing was measured. The cost figure also ignores `torch` environment install time and model download time on Serverless, which likely dominate.
- Fix: label them "estimated" or replace them with a measured job-run result.

### Test-standard deviations (`GEMINI.md` §4)

**T1. Inline test data in test bodies.**
- The rule is that test inputs must come from fixtures, never be built inline.
- `test_run_compute_visual_embeddings_caches_unchanged_and_handles_svg_only` builds images and `spark.createDataFrame([...])` inline.
- `test_visual_similarity_joins_feature_and_augments_cold_start_anchor` and `test_build_disjoint_ranking_folds_produces_three_temporal_splits` build `VisualSimilarityPair` lists inline.
- The `_FakeFaissIndex` class is defined inside a test.
- Fix: move these into fixtures in the test module or in `conftest.py`.

**T2. Multiple scenarios in one test.**
- The pipeline test covers first run, cache hit and SVG-only in one function.
- Fix: split it into three tests, or parametrize it over scenarios with `ids=[...]`.

**T3. Test file mirroring.**
- The `compute_visual_embeddings` end-to-end test lives in `tests/pipelines/test_pipeline_entrypoints.py`.
- A dedicated `tests/pipelines/test_compute_visual_embeddings.py` would be easier to find.

**T4. Unregistered pytest mark.**
- `@pytest.mark.mlflow` raises `PytestUnknownMarkWarning`. This is pre-existing, so register the mark under `[tool.pytest.ini_options] markers`.

---

## 3. What was verified as correct

- **Stage-1 score weights** (0.40 + 0.18 + 0.12 + 0.10 + 0.10 + 0.10) sum to exactly 1.0, so the visual term is bounded by 0.10.
- **SHA-256 cache invalidation** correctly handles all four cases:
  - New and changed images are re-embedded.
  - Unchanged images are reused.
  - A model-name change invalidates the whole cache (`existing_hashes` filters on `model_name`).
  - Removed products drop out of the merged result.
- **SVG placeholders** are never embedded.
- **Self-match exclusion and deterministic tie-break** (`candidate_product_id ASC`) hold on both the NumPy and FAISS paths.
- **15-feature contract** is consistent across `config.py`, `ranker_datasets.py`, candidate columns, the SHAP test and the leakage-guard tests.
- **Security guardrails:**
  - No secrets, tokens or keys in any new or changed file.
  - The AI Gateway encoder authenticates through runtime `WorkspaceClient()` only.
  - `databricks.yml` keeps the explanatory Service Principal ID comment.
  - The `visual_ai_gateway_endpoint` default of `""` becomes `None` through `or None`, so an empty endpoint with the gateway backend fails fast with a clear error.
- **DAB wiring:** `compute_visual_embeddings` runs in parallel with `refresh_silver_sdp` and gates `train_similarity_and_ranker`. The vision environment is isolated from the training environment, so `torch` and `transformers` do not bloat the training task.

---

## 4. Suggested fix order

1. **M1 + M2**: narrow the exception handler, share the helper, add the orchestrator wiring test.
2. **M4 + M3**: pin and stage model weights, pin the dependency upper bounds, add the FAISS-installed smoke test.
3. **T1 + T2**: bring the tests in line with `GEMINI.md`.
4. **L1 + L2**: only if the catalog is expected to grow well beyond ~360 SKUs.
5. **L9**: replace the estimated figures with one measured Serverless run.
