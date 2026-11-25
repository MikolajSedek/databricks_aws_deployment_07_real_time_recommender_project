# Code Review Summary — Real-Time Recommender (Project 07)

| | |
| :--- | :--- |
| **Date** | 2026-11-25 |
| **Reviewer role** | Senior software engineer (PySpark / Python / Databricks) |
| **Standards applied** | [REVIEW_STANDARDS.md](REVIEW_STANDARDS.md) |
| **Scope** | `src/python`, `src/apps`, `scripts`, `notebooks`, `tests`, `databricks.yml`, `pyproject.toml`. Extra depth on [generate_catalog_prompts.py](scripts/generate_catalog_prompts.py) and [catalog_generator.py](src/python/modules/ingestion/catalog_generator.py). |
| **Method** | Static read-through. Nothing was deployed or executed against Databricks for this review. |
| **Baseline (previous gate run)** | 62 pytest tests pass; ruff, black (120), mypy (55 files), bandit and yamllint clean; interrogate docstring coverage 96.5 %. |

> [!IMPORTANT]
> **Honesty notes.** (1) The 96.5 % is *docstring* coverage; **line/branch test coverage has never been measured**. (2) Items tagged `verify` are inferred from code or docs and need confirmation on a real workspace. (3) Some files were only partially read (`zerobus_producer.py`, `lgbm_similarity_experiment.py`, `train_similarity_and_ranker.py`, `app.py`, `image_grid_slicer.py`). Findings there are limited to what was read.

---

## 1. Executive Summary

**Verdict: *Approve for dev / local use. Do not promote to prod until the P0 items below are fixed.***

The architecture is sound and the code is clean and tested at unit level. Strengths are pure functional PySpark, deterministic data generation, a fail-closed auth middleware and a private-by-design app. The risks are mostly operational: non-idempotent or destructive writes, silent fallbacks, dev literals leaking into the prod target, and an app deployment layout that probably cannot import its own backend dependencies.

| Severity | Count |
| :--- | :---: |
| Blocker | 0 |
| High | 11 |
| Medium | 22 |
| Low / Nit | 13 |

*(No secret leaks were found in the files reviewed. The only SP id is the zero-GUID placeholder, which carries the required comment.)*

### Scorecard (1–5, see rubric in standards §3)

| Area | Score | Comment |
| :--- | :---: | :--- |
| Security posture | 3 | Private app and fail-closed auth are good; the test-event endpoint ships enabled and mock fallback is fail-open |
| Python code quality | 4 | Typed, pure, tested; some SRP and duplication issues |
| PySpark quality | 3.5 | Idiomatic; schema contracts and driver-side generation need work |
| Streaming / Lakeflow | 3 | Correct design; sink idempotency, observability, swallowed SDP errors |
| Databricks deploy (DAB/App) | 2.5 | Target parity and app packaging gaps |
| ML / MLflow | 4 | UC aliases, tracing, leakage guard; magic-number weights |
| Testing | 3.5 | Good structure; coverage unmeasured, slow, scripts/apps untested |
| Documentation | 4 | README and ARCHITECTURE exist; ADR for TTL/anchoring missing |

---

## 2. Top Risks (prioritised)

Paths are relative to the project root. Line numbers are omitted where the file was not re-read at line level.

| ID | Sev | Location | Finding | Recommendation |
| :--- | :---: | :--- | :--- | :--- |
| R-01 | **High** | [bootstrap_catalog_and_backfill.py](src/python/pipelines/bootstrap_catalog_and_backfill.py) | `.mode("overwrite")` on `raw_events_fqn`, the live Zerobus target. A re-run destroys ingested events and breaks downstream streams. Not idempotent. | Seed with `MERGE` on deterministic `event_id`, or write only if the table is empty. Never overwrite a table with an external producer. |
| R-02 | **High** | [lakebase_sink.py](src/python/modules/streaming/lakebase_sink.py) | Upsert has no version guard. `foreachBatch` is at-least-once, so a replayed or out-of-order batch can regress a newer carousel. | `ON CONFLICT … DO UPDATE … WHERE EXCLUDED.carousel_version >= t.carousel_version`. Use `batch_id` for logging or dedup. |
| R-03 | **High** | [lakebase_sink.py](src/python/modules/streaming/lakebase_sink.py) | `batch_df.collect()` to the driver, a new connection per micro-batch, and 3 statements per user (N+1). | Use `foreachPartition` or `execute_values`/`executemany` in one transaction through a pooled connection. |
| R-04 | **High** | [lakeflow_silver_events_sdp.py](src/python/pipelines/lakeflow_silver_events_sdp.py) | Module ends with `try: … except Exception: pass`. If registration fails the pipeline silently has no tables. | Catch `ImportError` only, and log it. Let everything else fail. |
| R-05 | **High** | [backend.py](src/apps/recommender_webui/backend.py), [requirements.txt](src/apps/recommender_webui/requirements.txt) | **Confirmed**: backend imports `src.python.modules.*` (`lakebase_auth`, `zerobus_producer`, `catalog_generator`, `carousel_cascade`) but the app `requirements.txt` has only dash, sdk, gunicorn, psycopg and pydantic, with no wheel. Databricks Apps deploys only `source_code_path`, so the app fails with `ImportError` at runtime. | Add the project wheel (pinned) plus `zerobus` to `requirements.txt`, or vendor the needed modules. Add a CI smoke test that imports the app from a clean venv. |
| R-06 | **High** | `create_backend_from_env()` in [backend.py](src/apps/recommender_webui/backend.py) | Silently falls back to `LocalMockBackend` when `PGHOST` is empty. In prod a bad binding shows **fake data** to users (fail-open). | Require an explicit `LOCAL_MOCK=true`. Otherwise raise at startup. Move the mock out of the production module. |
| R-07 | **High** | [app.yaml](src/apps/recommender_webui/app.yaml) | `ENABLE_TEST_EVENT_TRIGGER=true` is shipped in the shared manifest (the comment says to disable it in prod). Any `CAN_USE` user can inject events for any user into bronze. | Default `false`. Enable only through the dev target's env. |
| R-08 | **High** | [app.yaml](src/apps/recommender_webui/app.yaml), [databricks.yml](databricks.yml) | The dev Lakebase branch (`recommender-oltp-dev/branches/production`) and `recommender_dev` volume are hardcoded in a file shared by all targets. A prod app would hit dev. | Per-target variables injected through `resources.apps.<app>.config.env`. |
| R-09 | **High** `verify` | [app.yaml](src/apps/recommender_webui/app.yaml) | `resources:` is declared in `app.yaml`. Resources are declared in the bundle (`resources.apps.<name>.resources`), and `app.yaml` only supports `command` and `env`, so `valueFrom: database` is probably unresolved. | Move to `databricks.yml`. Confirm with `bundle validate` and a deploy to dev. |
| R-10 | **High** | `trigger_dev_test_event` in [backend.py](src/apps/recommender_webui/backend.py) | `event_type` is not validated against `EVENT_POINTS`. `user_id` is unvalidated on the Lakebase path (the mock validates). The in-memory per-worker rate limit doubles with gunicorn `-w 2`. No audit identity. | Allow-list validation, a shared limit (Lakebase counter), an audit row with the viewer email. |
| R-11 | **High** `verify` | [metadata.py](src/python/modules/utils/metadata.py), [databricks.yml](databricks.yml) | `MANAGED LOCATION` is applied only if `catalog_s3_location` is passed. The bootstrap job does not pass it. If the catalog is created by this job it lands on default storage, which violates the Zerobus rule. | Make the S3 location a required bundle variable, or assert that the catalog already exists with a managed location. |
| R-12 | Medium | [catalog_generator.py](src/python/modules/ingestion/catalog_generator.py) | `render_fallback_product_svg` escapes the name **then** truncates `[:25]`. This can split an entity (e.g. `Suede & Mesh` → `&am`) and produce invalid SVG. | Truncate first, then `html.escape`. Add a regression test. |
| R-13 | Medium | [run_realtime_carousel_stream.py](src/python/pipelines/run_realtime_carousel_stream.py) | Inner joins on products silently drop unknown products. | Left join plus a quarantine table and a dropped-rows metric. |
| R-14 | Medium | [lakebase_sink.py](src/python/modules/streaming/lakebase_sink.py) | `_normalize_timestamp` falls back to `datetime.now(UTC)` on bad input. This hides bugs and corrupts the `updated_at` used for UI polling. | Raise or quarantine. |
| R-15 | Medium | [stateful_processor.py](src/python/modules/streaming/stateful_processor.py) `verify` | `handleInitialState` seeds the purchased-90d state with the user's *max event time*, not the purchase time. TTL is write-time based, so old purchases get their exclusion window extended. | Document, or seed with a TTL-adjusted timestamp. Add a test with an old purchase. |
| R-16 | Medium | [databricks.yml](databricks.yml) | The streaming job is a one-shot job with no `continuous`/`max_retries: -1`, no health rules, notifications, `run_as`, tags or timeout. | Add them. Use a continuous job or a restart policy. |
| R-17 | Medium | [databricks.yml](databricks.yml) | The wheel version `0.1.0` is hardcoded in two places. The environment spec uses `>=` ranges (non-reproducible). Unused variables `lakebase_project_id` and `lakebase_branch_id`. A warehouse lookup by name is brittle. `target:` is used instead of `schema:`. | Variable-ise the wheel, add a lock/constraints file, remove or wire the unused variables, and use an id variable for the warehouse. |
| R-18 | Medium | streaming cluster in [databricks.yml](databricks.yml) | `spark.sql.shuffle.partitions` is unset (200). With ~2k users, 200 RocksDB state partitions is wasteful. | Set it to about 2–4× the cores. |
| R-19 | Medium | [train_similarity_and_ranker.py](src/python/pipelines/train_similarity_and_ranker.py) → [run_realtime_carousel_stream.py](src/python/pipelines/run_realtime_carousel_stream.py) | One pipeline imports a function from another. This pulls mlflow/lightgbm/shap onto the streaming cluster. | Move `build_fallback_lookups_from_rows` into a module. |
| R-20 | Medium | [pyproject.toml](pyproject.toml) | `packages = ["src"]` publishes a top-level `src` package. `loguru` is declared but unused (**confirmed by grep**). `pandas-stubs` is a runtime dependency. The `zerobus` SDK is not declared (**confirmed**) although it is imported lazily. | Rename the package (e.g. `recommender`), prune dependencies, move `pandas-stubs` to dev, add `zerobus` as an extra. |
| R-21 | Medium | `/api/product-image/<id>` in [backend.py](src/apps/recommender_webui/backend.py) | `Cache-Control: private, max-age=86400, immutable` on non-fingerprinted URLs, plus a process LRU. **When the AI thumbnails replace the fallbacks, users see stale images for 24h and the server until restart.** | Use `?v=<content-hash>` or drop `immutable`. Clear the cache on volume refresh. |
| R-22 | Medium | `bootstrap_catalog_and_backfill.py` | DataFrames are built from lists of dicts with no `StructType`. About 200k events are generated on the driver. `except OSError` swallows volume errors. `seed`/`num_users` are not on the CLI. No post-load assertions. | Explicit schemas, generate in Spark (`range` + `rand(seed)`), log and raise on I/O errors, add count/null assertions. |
| R-23 | Medium | [similarity_engineering.py](src/python/modules/features/similarity_engineering.py) | The P2P self-join `user_item a JOIN user_item b ON user_id` is O(Σ items²) per user. `collect_set(session_id)` plus `array_intersect` is expensive. Fine at 2k users, but it does not scale. | Cap top-K items per user (by recency/weight), and state the complexity in the docstring. |
| R-24 | Medium | [lakebase_auth.py](src/python/modules/utils/lakebase_auth.py), `ConnectionPool` in [backend.py](src/apps/recommender_webui/backend.py) | The DB user falls back to the literal `"token"`. The OAuth token is interpolated into an f-string conninfo. `sslmode=require`. No `application_name` or `statement_timeout`. `ConnectionPool(conninfo=<callable>)` is not a documented contract (`verify`). | Pass `kwargs={"password": callable}` or a custom `connection_class`, use the SP identity as the role, `verify-full`, timeouts. |
| R-25 | Medium | [catalog_generator.py](src/python/modules/ingestion/catalog_generator.py) | 575-line module mixing the taxonomy, persona generation and prompt/SVG/IO. See §3. | Split, and move the taxonomy to YAML plus a validator. |
| R-26 | Medium | `recommender_dev` literal | Hardcoded in about 10 places (`catalog_generator.py` ×2, `app.yaml`, `backend.py` ×3+, the pipelines, the script default). | Single source: `RecommenderProjectConfig` / the bundle variable. |
| R-27 | Medium | tests | Coverage unmeasured. `scripts/`, `src/apps` and `notebooks` are untested. The suite takes ~200s. A fixture was shrunk to dodge a timeout. | `--cov-branch` in CI, tests for the script and the app auth/validation, a shared session Spark fixture, a separate scale test. |
| R-28 | Medium | [lakebase_sink.py](src/python/modules/streaming/lakebase_sink.py) / sink in prod | There is no `queryName`, no `StreamingQueryListener` and no metrics or alerting for the stream. | Add them (ST-1). |
| R-29 | Medium | [auth.py](src/apps/recommender_webui/auth.py) | The `REQUIRE_DATABRICKS_USER_AUTH` env toggle can disable auth. The viewer identity is not audit-logged. | Remove the toggle in prod builds, or allow it only with `LOCAL_MOCK`. Log the identity. |
| R-30 | Medium | `set_config('app.user')` in [backend.py](src/apps/recommender_webui/backend.py) | The setting is applied but no RLS policy using it was found (`verify`). It gives a false sense of isolation. | Add RLS policies, or remove the call and document that users share data. |
| R-31 | Medium | mypy/ruff/pytest config in [pyproject.toml](pyproject.toml) | `ignore_missing_imports = true`, mypy not strict, ruff lacks `S, N, PT, C4, RUF`, no `--strict-markers` (the `mlflow` mark warned). | Tighten gradually, register markers. |
| R-32 | Medium | [lakeflow_silver_events_sdp.py](src/python/pipelines/lakeflow_silver_events_sdp.py) | `_pipeline_catalog` falls back to `"recommender_dev"`. The seed window is anchored to the global max event time, not wall-clock, and this is undocumented. The inner join drops unknown products. | Require the config key, document the anchor, add quarantine. |
| R-33 | Medium | [catalog_generator.py](src/python/modules/ingestion/catalog_generator.py) | Referential integrity of `complementary_subcategories` and persona subcategories is not validated (only counts). | Add a validator test over the taxonomy graph. |

---

## 3. Detailed Review: `scripts/generate_catalog_prompts.py` and `catalog_generator.py`

### 3.1 The script ([generate_catalog_prompts.py](scripts/generate_catalog_prompts.py), 33 lines)

**Good.** It is a thin Click CLI that delegates to the module, and it has no business logic.

| # | Sev | Finding | Fix |
| :-: | :---: | :--- | :--- |
| S-1 | Medium | Default `--volume-base-path` is hardcoded to `/Volumes/recommender_dev/gold/product_images`. | Derive from `RecommenderProjectConfig` (catalog + schema + volume) and expose `--catalog`. |
| S-2 | Low | Default output paths are CWD-relative, so running from another directory writes elsewhere. | Resolve against the repo root (`Path(__file__).resolve().parents[1]`). |
| S-3 | Medium | No `--check` mode. In CI you cannot detect that committed prompts/CSV drifted from the generator. | Add `--check` that regenerates in memory, diffs and exits 1. |
| S-4 | Low | Writes are non-atomic and overwrite silently. | Write to a temp file and `os.replace`. Add `--force` or a dry run. |
| S-5 | Low | JSON is written without `sort_keys=True` and without a trailing newline. | Add both for stable diffs. |
| S-6 | Medium | No test. `tests/` mirrors only `src/python/modules`. | Add `tests/scripts/test_generate_catalog_prompts.py` using Click's `CliRunner`, `tmp_path`, fixtures and `parametrize`. |
| S-7 | Low | `import src.python…` only works because the wheel ships the top-level `src`. | Fixed by R-20 (rename the package). |

### 3.2 The module ([catalog_generator.py](src/python/modules/ingestion/catalog_generator.py), 575 lines)

**Strengths**

- Deterministic output, frozen dataclasses, and a seeded RNG with a justified `# noqa: S311`.
- Hard invariants enforced with `ValueError`: 360 SKUs, 20 subcategories, 40 grids of 9.
- Product-name uniqueness holds by construction.

**Findings**

| # | Sev | Finding | Fix |
| :-: | :---: | :--- | :--- |
| C-1 | Medium (bug) | Escape-before-truncate SVG bug (R-12). | Truncate → escape. Test with `"Suede & Mesh Sneaker Deluxe Edition"`. |
| C-2 | Medium | SRP: taxonomy blob + persona logic + prompt/IO/SVG in one 575-line file. | Split into `catalog_taxonomy.yaml` (+ loader/validator), `catalog_generator.py` (products), `persona_generator.py`, `catalog_prompts.py`, `catalog_svg.py`. |
| C-3 | Medium | Persona blueprints are untyped `dict[str, Any]`. | Frozen `@dataclass(slots=True) PersonaBlueprint`. |
| C-4 | Medium | No referential-integrity checks (R-33). | Validate that every `complementary_subcategory` and persona subcategory exists, that there are no self-references, and that weights sum correctly. |
| C-5 | Medium | **Realism**: `Toddler_Rompers` and `Kids_Jackets` are `KIDS_GIRL` only; `Kids_Sneakers` and `Kids_Trousers_Leggings` are `KIDS_BOY` only. A single gender per kids subcategory is unrealistic and makes the demographic guard more rigid than real shoppers. | Use `KIDS_UNISEX`, or two target genders per subcategory. |
| C-6 | Low | `Kids_Baby` conflates toddlers with ages 0–12. | Split age groups (`BABY_0_2`, `KIDS_3_12`). |
| C-7 | Low | The Teen persona lists `"UNISEX"` among `genders`. That is a product attribute, not a user demographic, and it leaks into the compatibility guard. | Model persona gender as `{FEMALE, MALE}` and treat `UNISEX` only on the product side. |
| C-8 | Low | The magic number 9 (tiles per grid) is repeated. | A `GRID_TILES = 9` constant. |
| C-9 | Nit | `generate_product_catalog` takes no `reference_time` (fine for determinism, but undocumented). | Document it in the docstring. |

---

## 4. Findings by Area

### 4.1 Deployment ([databricks.yml](databricks.yml), [app.yaml](src/apps/recommender_webui/app.yaml))

- R-07…R-09, R-11, R-16, R-17, R-18 (above).
- `prod` target has no `run_as` or `git` block (Medium).
- The private-app setup is **correct**: `CAN_USE` granted to a workspace group, with an explaining comment. Keep it.
- The placeholder `deploy_service_principal_id` (`0000…`) is commented as required. Make sure that CI sets it per target and that no real secret ever appears.

### 4.2 Streaming and Lakeflow

- R-02…R-04, R-13…R-15, R-19, R-28, R-32.
- `.withWatermark` before a stream-static join and `transformWithState` with `timeMode="ProcessingTime"` has no effect and is misleading (Low). Remove it or move it to where it matters.
- `FallbackLookupCache` has no lock (Low). State is held as JSON strings in a `ValueState`; this is OK but untyped (Low).
- `try/except ImportError` with `_BaseStatefulProcessor = object` could mask a missing PySpark (Low). Fail loudly outside tests.
- **Strengths**: `dropDuplicatesWithinWatermark`, `cluster_by`, `.withColumns` usage and pure transform functions.

### 4.3 Databricks App ([backend.py](src/apps/recommender_webui/backend.py), [auth.py](src/apps/recommender_webui/auth.py), [app.py](src/apps/recommender_webui/app.py))

- R-05, R-06, R-10, R-21, R-24, R-29, R-30.
- `LocalMockBackend` (~330 lines) sits in the production module and ships in the wheel. `_cat_sim` is never populated in the mock. The trigger default differs (`"false"` on Lakebase, `"true"` in the mock), so behaviour is inconsistent between environments (Medium).
- `ILIKE` search does not escape `%` and `_` (Low). `ORDER BY RANDOM()` is fine at ~2k rows but does not scale (Low).
- `app.py` reads `src/apps/recommender_webui/models.py` through flat imports (`from models import …`) while `backend.py` mixes in `src.python…` imports. Pick one layout (Low).
- No `dangerously_allow_html` / `allow_html` use was found in the source (**confirmed by grep**).
- **Strengths**: fail-closed header guard, `/healthz` exemption, bandit-clean host binding via env, private caching headers.

### 4.4 Features and ranking ([similarity_engineering.py](src/python/modules/features/similarity_engineering.py))

- R-23.
- `compute_event_points_expr` builds nested `when` in a Python loop (Low). Use a map literal with `F.element_at`.
- Blend weights `0.45/0.20/0.15/0.10/0.10` and `0.65/0.35` are magic numbers (Medium by ML-6). Make them config constants logged with the MLflow run.
- Category similarity depends on `UNISEX` / `ALL_ADULT` sentinel strings (Low).
- Label/feature overlap: Stage-1 weights and the ranker's relevance labels derive from the same signals. Leakage is partly mitigated by disjoint folds and the single-feature leakage guard; **document the residual risk** (Medium).
- **Strengths**: pure Column/DataFrame functions, bounded exponential decay with a `MIN_DECAY_WEIGHT=0.10` floor, Bayesian smoothing, a demographic compatibility guard.

### 4.5 Tooling and tests

- R-20, R-27, R-31.
- `zerobus` SDK is imported lazily in `zerobus_producer`, but is not in `pyproject.toml` or the job environment (confirmed); the producer job would fail at import.
- Earlier-session test adjustments to document as technical debt: the `test_ranker_datasets` fixture shrunk to 25 users × 6 sessions, and the `event_simulator.py` session-start clamp.

---

## 5. Strengths Worth Preserving

1. Pure, single-purpose functions with `.withColumns` and `.transform()` composition.
2. Deterministic synthetic data and exact catalog invariants.
3. The private app model (`CAN_USE` group, auth middleware that fails closed).
4. Lakebase OAuth flow with no stored passwords, plus the MLflow 3 UC alias governance.
5. Tests follow the project standards (fixtures, `parametrize`, `pytest-mock`) and mirror the module tree.
6. Clean automated gates (ruff/black/mypy/bandit/yamllint).
7. No secrets in code; the SP placeholder is commented per policy.

---

## 6. Remediation Roadmap

### P0 — before any prod promotion (est. 2–3 days)

| Task | Refs |
| :--- | :--- |
| Make the bootstrap/backfill idempotent, no overwrite of the Zerobus table | R-01 |
| Add a version guard and bulk upsert to the Lakebase sink | R-02, R-03 |
| Narrow the SDP registration `except` to `ImportError` | R-04 |
| Fix the app dependency layout (`requirements.txt` + wheel + zerobus) and add an import smoke test | R-05 |
| Remove the mock fail-open and disable the test trigger by default; validate trigger inputs | R-06, R-07, R-10 |
| Per-target app config, resources moved into the bundle, confirm with `bundle validate` | R-08, R-09 |
| Resolve the `MANAGED LOCATION` question | R-11 |

### P1 — next sprint

R-12 (SVG bug + test), R-13/R-14 (quarantine, no `now()` fallback), R-16 (job resilience), R-17/R-18 (reproducible env, shuffle partitions), R-19, R-20, R-21 (image versioning, **required before the AI thumbnails are swapped in**), R-22, R-24, R-26, R-27.

### P2 — backlog

R-15, R-23, R-25 (+ C-2…C-8 refactor and realism fixes), R-28…R-33, plus the Low/Nit items.

---

## 7. `verify` Checklist

- [ ] R-09: does `valueFrom: database` resolve when declared in `app.yaml`? (`bundle validate` + dev deploy)
- [ ] R-11: is the catalog created by the job, or already existing with a managed location?
- [ ] R-15: TTL semantics of `handleInitialState` on a real RocksDB state store
- [ ] R-24: `ConnectionPool(conninfo=<callable>)` behaviour in the installed psycopg_pool version
- [ ] R-30: any RLS policy that uses `app.user`
- [ ] Partially read files (see the honesty notes)

## 8. Suggested CI Additions

```yaml
- run: uv run pytest --cov=src/python/modules --cov=src/apps --cov-branch --cov-fail-under=85 -q
- run: uv run detect-secrets scan --baseline .secrets.baseline
- run: uv run python scripts/generate_catalog_prompts.py --check   # after S-3
- run: databricks bundle validate --target dev && databricks bundle validate --target prod
- run: python -m venv /tmp/appenv && /tmp/appenv/bin/pip install -r src/apps/recommender_webui/requirements.txt && /tmp/appenv/bin/python -c "import sys; sys.path.insert(0,'src/apps/recommender_webui'); import app"
```

Both documents were scanned for credentials by pattern (`dapi`, `AKIA`/`ASIA`, `secret`, `password`). The only matches are references to policy text or placeholders.
