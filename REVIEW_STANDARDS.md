# Code Review Standards

Project: **Real-Time E-commerce Recommender on Databricks AWS**
(Zerobus → Lakeflow SDP → Structured Streaming `transformWithState` → Lakebase Postgres → private Dash Databricks App; MLflow 3 + LightGBM `LGBMRanker`)

Audience: authors and reviewers of any change in this repository.
Companion document: [REVIEW_SUMMARY.md](REVIEW_SUMMARY.md) (applies these standards to the current code base).
Related: [GEMINI.md](GEMINI.md) (engineering constraints), [ARCHITECTURE.md](ARCHITECTURE.md).

---

## 1. Purpose and Principles

A review exists to protect **correctness, security, operability and maintainability** — in that order. Style is automated (ruff, black); reviewers spend human attention on design, failure modes and data semantics.

Principles:

1. **Fail closed, fail loud.** Security and data-integrity paths must reject on ambiguity. Silent fallbacks (`except: pass`, mock backends, `datetime.now()` on parse failure) are defects, not conveniences.
2. **One source of truth for configuration.** No environment-specific literal (catalog, branch, volume, workspace id) is allowed outside the config layer or bundle variables.
3. **Idempotent and replayable.** Every job, stream sink and backfill must be safe to re-run and safe under at-least-once delivery.
4. **Pure core, thin shell.** Business logic is pure (`Column → Column`, `DataFrame → DataFrame`, `dict → dict`); I/O lives at the edges and is covered by mocks/integration tests.
5. **Evidence over assertion.** A claim ("tests pass", "coverage is high", "it is private") needs a command, a measurement or a link. Mark unverified items `verify`.
6. **Proportionality.** Match rigour to blast radius: write paths to production tables, auth code and deploy config get the strictest review.

---

## 2. Severity Model and Merge Gates

| Level | Meaning | Examples | Gate |
| :--- | :--- | :--- | :--- |
| **Blocker** | Security breach, data loss/corruption, secret leak, or production outage is possible | Plaintext token, destructive `overwrite` on a live ingest table, public app, auth bypass | **Must fix before merge** |
| **High** | Likely incorrect behaviour or serious operational/security risk under normal use | Fail-open fallback, non-idempotent sink, prod config pointing at dev, swallowed registration errors | **Must fix before merge** or have an approved, dated waiver |
| **Medium** | Maintainability, scalability or correctness risk with a workaround | O(n²) self-join without a cap, mixed-responsibility module (> 500–1,000 lines), function with > 5 parameters (`PLR0913`), overly long/complex function (> 70 lines, CC ≥ 10, nesting > 3), duplicated literals | Fix in the same PR or tracked issue with owner (≤ 2 sprints) |
| **Low** | Minor risk, readability, small inefficiency | Nested `when` chain in loop, missing `sort_keys` | Fix opportunistically |
| **Nit** | Preference, no impact | Naming, ordering | Optional |

Tags: `verify` = reviewer could not confirm from the code alone; the author must confirm or refute with evidence.

A PR is **approvable** when: zero Blocker, zero un-waived High, all automated gates green, and every Medium has an issue.

---

## 3. Review Process

1. **Author self-review** against §13 checklist before requesting review.
2. **Automated gates first** (reviewer does not start until green):
   ```bash
   uv run ruff check src/python src/apps tests scripts
   uv run complexipy --max-complexity-allowed 15 --failed src/python src/apps scripts
   uv run pylint --recursive=y --disable=all --enable=too-many-lines --max-module-lines=1000 --score=no src/python src/apps scripts
   uv run black --check --line-length=120 src/python src/apps tests scripts
   uv run mypy src/python tests
   uv run bandit -c bandit.yaml -r src/python src/apps scripts -ll -ii
   uv run interrogate -v --fail-under 95 src/python
   uv run pytest --cov=src/python/modules --cov-branch --cov-report=term-missing
   databricks bundle validate --target dev
   ```
3. **Reviewer pass order**: (a) security & secrets → (b) data correctness & idempotency → (c) failure modes → (d) config/deploy parity → (e) design/SRP → (f) tests → (g) style.
4. **Comment format**: `[SEV][category] finding — why it matters — suggested fix`. Example: `[High][streaming] upsert has no version guard — replayed batch can regress a newer carousel — add WHERE EXCLUDED.version >= t.version`.
5. **Turnaround**: first response ≤ 1 working day; PR size ≤ ~400 changed lines (excluding generated assets) — larger changes must be split.
6. **Waivers** are written into the PR (what, why, owner, expiry date). No verbal waivers.

### Scoring rubric (used in review summaries)

Each area is scored 1–5:

| Score | Meaning |
| :---: | :--- |
| 5 | Exemplary; no findings above Low |
| 4 | Solid; only Medium/Low findings |
| 3 | Acceptable for dev; High findings must be resolved before production |
| 2 | Significant gaps; Blocker/High findings in core paths |
| 1 | Unsafe; redesign required |

---

## 4. Security Standards (Highest Priority)

| ID | Standard | Severity if violated |
| :--- | :--- | :---: |
| SEC-1 | No secret, token (`dapi…`), AWS key (`AKIA…`/`ASIA…`), OAuth client secret or password in any file, notebook output, test fixture or doc. Credentials only via runtime env, Databricks secret scopes, or CLI profiles. | Blocker |
| SEC-2 | Every Service Principal / client id / role ARN in config carries a comment stating its purpose **and** that the secret is never committed. | High |
| SEC-3 | Databricks App is private: access granted to a workspace **group** with `CAN_USE`; no public/anonymous access; auth middleware fails **closed** when identity headers are absent (except `/healthz`). | Blocker |
| SEC-4 | Security toggles (e.g. `REQUIRE_DATABRICKS_USER_AUTH`, `ENABLE_TEST_EVENT_TRIGGER`) default to the **safe** value in production targets and are set per bundle target, not in a shared file. | High |
| SEC-5 | Every write endpoint validates all inputs against an allow-list (types, enums, ids), is authorised per caller identity, rate-limited in a shared (not per-process) manner, and audit-logged with viewer identity. | High |
| SEC-6 | SQL is parameterised; `LIKE/ILIKE` user input has wildcards escaped; no f-string SQL with user data. | High |
| SEC-7 | Database access uses short-lived OAuth tokens; tokens are never logged, never interpolated into logged strings or exception messages; TLS `verify-full` where CA is available. | High |
| SEC-8 | Least privilege: bundle `run_as` is a service principal; UC grants are explicit and minimal; app SP gets only `SELECT`/`CONNECT` it needs. | Medium |
| SEC-9 | `detect-secrets`, `detect-aws-credentials` and `bandit` run in pre-commit and CI. | Medium |
| SEC-10 | Caching headers on authenticated responses use `private`; user-specific data is never `public`. | Medium |

---

## 5. Python Standards

| ID | Standard |
| :--- | :--- |
| PY-1 | **Typing**: full annotations on public functions; `mypy` clean; avoid `Any` except at I/O boundaries; prefer frozen `@dataclass(slots=True)`/`NamedTuple`/`TypedDict` over `dict[str, Any]` blueprints. |
| PY-2 | **Error handling**: never bare `except`, never `except Exception: pass`. Catch the narrowest exception, log with context, re-raise or convert to a domain error. A fallback is allowed only if it is explicit, logged at WARNING+, and **not** in a security or data-integrity path. |
| PY-3 | **Configuration over literals**: catalogs, schemas, paths, branch ids, thresholds and weights come from `RecommenderProjectConfig`/CLI/bundle variables. A literal like `recommender_dev` appearing twice is a defect. |
| PY-4 | **Module design & length**: single responsibility; **sweet spot is 100–500 lines** (fits in your head and navigates cleanly); **warning threshold is 1,000 lines** (matching Pylint `max-module-lines`), after which mixed responsibilities should be split into a package or focused sibling modules. **Cohesion beats line count**: a cohesive 1,200-line parser or state machine beats six fragmented 200-line files; split along genuine responsibility boundaries, never arbitrarily. Large static taxonomies live in dedicated data modules or versioned YAML/JSON files with a validator, not mixed into business logic. |
| PY-4a | **Function sizing, parameters, complexity & decomposition (enforced by Ruff + `complexipy` + Pylint `C0302` pre-commit hooks)**: target **0–3 parameters** (warning ceiling **≤ 5 parameters**, `PLR0913` / Pylint `max-args` — group related data into a frozen `@dataclass`/`NamedTuple`, or enforce keyword-only arguments with `*` for genuine multi-option configuration/data-science APIs); target 15–35 lines per function (methods/properties 5–25 lines), **≤ 50 statements** (`PLR0915`), **McCabe cyclomatic complexity < 10** (`C901`, `max-complexity = 9`), **cognitive complexity ≤ 15** (`complexipy`), **≤ 9 branches** (`PLR0912`), and **≤ 6 returns** (`PLR0911`). Keep orchestrators thin (20–35 lines delegating to named phase helpers), flatten nesting with guard clauses/early returns, replace > 3-branch `if/elif` chains with dispatch maps, and avoid over-fragmenting into trivial 1-line pass-throughs. Automated by `ruff check`, `complexipy`, and `pylint --enable=too-many-lines` (`C0302`) in `.pre-commit-config.yaml`. |
| PY-4b | **Zero magic numbers & strings**: magic numbers (thresholds, weights, multipliers, timeouts, ports, window sizes) and literal magic strings must be moved to function arguments with documented default values or named constants with explanatory comments. |
| PY-4c | **OOP & Design Principles**: (1) **Dependency injection over singletons**: inject collaborating services, pools, token providers, and configs explicitly via constructors/parameters rather than global singletons or ambient state. (2) **Composition over inheritance**: prefer composition (`typing.Protocol`, delegates) over deep inheritance hierarchies; inherit only when extending framework classes (e.g. `PythonModel`, `StreamingQueryListener`). (3) **Prototypes over factory methods**: prefer prototype cloning/copying (`dataclasses.replace`, `.clone()`, prototype instances) over complex factory classes/methods when generating configured variants. (4) **Factory method discipline**: use factory methods only where strictly required (e.g. polymorphic dispatch based on runtime configuration strings or deserializing dynamic payloads). (5) **Pydantic dataclasses**: prefer Pydantic dataclasses (`from pydantic.dataclasses import dataclass`) over standard dataclasses where runtime validation, type coercion, or data contract enforcement is beneficial. (6) **Small methods & properties**: keep methods and properties small (ideally 5–25 lines) with single logical responsibility; properties must be fast, side-effect-free accessors. |
| PY-5 | **Purity & immutability**: no hidden global state; no module-level mutable caches without a lock and a documented eviction policy; no mutation of inputs. |
| PY-6 | **Determinism**: seeded RNG passed explicitly; time injected (`reference_time`) rather than read via `datetime.now()` inside logic. |
| PY-7 | **Validation**: referential integrity of reference data is asserted in code (e.g. every `complementary_subcategory` exists), not only counts. |
| PY-8 | **Logging**: one logger per module (`logging`/`loguru` — pick one project-wide), structured context, no `print` in library code, no secrets. |
| PY-9 | **CLIs** (Click): defaults derived from config, repo-root-relative paths, explicit `--dry-run/--check` for generators, exit non-zero on drift or failure, atomic writes (temp + rename), trailing newline, `sort_keys=True` for JSON artefacts. |
| PY-10 | **Escaping order**: escape (HTML/SQL/shell) **after** truncation/formatting, never before. |
| PY-11 | **Packaging**: the wheel exposes a uniquely named top-level package (e.g. `recommender`), not `src`. Every runtime import is declared in `dependencies`; dev tools (`pandas-stubs`, `mypy`, `pytest`) are in extras. Unused dependencies are removed. |
| PY-12 | **Docstrings**: public API documented (Google style); `interrogate ≥ 95 %` globally and ≥ 85 % per module. |

---

## 6. PySpark Standards

| ID | Standard |
| :--- | :--- |
| SP-1 | **Composition**: Tier-1 `Column → Column` builders; Tier-2 `DataFrame → DataFrame` steps chained with `.transform()`. |
| SP-2 | **Projections**: batch with `.withColumns({...})`; never chain multiple `.withColumn()` and never loop-mutate a DataFrame. Build expressions from maps (`F.create_map`, `F.element_at`) instead of Python-loop nested `when`. |
| SP-3 | **Schemas are contracts**: explicit `StructType` (with nullability) for every `createDataFrame`, `from_json`, read of non-self-describing sources, and for every table write. Never rely on inference from lists of dicts. |
| SP-4 | **Driver safety**: no `.collect()`/`.toPandas()` on unbounded data; generate large synthetic data with Spark (`range`, `sequence`, `rand(seed)`), not on the driver. |
| SP-5 | **Joins**: broadcast small dimensions explicitly; inner joins that can drop rows must be justified or replaced by left join + quarantine/metric; no self-joins on a high-cardinality key without a cap (top-K per key) or skew mitigation. |
| SP-6 | **Writes**: `overwrite` only on tables owned by the same job; never on tables with concurrent producers (e.g. Zerobus targets). Prefer `MERGE`/`replaceWhere`/`INSERT … REPLACE ON`. Backfills are idempotent (deterministic keys, `MERGE`). |
| SP-7 | **Shuffle & parallelism**: set `spark.sql.shuffle.partitions` (and for stateful streaming, state partitions) to match data volume; enable AQE; avoid Python UDFs where a native function exists (use pandas/Arrow UDFs otherwise). |
| SP-8 | **Time semantics**: document whether windows are anchored to event time, max-event time or wall-clock; avoid `crossJoin` against a global aggregate when a `Window` or broadcast variable states intent. |
| SP-9 | **Layering**: pipeline entrypoints never import from other pipeline entrypoints; shared code lives in `src/python/modules`. |
| SP-10 | **Data quality**: expectations/DQX at layer boundaries; row counts and null-rate assertions after loads. |
| SP-11 | **Refactor complex logical operations** (Palantir style guide): Keep logic expressions inside .filter() or F.when() to at most 3 expressions. Group complex logic into descriptive named boolean Column variables (e.g. has_operator, is_active, within_window). Eliminate nested parenthesis soup and redundant sub-conditions. |
| SP-12 | **Limit chaining of expressions & isolate contexts** (Palantir style guide): Avoid multi-line chains mixing operations of different types or contexts (.select, .filter, .withColumns, .join). Isolate into sequential steps (1: select & filter; 2: withColumns; 3: joins; 4: final select contract). Limit chains to at most 3–5 statements per logical concern; extract longer chains into named functions. Never use \\ for line breaks; wrap multiline expressions in parentheses. |

---

## 7. Structured Streaming, Lakeflow SDP and `transformWithState`

| ID | Standard |
| :--- | :--- |
| ST-1 | Every query has `queryName`, a durable UC-Volume `checkpointLocation` (never inside SDP, which manages its own), a `StreamingQueryListener` or metrics sink, and alerting on lag/failed batches. |
| ST-2 | `foreachBatch` sinks are **idempotent**: key + monotonic version guard (`ON CONFLICT … DO UPDATE … WHERE EXCLUDED.version >= t.version`) and/or batch-id dedup; batches are written in bulk (`executemany`/`COPY`/`execute_values`), on executors via `foreachPartition` when volume warrants, with pooled connections. |
| ST-3 | Watermarks are placed where they take effect (before stateful aggregation/dedup/join) and documented; `withWatermark` before a stream-static join with no stateful consumer is misleading. |
| ST-4 | `transformWithState`: declare TTL semantics explicitly (TTL is write-time based — seeding state with *event* time can over-extend); use typed state (`ValueState` with a schema), bounded `MapState`, RocksDB provider, and test `handleInitialState`/timers. |
| ST-5 | Late/unknown/invalid records go to a **quarantine** table with a reason code; they are never silently dropped. |
| ST-6 | Streaming jobs set `max_retries: -1`/restart policy (or `continuous`), health rules (`STREAMING_BACKLOG_*`), notifications, timeouts, and `run_as` a service principal. |
| ST-7 | SDP: `from pyspark import pipelines as dp`; no manual checkpoints; table registration code must not swallow exceptions (catch `ImportError` only); `schema:` (not deprecated `target:`); set `root_path: "${workspace.file_path}"` (and `environment.dependencies` for third-party packages/wheels) for Python imports instead of mutating `sys.path` or passing custom `bundle_files_root` Spark confs; expectations declared; `dry-run`/`bundle validate` in CI. |
| ST-8 | Choose engine by SLA: Enzyme MV for incremental SQL; streaming table for managed CDC; Structured Streaming for custom state or sub-second RTM (`trigger(realTime=…)`, Photon off, fixed-size cluster). |
| ST-9 | Bad-input timestamps must **fail the row/batch** or be quarantined — never replaced by `now()`. |

---

## 8. Databricks, DAB, Apps and Lakebase Standards

| ID | Standard |
| :--- | :--- |
| DB-1 | **Target parity**: `dev`, `staging`, `prod` each define catalog, Lakebase project/branch, volume, warehouse, run_as, permissions and feature toggles via bundle variables; a shared file (e.g. `app.yaml`) must not hardcode dev values. |
| DB-2 | **App manifest**: `app.yaml` holds only `command` and `env`; resource bindings (`database`, `sql_warehouse`, …) are declared under `resources.apps.<name>.resources` in `databricks.yml` and referenced with `valueFrom`. |
| DB-3 | **App deployability**: only `source_code_path` is deployed → every import the app needs is satisfied by `requirements.txt` (wheel/pinned deps) or vendored inside that folder. CI smoke-tests this (`python -c "import app"` inside a clean venv built from the app folder only). |
| DB-4 | **Compute/envs reproducible**: serverless environment dependencies are pinned (lock file / constraints); wheel path/version is a bundle variable, not duplicated literals. |
| DB-5 | **Lakebase**: OAuth token minted per connection (`generate_database_credential`), connection pool with `check`/`max_lifetime` shorter than token TTL, `sslmode=verify-full`, `application_name`, `statement_timeout`, role = service principal (never literal `"token"`). Credentials passed via `kwargs`, not f-string conninfo. |
| DB-6 | **Jobs**: tags, timeouts, retries, notifications, health rules and `run_as` defined; no brittle name-based lookups for warehouses in prod (use id variables). |
| DB-7 | **Images/assets**: URLs for replaceable binary assets are version-fingerprinted (`?v=<etag>`); `immutable` caching only on fingerprinted URLs. |
| DB-8 | **Fail-closed backends**: production must refuse to start if required bindings are missing; mock/local backends are enabled only by an explicit `LOCAL_MOCK=true` flag and live in a dev-only module/tests. |
| DB-9 | **Zerobus**: target tables live in a catalog with explicit `MANAGED LOCATION`; the SP has explicit `USE CATALOG/USE SCHEMA/SELECT/MODIFY`; Protobuf uses a single root message with `buf.validate` string enums. |
| DB-10 | **Governance**: UC aliases (`@Champion`, `@Challenger`, `@PreviousChampion`), never stages; table/column comments and tags for PII. |
| DB-11 | **Post-deployment & completeness verification**: Use Genie Code CLI (genie) and AGENTS.md verification contracts to assert deployment health (DABs, pipelines, apps, serving endpoints) and data completeness (row counts, partition coverage, embedding dimensions, zero-null constraints) before signing off deployments. |

---

## 9. MLflow and ML Standards

| ID | Standard |
| :--- | :--- |
| ML-1 | `mlflow.set_registry_uri("databricks-uc")`; tracing with `@mlflow.trace` and spans around training, HPO, evaluation, governance. |
| ML-2 | HPO trials use `autolog(log_models=False)`; only final candidates are logged with `name="model"`, `signature`, `input_example`. |
| ML-3 | **Leakage control**: labels and features must come from disjoint time/user folds; a single-feature leakage guard runs in CI; features derived from the same signals as labels are documented. |
| ML-4 | **Reproducibility**: seeds, data snapshot version (Delta version/timestamp), package versions and config logged as run params/tags. |
| ML-5 | **Promotion gate**: Challenger → Champion only after holdout evaluation with metric thresholds and a non-regression check; alias moves are logged and traced. |
| ML-6 | Business magic numbers (blend weights, decay floors, smoothing priors) are named constants/config, logged with the run, and covered by tests. |
| ML-7 | Models reference no environment literals; feature lookups use UC feature tables. |

---

## 10. Testing Standards

| ID | Standard |
| :--- | :--- |
| TS-1 | `tests/` mirrors `src/python/modules/` 1:1 (`test_<module>.py`). Scripts and app code get tests under `tests/scripts/` and `tests/apps/`. |
| TS-2 | Test data only via `pytest.fixture` (shared in `conftest.py`); no inline DataFrames/dicts in test bodies. |
| TS-3 | Multi-case behaviour uses `@pytest.mark.parametrize(..., ids=[...])`. |
| TS-4 | Mocking uses `pytest-mock` (`mocker`); `unittest.mock` imports are forbidden. |
| TS-5 | **Measured coverage**: line **and branch** coverage reported in CI (`--cov-branch`), threshold ≥ 85 % overall and ≥ 70 % per module; docstring coverage is *not* test coverage. |
| TS-6 | `--strict-markers` on; every custom marker registered in `pyproject.toml`. |
| TS-7 | Tests are fast: one session-scoped Spark fixture with small shuffle partitions; shrinking a fixture to dodge a timeout requires a note and a separate scale test. |
| TS-8 | Each bug fix includes a regression test that fails before the fix. |
| TS-9 | Security-relevant code (auth middleware, input validation, write endpoints) has negative tests (missing header, invalid enum, over-limit rate). |
| TS-10 | No network, no Databricks workspace and no real clocks in unit tests. |

---

## 11. Performance and Observability

- State complexity (big-O in rows/users/items) for every join, self-join, window and UDF in the docstring of non-trivial transforms.
- Every streaming/batch job emits: input rows, output rows, dropped/quarantined rows, latency (p50/p95), and failures.
- UI endpoints define timeouts and p95 targets; pool sizes are configured, not defaulted.
- `ORDER BY RANDOM()`, `SELECT *` and unbounded result sets are not allowed on tables expected to grow.

---

## 12. Documentation Standards

- README: purpose, architecture diagram link, quick start, deploy, runbook.
- ARCHITECTURE.md reflects reality; changed behaviour updates it in the same PR.
- Every non-obvious decision (e.g. TTL semantics, anchor of 90-day windows) has an inline rationale or ADR.
- Generated artefacts (catalog JSON/SVG, prompts) state their generator command and are drift-checked in CI.

---

## 13. Pull Request Checklist

**Author**

- [ ] No secrets; SP ids commented (SEC-1/2); `detect-secrets` clean
- [ ] No environment literals; config/bundle variables used (PY-3, DB-1)
- [ ] No swallowed exceptions or silent fallbacks (PY-2, ST-9, DB-8)
- [ ] New writes are idempotent and version-guarded (ST-2, SP-6)
- [ ] Explicit schemas for new DataFrames/tables (SP-3)
- [ ] Module length in 100–500 line sweet spot (≤ 1,000 Pylint `C0302` warning limit unless cohesive); function parameters 0–3 (≤ 5 `PLR0913` ceiling via `@dataclass`/`NamedTuple` or `*`); ≤ 50 statements (`PLR0915`), CC < 10 (`C901`), cognitive complexity ≤ 15 (`complexipy`); Ruff + `complexipy` + Pylint `C0302` green (PY-4, PY-4a)
- [ ] Complexity noted for joins/windows (SP-5, §11)
- [ ] Tests added: fixtures, parametrize with ids, `mocker`; regression test for fixes (TS-2…TS-8)
- [ ] Docs/ARCHITECTURE updated; docstrings present (PY-12)
- [ ] `databricks bundle validate` for every target touched

**Reviewer**

- [ ] Automated gates green
- [ ] Security pass (§4) done
- [ ] Failure-mode pass: what happens on retry, replay, bad input, missing binding?
- [ ] Prod-vs-dev parity verified
- [ ] Severity-tagged comments; waivers recorded

---

## 14. Review Summary Template

```markdown
# Review Summary — <scope> — <date>
1. Scope and baseline (tests, linters, coverage measured?)
2. Verdict and severity counts
3. Top risks table: ID | Severity | Location | Finding | Recommendation
4. Detailed findings per area
5. Strengths
6. `verify` items
7. Remediation roadmap (P0 / P1 / P2)
8. Scorecard (1–5 per area)
```
