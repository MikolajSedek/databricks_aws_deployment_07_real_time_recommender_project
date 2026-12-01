# Gemini & Genie Agent Project Instructions

Project: **Enterprise Real-Time E-Commerce Recommender on Databricks AWS** (`databricks_realtime_recommender`)

This consolidated instructions file merges the repository's Databricks Genie Code CLI invariants (`AGENTS.md`) and Gemini Developer & Agent Guidelines (`GEMINI.md`) into a single authoritative reference under `.gemini/instructions.md`.

---

## TOP PRIORITY: Mandatory Security Guardrails (Zero Secret Leakage)

> [!CAUTION]
> ### STRICT PROHIBITION ON CREDENTIAL LEAKS & MANDATORY SECRET SCANNING
>
> 1. **NEVER Place Databricks Service Principal Secrets, PAT Tokens, or AWS Secret Keys in Any File**:
>    - **Absolute Prohibition**: Never write, hardcode, paste, commit, or reference plaintext Databricks Service Principal secrets (`DATABRICKS_CLIENT_SECRET`, `ARM_CLIENT_SECRET`), AWS secret access keys (`AWS_SECRET_ACCESS_KEY`), session tokens (`AWS_SESSION_TOKEN`), Databricks Personal Access Tokens (`DATABRICKS_TOKEN`, `dapi...`), passwords, or private keys into any newly created or updated files (e.g., `databricks.yml`, `app.yaml`, `.mcp.json`, `.vscode/mcp.json`, `.cursor/mcp.json`, Terraform configs, GitHub Actions workflows, Python modules, shell scripts, notebooks, or documentation).
>    - **MLflow MCP Config Guardrail**: When configuring the MLflow MCP server (`mlflow mcp run`), **NEVER** include `"DATABRICKS_TOKEN": "<your-token>"` or plaintext secrets in `.mcp.json` or IDE configs. Supply authentication exclusively through secure runtime environment variables (`DATABRICKS_HOST`, `DATABRICKS_CLIENT_ID`, `DATABRICKS_CLIENT_SECRET`) or Databricks CLI profiles.
>    - **Runtime & Vault Injection Only**: All sensitive credentials must be supplied exclusively through secure runtime environment variables or vault secret managers (e.g., GitHub Environment Secrets, Databricks Secret Scopes `dbutils.secrets.get()`, or AWS Secrets Manager).
>
> 2. **Service Principal IDs for Deployment Require Explicit Purpose Comments**:
>    - **Deployment Configuration**: When a Databricks Service Principal Application/Client ID (`service_principal_name`, `client_id`, `DATABRICKS_CLIENT_ID`) or AWS Account ID / IAM Role ARN is legitimately required for deployment configurations (e.g., `databricks.yml` `run_as` blocks, Terraform provider definitions, or CI/CD job configurations), you **MUST** accompany it with a clear, descriptive comment explaining its purpose and explicitly stating that the corresponding secret must never be committed to code or configuration files.
>    - **Compliant Pattern**:
>      ```yaml
>      # Databricks Service Principal Application ID used for automated headless bundle deployment and job execution.
>      # NOTE: The client secret must NEVER be placed in code or config; provide via DATABRICKS_CLIENT_SECRET environment variable.
>      run_as:
>        service_principal_name: "<service-principal-client-id>"
>      ```
>
> 3. **Proactive Secret Scanning on All Newly Created or Updated Files**:
>    - **Pre-Save & Pre-Commit Verification**: Always thoroughly scan newly created or updated files for accidental secrets, tokens, or credential patterns before finalizing edits, staging, or committing.
>    - **Patterns to Inspect**:
>      - Databricks tokens (e.g., `dapi...`)
>      - AWS Access Key IDs (e.g., `AKIA...`, `ASIA...`) and Secret Access Keys
>      - OAuth client secrets (`dose...`), private keys, high-entropy tokens, or password strings
>    - **Verification**: Run pre-commit hooks (`detect-secrets`, `detect-aws-credentials`, `bandit -c bandit.yaml`) and secret scanning checks. Immediately sanitize, scrub, and replace any detected credentials with environment variable bindings before saving.

---

## 1. Databricks CLI Profile, Target Environment & Data Invariants (`dev`)

### 1.1 CLI & Bundle Guardrails
- For every Databricks CLI command, always pass `--profile dev`.
- Active Databricks Asset Bundle: `databricks_realtime_recommender` (`target: dev`).
- GitHub Actions CI/CD deployment is strictly restricted to the **`dev`** environment ([`.github/workflows/deploy-dev.yml`](../.github/workflows/deploy-dev.yml)).

### 1.2 Target Environment (`dev`)
- Active Unity Catalog: `data_engineering_dev` (configured with explicit AWS S3 `MANAGED LOCATION`, required for Zerobus Ingest)
- Schemas: `bronze`, `silver`, `gold`, `ml_features`, `ml_models`, `ml_traces`
- Managed Volumes:
  - `/Volumes/data_engineering_dev/gold/product_images` (360 `.webp` + 360 `.svg` thumbnails)
  - `/Volumes/data_engineering_dev/silver/streaming_checkpoints`
- Serverless SQL Warehouse ID: `<your-sql-warehouse-id>` (`Serverless Starter Warehouse`, supplied via `BUNDLE_VAR_trace_warehouse_id`)
- Lakebase Postgres Autoscaling Project: `recommender-oltp-dev` (branch: `production`, database: `databricks_postgres`, endpoint: `primary`, `1 CU`, `suspend_timeout_duration: 300s`)
- Zerobus Secret Scope (when provisioned): `recommender-zerobus-dev` (`client_id`, `client_secret`)

### 1.3 Expected Data Invariants (Completeness Baseline)
- `data_engineering_dev.gold.dim_products`: Exactly 360 rows, 20 subcategories (18 SKUs each), zero null `product_id`.
- `data_engineering_dev.gold.dim_users`: Exactly 2,000 persona rows, zero null `user_id`.
- `data_engineering_dev.bronze.raw_user_events`: Non-empty 30d/90d historical event backfill, valid `event_type` enum.
- `data_engineering_dev.silver.cleaned_user_events`: Deduplicated valid events, zero invalid timestamps, zero negative unit prices.
- `data_engineering_dev.silver.quarantined_user_events`: Malformed/quarantined records isolated without failing the SDP pipeline.
- `data_engineering_dev.silver.user_initial_state_seed`: Up to 2,000 user initial state seed rows for Lakebase warm-seeding.
- `data_engineering_dev.ml_features.product_image_embeddings`: Exactly 360 rows, `embedding_dim = 768`, zero null vectors.
- `data_engineering_dev.ml_features.product_visual_similarity`: Non-empty visual cosine similarity pairs across 360 anchor SKUs.
- `data_engineering_dev.ml_features.product_to_product_similarity`: Top-30 ranked candidate pairs per anchor SKU (~10,800 rows).
- `data_engineering_dev.ml_features.product_to_product_top30_packed`: Exactly 360 rows with packed `top_30_candidates` structs.
- `data_engineering_dev.ml_features.subcategory_to_subcategory_similarity`, `category_to_category_similarity`, and `category_subcategory_bestsellers`: Populated fallback lookup tables.

### 1.4 Model Governance Invariants
- Registered Model: `data_engineering_dev.ml_models.lgbm_product_similarity_ranker`
- Required Active Alias: `@Champion`
- Evaluation: Valid `ModelSignature` (15 features including `visual_cosine_sim`) and holdout NDCG@10 / MAP@10 logged in MLflow 3.

### 1.5 Deployment Assets
- Lakeflow Pipeline: `recommender_silver_events_sdp`
- Batch Workflow: `recommender_batch_bootstrap_and_train` (all tasks configured with `max_retries: 0`, `performance_target: STANDARD`)
- On-Demand Visual Refresh Job: `recommender_refresh_visual_embeddings` (`max_retries: 0`)
- On-Demand Zerobus Traffic Producer Job: `recommender_traffic_producer` (`max_retries: 0`, `performance_target: STANDARD`, 10,000-batch Markov rounds up to 10,000,000 batches)
- Real-Time Streaming Job: `recommender_realtime_carousel_stream` (`continuous.task_retry_mode: NEVER`, `performance_target: STANDARD`, `streaming_pause_status: PAUSED` by default in `dev`, Serverless Env v5 + Native Lakebase sink)
- Databricks App: `recommender-webui-dev` (workspace-private Dash + Gunicorn WebUI; when active, state must be `RUNNING` with deployment `SUCCEEDED`)

---

## 2. Imperative Sources of Truth

All MLflow 3, LightGBM/XGBoost, Unity Catalog Feature Engineering, Lakebase, Zerobus, Structured Streaming, Lakeflow Spark Declarative Pipelines, Databricks Apps, and MCP implementations in this project **MUST** adhere to these authoritative references:
1. **Databricks MLflow 3 Documentation**: [`https://docs.databricks.com/aws/en/mlflow/`](https://docs.databricks.com/aws/en/mlflow/)
2. **MLflow Python API Reference (`mlflow`, `mlflow.lightgbm`, `mlflow.xgboost`, `mlflow.models`, `mlflow.pyfunc`, `mlflow.tracing`)**: [`https://mlflow.org/docs/latest/api_reference/python_api/index.html`](https://mlflow.org/docs/latest/api_reference/python_api/index.html)
3. **MLflow MCP Server Documentation**: [`https://mlflow.org/docs/latest/genai/mcp/`](https://mlflow.org/docs/latest/genai/mcp/)
4. **Databricks MLflow 3 Tracing & MCP Server**: [`https://docs.databricks.com/aws/en/mlflow3/genai/tracing/mlflow-mcp`](https://docs.databricks.com/aws/en/mlflow3/genai/tracing/mlflow-mcp)
5. **Databricks AI Dev Kit & Agent Skills**: [`https://github.com/databricks-solutions/ai-dev-kit/tree/main`](https://github.com/databricks-solutions/ai-dev-kit/tree/main)
6. **Databricks Agent Skills (Official AI Tools & Coding Standards)**: [`https://github.com/databricks/databricks-agent-skills`](https://github.com/databricks/databricks-agent-skills)
7. **Databricks Apps Documentation**: [`https://docs.databricks.com/aws/en/dev-tools/databricks-apps/`](https://docs.databricks.com/aws/en/dev-tools/databricks-apps/)
8. **Databricks Lakebase Postgres Documentation**: [`https://docs.databricks.com/aws/en/oltp/projects/`](https://docs.databricks.com/aws/en/oltp/projects/)
9. **Databricks Zerobus Ingest Overview**: [`https://docs.databricks.com/aws/en/ingestion/zerobus-overview`](https://docs.databricks.com/aws/en/ingestion/zerobus-overview)
10. **Databricks Zerobus Ingest API & SDK Guide**: [`https://docs.databricks.com/aws/en/ingestion/zerobus-ingest`](https://docs.databricks.com/aws/en/ingestion/zerobus-ingest)
11. **Databricks Structured Streaming Concepts**: [`https://docs.databricks.com/aws/en/structured-streaming/concepts`](https://docs.databricks.com/aws/en/structured-streaming/concepts)
12. **Apache Spark Structured Streaming Getting Started Guide**: [`https://www.databricks.com/spark/getting-started-with-apache-spark/streaming`](https://www.databricks.com/spark/getting-started-with-apache-spark/streaming)
13. **Streaming on the Data Intelligence Platform (Indrajit Roy & Ray Zhu, Data + AI Summit)**: [`https://www.youtube.com/watch?v=gxipnXaR09Y`](https://www.youtube.com/watch?v=gxipnXaR09Y)
14. **Databricks' Zerobus Event Data Ingestion Deep-Dive Demo (Josue Bogran & Scott Haines)**: [`https://www.youtube.com/watch?v=UNxJor_w8yE`](https://www.youtube.com/watch?v=UNxJor_w8yE) (companion repo: [`newfront/zerobus-flow`](https://github.com/newfront/zerobus-flow))
15. **Lakeflow Spark Declarative Pipelines: Streaming and Batch ETL Deep Dive (Jacek Laskowski)**: [`https://www.youtube.com/watch?v=M0DJCER2Rl4`](https://www.youtube.com/watch?v=M0DJCER2Rl4) (companion book: [`books.japila.pl/spark-declarative-pipelines`](https://books.japila.pl/spark-declarative-pipelines))

---

## 3. Critical Engineering Constraints

0. **Zero Credential Leakage & Proactive Secret Scanning**:
   - Never commit secrets, tokens, or keys (including in `app.yaml`, `databricks.yml`, or `.mcp.json`), always comment Service Principal IDs, and scan all modified/new files.
1. **MLflow 3 & Model Governance Standards**:
   - Always configure `mlflow.set_registry_uri("databricks-uc")`.
   - Disable per-trial model logging during Optuna HPO so individual trials do not pollute the Unity Catalog Model Registry.
   - Log final candidate models with explicit `ModelSignature`, `input_example`, and holdout evaluation metrics.
   - Use movable aliases (`@Champion`, `@Challenger`, `@PreviousChampion`) via `MlflowClient.set_registered_model_alias()`; never use deprecated stages (`Staging`, `Production`).
2. **MLflow 3 Tracing & MLflow MCP Server (`mlflow[databricks,mcp]>=3.5.1`)**:
   - Decorate experiment orchestration, HPO studies, evaluation, and alias governance functions with `@mlflow.trace` and nested `mlflow.start_span()` blocks so coding agents can inspect spans via `mlflow mcp run`.
3. **Functional PySpark Principles (Palantir & Mikołaj Sędek Standards)**:
   - Pure, single-responsibility functions residing in `src/python/modules/`.
   - Tier 1 `Column -> Column` expression builders + Tier 2 `DataFrame -> DataFrame` step functions composed via `.transform()`.
   - Batch column projections via `.withColumns({...})`; never chain multiple `.withColumn()` calls or mutate DataFrames in `for` loops.
   - Explicit `.select()` schema contracts and `StructType` nullability definitions.
   - **Module Length, Function Size, Parameters & Complexity Budgets (Mechanically Enforced)**:
     - **Python Module Length**:
       - **Sweet spot**: **100–500 lines** — small enough to hold in your head at once and easy to navigate without excessive scrolling.
       - **Warning threshold**: **1,000 lines** (matching Pylint's default `max-module-lines = 1000`). Crossing 1,000 lines usually indicates multiple unrelated responsibilities that should be split into a package or focused sibling modules.
       - **When to ignore the limit (Cohesion beats line count)**: A cohesive 1,200-line module doing one well-defined job (e.g., a single parser or state machine) is better than six fragmented 200-line files that force jumping back and forth to follow the logic (as in Python's standard library). Split along genuine responsibility boundaries, never arbitrarily.
     - **Python Function Parameters**:
       - **Sweet spot**: **0–3 parameters** — easy to read, remember, and unit test.
       - **Warning threshold**: **> 5 parameters** (flagged by Pylint `max-args` and Ruff `PLR0913` by default, `max-args = 5`).
       - **How to fix too many parameters**:
         1. **Group related data**: Bundle cohesive related arguments (e.g., `host`, `port`, `user`, `password`, or pipeline/connection/ranking options) into a frozen `@dataclass(frozen=True)` (preferring Pydantic dataclasses where validation helps) or `NamedTuple`.
         2. **Use keyword-only arguments (`*`)**: When a function genuinely needs many optional settings (common in configuration, CLI, or data-science APIs), enforce keyword-only arguments with `*`.
      - **Function Size & Complexity Hard Ceilings**: Target **15–35 lines** per function (methods/properties **5–25 lines**), **$\le 50$ statements** (`PLR0915`), **McCabe cyclomatic complexity $< 10$** (`C901`, `max-complexity = 9`), **cognitive complexity $\le 15$** (`complexipy`), **$\le 9$ branches** (`PLR0912`), **$\le 6$ returns** (`PLR0911`), and **$\le 5$ parameters** (`PLR0913`, sweet spot 0–3).
     - **Orchestrator + Named Phase Helpers**: Pipeline/workflow entrypoints must read top-to-bottom like a concise table of contents (20–35 lines), delegating each cohesive phase (DDL bootstrap, schema/data preparation, validation, I/O persistence, telemetry) to single-responsibility helper functions.
     - **Flatten Nesting & Branching**: Use fail-fast guard clauses and early `return`/`continue`/`raise` statements instead of deeply nested `if/else` pyramids; replace $> 3$-branch `if/elif` chains with declarative dispatch maps (`dict[str, Callable]`) or Spark `F.create_map`/`F.element_at`; extract inner loop bodies into atomic helpers, comprehensions, or generators.
     - **Pure Core, Thin I/O Shell (No Over-Fragmentation)**: Separate pure domain transformations from I/O, retries, and logging so helpers are independently unit-testable, without creating trivial 1–2 line single-use pass-through wrappers that obscure control flow.
      - **Automated Pre-Commit & CI Gates**: Enforced via standard pre-commit hooks in `.pre-commit-config.yaml`: Ruff (`C901`, `PLR0911`, `PLR0912`, `PLR0913`, `PLR0915` in `pyproject.toml`), `complexipy` (`--max-complexity-allowed 15`), and Pylint `C0302` (`--disable=all --enable=too-many-lines --max-module-lines=1000`, opt-out via `# pylint: disable=too-many-lines` on line 1 for cohesive modules).
   - **Zero Magic Numbers and Strings**: Move all thresholds, weights, window lengths, status codes, rates, timeouts, and literals to function arguments with sensible default values or module-level documented constants accompanied by explanatory comments.
   - **Refactor Complex Logical Operations (Palantir Standards)**: Keep boolean expressions inside `.filter()` or `F.when()` to at most 3 expressions inline. Group complex conditions into descriptive, named boolean Column variables.
   - **Limit Chaining of Expressions & Isolate Contexts (Palantir Standards)**: Avoid chaining heterogeneous operations (`.select`, `.filter`, `.withColumns`, `.join`) in a single multi-line statement. Keep chains to at most 3–5 statements per logical concern; never use `\` for line breaks—wrap multiline expressions in parentheses.
4. **Object-Oriented Programming (OOP) & Architecture Standards**:
   - **Dependency Injection over Singletons**: Always prefer dependency injection over singletons or ambient global state. Pass collaborating services, connection pools, token providers, clocks, and configurations as explicit constructor or method arguments.
   - **Composition over Inheritance**: Prefer object composition (delegation, `typing.Protocol` interfaces, composite components) over deep inheritance hierarchies. Inherit only when extending third-party framework classes (e.g., `mlflow.pyfunc.PythonModel`, `StreamingQueryListener`).
   - **Prototypes over Factory Methods**: Prefer prototype cloning/copying (`dataclasses.replace`, `.clone()`, prototype instances) over complex factory classes when generating variants of configured objects.
   - **Factory Method Discipline**: Restrict factory methods to legitimate polymorphic dispatch based on runtime configuration strings (e.g., selecting an image encoder backend) or deserialization from dynamic wire formats.
   - **Pydantic Dataclasses over Standard Dataclasses**: Use Pydantic dataclasses (`from pydantic.dataclasses import dataclass`) where runtime validation, type coercion, or data contract enforcement is beneficial.
   - **Small Methods & Cohesive Properties**: Keep methods and properties small (5–25 lines) with single logical responsibility; properties must be fast and side-effect-free.
5. **Databricks Lakebase Postgres Standards**:
   - Manage projects, branches, and autoscaling compute via modern `databricks postgres` CLI / SDK APIs (`w.postgres`).
   - Configure explicit Postgres 17 `GRANT USAGE ON SCHEMA public` and `GRANT SELECT ON TABLE ... TO PUBLIC` on serving tables so the managed Databricks App Service Principal can query tables owned by the batch/streaming Service Principal.
   - Enforce OAuth / Databricks Service Principal authentication; never place database credentials or passwords in configurations or code.
6. **Databricks Zerobus Ingest Standards**:
   - Ingest high-volume telemetry and streaming events directly into pre-created Unity Catalog Managed Delta tables using official Zerobus gRPC SDKs (`zerobus.sdk` with non-blocking `ingest_records_offset()` / `ingest_record_offset()` + `AckCallback`).
   - Configure an explicit external catalog `MANAGED LOCATION` (`storage_root`)—never rely on default serverless workspace storage for Zerobus targets—and grant explicit `USE CATALOG`, `USE SCHEMA`, `SELECT`, and `MODIFY` privileges directly to the Service Principal.
   - Resolve Zerobus OAuth credentials strictly via environment variables or Databricks Secret Scopes (`recommender-zerobus-<target>`) provisioned via `scripts/provision_zerobus_secret_scope.py`.
   - When authoring Protobuf schemas (`FileDescriptorSet`), nest all dependent sub-messages and enums inside a **single root `message`**, and represent enum wire fields as `string` constrained via `buf.validate` (`string.in`).
7. **Apache Spark Structured Streaming & Lakeflow SDP Standards**:
   - Match engine to SLA: use **Enzyme-backed Materialized Views** (`@dp.materialized_view`) for incremental Silver/Gold SQL batch semantics; **Lakeflow Streaming Tables** (`from pyspark import pipelines as dp`, `@dp.table`, `dp.create_auto_cdc_flow`) for managed streaming/CDC pipelines with automatic per-flow checkpoints (never set manual `checkpointLocation` inside SDP, and validate DAGs via `spark-pipelines dry-run` / `databricks bundle validate`); and raw **Structured Streaming** for sub-second operational SLAs or custom stateful logic.
   - **Declarative Python Imports in Lakeflow SDP & DABs (Never Mutate `sys.path`)**: Configure `root_path: "${workspace.file_path}"` on `resources.pipelines.*` in `databricks.yml` so Lakeflow SDP natively adds the bundle source root to `sys.path` before executing pipeline Python files, and declare third-party packages or built wheels in `environment.dependencies`. For non-SDP jobs, package shared modules into the bundle wheel (`artifacts` + `python_wheel_task`). **Never** add runtime `sys.path` crawlers, `Path(__file__).parents` probes, or custom `pipeline.bundle_files_root` Spark conf workarounds.
   - For Serverless Structured Streaming (`environment_version: "5"`), use `transformWithStateInPandas` (`StatefulProcessor` with RocksDB `RocksDBStateStoreProvider`) + warm `Trigger.AvailableNow()` snapshot-refresh loop writing to the native Databricks Lakebase Postgres sink (`format("postgresql")`) alongside persistent UC Volume `checkpointLocation` and event-time watermarking (`withWatermark()`).
8. **Databricks Apps Standards**:
   - Declare environment variables via `app.yaml` `valueFrom` (e.g., `valueFrom: "database"`, `valueFrom: "product-images-volume"`). Never hardcode warehouse IDs or database passwords.
   - Bind HTTP servers to `0.0.0.0` on port `DATABRICKS_APP_PORT` (default `8000`). Never bind to `8080`.
   - Keep `src/apps/recommender_webui` completely self-contained (zero `from src...` imports so standalone Databricks App deployments never break).
   - Use the auto-injected application Service Principal (`Config()`) for backend operations, and scope `CAN_USE` strictly to authenticated workspace users (`app_viewer_group`).

---

## 4. Local Testing & Verification (`pytest` & `pytest-mock`)

All unit and integration tests must strictly adhere to these core testing standards:
1. **Tests Folders Reflect Python Modules**: Mirror `src/python/modules/<layer>/<module>.py` 1:1 in `tests/modules/<layer>/test_<module>.py`.
2. **Always Use `pytest.fixture` to Provide Data to Tests**: Never instantiate repetitive test DataFrames or dictionaries inline inside test function bodies.
3. **Use `@pytest.mark.parametrize` for Multi-Case Testing**: Consolidate related boundary conditions and variants into parametrized tests with explicit `ids=[...]`.
4. **Use `pytest-mock` (`mocker` fixture) Instead of `unittest.mock`**: Always inject the `mocker` fixture rather than importing from `unittest.mock`.

Commands for running tests and quality checks:
```bash
# Install frozen dev & app dependencies
uv sync --frozen --extra app --extra dev

# Run parallel test suite with branch coverage enforcement
uv run pytest -v -n 4 --dist=loadgroup --cov=src/python --cov-branch --cov-fail-under=85 tests/

# Static analysis, complexity, formatting, YAML, and security checks
uv run ruff check src/python src/apps scripts tests
uv run complexipy --max-complexity-allowed 15 --failed src/python src/apps scripts
uv run pylint --recursive=y --disable=all --enable=too-many-lines --max-module-lines=1000 --score=no src/python src/apps scripts
uv run black --check --line-length=120 src/python src/apps scripts tests
uv run mypy src/python tests scripts
uv run bandit -c bandit.yaml -r src/python -ll -ii
uv run interrogate -v --fail-under 95 src/python
uv run yamllint -c .yamllint.yml .github/workflows databricks.yml
```

---

## 5. Deployment via Databricks Asset Bundles (DAB)

- Deployment manifest: [`databricks.yml`](../databricks.yml)
- Reference DDLs & Grants: [`sql/01_unity_catalog_ddls_and_grants.sql`](../sql/01_unity_catalog_ddls_and_grants.sql), [`sql/02_lakebase_postgres_ddls_and_grants.sql`](../sql/02_lakebase_postgres_ddls_and_grants.sql)
- Secret Scope Provisioner: [`scripts/provision_zerobus_secret_scope.py`](../scripts/provision_zerobus_secret_scope.py)
- Standard bundle commands (`dev`):
  ```bash
  export BUNDLE_VAR_deploy_service_principal_id="<deploy-service-principal-id>"
  databricks bundle validate --target dev --profile dev
  databricks bundle deploy --target dev --profile dev
  databricks bundle run recommender_batch_bootstrap_and_train --target dev --profile dev
  ```

---

## 6. Skills Reference

Domain skills are available in `.gemini/skills/` (and mirrored in `.github/copilot/skills/`):
- `databricks-apps`, `databricks-apps-python`, `databricks-app-design`, `databricks-aibi-dashboards`, `databricks-ai-functions`
- `databricks-python-sdk`, `databricks-vector-search`, `databricks-metric-views`, `databricks-lakeflow-connect`, `databricks-core`
- `databricks-dbsql`, `databricks-data-discovery`, `databricks-execution-compute`, `databricks-serverless-migration`
- `databricks-lakebase`, `databricks-spark-declarative-pipelines`, `databricks-spark-structured-streaming`, `databricks-zerobus-ingest`
- `databricks-ml-training`, `mlflow-xgboost-python-api`, `databricks-mlflow-evaluation`, `databricks-mlflow-tracing`, `databricks-model-serving`
- `databricks-genie-code-cli`, `databricks-bundles`, `databricks-jobs`, `databricks-mcps`, `databricks-docs`
- `databricks-aws-unity-catalog`, `databricks-aws-workspace`, `databricks-data-vault-2-0`, `databricks-dqx`
- `pytest`, `pytest-coverage`, `functional-programming`, `pyspark-style-guide`, `lakehouse-sql-style-guide`, `kimball-dimensional-modeling`, `github-workflows`
