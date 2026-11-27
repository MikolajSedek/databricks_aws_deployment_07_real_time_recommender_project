# Gemini Developer & Agent Guidelines

Project: **Enterprise MLflow 3 & XGBoost Experimentation, Feature Store & Model Governance on Databricks AWS**
Upstream Data Platform: **[`databricks_aws_deployment_05_data_vault_and_dwh`](https://github.com/MikolajSedek/databricks_aws_deployment_05_data_vault_and_dwh)**

This document provides architectural standards, imperative sources of truth, critical engineering constraints, and development workflows for Gemini agents working in this repository.

---

## TOP PRIORITY: Mandatory Security Guardrails (Zero Secret Leakage)

> [!CAUTION]
> ### STRICT PROHIBITION ON CREDENTIAL LEAKS & MANDATORY SECRET SCANNING
>
> 1. **NEVER Place Databricks Service Principal Secrets, PAT Tokens, or AWS Secret Keys in Any File**:
>    - **Absolute Prohibition**: Never write, hardcode, paste, commit, or reference plaintext Databricks Service Principal secrets (`DATABRICKS_CLIENT_SECRET`, `ARM_CLIENT_SECRET`), AWS secret access keys (`AWS_SECRET_ACCESS_KEY`), session tokens (`AWS_SESSION_TOKEN`), Databricks Personal Access Tokens (`DATABRICKS_TOKEN`, `dapi...`), passwords, or private keys into any newly created or updated files (e.g., `databricks.yml`, `app.yaml`, `.mcp.json`, `.vscode/mcp.json`, `.cursor/mcp.json`, Terraform configs, GitHub Actions workflows, Python modules, shell scripts, notebooks, or documentation).
>    - **MLflow MCP Config Guardrail**: When configuring the MLflow MCP server (`mlflow mcp run`), **NEVER** include `"DATABRICKS_TOKEN": "<your-token>"` or plaintext secrets in `.mcp.json` or IDE configs. Supply authentication exclusively through secure runtime environment variables (`DATABRICKS_HOST`, `DATABRICKS_CLIENT_ID`, `DATABRICKS_CLIENT_SECRET`) or Databricks CLI profiles.
>    - **Runtime & Vault Injection Only**: All sensitive credentials must be supplied exclusively through secure runtime environment variables or vault secret managers (e.g., GitHub Actions Secrets, Databricks Secret Scopes `dbutils.secrets.get()`, or AWS Secrets Manager).
>
> 2. **Service Principal IDs for Deployment Require Explicit Purpose Comments**:
>    - **Deployment Configuration**: When a Databricks Service Principal Application/Client ID (`service_principal_name`, `client_id`, `DATABRICKS_CLIENT_ID`) or AWS Account ID / IAM Role ARN is legitimately required for deployment configurations (e.g., `databricks.yml` `run_as` blocks, Terraform provider definitions, or CI/CD job configurations), you **MUST** accompany it with a clear, descriptive comment explaining its purpose and explicitly stating that the corresponding secret must never be committed to code or configuration files.
>    - **Compliant Pattern**:
>      ```yaml
>      # Databricks Service Principal Application ID used for automated headless bundle deployment and MLflow job execution.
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
>      - OAuth client secrets, private keys, high-entropy tokens, or password strings
>    - **Verification**: Run pre-commit hooks (`detect-secrets`, `detect-aws-credentials`, `bandit -c bandit.yaml`) and secret scanning checks. Immediately sanitize, scrub, and replace any detected credentials with environment variable bindings before saving.

---

## 1. Imperative Sources of Truth

All MLflow 3, XGBoost, Unity Catalog Feature Engineering, Lakebase, Zerobus, Structured Streaming, Lakeflow Spark Declarative Pipelines, Databricks Apps, and MCP implementations in this project **MUST** adhere to these authoritative references:
1. **Databricks MLflow 3 Documentation**: [`https://docs.databricks.com/aws/en/mlflow/`](https://docs.databricks.com/aws/en/mlflow/)
2. **MLflow Python API Reference (`mlflow`, `mlflow.xgboost`, `mlflow.models`, `mlflow.pyfunc`, `mlflow.tracing`)**: [`https://mlflow.org/docs/latest/api_reference/python_api/index.html`](https://mlflow.org/docs/latest/api_reference/python_api/index.html)
3. **MLflow MCP Server Documentation**: [`https://mlflow.org/docs/latest/genai/mcp/`](https://mlflow.org/docs/latest/genai/mcp/)
4. **Databricks MLflow 3 Tracing & MCP Server**: [`https://docs.databricks.com/aws/en/mlflow3/genai/tracing/mlflow-mcp`](https://docs.databricks.com/aws/en/mlflow3/genai/tracing/mlflow-mcp)
5. **Databricks AI Dev Kit & Agent Skills**: [`https://github.com/databricks-solutions/ai-dev-kit/tree/main`](https://github.com/databricks-solutions/ai-dev-kit/tree/main)
6. **Databricks Agent Skills (Official AI Tools & Coding Standards)**: [`https://github.com/databricks/databricks-agent-skills`](https://github.com/databricks/databricks-agent-skills)
7. **Databricks Apps Documentation**: [`https://docs.databricks.com/aws/en/dev-tools/databricks-apps/`](https://docs.databricks.com/aws/en/dev-tools/databricks-apps/)
   - Serverless application hosting platform supporting AppKit (Node.js/TypeScript/React), Python backends (FastAPI, Streamlit, Dash, Flask, Gradio), declarative `valueFrom` resource binding, and dual Service Principal / On-Behalf-Of (OBO) user authorization.
8. **Upstream Data Platform (Project 05 — Data Vault 2.0 & Kimball DWH)**: [`https://github.com/MikolajSedek/databricks_aws_deployment_05_data_vault_and_dwh`](https://github.com/MikolajSedek/databricks_aws_deployment_05_data_vault_and_dwh)
9. **Databricks Lakebase Postgres Documentation**: [`https://docs.databricks.com/aws/en/oltp/projects/`](https://docs.databricks.com/aws/en/oltp/projects/)
   - Fully managed OLTP Postgres database integrated into Databricks platform, supporting automatic scaling, instant branching, native Unity Catalog integration, synced tables (`UC Delta -> Postgres`), Lakebase CDF (`Postgres -> Delta`), and low-latency transactional serving for real-time applications and online feature stores.
10. **Databricks Zerobus Ingest Overview**: [`https://docs.databricks.com/aws/en/ingestion/zerobus-overview`](https://docs.databricks.com/aws/en/ingestion/zerobus-overview)
    - Push-based streaming ingestion API writing directly into Unity Catalog Delta tables at scale without requiring intermediate message brokers (Kafka/Kinesis), achieving ~150ms durability acknowledgment and ~5s SQL query readiness.
11. **Databricks Zerobus Ingest API & SDK Guide**: [`https://docs.databricks.com/aws/en/ingestion/zerobus-ingest`](https://docs.databricks.com/aws/en/ingestion/zerobus-ingest)
    - Practical ingestion implementation using Zerobus gRPC SDKs (Python, Rust, Go, Java, TypeScript, .NET, C++), REST API, OpenTelemetry OTLP (traces, logs, metrics), MQTT v5, and Kafka-compatible protocol adapters.
12. **Databricks Structured Streaming Concepts**: [`https://docs.databricks.com/aws/en/structured-streaming/concepts`](https://docs.databricks.com/aws/en/structured-streaming/concepts)
    - Unified streaming architecture supporting Real-Time Mode (RTM, `trigger(realTime=...)` sub-second operational pipelines) and Micro-Batch mode (analytical ETL pipelines), Delta Lake streaming source/sink semantics, Auto Loader, rate limits, and Lakeflow pipelines.
13. **Apache Spark Structured Streaming Getting Started Guide**: [`https://www.databricks.com/spark/getting-started-with-apache-spark/streaming`](https://www.databricks.com/spark/getting-started-with-apache-spark/streaming)
    - Primitives for streaming DataFrames, sliding/tumbling windows, event-time watermarking, stateful transformations (`transformWithState`), triggers, output modes (`append`, `update`, `complete`), and streaming joins.
14. **Streaming on the Data Intelligence Platform (Indrajit Roy & Ray Zhu, Data + AI Summit)**: [`https://www.youtube.com/watch?v=gxipnXaR09Y`](https://www.youtube.com/watch?v=gxipnXaR09Y)
    - Architectural decision framework across Enzyme-backed Materialized Views, Lakeflow Streaming Tables, and Structured Streaming (`transformWithState` & Real-Time Mode).
15. **Databricks' Zerobus Event Data Ingestion Deep-Dive Demo (Josue Bogran & Scott Haines)**: [`https://www.youtube.com/watch?v=UNxJor_w8yE`](https://www.youtube.com/watch?v=UNxJor_w8yE) (companion repo: [`newfront/zerobus-flow`](https://github.com/newfront/zerobus-flow))
    - Brokerless Zerobus gRPC/Protobuf ingestion into Unity Catalog Managed Delta tables, catalog `MANAGED LOCATION` prerequisites, single root-message `FileDescriptorSet` rules, `buf.validate` string enums, and Zerobus vs. Kafka vs. Real-Time Mode trade-offs.
16. **Lakeflow Spark Declarative Pipelines: Streaming and Batch ETL Deep Dive (Jacek Laskowski)**: [`https://www.youtube.com/watch?v=M0DJCER2Rl4`](https://www.youtube.com/watch?v=M0DJCER2Rl4) (companion book: [`books.japila.pl/spark-declarative-pipelines`](https://books.japila.pl/spark-declarative-pipelines))
    - Apache Spark 4.1+ `pyspark.pipelines` (`@dp.table`, `@dp.materialized_view`, `dp.create_auto_cdc_flow`), Spark Connect gRPC `DataflowGraph` resolution, automatic per-flow checkpointing, and `spark-pipelines` CLI (`init`, `dry-run`, `run`).

---

## 2. Architecture Overview & Upstream Data Contracts

This repository consumes governed Gold Kimball Star Schema views produced by **Project 05 (`databricks_aws_deployment_05_data_vault_and_dwh`)** in catalog `data_engineering_dev` and implements an end-to-end **MLflow 3 + XGBoost** MLOps lifecycle across two machine learning domains:

1. **Upstream Gold Views (`data_engineering_dev.gold`)**:
   - `data_engineering_dev.gold.vw_ml_customer_churn_features`:
     - **Grain**: One row per active customer (`sk_user`, `user_id`).
     - **Attributes**: `country_code`, `loyalty_tier`, `calculated_customer_segment`, `total_orders`, `total_net_revenue_usd`, `avg_order_value_usd`, `total_events_count`, `distinct_sessions_count`, `avg_session_duration_sec`, `page_view_count`, `add_to_cart_count`, `checkout_start_count`, `purchase_event_count`, `product_search_count`, `days_since_last_order`, `days_since_last_event`, `cart_to_purchase_rate`, `churn_risk_score`, and binary target `is_churn_candidate`.
   - `data_engineering_dev.gold.vw_ml_product_affinity_features`:
     - **Grain**: One row per active product (`sk_product`, `product_id`).
     - **Attributes**: `product_name`, `category`, `subcategory`, `unit_price`, `gross_margin_pct`, `total_orders`, `distinct_buyers_count`, `total_units_sold`, `total_net_revenue_usd`, `total_events_count`, `repeat_purchase_ratio`, `category_revenue_share_pct`, `cart_to_purchase_rate`, and continuous target `affinity_index_score`.
2. **Feature Engineering & Unity Catalog Feature Store (`data_engineering_dev.ml_features`)**:
   - Pure functional PySpark feature engineering in `src/python/modules/features/feature_engineering.py` encodes categorical attributes and derives interaction ratios using `.withColumns({...})` and `.transform()`.
   - Governed Unity Catalog Feature Tables registered via `FeatureEngineeringClient`:
     - `data_engineering_dev.ml_features.fe_customer_churn_features` (Primary Key: `user_id`)
     - `data_engineering_dev.ml_features.fe_product_affinity_features` (Primary Key: `product_id`)
3. **Optuna Hyperparameter Optimization & MLflow 3 Experiment Tracking (`mlflow.xgboost` + `@mlflow.trace`)**:
   - **Customer Churn Classification (`XGBClassifier`)**: Experiment `/Shared/mlflow_xgboost_customer_churn`, optimizing validation `val_roc_auc` across nested Optuna TPE child runs with class-imbalance `scale_pos_weight`.
   - **Product Affinity Regression (`XGBRegressor`)**: Experiment `/Shared/mlflow_xgboost_product_affinity`, optimizing validation `val_rmse` / `val_r2` across nested Optuna TPE child runs.
   - Instrumented with `@mlflow.trace` and `mlflow.start_span()` for programmatic trace inspection via the **MLflow MCP Server (`mlflow-mcp`)**.
4. **Unity Catalog Model Registry (`data_engineering_dev.ml_models`) & `@Champion` / `@Challenger` Governance**:
   - Final candidates retrained on Train + Validation splits, evaluated on untouched Holdout Test sets with `mlflow.evaluate()`, logged in Universal Binary JSON (`model_format="ubj"`) with inferred `ModelSignature` and `input_example`, and registered to Unity Catalog (`databricks-uc`):
     - `data_engineering_dev.ml_models.xgb_customer_churn_classifier`
     - `data_engineering_dev.ml_models.xgb_product_affinity_regressor`
   - Automated Champion/Challenger promotion assigns movable `@Champion`, `@PreviousChampion`, and `@Challenger` aliases via `MlflowClient.set_registered_model_alias()`.
5. **Distributed Batch Inference (`data_engineering_dev.ml_predictions`)**:
   - Distributed Spark scoring via `fe.score_batch()` and `mlflow.pyfunc.spark_udf(..., env_manager="local")` writing governed prediction tables:
     - `data_engineering_dev.ml_predictions.pred_customer_churn_xgboost`
     - `data_engineering_dev.ml_predictions.pred_product_affinity_xgboost`
6. **Real-Time Streaming, Ingestion & Operational OLTP Serving**:
   - **Zerobus Direct Ingestion**: High-throughput gRPC/Protobuf producer telemetry and event streams written straight to Unity Catalog Managed Delta tables with zero broker hops, WAL buffering (preventing small files), ~150ms durability, and ~5s SQL readiness.
   - **Structured Streaming & Lakeflow Declarative Pipelines**: Enzyme-backed Materialized Views for incremental SQL Silver/Gold rollups, Lakeflow Streaming Tables (`pyspark.pipelines as dp`) with automatic per-flow checkpointing and `AUTO CDC` (SCD1/SCD2), and Structured Streaming with `transformWithState` (`StatefulProcessor`) and Real-Time Mode (`trigger(realTime="5 minutes")`) for sub-second operational actions.
   - **Lakebase Postgres Operational Serving**: Low-latency transactional applications, online feature stores, and agent state stores backed by serverless autoscaling Postgres with instant branching, synced tables from Unity Catalog Delta tables, and Lakebase CDF change streaming.
7. **Databricks Apps Operational Serving**:
   - High-performance operational serving and user interfaces hosted on serverless **Databricks Apps**:
     - Python FastAPI backends (`uvicorn app:app --port 8000`) for async REST API scoring and Lakebase point lookups.
     - Full-stack AppKit (React/TypeScript) for rich interactive data exploration and Metric Views.
     - Automated bundle deployment via `databricks.yml` (`resources.apps`).

---

## 3. Critical Engineering Constraints

0. **Zero Credential Leakage & Proactive Secret Scanning**:
   - Never commit secrets, tokens, or keys (including in `app.yaml`, `databricks.yml`, or `.mcp.json`), always comment Service Principal IDs, and scan all modified/new files.
1. **MLflow 3 & `mlflow.xgboost` Standards**:
   - Always configure `mlflow.set_registry_uri("databricks-uc")`.
   - Use `mlflow.xgboost.autolog(log_models=False, silent=True)` during Optuna trials so individual HPO trials do not pollute the Unity Catalog Model Registry.
   - Log final candidate models with `name="model"`, `model_format="ubj"`, `signature=infer_signature(...)`, and `input_example=...` (via `fe.log_model` when bound to a UC `TrainingSet`, or `mlflow.xgboost.log_model`).
   - Use movable aliases (`@Champion`, `@Challenger`, `@PreviousChampion`) via `MlflowClient.set_registered_model_alias()`; never use deprecated stages (`Staging`, `Production`).
2. **MLflow 3 Tracing & MLflow MCP Server (`mlflow[databricks,mcp]>=3.5.1`)**:
   - Decorate experiment orchestration, HPO studies, evaluation, and alias governance functions with `@mlflow.trace` and nested `mlflow.start_span()` blocks so coding agents can inspect spans via `mlflow mcp run`.
3. **Functional PySpark Principles (Palantir & Mikołaj Sędek Standards)**:
   - Pure, single-responsibility functions residing in `src/python/modules/`.
   - Tier 1 `Column -> Column` expression builders + Tier 2 `DataFrame -> DataFrame` step functions composed via `.transform()`.
   - Batch column projections via `.withColumns({...})`; never chain multiple `.withColumn()` calls or mutate DataFrames in `for` loops.
   - Explicit `.select()` schema contracts and `StructType` nullability definitions.
    - **Function Length, Complexity & Decomposition Budgets (Mechanically Enforced)**:
      - **Hard Ceilings**: Keep every function **$\le 70$ physical lines** (target **15–35 lines**; methods/properties **5–25 lines**), **$\le 50$ statements** (`PLR0915`), **McCabe cyclomatic complexity $< 10$** (`C901`, `max-complexity = 9`), **$\le 9$ branches** (`PLR0912`), **$\le 6$ returns** (`PLR0911`), **control-flow nesting depth $\le 3$** (`elif`-aware), and **loop nesting depth $\le 2$** (zero 3+ level nested loops). Keep modules cohesive and **$\le 250\text{--}300$ lines**.
      - **Lean Signatures**: Avoid passing sprawling positional argument lists ($\ge 6$ required args); group cohesive parameters into frozen Pydantic dataclasses / config objects (`@dataclass(frozen=True)`).
      - **Orchestrator + Named Phase Helpers**: Pipeline/workflow entrypoints must read top-to-bottom like a concise table of contents (20–35 lines), delegating each cohesive phase (DDL bootstrap, schema/data preparation, validation, I/O persistence, telemetry) to single-responsibility helper functions.
      - **Flatten Nesting & Branching**: Use fail-fast guard clauses and early `return`/`continue`/`raise` statements instead of deeply nested `if/else` pyramids; replace $> 3$-branch `if/elif` chains with declarative dispatch maps (`dict[str, Callable]`) or Spark `F.create_map`/`F.element_at`; extract inner loop bodies into atomic helpers, comprehensions, or generators.
      - **Pure Core, Thin I/O Shell (No Over-Fragmentation)**: Separate pure domain transformations from I/O, retries, and logging so helpers are independently unit-testable, without creating trivial 1–2 line single-use pass-through wrappers that obscure control flow.
      - **Automated Pre-Commit & CI Gates**: Enforced via Ruff (`C901`, `PLR0911`, `PLR0912`, `PLR0915` in `pyproject.toml`) and `scripts/check_function_complexity.py` in `.pre-commit-config.yaml`.
   - **Zero Magic Numbers and Strings**: Move all thresholds, weights, window lengths, status codes, rates, timeouts, and literals to function arguments with sensible default values or module-level documented constants accompanied by explanatory comments.
   - **Refactor Complex Logical Operations (Palantir Standards)**: Keep boolean expressions inside .filter() or F.when() to at most 3 expressions inline. Group complex conditions into descriptive, named boolean Column variables (e.g. is_active = (has_registration | has_operator)). Eliminate nested parenthesis soup and redundant sub-conditions.
   - **Limit Chaining of Expressions & Isolate Contexts (Palantir Standards)**: Avoid chaining heterogeneous operations (.select, .filter, .withColumns, .join) in a single multi-line statement. Divide into clear, sequential logical steps (Step 1: select & filter; Step 2: derive with .withColumns(); Step 3: joins; Step 4: final schema contract .select()). Keep chains to at most 3–5 statements per logical concern; extract longer chains into named functions. Never use \\ for line breaks; wrap multiline expressions in parentheses.
4. **Object-Oriented Programming (OOP) & Architecture Standards**:
   - **Dependency Injection over Singletons**: Always prefer dependency injection over singletons or ambient global state. Pass collaborating services, connection pools, token providers, clocks, and configurations as explicit constructor or method arguments, defaulting to standard implementations.
   - **Composition over Inheritance**: Always prefer object composition (delegation, `typing.Protocol` interfaces, composite components) over deep inheritance hierarchies. Inherit only when extending third-party framework classes (e.g. `mlflow.pyfunc.PythonModel`, `StreamingQueryListener`).
   - **Prototypes over Factory Methods**: Prefer prototype cloning/copying (`dataclasses.replace`, `.clone()`, prototype instances) over complex factory classes or methods when generating variants of configured objects.
   - **Factory Method Discipline**: Restrict factory methods to cases with legitimate polymorphic dispatch based on runtime configuration strings (e.g. selecting an image encoder backend) or deserialization from dynamic wire formats.
   - **Pydantic Dataclasses over Standard Dataclasses**: Use Pydantic dataclasses (`from pydantic.dataclasses import dataclass`) where runtime validation, type coercion, or data contract enforcement is beneficial.
   - **Small Methods & Cohesive Properties**: Keep methods and properties small (ideally 5–25 lines) with single logical responsibility. Properties must be fast, side-effect-free accessors.
5. **Databricks Lakebase Postgres Standards**:
   - Manage projects, branches, and autoscaling compute via modern `databricks postgres` CLI / SDK APIs (`w.postgres`).
   - Synchronize governed Unity Catalog Delta tables into Lakebase using `postgres_synced_tables` or DAB configurations for sub-millisecond application reads and online ML feature retrieval.
   - Enforce OAuth / Databricks Service Principal authentication; never place database credentials or passwords in configurations or code.
6. **Databricks Zerobus Ingest Standards**:
   - Ingest high-volume telemetry and streaming events directly into pre-created Unity Catalog Managed Delta tables using official Zerobus gRPC SDKs (`zerobus.sdk` with non-blocking `ingest_record_offset()` + `AckCallback`) or REST/OTLP/MQTT endpoints; skip Kafka/Kinesis unless multi-consumer non-Lakehouse pub/sub fan-out is required.
   - Configure an explicit external catalog `MANAGED LOCATION` (`storage_root`)—never rely on default serverless workspace storage for Zerobus targets—and grant explicit `USE CATALOG`, `USE SCHEMA`, `SELECT`, and `MODIFY` privileges directly to the Service Principal.
   - When authoring Protobuf schemas (`FileDescriptorSet`), nest all dependent sub-messages and enums inside a **single root `message`**, and represent enum wire fields as `string` constrained via `buf.validate` (`string.in`) so Delta columns land as readable strings rather than integers.
7. **Apache Spark Structured Streaming & Lakeflow SDP Standards**:
   - Match engine to SLA: use **Enzyme-backed Materialized Views** (`@dp.materialized_view`) for incremental Silver/Gold SQL batch semantics; **Lakeflow Streaming Tables** (`from pyspark import pipelines as dp`, `@dp.table`, `dp.create_auto_cdc_flow`) for managed streaming/CDC pipelines with automatic per-flow checkpoints (never set manual `checkpointLocation` inside SDP, and validate DAGs via `spark-pipelines dry-run` / `databricks bundle validate`); and raw **Structured Streaming** for sub-second operational SLAs or custom stateful logic.
   - **Declarative Python Imports in Lakeflow SDP & DABs (Never Mutate `sys.path`)**: Configure `root_path: "${workspace.file_path}"` on `resources.pipelines.*` in `databricks.yml` so Lakeflow SDP natively adds the bundle source root to `sys.path` before executing pipeline Python files (enabling clean top-level `from src.python.modules...` imports), and declare third-party packages or built wheels in `environment.dependencies` (never in pipeline `libraries`, which is strictly for pipeline source definitions). For non-SDP jobs, package shared modules into the bundle wheel (`artifacts` + `python_wheel_task`). **Never** add runtime `sys.path` crawlers, `Path(__file__).parents` probes, or custom `pipeline.bundle_files_root` Spark conf workarounds in Python source files.
   - For Real-Time Mode (RTM, ~5ms–500ms operational latency), use `.trigger(realTime="5 minutes")` with `.outputMode("update")`, `spark.databricks.streaming.realTimeMode.enabled=true`, Photon disabled, and fixed-size classic compute—never use unsupported `.trigger(continuous=...)`.
   - For custom stateful streaming, use `transformWithState` (`StatefulProcessor` with RocksDB `RocksDBStateStoreProvider`, `ValueState`/`ListState`/`MapState`, and `ttlDurationMs`/timers) alongside persistent UC Volume `checkpointLocation` and event-time watermarking (`withWatermark()`).
8. **Databricks Apps Standards**:
   - Select the appropriate framework: **AppKit** (TypeScript/React) for full-stack data apps; **FastAPI** (`uvicorn app:app --port 8000`) for Python backends and ML inference proxying.
   - Declare environment variables via `app.yaml` `valueFrom` (e.g. `valueFrom: "sql-warehouse"`, `valueFrom: "database"`). Never hardcode warehouse IDs or database passwords.
   - Bind HTTP servers to `0.0.0.0` on port `DATABRICKS_APP_PORT` (default `8000`). Never bind to `8080`.
   - Use the auto-injected application Service Principal (`Config()`) for backend operations, and forward `x-forwarded-access-token` only when user row-level access control is required.

---

## 4. Local Testing & Verification (`pytest` & `pytest-mock`)

All unit and integration tests must strictly adhere to these core testing standards:
1. **Tests Folders Reflect Python Modules**:
   - The directory layout in `tests/` must strictly mirror `src/python/modules/` (e.g. `src/python/modules/<layer>/<module>.py` maps 1:1 to `tests/modules/<layer>/test_<module>.py`).
2. **Always Use `pytest.fixture` to Provide Data to Tests**:
   - Never instantiate hardcoded, repetitive test DataFrames or dictionaries inline inside test function bodies.
   - Provide test inputs, schemas, and sample DataFrames via reusable fixtures in `tests/conftest.py` or local test modules.
3. **Use `@pytest.mark.parametrize` for Multi-Case Testing**:
   - Consolidate related test scenarios, boundary conditions, and threshold variants into a single test function decorated with `@pytest.mark.parametrize` with explicit `ids=[...]`.
4. **Use `pytest-mock` (`mocker` fixture) Instead of `unittest.mock`**:
   - Always inject and use the `mocker` fixture (`mocker.patch`, `mocker.MagicMock`, `mocker.spy`) from `pytest-mock` rather than importing from `unittest.mock` (`Mock`, `MagicMock`, `@patch`).

Commands for running tests and quality checks:
```bash
# Run the complete test suite
uv run pytest -v

# Run with test coverage enforcement
uv run pytest --cov=src/python/modules --cov-report=term-missing

# Static analysis, formatting, and security checks
uv run ruff check src/python src/apps scripts tests
uv run python scripts/check_function_complexity.py src/python src/apps scripts
uv run black --check --line-length=120 src/python src/apps scripts tests
uv run mypy src/python tests
uv run bandit -c bandit.yaml -r src/python -ll -ii
uv run interrogate -v --fail-under 95 src/python
```

---

## 5. Deployment via Databricks Asset Bundles (DAB)

- Deployment configuration: [`databricks.yml`](databricks.yml).
- Standard bundle commands:
  ```bash
  databricks bundle validate --target dev
  databricks bundle deploy --target dev
  databricks bundle run mlflow_xgboost_end_to_end_workflow --target dev
  ```

---

## 6. Skills Reference

Domain skills are available in `.gemini/skills/` (and mirrored in `.github/copilot/skills/`):
- `databricks-apps` (Databricks Apps platform, AppKit React/TypeScript, FastAPI backend, app.yaml, and DABs deployment)
- `databricks-apps-python` (Python backends for Databricks Apps: FastAPI, Flask, Streamlit, Dash, Gradio)
- `databricks-app-design` (UI/UX design principles, IBCS charts, layout, and AppKit component mappings)
- `databricks-aibi-dashboards` (Managed Databricks AI/BI Lakeview dashboards)
- `databricks-ai-functions` (Built-in SQL/PySpark AI functions: ai_query, ai_classify, ai_extract)
- `databricks-python-sdk` (Databricks SDK for Python: WorkspaceClient, Config, account and workspace automation)
- `databricks-vector-search` (Databricks Vector Search endpoints, index management, and RAG pipelines)
- `databricks-metric-views` (Governed Unity Catalog Metric Views and semantic modeling)
- `databricks-lakeflow-connect` (Lakeflow Connect ingestion pipelines and managed connectors)
- `databricks-core` (Core Databricks CLI commands, authentication profiles, and workspace navigation)
- `databricks-dbsql` (Databricks SQL warehouses, query optimization, and execution patterns)
- `databricks-data-discovery` (Catalog navigation and Unity Catalog schema discovery)
- `databricks-execution-compute` (Compute selection, cluster sizing, and serverless compute execution)
- `databricks-serverless-migration` (Workload scanning and migration to serverless compute)
- `databricks-lakebase` (Lakebase Autoscaling Postgres, branching, synced tables, CDF, and low-latency feature serving)
- `databricks-spark-declarative-pipelines` (`pyspark.pipelines`, Spark Connect `DataflowGraph`, Enzyme MVs, automatic flow checkpoints, `spark-pipelines dry-run`, `AUTO CDC`)
- `databricks-spark-structured-streaming` (Engine matrix, Enzyme vs Streaming, Real-Time Mode `trigger(realTime=...)`, micro-batch, Lakebase Postgres sink, watermarks, `transformWithState`)
- `databricks-ml-training` (MLflow 3, XGBoost, Optuna, UC Feature Store `FeatureLookup`, `fe.log_model`, `fe.score_batch`, `spark_udf`)
- `mlflow-xgboost-python-api` (`mlflow.xgboost`, `ubj` serialization, `LoggedModel`, `ModelSignature`, autologging)
- `databricks-mlflow-evaluation` (`mlflow.evaluate`, holdout validation gating, `@Champion`/`@Challenger` promotion)
- `databricks-mlflow-tracing` (`@mlflow.trace`, `mlflow.start_span`, and **MLflow MCP Server** `mlflow-mcp`)
- `databricks-model-serving` (Databricks Model Serving endpoints, zero-downtime `@Champion` version swaps)
- `databricks-zerobus-ingest` (Brokerless push streaming API to UC Delta tables, Protobuf single-root & string-enum rules, multi-language gRPC SDKs, REST, OTLP, MQTT)
- `pytest` (PyTest testing standards: directory mirroring, fixture data provision, parametrization, and pytest-mock)
- `pytest-coverage` (Test coverage enforcement, branch coverage discovery, and 100% line coverage recipes)
- `functional-programming`
- `pyspark-style-guide`
- `lakehouse-sql-style-guide`
- `kimball-dimensional-modeling`
- `databricks-data-vault-2-0`
- `databricks-dqx`
- `databricks-bundles`
- `databricks-jobs`
- `databricks-mcps`
- `databricks-docs`
- `databricks-aws-unity-catalog`
- `databricks-aws-workspace`
- `github-workflows`
