# GitHub Copilot Instructions

Project: **Enterprise MLflow 3 & XGBoost Experimentation, Feature Store & Model Governance on Databricks AWS**
Upstream Data Platform: **[`databricks_aws_deployment_05_data_vault_and_dwh`](https://github.com/MikolajSedek/databricks_aws_deployment_05_data_vault_and_dwh)**

Follow these authoritative guidelines when suggesting or generating code in this repository:

---

## TOP PRIORITY: Mandatory Security Guardrails (Zero Secret Leakage)

> [!CAUTION]
> ### STRICT PROHIBITION ON CREDENTIAL LEAKS & MANDATORY SECRET SCANNING
>
> 1. **NEVER Place Databricks Service Principal Secrets, PAT Tokens, or AWS Secret Keys in Any File**:
>    - **Absolute Prohibition**: Never write, hardcode, paste, commit, or reference plaintext Databricks Service Principal secrets (`DATABRICKS_CLIENT_SECRET`, `ARM_CLIENT_SECRET`), AWS secret access keys (`AWS_SECRET_ACCESS_KEY`), session tokens (`AWS_SESSION_TOKEN`), Databricks Personal Access Tokens (`DATABRICKS_TOKEN`, `dapi...`), passwords, or private keys into any newly created or updated files (e.g., `databricks.yml`, `app.yaml`, `.mcp.json`, `.vscode/mcp.json`, `.cursor/mcp.json`, Terraform configs, GitHub Actions workflows, Python modules, shell scripts, notebooks, or documentation).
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
>    - **Verification**: Run pre-commit hooks (`detect-secrets`, `detect-aws-credentials`, `bandit -c bandit.yaml`) and secret scanning checks. Immediately sanitize, scrub, and replace any detected credentials with environment variable bindings before saving.

---

## 1. Imperative Sources of Truth

All implementations in this project **MUST** adhere to these authoritative references:
1. **Databricks MLflow 3 Documentation**: [`https://docs.databricks.com/aws/en/mlflow/`](https://docs.databricks.com/aws/en/mlflow/)
2. **MLflow Python API Reference**: [`https://mlflow.org/docs/latest/api_reference/python_api/index.html`](https://mlflow.org/docs/latest/api_reference/python_api/index.html)
3. **MLflow MCP Server Documentation**: [`https://mlflow.org/docs/latest/genai/mcp/`](https://mlflow.org/docs/latest/genai/mcp/)
4. **Databricks MLflow 3 Tracing & MCP Server**: [`https://docs.databricks.com/aws/en/mlflow3/genai/tracing/mlflow-mcp`](https://docs.databricks.com/aws/en/mlflow3/genai/tracing/mlflow-mcp)
5. **Databricks AI Dev Kit & Agent Skills**: [`https://github.com/databricks-solutions/ai-dev-kit/tree/main`](https://github.com/databricks-solutions/ai-dev-kit/tree/main)
6. **Databricks Agent Skills (Official AI Tools & Coding Standards)**: [`https://github.com/databricks/databricks-agent-skills`](https://github.com/databricks/databricks-agent-skills)
7. **Databricks Apps Documentation**: [`https://docs.databricks.com/aws/en/dev-tools/databricks-apps/`](https://docs.databricks.com/aws/en/dev-tools/databricks-apps/)
8. **Upstream Data Platform (Project 05 — Data Vault 2.0 & Kimball DWH)**: [`https://github.com/MikolajSedek/databricks_aws_deployment_05_data_vault_and_dwh`](https://github.com/MikolajSedek/databricks_aws_deployment_05_data_vault_and_dwh)
9. **Databricks Lakebase Postgres**: [`https://docs.databricks.com/aws/en/oltp/projects/`](https://docs.databricks.com/aws/en/oltp/projects/)
10. **Databricks Zerobus Ingest Overview**: [`https://docs.databricks.com/aws/en/ingestion/zerobus-overview`](https://docs.databricks.com/aws/en/ingestion/zerobus-overview)
11. **Databricks Zerobus Ingest Guide**: [`https://docs.databricks.com/aws/en/ingestion/zerobus-ingest`](https://docs.databricks.com/aws/en/ingestion/zerobus-ingest)
12. **Databricks Structured Streaming Concepts**: [`https://docs.databricks.com/aws/en/structured-streaming/concepts`](https://docs.databricks.com/aws/en/structured-streaming/concepts)
13. **Apache Spark Structured Streaming**: [`https://www.databricks.com/spark/getting-started-with-apache-spark/streaming`](https://www.databricks.com/spark/getting-started-with-apache-spark/streaming)
14. **Streaming on the Data Intelligence Platform (Indrajit Roy & Ray Zhu)**: [`https://www.youtube.com/watch?v=gxipnXaR09Y`](https://www.youtube.com/watch?v=gxipnXaR09Y)
15. **Databricks' Zerobus Event Data Ingestion Deep-Dive Demo (Josue Bogran & Scott Haines)**: [`https://www.youtube.com/watch?v=UNxJor_w8yE`](https://www.youtube.com/watch?v=UNxJor_w8yE) ([`newfront/zerobus-flow`](https://github.com/newfront/zerobus-flow))
16. **Lakeflow Spark Declarative Pipelines: Streaming and Batch ETL Deep Dive (Jacek Laskowski)**: [`https://www.youtube.com/watch?v=M0DJCER2Rl4`](https://www.youtube.com/watch?v=M0DJCER2Rl4) ([`books.japila.pl/spark-declarative-pipelines`](https://books.japila.pl/spark-declarative-pipelines))

17. **Databricks Genie Code CLI Documentation**: [https://docs.databricks.com/aws/en/genie-code/genie-code-cli?language=Windows](https://docs.databricks.com/aws/en/genie-code/genie-code-cli?language=Windows)
    - Terminal-native coding agent running locally on Windows/macOS/Linux, preconfigured for Databricks data, pipelines, models, and apps. Uses Databricks CLI and Genie One (databricks genie ask) under OAuth U2M authentication to discover and query Unity Catalog data, inspect deployment results, and assert data/pipeline completeness without separate model subscriptions.

---

## 2. Architecture & Upstream Data Contract
- **Upstream Source (`data_engineering_dev.gold`)**: Reads governed Gold ML Feature Views created by Project 05 (`vw_ml_customer_churn_features` keyed by `user_id`, and `vw_ml_product_affinity_features` keyed by `product_id`).
- **Feature Store (`data_engineering_dev.ml_features`)**: Functional PySpark transformations prepare numeric/encoded features and upsert Unity Catalog Feature Tables (`fe_customer_churn_features` and `fe_product_affinity_features`) via `FeatureEngineeringClient`.
- **MLflow 3 + Optuna + XGBoost (`mlflow.xgboost`)**:
  - `XGBClassifier` for customer churn binary classification (`is_churn_candidate`).
  - `XGBRegressor` for product affinity regression (`affinity_index_score`).
  - Nested Optuna trials with `@mlflow.trace` instrumentation, `model_format="ubj"`, `infer_signature`, and `mlflow.evaluate()` holdout verification.
- **Unity Catalog Model Registry (`data_engineering_dev.ml_models`)**:
  - Models registered under `databricks-uc` and promoted via movable aliases (`@Champion`, `@Challenger`, `@PreviousChampion`).
- **Distributed Spark Batch Inference (`data_engineering_dev.ml_predictions`)**:
  - Batch scoring via `fe.score_batch()` and `mlflow.pyfunc.spark_udf(..., env_manager="local")`.
- **Real-Time Streaming, Ingestion & Operational Serving**:
  - **Zerobus Direct Ingest**: Direct brokerless gRPC/Protobuf push streaming straight to Unity Catalog Managed Delta tables (~150ms durability, ~5s SQL readiness) with WAL buffering and serverless scaling.
  - **Structured Streaming & Lakeflow SDP**: Enzyme-backed Materialized Views (`@dp.materialized_view`) for incremental SQL batch rollups, Lakeflow Streaming Tables (`@dp.table`, `AUTO CDC`) with automatic flow checkpoints, and Structured Streaming with `transformWithState` (`StatefulProcessor`) and Real-Time Mode (`trigger(realTime="5 minutes")`) for sub-second operational actions.
  - **Lakebase Postgres**: Serverless OLTP Postgres with instant branching, synced tables from Unity Catalog Delta tables, and Lakebase CDF change streaming for low-latency operational serving and online feature store.
- **Databricks Apps**: Serverless operational hosting for Python FastAPI backends and AppKit React UIs, configured via `app.yaml` `valueFrom` bindings and automated DABs deployment.

---

## 3. Key Engineering Constraints
0. **Zero Credential Leakage & Proactive Secret Scanning**:
   - Never commit secrets (including in `app.yaml`, `databricks.yml`, or `.mcp.json`), always comment Service Principal IDs, and scan all modified/new files.
1. **MLflow 3 & Unity Catalog**:
   - Always call `mlflow.set_registry_uri("databricks-uc")`.
   - Use `mlflow.xgboost.autolog(log_models=False)` during Optuna trials; log only the final retrained candidate model with `name="model"`, `model_format="ubj"`, `signature`, and `input_example`.
   - Use `MlflowClient.set_registered_model_alias()` (`@Champion`, `@Challenger`); never use deprecated model stages.
2. **PySpark Style**:
   - Composable pure functions (`Column -> Column` and `DataFrame -> DataFrame`) in `src/python/modules/` chained via `.transform()`.
   - Single-projection `.withColumns({...})` dictionaries; zero chained `.withColumn()` calls.
   - Explicit `.select()` column contracts and `StructType` nullability.
   - **Module Length, Function Size, Parameters & Complexity Budgets (Mechanically Enforced)**:
     - **Python Module Length**: Sweet spot **100–500 lines** (fits in your head and navigates cleanly); warning threshold **1,000 lines** (matching Pylint's default `max-module-lines = 1000`, signalling multiple unrelated responsibilities to split into a package/submodules). **Cohesion beats line count**: a cohesive 1,200-line parser or state machine beats six fragmented 200-line files; split along genuine responsibility boundaries, never arbitrarily.
     - **Python Function Parameters**: Sweet spot **0–3 parameters** (easy to read, remember, and unit test); warning threshold **> 5 parameters** (flagged by Pylint `max-args` and Ruff `PLR0913`). Fix excess parameters by (1) **grouping related data** (e.g., `host`, `port`, `user`, `password`) into a frozen `@dataclass(frozen=True)` or `NamedTuple`, and (2) **enforcing keyword-only arguments with `*`** when a configuration or data-science API genuinely requires many optional settings.
      - **Hard Ceilings**: Target 15–35 lines per function (methods/properties 5–25 lines), **≤ 50 statements** (`PLR0915`), **McCabe cyclomatic complexity < 10** (`C901`, `max-complexity = 9`), **cognitive complexity ≤ 15** (`complexipy`), **≤ 9 branches** (`PLR0912`), **≤ 6 returns** (`PLR0911`), and **≤ 5 parameters** (`PLR0913`, sweet spot 0–3).
      - **Decomposition Patterns**: Keep pipeline/workflow orchestrators thin (20–35 lines) delegating cohesive phases to named private helpers; flatten nested `if/else` pyramids with fail-fast guard clauses and early returns; replace > 3-branch `if/elif` chains with dispatch tables or Spark `F.create_map`; group cohesive parameter clusters into frozen Pydantic dataclasses / `NamedTuple`s; separate pure domain logic from I/O shells without over-fragmenting into trivial 1-line pass-through wrappers.
      - **Pre-Commit Enforcement**: Verified automatically in `.pre-commit-config.yaml` by `ruff check` (`C901`, `PLR0911`, `PLR0912`, `PLR0913`, `PLR0915`), `complexipy` (`--max-complexity-allowed 15`), and `pylint --enable=too-many-lines` (`C0302`, `max-module-lines = 1000`; opt out via `# pylint: disable=too-many-lines` on line 1 for cohesive modules).
   - **Zero Magic Numbers/Strings**: Move all thresholds, weights, multipliers, timeouts, and string literals to function arguments with documented defaults or named constants with explanatory comments.
   - **Refactor Complex Logical Operations (Palantir Style Guide)**: In `.filter()` and `F.when()`, avoid inline logic with more than 3 expressions. Group complex conditions into descriptive named boolean `Column` variables to eliminate parentheses soup and redundant sub-conditions.
   - **Limit Chaining of Expressions & Isolate Contexts (Palantir Style Guide)**: Avoid multi-line chains mixing operations of different types or contexts (`.select`, `.filter`, `.withColumns`, `.join`). Isolate into sequential steps (1: select & filter; 2: withColumns; 3: joins; 4: final select contract). Limit chains to at most 3–5 statements per logical concern; extract longer chains into named functions. Never use `\` for line continuations; wrap in parentheses. Assign intermediate DataFrames to descriptive variable names.
3. **Object-Oriented Programming (OOP) & Architecture Standards**:
   - **Dependency Injection over Singletons**: Always prefer dependency injection over singletons or ambient global state. Pass collaborating services, connection pools, token providers, clocks, and configurations as explicit constructor or method arguments, defaulting to standard implementations.
   - **Composition over Inheritance**: Always prefer object composition (delegation, `typing.Protocol` interfaces, composite components) over deep inheritance hierarchies. Inherit only when extending third-party framework classes (e.g. `mlflow.pyfunc.PythonModel`, `StreamingQueryListener`).
   - **Prototypes over Factory Methods**: Prefer prototype cloning/copying (`dataclasses.replace`, `.clone()`, prototype instances) over complex factory classes or methods when generating configured variants of objects.
   - **Factory Method Discipline**: Restrict factory methods to cases with legitimate polymorphic dispatch based on runtime configuration strings (e.g. selecting an image encoder backend) or deserialization from dynamic wire formats.
   - **Pydantic Dataclasses over Standard Dataclasses**: Use Pydantic dataclasses (`from pydantic.dataclasses import dataclass`) where runtime validation, type coercion, or data contract enforcement is beneficial.
   - **Small Methods & Cohesive Properties**: Keep methods and properties small (ideally 5–25 lines) with single logical responsibility. Properties must be fast, side-effect-free accessors.
4. **Databricks Lakebase Postgres**:
   - Manage projects, branches, and autoscaling compute via `databricks postgres` CLI / SDK endpoints.
   - Use `postgres_synced_tables` to mirror Unity Catalog Delta tables for sub-millisecond application reads.
   - Enforce OAuth / Service Principal tokens; never hardcode connection credentials.
5. **Databricks Zerobus Ingest**:
   - Stream telemetry directly to pre-created Unity Catalog Managed Delta tables via non-blocking Zerobus gRPC SDKs (`ingest_record_offset()` + `AckCallback`) or REST/OTLP/MQTT endpoints without intermediate message brokers.
   - Target catalogs **MUST** configure an explicit external `MANAGED LOCATION` (`storage_root`); grant explicit `USE CATALOG`, `USE SCHEMA`, `SELECT`, and `MODIFY` privileges directly to the Service Principal.
   - Follow the Protobuf single root-message `FileDescriptorSet` rule and declare enum wire fields as `string` with `buf.validate` (`string.in`) constraints.
6. **Apache Spark Structured Streaming & Lakeflow SDP**:
   - Match engine to SLA: **Enzyme Materialized Views** (`@dp.materialized_view`) for incremental Silver/Gold SQL batch semantics; **Lakeflow Streaming Tables** (`from pyspark import pipelines as dp`, `@dp.table`, `dp.create_auto_cdc_flow`) with automatic per-flow checkpoints and `spark-pipelines dry-run` / `databricks bundle validate` verification; and **Structured Streaming** for sub-second operational SLAs or custom stateful logic.
   - **Declarative Python Imports in Lakeflow SDP & DABs (Never Mutate `sys.path`)**: Configure `root_path: "${workspace.file_path}"` on `resources.pipelines.*` in `databricks.yml` so Lakeflow SDP natively adds the bundle source root to `sys.path` before executing pipeline Python files (allowing standard top-level `from src.python.modules...` imports), and declare third-party packages/wheels in `environment.dependencies` (never in pipeline `libraries`). For non-SDP jobs, package shared modules into the bundle wheel (`artifacts` + `python_wheel_task`). **Never** add runtime `sys.path` crawlers, `Path(__file__).parents` probes, or custom `pipeline.bundle_files_root` Spark conf workarounds in Python source files.
   - For Real-Time Mode (RTM, ~5ms–500ms latency), use `.trigger(realTime="5 minutes")` + `.outputMode("update")` + `spark.databricks.streaming.realTimeMode.enabled=true` on fixed-size classic compute (Photon disabled); never use unsupported `.trigger(continuous=...)`.
   - Use `transformWithState` (`StatefulProcessor` + RocksDB `RocksDBStateStoreProvider` + `ttlDurationMs`/timers), persistent UC Volume `checkpointLocation`, and event-time watermarking (`withWatermark()`).
7. **Databricks Apps**:
   - Choose AppKit (TypeScript/React) for full-stack data apps; FastAPI (`uvicorn app:app --port 8000`) for Python backend/ML serving.
   - Bind resources via `app.yaml` `valueFrom` (never hardcode warehouse IDs or passwords).
   - Listen on `0.0.0.0` at `DATABRICKS_APP_PORT` (default 8000). Never bind to port 8080.
8. **Testing (`pytest` & `pytest-mock`)**:
   - **Mirroring**: Test folder hierarchy must strictly mirror `src/python/modules/` (e.g. `tests/modules/<layer>/test_<module>.py`).
   - **Fixtures**: Always use `@pytest.fixture` to supply test DataFrames and data payloads; never instantiate hardcoded test data inline in test bodies.
   - **Parametrization**: Use `@pytest.mark.parametrize` with explicit `ids` to run multiple test scenarios/edge cases in a single test function.
   - **Mocking**: Use `pytest-mock` (`mocker` fixture) instead of `unittest.mock` (`Mock`, `MagicMock`, `@patch`) for automatic teardown and clean dependency injection.

---

## 4. Skills Reference
Domain skills are configured in `.github/copilot/skills/` (matching `.gemini/skills/`):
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
- `databricks-ml-training` (MLflow 3, XGBoost, Optuna, UC Feature Store, batch inference)
- `mlflow-xgboost-python-api` (MLflow 3 XGBoost API, UBJ serialization, autologging)
- `databricks-mlflow-evaluation` (Evaluation, holdout gating, `@Champion`/`@Challenger` aliases)
- `databricks-mlflow-tracing` (OpenTelemetry tracing, MLflow MCP server)
- `databricks-model-serving` (Databricks Model Serving endpoints, zero-downtime swaps)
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
