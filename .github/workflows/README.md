# GitHub Actions CI/CD Deployment Workflows (Dev Environment Only)

[![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-CI%2FCD-2088FF?logo=github-actions)](https://docs.github.com/en/actions)
[![Databricks](https://img.shields.io/badge/Databricks-Asset_Bundles_(DAB)-FF3621?logo=databricks)](https://docs.databricks.com/dev-tools/bundles/index.html)
[![Apache Spark](https://img.shields.io/badge/Apache_Spark-PySpark_3.5+-E25A1C?logo=apache-spark)](https://spark.apache.org/docs/latest/api/python/)
[![Java](https://img.shields.io/badge/Java_JDK-17_(Temurin)-ED8B00?logo=openjdk)](https://adoptium.net/)
[![Astral uv](https://img.shields.io/badge/uv-Package_Manager-DE5FE9?logo=python)](https://github.com/astral-sh/uv)
[![Pytest](https://img.shields.io/badge/pytest-Testing_Framework-0A9EDC?logo=pytest)](https://docs.pytest.org/)

---

## 1. Executive Summary

- **Purpose & Scope**:
  This directory contains the GitHub Actions CI/CD automation pipelines for the **Enterprise Real-Time E-Commerce Recommender on Databricks AWS** (`databricks_realtime_recommender`), managing quality gates, local PySpark/MLflow/Streaming/WebUI test suites, and **Databricks Asset Bundle (DAB)** deployments strictly to the **`dev`** environment.
- **Three-Tier Reusable Architecture**:
  1. **Step 0 — Pre-commit Quality, Complexity & Security** ([`dpl-01-precommit.yml`](./dpl-01-precommit.yml)): Runs Ruff (`C901`, `PLR0911`–`PLR0915`: CC $< 10$, $\le 5$ args, $\le 50$ statements), `complexipy` (cognitive complexity $\le 15$), Pylint `C0302` ($\le 1,000$ module lines), Black (`--line-length=120`), Mypy, Bandit, `detect-secrets`, `detect-aws-credentials`, Interrogate ($\ge 95\%$ docstrings), Codespell, and `yamllint` across `.github/workflows` and bundle YAML files.
  2. **Step 1 — PySpark, MLflow 3, Streaming & WebUI Unit Tests** ([`dpl-02-test.yml`](./dpl-02-test.yml)): Configures Eclipse Temurin JDK 17 and Python `3.12` via `uv sync --frozen --extra app --extra dev` (skipping multi-GB local vision extras), verifies `uv build --wheel` filename parity with `databricks.yml`, executes the standalone Databricks App isolated-import smoke test (`src/apps/recommender_webui`), and runs parallel `pytest -n 4 --dist=loadgroup --cov=src/python --cov-branch --cov-fail-under=85`.
  3. **Step 2 — Databricks Asset Bundle Validate & Deploy (`main` Branch -> `dev` Only)** ([`dpl-03-deploy.yml`](./dpl-03-deploy.yml)): Runs **strictly on `main`**, enforces hard `dev`-only and `main`-branch guards, authenticates via OAuth M2M Service Principal environment variables (`DATABRICKS_HOST`, `DATABRICKS_CLIENT_ID`, `DATABRICKS_CLIENT_SECRET`), validates and deploys `databricks.yml` under GitHub `dev` Environment gates and concurrency locks, ensures the Lakebase Postgres SP role, and optionally deploys `recommender-webui-dev` or triggers `recommender_batch_bootstrap_and_train`.
- **Root Orchestrator**:
  [`deploy-dev.yml`](./deploy-dev.yml) runs pre-commit and unit tests on **every branch** (pushes, pull requests to `main`, and manual dispatches) and runs `dev` deployment **only on `main`**.
- **Zero AWS IAM Keys Required in CI/CD**:
  This repository deploys exclusively through the Databricks Workspace REST API (`databricks bundle validate` / `deploy` / `run`). Underlying AWS S3 storage access and compute provisioning are governed by Unity Catalog Storage Credentials and Serverless/Lakebase control planes; no AWS IAM access keys or STS tokens are stored in GitHub Actions.

---

## 2. Workflow Orchestration & Operational Flow

### 2.1 Pipeline Lifecycle & Flow

```mermaid
flowchart TD
    classDef trigger fill:#ECEFF1,stroke:#455A64,stroke-width:1.5px,color:#263238;
    classDef stage fill:#E1F5FE,stroke:#0288D1,stroke-width:1.5px,color:#01579B;
    classDef gate fill:#FFF3E0,stroke:#E65100,stroke-width:1.5px,color:#BF360C;
    classDef finish fill:#E8F5E9,stroke:#2E7D32,stroke-width:1.5px,color:#1B5E20;

    Trigger["Push (All Branches) / PR (main) / Manual Dispatch"]:::trigger
    Precommit["Step 0: dpl-01-precommit.yml<br/>(Ruff, Black, Mypy, Complexity, Bandit, Secrets, Yamllint)"]:::stage
    UnitTest["Step 1: dpl-02-test.yml<br/>(JDK 17, uv, Wheel Parity, App Isolation, Pytest >=85% Branch Cov)"]:::stage
    CIDone["CI Complete (Feature Branch / PR)<br/>No Databricks Secrets or Deploy Needed"]:::finish
    EnvGate["GitHub Environment Gate: dev<br/>(Optional Required Reviewers Approval)"]:::gate
    Deploy["Step 2: dpl-03-deploy.yml (main only)<br/>Bundle Validate + Deploy (dev) + Lakebase SP Role"]:::stage
    Done["Dev Deployment Complete<br/>(Lakebase, UC Volumes, SDP, Jobs, Private Dash App)"]:::finish

    Trigger --> Precommit
    Precommit --> UnitTest
    UnitTest -->|"Feature Branch / PR"| CIDone
    UnitTest -->|"main (Push / Approved Dispatch)"| EnvGate
    EnvGate -->|"Approved"| Deploy
    Deploy --> Done
```

### 2.2 Trigger & Branching Matrix

| Workflow | Trigger Event | Branch Scope | Pre-commit | Unit Tests & Wheel | Bundle Validate & Deploy (`dev`) |
|:---|:---|:---|:---:|:---:|:---:|
| [`deploy-dev.yml`](./deploy-dev.yml) | `push` | Feature branches (`**` != `main`) | Yes | Yes | No |
| [`deploy-dev.yml`](./deploy-dev.yml) | `pull_request` | Target `main` | Yes | Yes | No |
| [`deploy-dev.yml`](./deploy-dev.yml) | `push` | `main` | Yes | Yes | Yes (`dev` env gate) |
| [`deploy-dev.yml`](./deploy-dev.yml) | `workflow_dispatch` | Feature branch (`!= main`) | Yes | Yes | No (`main` only) |
| [`deploy-dev.yml`](./deploy-dev.yml) | `workflow_dispatch` | `main` | Yes | Yes | If `auto_deploy: true` |

---

## 3. Workflow Architecture & Reusable Modules

```mermaid
graph TD
    classDef root fill:#ECEFF1,stroke:#37474F,stroke-width:2px,color:#212121;
    classDef subwf fill:#E8F5E9,stroke:#2E7D32,stroke-width:1.5px,color:#1B5E20;

    Dev["<b>deploy-dev.yml</b><br/>(CI + Dev CD Orchestrator)"]:::root
    Precommit["<b>dpl-01-precommit.yml</b><br/>(Quality, Complexity & Security)"]:::subwf
    UnitTest["<b>dpl-02-test.yml</b><br/>(PySpark, MLflow, WebUI Tests)"]:::subwf
    Deploy["<b>dpl-03-deploy.yml</b><br/>(DAB Validate & Deploy - dev Only)"]:::subwf

    Dev -->|"job: precommit"| Precommit
    Dev -->|"job: test"| UnitTest
    Dev -->|"job: deploy-dev (main only)"| Deploy
```

---

## 4. Workflow Inventory

| Workflow File | Trigger Type | Primary Role | Key Inputs & Defaults |
|:---|:---:|:---|:---|
| [`deploy-dev.yml`](./deploy-dev.yml) | `push`, `pull_request`, `workflow_dispatch` | Pre-commit + unit tests on every branch; `dev` validate & deploy strictly on `main` | `auto_deploy: true`, `deploy_app: false`, `run_bootstrap_job: false` |
| [`dpl-01-precommit.yml`](./dpl-01-precommit.yml) | `workflow_call` | Lint, formatting, complexity guard, Mypy, Bandit, secret scan, `yamllint` | `python_version: '3.12'` |
| [`dpl-02-test.yml`](./dpl-02-test.yml) | `workflow_call` | JDK 17 + `uv`, wheel parity, App isolation test, parallel Pytest + coverage | `python_version: '3.12'`, `java_version: '17'`, `min_branch_coverage: '85'` |
| [`dpl-03-deploy.yml`](./dpl-03-deploy.yml) | `workflow_call` | `dev`-only Databricks CLI validate/deploy with OAuth M2M secrets & concurrency lock | `target: 'dev'`, `environment: 'dev'`, `dry_run: false`, `deploy_app: false`, `run_bootstrap_job: false` |

---

## 5. GitHub Actions Toolchain & Versions

| Plugin / Action | Version | Purpose |
|:---|:---|:---|
| `actions/checkout` | `@v4` | Checks out repository source with minimal `contents: read` permission. |
| `actions/setup-java` | `@v4` | Installs Eclipse Temurin JDK 17 for local PySpark driver JVM execution. |
| `astral-sh/setup-uv` | `@v5` | Installs `uv` with Python `3.12` and lockfile (`uv.lock`) dependency caching. |
| `actions/cache` | `@v4` | Persists `~/.cache/pre-commit` keyed by `.pre-commit-config.yaml`. |
| `databricks/setup-cli` | `@main` | Installs modern Databricks CLI for `databricks bundle validate` / `deploy` / `run`. |
| `actions/upload-artifact` | `@v4` | Retains `coverage.xml` (`recommender-test-coverage`) for 7 days. |

---

## 6. Required GitHub Environment Secrets & Variables (`dev`)

Configure a GitHub Environment named **`dev`** under **Settings** $\rightarrow$ **Environments**.

### 6.1 Environment Secrets (Mandatory)

| Secret Name | Required | Description | Format / Notes |
|:---|:---:|:---|:---|
| `DATABRICKS_HOST` | **Yes** | Target `dev` Databricks Workspace URL | `https://dbc-xxxxxxxx-xxxx.cloud.databricks.com` |
| `DATABRICKS_CLIENT_ID` | **Yes** | OAuth M2M Service Principal Application UUID | `<service-principal-client-id>` (or `DATABRICKS_SERVICE_PRINCIPAL_ID`) |
| `DATABRICKS_CLIENT_SECRET` | **Yes** | OAuth M2M Service Principal Secret | Sensitive OAuth secret (or `DATABRICKS_SERVICE_PRINCIPAL_SECRET`) |
| `DATABRICKS_ACCOUNT_ID` | Recommended | Databricks Account UUID | Required for account-level Lakebase/SP operations |

> [!CAUTION]
> Never store plaintext Databricks OAuth secrets, PAT tokens, or AWS keys in repository files (`databricks.yml`, `app.yaml`, `.mcp.json`, scripts, or docs). All credentials must come exclusively from GitHub `dev` Environment Secrets or Databricks Secret Scopes.

### 6.2 Environment Variables (Optional Non-Secret Bundle Overrides)

`dpl-03-deploy.yml` maps GitHub `dev` Environment Variables directly to `BUNDLE_VAR_*` overrides:

| GitHub Variable | Mapped DAB Variable | Example / Purpose |
|:---|:---|:---|
| `DEPLOY_SERVICE_PRINCIPAL_ID` | `deploy_service_principal_id` | Service Principal Application UUID (defaults to `DATABRICKS_CLIENT_ID` if unset) |
| `ZEROBUS_SERVER_ENDPOINT` | `zerobus_server_endpoint` | `https://<workspace-id>.zerobus.<region>.cloud.databricks.com` |
| `TRACE_WAREHOUSE_ID` | `trace_warehouse_id` | Serverless SQL Warehouse ID for UC OpenTelemetry trace queries |
| `LAKEBASE_HOST` | `lakebase_host` | Lakebase Autoscaling Postgres endpoint hostname (auto-discovered if empty) |
| `STREAMING_PAUSE_STATUS` | `streaming_pause_status` | `PAUSED` (scale-to-zero dev default) or `UNPAUSED` |

---

## 7. Local Developer Parity Commands

Run the exact same checks locally before opening a pull request:

```bash
# 1. Install locked dev & app dependencies (no multi-GB vision extras needed for CI parity)
uv sync --frozen --extra app --extra dev

# 2. Run all pre-commit hooks (Ruff, Black, Mypy, complexity guard, Bandit, secrets, codespell, yamllint)
uv run pre-commit run --all-files
uv run yamllint -c .yamllint.yml .github/workflows databricks.yml

# 3. Build wheel & run parallel Pytest suite with branch coverage gate (>= 85%)
uv build --wheel
uv run pytest -v -n 4 --dist=loadgroup --cov=src/python --cov-branch --cov-fail-under=85 tests/

# 4. Validate & deploy Databricks Asset Bundle (always pass --profile dev locally)
export BUNDLE_VAR_deploy_service_principal_id="<deploy-service-principal-id>"
databricks bundle validate --target dev --profile dev
databricks bundle deploy --target dev --profile dev
```

---

## 8. Internal References

- [Project README](../../README.md)
- [Architecture Specification](../../ARCHITECTURE.md)
- [Databricks Asset Bundle Manifest](../../databricks.yml)
- [Unity Catalog DDLs & Grants](../../sql/01_unity_catalog_ddls_and_grants.sql)
- [Lakebase Postgres DDLs & Grants](../../sql/02_lakebase_postgres_ddls_and_grants.sql)
- [Pre-commit Configuration](../../.pre-commit-config.yaml)
- [Yamllint Configuration](../../.yamllint.yml)
