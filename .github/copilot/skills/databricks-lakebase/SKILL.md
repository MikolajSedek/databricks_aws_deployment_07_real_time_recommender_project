---
name: databricks-lakebase
description: "Authoritative skill and patterns for Databricks Lakebase Postgres: serverless autoscaling projects, instant branching, scale-to-zero, OAuth/service principal authentication, Data API, Lakebase synced tables (Unity Catalog Delta -> Postgres), Lakebase CDF (Postgres -> Delta), pgvector, and low-latency operational ML feature serving."
compatibility: "Databricks CLI (>= v0.294.0), Databricks Lakebase, Unity Catalog, PostgreSQL 16+"
metadata:
  version: "1.1.0"
  category: OLTP & Operational Serving
tags:
  - databricks
  - lakebase
  - postgres
  - oltp
  - synced-tables
  - cdf
  - online-feature-store
  - databricks-apps
---

# Databricks Lakebase Postgres

This skill provides authoritative patterns, architectural best practices, and recipes for building transactional and operational workloads with **Databricks Lakebase Postgres**—Databricks' fully managed serverless Postgres database with automatic scaling, instant branching, and native Unity Catalog integration.

### Authoritative References
- [Databricks Lakebase Documentation](https://docs.databricks.com/aws/en/oltp/projects/)
- [Databricks Agent Skills Repository (`databricks-apps` & `databricks-lakebase`)](https://github.com/databricks/databricks-agent-skills)

---

## 1. Golden Rules of Lakebase Postgres

1. **Autoscaling Tier Only (Provisioned Tier is Retired)**:
   - Always use `databricks postgres` (CLI) and `w.postgres` (Python SDK).
   - Never use the retired `databricks database` CLI or `w.database` SDK.
   - Resource hierarchy: `Project` -> `Branch` -> `Endpoint` (Compute) / `Database` / `Role`.
2. **Synced Tables for Low-Latency Lakehouse Serving**:
   - Use `postgres_synced_tables` bundle resources or `databricks postgres create-synced-table` to mirror governed Unity Catalog Delta tables into Lakebase Postgres.
   - Provides sub-millisecond point lookups for online feature stores, real-time recommendation scoring, and Databricks Apps.
3. **Data Access Decision Gate (Lakebase vs. SQL Warehouse)**:
   - **Lakebase Synced Tables**: Sub-second (<10ms) responses. Use for point lookups by ID, full-text search, typeahead autocomplete, and operational CRUD state in Databricks Apps.
   - **Databricks SQL Warehouse**: Takes seconds. Use for large-scale analytical scans, complex joins, KPI aggregations, and BI dashboards.
4. **Zero Hardcoded Credentials**:
   - Authenticate client applications exclusively through Databricks OAuth tokens or Service Principal temporary credentials.
   - Inject connection credentials dynamically at runtime via environment variables (`DATABRICKS_HOST`, `DATABRICKS_CLIENT_ID`, `DATABRICKS_CLIENT_SECRET`, or `app.yaml` `valueFrom: "database"`).
5. **Connection Pooling & Per-User Roles (500 Role Limit)**:
   - A Lakebase branch holds at most 500 Postgres roles. Never create one database role per end user.
   - Connect applications via a shared Service Principal connection pool and set the active application user per transaction:
     ```sql
     SELECT set_config('app.user', $1, true);
     ```
6. **Row-Level Security (RLS) Guardrails**:
   - Wrap session settings in `NULLIF` to guard against empty strings in pooled connections:
     ```sql
     CREATE POLICY user_isolation_policy ON app_data
     USING (owner_email = (SELECT NULLIF(current_setting('app.user', true), '')));
     ALTER TABLE app_data FORCE ROW LEVEL SECURITY;
     ```
   - Never test RLS as `databricks_superuser` or project owner (both bypass RLS).
7. **Data API Security Before Production**:
   - PostgREST-compatible HTTP CRUD API defaults to open CORS and unlimited rows.
   - Explicitly configure allowed app origins, enforce maximum row return limits, and expose dedicated application schemas rather than `public`.

---

## 2. Resource Hierarchy & CLI Commands

```
Project (top-level container: projects/{project_id})
  └── Branch (isolated database environment, copy-on-write: branches/{branch_id})
        ├── Endpoint (compute: primary read-write, read-only secondaries)
        ├── Database (default: databricks_postgres)
        └── Role (Postgres roles, max 500)
```

### CLI Project Lifecycle:
```bash
# List existing Lakebase projects
databricks postgres list-projects

# Create an autoscaling project (0.5 to 4 Capacity Units, scale-to-zero enabled)
databricks postgres create-project \
  --project-id "recommender-oltp-dev" \
  --spec '{
    "display_name": "Real-Time Recommender Online Serving",
    "region": "us-east-1",
    "autoscale": {
      "min_capacity_units": 0.5,
      "max_capacity_units": 4.0,
      "auto_pause": {"enable": true, "duration_minutes": 15}
    }
  }'

# Create an isolated development branch (instant copy-on-write branching)
databricks postgres create-branch \
  --project-id "recommender-oltp-dev" \
  --branch-id "feature-fast-retrieval" \
  --spec '{"parent_branch": "projects/recommender-oltp-dev/branches/production"}'
```

---

## 3. Lakebase Synced Tables (Unity Catalog Delta -> Postgres)

Synchronize governed Unity Catalog Delta feature tables (e.g., customer churn propensity and product affinity features) directly into Lakebase Postgres for sub-second operational lookups.

### Databricks Asset Bundle (DAB) Configuration:
```yaml
resources:
  postgres_synced_tables:
    synced_customer_churn_features:
      table_name: "data_engineering_dev.ml_features.fe_customer_churn_features"
      project_id: "recommender-oltp-dev"
      branch_id: "production"
      database_name: "databricks_postgres"
      target_schema: "public"
      target_table: "fe_customer_churn_online"
      sync_mode: "CONTINUOUS"
```

---

## 4. Databricks Apps & Lakebase Integration

When wiring Lakebase into a Databricks App (Python FastAPI/Flask or Node/AppKit):

### 1. Declare Database Resource in `app.yaml`:
```yaml
env:
  - name: PGHOST
    valueFrom: "database"
  - name: PGDATABASE
    value: "databricks_postgres"

resources:
  - name: "database"
    database:
      branch: "projects/recommender-oltp-dev/branches/production"
      database: "databricks_postgres"
```

### 2. Connect via `psycopg2` / `asyncpg` with OAuth:
```python
import os
import psycopg2
from psycopg2.extras import RealDictCursor
from databricks.sdk.core import Config


def get_db_pool():
    cfg = Config()
    return psycopg2.connect(
        host=os.environ["PGHOST"],
        port=os.getenv("PGPORT", "5432"),
        dbname=os.getenv("PGDATABASE", "databricks_postgres"),
        user="token",
        password=cfg.authenticate()["Authorization"].split(" ")[1],
        sslmode="require",
        cursor_factory=RealDictCursor,
    )
```

---

## 5. Production Operational Checklist

- [ ] Project compute uses serverless autoscaling (`min_capacity_units` >= 0.5, scale-to-zero enabled).
- [ ] Production branches use copy-on-write branching for safe migration testing.
- [ ] Connection pool uses a single shared Service Principal role (never one role per app user; 500 role limit).
- [ ] RLS policies handle empty string settings with `NULLIF(current_setting('app.user', true), '')`.
- [ ] Synced tables configured for continuous sync from governed Delta tables.
- [ ] Databricks Apps declare `valueFrom: "database"` in `app.yaml` rather than hardcoding endpoints.
