---
name: databricks-apps
description: "Authoritative skill and production patterns for building, deploying, and governing applications on Databricks Apps. Covers full-stack AppKit (React/TypeScript/Node), Python web frameworks (FastAPI default, Streamlit, Dash, Flask, Gradio), app.yaml manifest and DABs configuration, service principal and on-behalf-of (OBO) user authorization, Lakebase Postgres and SQL warehouse integration, Model Serving / MLflow connections, and deployment lifecycle."
compatibility: "Databricks CLI (>= v1.0.0, >= v1.20.0 for per-resource authMode), Databricks Apps Serverless Runtime, Unity Catalog"
metadata:
  version: "1.0.0"
  category: Application Development & Serving
tags:
  - databricks
  - databricks-apps
  - appkit
  - fastapi
  - streamlit
  - lakebase
  - sql-warehouse
  - model-serving
  - unity-catalog
---

# Databricks Apps

This skill provides authoritative patterns, architectural best practices, and recipes for building, configuring, validating, and deploying applications on **Databricks Apps**—the fully managed, serverless application hosting platform on Databricks Lakehouse.

### Authoritative References
- [Databricks Apps Official Documentation](https://docs.databricks.com/aws/en/dev-tools/databricks-apps/)
- [Databricks Apps Authorization & Security](https://docs.databricks.com/aws/en/dev-tools/databricks-apps/auth)
- [Databricks Apps Resources & Environment](https://docs.databricks.com/aws/en/dev-tools/databricks-apps/resources)
- [Databricks Agent Skills Repository (`databricks-apps`)](https://github.com/databricks/databricks-agent-skills/tree/main/skills/databricks-apps)

---

## 1. Golden Rules of Databricks Apps

1. **Framework Selection & Posture**:
   - **Default for Full-Stack / Interactive Apps**: Use **AppKit** (Node.js + TypeScript + React SDK) scaffolded via `databricks apps init --features analytics,lakebase` for rich UIs, governed Metric Views, and type-safe SQL.
   - **Default for Python Backends & ML Serving**: Use **FastAPI** (`uvicorn app:app --host 0.0.0.0 --port 8000`) for high-performance async REST APIs, ML model inference proxying, and Lakebase integrations. Reach for **Streamlit** only when rapid data-science prototyping with Python-native widgets is explicitly requested.
2. **Zero Hardcoded Credentials & Dynamic Resource Binding (`valueFrom`)**:
   - Never write or hardcode Databricks PAT tokens, Service Principal client secrets, or AWS keys into `app.yaml`, `databricks.yml`, or application code.
   - Inject resources declaratively using `valueFrom` in `app.yaml`:
     ```yaml
     env:
       - name: DATABRICKS_WAREHOUSE_ID
         valueFrom: "sql-warehouse"
       - name: PGHOST
         valueFrom: "database"
     ```
3. **Execution Identity (App Auth vs. User Auth)**:
   - **Service Principal (SP)**: Default identity. The platform automatically provisions and manages an application Service Principal with runtime environment variables (`DATABRICKS_CLIENT_ID`, `DATABRICKS_CLIENT_SECRET`, `DATABRICKS_HOST`). Used for background tasks, caching, and shared data reads.
   - **On-Behalf-Of (OBO) User Auth**: Enforce when queries must respect the viewing user's own Unity Catalog row-level / column-level permissions. Extract the user's OAuth token from the `x-forwarded-access-token` HTTP request header and pass it to SDK/SQL clients.
4. **Data Access Decision Gate: Lakebase Synced Tables vs. SQL Warehouse**:
   - **Lakebase Synced Tables (Postgres)**: Sub-second response times (<10ms). Best for transactional CRUD, full-text search, typeahead autocomplete, and low-latency online ML feature retrieval.
   - **Databricks SQL Warehouse**: Takes a few seconds per query. Best for analytical aggregations, complex BI joins, KPI dashboards, and browsing large Delta tables.
5. **Port Binding & Health Checks**:
   - Applications must bind to `0.0.0.0` on the port specified by the `DATABRICKS_APP_PORT` environment variable (defaults to `8000`). Never bind to port `8080`.
6. **Pre-Deployment Validation**:
   - Always run `databricks apps validate --profile <profile>` or `databricks bundle validate --target dev` before deployment.
   - Verify active status after deployment using `databricks apps get <app-name>` and stream live logs with `databricks apps logs <app-name> --follow`.

---

## 2. Decision Tree: Choosing the App Pattern

```
Need to build an application on Databricks?
 ├── Simple KPI / dashboard with a few charts?
 │    └── Managed AI/BI (Lakeview) Dashboard (simpler, zero-code maintenance)
 └── Custom interactivity, bespoke components, ML inference, or write-back?
      ├── Full-Stack TypeScript/React with rich UI components ──> AppKit (Node.js + React)
      ├── High-performance REST API / ML Model Serving backend ──> Python + FastAPI (Default)
      ├── Rapid data-science prototype with Python widgets  ──> Python + Streamlit
      └── Interactive multi-page Python dashboard ────────────> Python + Dash
```

---

## 3. Python FastAPI Backend Pattern (Recommended Default)

FastAPI provides type-safe OpenAPI endpoints, asynchronous request handling, and native integration with the Databricks Python SDK and MLflow Model Serving endpoints.

### Project Layout:
```
recommender_app/
├── app.py              # FastAPI application entrypoint
├── models.py           # Pydantic request/response schemas
├── backend.py          # Data access layer (Lakebase / SQL / Serving)
├── requirements.txt    # Additional Python dependencies
└── app.yaml            # Databricks Apps runtime manifest
```

### Application Code (`app.py`):
```python
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from databricks.sdk import WorkspaceClient
from databricks.sdk.core import Config
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

# Pydantic schemas for request/response validation
class RecommendationRequest(BaseModel):
    user_id: str = Field(..., description="Unique customer user ID")
    limit: int = Field(default=5, ge=1, le=50)


class RecommendationResponse(BaseModel):
    user_id: str
    recommendations: list[dict[str, Any]]
    model_version: str


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Initialize shared Databricks WorkspaceClient using auto-injected SP credentials
    app.state.workspace_client = WorkspaceClient(config=Config())
    yield


app = FastAPI(
    title="Real-Time Recommender Serving App",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/healthz")
async def health_check() -> dict[str, str]:
    return {"status": "healthy"}


@app.post("/api/v1/recommend", response_model=RecommendationResponse)
async def get_recommendations(
    req: RecommendationRequest,
    x_forwarded_access_token: str | None = Header(default=None),
) -> RecommendationResponse:
    w: WorkspaceClient = app.state.workspace_client

    # Example: Query serving endpoint with app service principal or forwarded user token
    endpoint_name = os.getenv("SERVING_ENDPOINT_NAME", "recommender-churn-serving")
    try:
        response = w.serving_endpoints.query(
            name=endpoint_name,
            dataframe_records=[{"user_id": req.user_id}],
        )
        predictions = response.predictions or []
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc

    return RecommendationResponse(
        user_id=req.user_id,
        recommendations=predictions[: req.limit],
        model_version=response.model_version or "latest",
    )
```

### Manifest Configuration (`app.yaml`):
```yaml
command:
  - "uvicorn"
  - "app:app"
  - "--host"
  - "0.0.0.0"
  - "--port"
  - "8000"

env:
  - name: SERVING_ENDPOINT_NAME
    value: "recommender-churn-serving"
  - name: DATABRICKS_WAREHOUSE_ID
    valueFrom: "sql-warehouse"

resources:
  - name: "sql-warehouse"
    sqlWarehouse:
      id: "a1b2c3d4e5f6g7h8"
```

---

## 4. Databricks Asset Bundle (DAB) Deployment Pattern

Deploy and govern the Databricks App alongside your MLflow models and Lakeflow pipelines in `databricks.yml`:

```yaml
resources:
  apps:
    recommender_serving_app:
      name: "recommender-serving-${bundle.target}"
      description: "FastAPI operational serving app for real-time customer recommendations"
      source_code_path: "./src/apps/recommender_serving"
      permissions:
        - level: "CAN_USE"
          group_name: "users"
        - level: "CAN_MANAGE"
          service_principal_name: "<service-principal-client-id>"
```

### Deployment Commands:
```bash
# Validate bundle and app configurations
databricks bundle validate --target dev

# Deploy app to target environment
databricks bundle deploy --target dev

# Check application status
databricks apps get recommender-serving-dev

# Stream live application logs
databricks apps logs recommender-serving-dev --follow
```

---

## 5. Connecting Apps to Lakebase Postgres

For sub-millisecond point lookups of user churn propensity and product affinity features:

```python
import os
import psycopg2
from psycopg2.extras import RealDictCursor
from databricks.sdk.core import Config


def get_lakebase_connection():
    """Connect to Databricks Lakebase Postgres using injected credentials."""
    cfg = Config()
    # Auto-injected or environment-bound Lakebase variables
    return psycopg2.connect(
        host=os.environ["PGHOST"],
        port=os.getenv("PGPORT", "5432"),
        dbname=os.getenv("PGDATABASE", "databricks_postgres"),
        user="token",
        password=cfg.authenticate()["Authorization"].split(" ")[1],
        sslmode="require",
        cursor_factory=RealDictCursor,
    )


def fetch_online_customer_features(user_id: str) -> dict | None:
    with get_lakebase_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT user_id, loyalty_tier, calculated_customer_segment,
                       total_orders, cart_to_purchase_rate, churn_risk_score
                FROM public.user_streaming_features_online
                WHERE user_id = %s;
                """,
                (user_id,),
            )
            return cur.fetchone()
```

---

## 6. Production Operational Checklist

- [ ] Evaluated managed AI/BI (Lakeview) dashboard vs. custom Databricks App.
- [ ] Appropriate framework selected (AppKit for TypeScript/React, FastAPI for Python backend default).
- [ ] Resources declared via `app.yaml` `valueFrom` (zero hardcoded warehouse IDs or database passwords).
- [ ] Application binds to `0.0.0.0` and respects `DATABRICKS_APP_PORT` (default 8000).
- [ ] Service Principal assigned least-privilege `CAN_USE` on required SQL warehouses, Lakebase branches, and serving endpoints.
- [ ] User authentication (`x-forwarded-access-token`) used if Unity Catalog row-level security must be enforced on-behalf-of viewers.
- [ ] App validated with `databricks apps validate` or `databricks bundle validate` prior to deployment.
- [ ] Post-deployment health verified via `databricks apps get <app-name>` (`RUNNING` state).
