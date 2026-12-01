---
name: databricks-ml-training
description: "Train ML models on Databricks with MLflow 3 and Unity Catalog. Use for: classification/regression (XGBoost, LightGBM, scikit-learn, PyTorch) with Optuna nested runs, @Champion/@Challenger/@prod UC aliases, batch scoring (mlflow.pyfunc.spark_udf for plain models, fe.score_batch for Feature Store models), Unity Catalog Feature Engineering (FeatureEngineeringClient, FeatureLookup, create_training_set, fe.log_model), declarative Feature Views, custom PyFunc models, and Model Serving / Databricks Apps integration."
compatibility: "Databricks Runtime ML, MLflow (>= 3.5.1), xgboost (>= 2.1.3, <= 3.4.1), databricks-feature-engineering (>= 0.16.0), databricks-sdk (>= 0.38.0)"
metadata:
  version: "1.1.0"
  category: Machine Learning & MLOps
tags:
  - mlflow
  - mlflow-3
  - xgboost
  - optuna
  - feature-store
  - unity-catalog
  - databricks-ml
  - databricks-apps
---

# Databricks ML Training with MLflow 3, XGBoost & Unity Catalog

Train with MLflow 3 -> register to Unity Catalog (`databricks-uc`) -> promote movable aliases (`@Champion`, `@Challenger`) -> consume the governed model via distributed Spark batch inference (`fe.score_batch` or `mlflow.pyfunc.spark_udf`), Databricks Model Serving endpoints, or custom Databricks Apps.

### Authoritative References
- [Databricks MLflow 3 Documentation](https://docs.databricks.com/aws/en/mlflow/)
- [MLflow Python API Reference](https://mlflow.org/docs/latest/api_reference/python_api/index.html)
- [Databricks Agent Skills Repository (`databricks-apps` & `databricks-python-sdk`)](https://github.com/databricks/databricks-agent-skills)

---

## 1. End-to-End Architecture

```
data_engineering_dev.gold.vw_ml_* (Upstream Gold Feature Views from Project 05)
        │
        ▼
  Functional PySpark Feature Engineering (.withColumns, Column -> Column, .transform)
        │
        ▼
  Unity Catalog Feature Table (FeatureEngineeringClient.create_table / write_table)
        │
        ▼
  FeatureLookup + fe.create_training_set()
        │
        ▼
  Optuna Hyperparameter Study (Parent MLflow Run + Nested Child Runs)
   ├── mlflow.xgboost.autolog(log_models=False) during HPO trials
   ├── Retrain winning XGBClassifier / XGBRegressor on Train + Validation
   ├── Evaluate on untouched Holdout Test Set (mlflow.evaluate + feature importance)
   ├── Register to Unity Catalog via fe.log_model(..., flavor=mlflow.xgboost)
   └── Promote movable alias (@Champion / @Challenger) via MlflowClient
        │
        ├─────────────────────────────────────────────┐
        ▼                                             ▼
  Distributed Batch Inference             Databricks Model Serving & Apps
  (fe.score_batch / spark_udf)             (WorkspaceClient.serving_endpoints.query)
        │                                             │
        ▼                                             ▼
  pred_*_xgboost tables                   Real-time FastAPI / AppKit responses
```

---

## 2. Critical MLflow 3 & Unity Catalog Rules

1. **Always Set Unity Catalog Registry URI**:
   - Call `mlflow.set_registry_uri("databricks-uc")` before any experiment or model registration call. Without it, models land in the deprecated workspace registry.
2. **Pre-Create Experiment Parent Directories**:
   - `mlflow.set_experiment("/Shared/my_project/experiment")` requires `/Shared/my_project` (or `/Users/<email>/...`) to exist in the workspace.
3. **Movable Aliases Instead of Deprecated Stages**:
   - Unity Catalog Model Registry dropped `Staging` and `Production` stages. Always use `MlflowClient(registry_uri="databricks-uc").set_registered_model_alias(model_name, "Champion", version)` and reference via `models:/<catalog>.<schema>.<model>@Champion`.
4. **Prevent HPO Trial Registry Pollution**:
   - During Optuna trials, disable model registration (`mlflow.xgboost.autolog(log_models=False)` or omit `registered_model_name`). Only log and register the final retrained candidate model in `"ubj"` (Universal Binary JSON) format.
5. **Feature Store Lineage vs. Direct PyFunc UDF**:
   - Models logged with `fe.log_model(..., training_set=training_set)` embed Unity Catalog feature lineage and are scored with `fe.score_batch(model_uri=..., df=keys_only_df)`.
   - Plain models logged with `mlflow.xgboost.log_model(..., model_format="ubj")` are scored with `mlflow.pyfunc.spark_udf(spark, model_uri=..., env_manager="local")`.
6. **Consuming Models in Databricks Apps & Real-Time APIs**:
   - For real-time scoring in Databricks Apps (FastAPI/Streamlit/AppKit), route requests through Databricks Model Serving endpoints using `WorkspaceClient.serving_endpoints.query()` or retrieve online features from Lakebase Postgres synced tables.
7. **Decompose Training, HPO & Evaluation Pipelines into Small Single-Responsibility Functions**:
   - Keep modules cohesive in the **100–500 line** sweet spot (**≤ 1,000-line** Pylint `C0302` warning ceiling; cohesion beats line count) and every training orchestrator, Optuna objective, feature prep step, evaluation helper, and governance function at **0–3 parameters** (**≤ 5** ceiling, `PLR0913` — group related settings into frozen `@dataclass`/`NamedTuple` configs or use keyword-only `*`), target **15–35 lines**, **≤ 50 statements**, **McCabe CC < 10**, and **cognitive complexity ≤ 15** (enforced by `ruff check`, `complexipy`, and Pylint `C0302`).
   - Keep top-level training entrypoints thin (20–35 lines), delegating dataset splitting, Optuna study execution, final model retraining, holdout evaluation, MLflow signature/artifact logging, and `@Champion`/`@Challenger` alias governance to cohesive helper functions.

---

## 3. Canonical XGBoost + Optuna + MLflow 3 Pattern

```python
import mlflow
import mlflow.xgboost
import optuna
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

mlflow.set_registry_uri("databricks-uc")
mlflow.set_experiment("/Shared/mlflow_xgboost_customer_churn")

FULL_MODEL_NAME = "data_engineering_dev.ml_models.xgb_customer_churn_classifier"

# Disable automatic model artifact logging during Optuna HPO trials
mlflow.xgboost.autolog(log_models=False, silent=True)


def objective(trial: optuna.Trial) -> float:
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 50, 300, step=25),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.25, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 5.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 5.0, log=True),
        "random_state": 42,
    }
    with mlflow.start_run(nested=True, run_name=f"trial_{trial.number}"):
        mlflow.log_params(params)
        clf = XGBClassifier(**params)
        clf.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        val_preds = clf.predict_proba(X_val)[:, 1]
        score = roc_auc_score(y_val, val_preds)
        mlflow.log_metric("val_roc_auc", score)
        return score
```

---

## 4. Production Operational Checklist

- [ ] `mlflow.set_registry_uri("databricks-uc")` invoked before logging or querying models.
- [ ] Autologging model artifact creation disabled during hyperparameter optimization trials.
- [ ] Final candidate retrained on combined Train + Validation sets.
- [ ] Candidate evaluated against holdout test set with `mlflow.evaluate()`.
- [ ] Governed movable aliases (`@Champion`, `@Challenger`) set via `MlflowClient`.
- [ ] Real-time serving routed via Databricks Model Serving or low-latency Lakebase Postgres.
