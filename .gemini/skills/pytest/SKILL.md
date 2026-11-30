---
name: pytest
description: "Authoritative skill and production patterns for local testing with pytest, pytest-mock, and PySpark: mirroring python module folders in tests, fixture-driven test data generation, multi-scenario parametrization with pytest.mark.parametrize, worker isolation under pytest-xdist, and mocking with the pytest-mock mocker fixture."
compatibility: "pytest (>= 8.0), pytest-mock (>= 3.14), pytest-cov (>= 6.0), PySpark (>= 3.4)"
metadata:
  version: "2.1.0"
category: Testing & Quality Assurance
tags:
  - pytest
  - pytest-mock
  - pytest-parametrize
  - fixtures
  - pyspark-testing
  - unit-testing
---

# Enterprise PyTest Testing Standards & Best Practices

This skill provides authoritative patterns, architectural standards, and coding conventions for unit and integration testing across PySpark, MLflow 3, and Python modules without requiring a remote Databricks cluster.

---

## 1. Golden Rules of PyTest Testing

1. **Test Folders MUST Reflect Python Module Layout**:
   - The directory structure in `tests/` must strictly mirror the application packages in `src/python/`.
   - Every module file `src/python/modules/<layer>/<module>.py` maps 1:1 to `tests/modules/<layer>/test_<module>.py`.
   - Pipelines in `src/python/pipelines/<pipeline>.py` map to `tests/pipelines/test_<pipeline>.py`.
   - Shared cross-cutting fixtures live in root `tests/conftest.py`, while layer-specific fixtures reside in `tests/modules/<layer>/conftest.py` or alongside their respective test files.

   ```
   src/python/
     ├── modules/
     │     ├── evaluation/
     │     │     ├── model_governance.py
     │     │     ├── shap_explainability.py
     │     │     └── uc_tracing.py
     │     ├── features/
     │     │     └── feature_engineering.py
     │     ├── inference/
     │     │     └── batch_scoring.py
     │     ├── training/
     │     │     ├── spark_optuna.py
     │     │     └── xgboost_experiment.py
     │     └── utils/
     │           └── config.py
     └── pipelines/
           └── train_churn_xgboost.py

   tests/
     ├── conftest.py                       <-- Global session fixtures (spark, mlflow_tracking_uri)
     ├── modules/
     │     ├── evaluation/
     │     │     ├── test_model_governance.py
     │     │     ├── test_shap_explainability.py
     │     │     └── test_uc_tracing.py
     │     ├── features/
     │     │     └── test_feature_engineering.py
     │     ├── inference/
     │     │     └── test_batch_scoring.py
     │     ├── training/
     │     │     ├── test_spark_optuna.py
     │     │     └── test_xgboost_experiments.py
     │     └── utils/
     │           └── test_config_and_metadata.py
     └── pipelines/
           └── test_pipeline_entrypoints.py
   ```

2. **ALWAYS Use `pytest.fixture` to Provide Data to Tests**:
   - Never instantiate repetitive, hardcoded test DataFrames, dictionaries, or models inline inside test function bodies.
   - Always encapsulate test inputs, sample rows, configurations, and mock payloads in `@pytest.fixture` functions.
   - Use function-scoped fixtures for mutable data or isolated test state, and session-scoped fixtures (`scope="session"`) for heavy, immutable resources (such as `SparkSession` or pre-migrated MLflow SQLite databases).

3. **Use `@pytest.mark.parametrize` for Multi-Case & Boundary Testing**:
   - Never write separate copy-pasted test functions for different inputs, threshold variations, or boundary values.
   - Consolidate related test scenarios into a single test function decorated with `@pytest.mark.parametrize`.
   - Always provide explicit, descriptive `ids=[...]` for readable failure reporting in IDEs and CI/CD logs.

4. **Use `pytest-mock` (`mocker` fixture) Instead of `unittest.mock`**:
   - Always use the `mocker` fixture provided by [`pytest-mock`](https://pypi.org/project/pytest-mock/) instead of importing `unittest.mock.Mock`, `unittest.mock.MagicMock`, or `@patch` decorators.
   - Advantages of `mocker`:
     - **Automatic Teardown**: Automatically unpatches and cleans up all spies and mocks at the end of each test, eliminating state leaks across tests.
     - **No Decorator Clutter**: Injected directly as a function argument without stacking multiple `@patch` decorators or dealing with inverted argument ordering.
     - **Type Safety & Spec Checking**: Supports `mocker.MagicMock(spec=...)` for strict interface validation.
   - Pattern replacement:
     ```python
     # AVOID: unittest.mock
     from unittest.mock import MagicMock, patch

     @patch("module.service_client")
     def test_legacy(mock_service):
         mock_client = MagicMock()
         ...

     # PREFER: pytest-mock
     import pytest_mock

      def test_modern(mocker: pytest_mock.MockerFixture):
          mock_service = mocker.patch("module.service_client")
          mock_client = mocker.MagicMock(spec=ExpectedClient)
          ...
      ```

5. **Keep Test Functions Concise, Flat & Low-Complexity**:
   - Keep each test function focused on one behavior: target **10–35 lines** (hard ceiling **≤ 70 lines**, **McCabe cyclomatic complexity < 10** (`C901`), **≤ 9 branches** (`PLR0912`)).
   - Eliminate loops and branching inside test bodies — use `@pytest.mark.parametrize(..., ids=[...])` for scenario matrices instead.
   - Move repetitive mock wiring, multi-step arrange logic, and assertion helpers into reusable `@pytest.fixture` factories or dedicated helper functions so each test reads cleanly as Arrange → Act → Assert.

---

## 2. Fixture-Driven Test Data Patterns

### Providing PySpark DataFrames via Fixtures:
```python
import pytest
from pyspark.sql import DataFrame, Row, SparkSession
from pyspark.sql.types import DoubleType, StringType, StructField, StructType

@pytest.fixture()
def customer_sample_schema() -> StructType:
    """Explicit StructType schema contract for customer churn input data."""
    return StructType([
        StructField("user_id", StringType(), False),
        StructField("total_orders", DoubleType(), True),
        StructField("total_net_revenue_usd", DoubleType(), True),
        StructField("is_churn_candidate", DoubleType(), True),
    ])

@pytest.fixture()
def customer_raw_df(spark: SparkSession, customer_sample_schema: StructType) -> DataFrame:
    """Reusable Spark DataFrame fixture providing controlled customer churn records."""
    data = [
        Row(user_id="U001", total_orders=12.0, total_net_revenue_usd=1500.0, is_churn_candidate=0.0),
        Row(user_id="U002", total_orders=1.0, total_net_revenue_usd=45.0, is_churn_candidate=1.0),
        Row(user_id="U003", total_orders=None, total_net_revenue_usd=0.0, is_churn_candidate=1.0),
    ]
    return spark.createDataFrame(data, schema=customer_sample_schema)
```

### Providing Pandas DataFrames for MLflow 3 Evaluation:
```python
import pandas as pd
import pytest

@pytest.fixture()
def holdout_evaluation_df() -> pd.DataFrame:
    """Fixture providing holdout test data for candidate vs. champion evaluation."""
    return pd.DataFrame({
        "feature_1": [0.1, 0.4, 0.7, 0.9],
        "feature_2": [1.2, 3.4, 2.1, 5.0],
        "target": [0, 0, 1, 1],
    })
```

---

## 3. Parametrized Scenario Testing (`@pytest.mark.parametrize`)

```python
import pytest

@pytest.mark.parametrize(
    ("candidate_metric", "incumbent_metric", "min_threshold", "min_delta", "expected_promoted", "expected_alias"),
    [
        (0.85, 0.80, 0.75, 0.02, True, "Champion"),          # Beats champion by > min_delta
        (0.81, 0.80, 0.75, 0.02, False, "Challenger"),        # Improves but < min_delta -> rejected
        (0.78, 0.80, 0.75, 0.02, False, "Challenger"),        # Worse than champion -> challenger
        (0.68, None, 0.75, 0.00, False, "Challenger"),        # First model below absolute gate -> rejected
        (0.82, None, 0.75, 0.00, True, "Champion"),           # First model above absolute gate -> champion
    ],
    ids=[
        "significant_improvement_promoted",
        "insufficient_improvement_challenger",
        "inferior_candidate_challenger",
        "below_absolute_threshold_rejected",
        "first_candidate_above_threshold_promoted",
    ],
)
def test_champion_gating_logic(
    candidate_metric: float,
    incumbent_metric: float | None,
    min_threshold: float,
    min_delta: float,
    expected_promoted: bool,
    expected_alias: str,
) -> None:
    decision = evaluate_champion_gating(
        candidate_metric=candidate_metric,
        incumbent_metric=incumbent_metric,
        min_threshold=min_threshold,
        min_delta=min_delta,
    )
    assert decision.is_promoted is expected_promoted
    assert decision.target_alias == expected_alias
```

---

## 4. Mocking with `pytest-mock` (`mocker` fixture)

### Mocking External Databricks SDK / MLflow Client:
```python
import pytest
import pytest_mock
from mlflow.tracking import MlflowClient

def test_governance_with_mocker(mocker: pytest_mock.MockerFixture) -> None:
    # 1. Create a mock client with spec enforcement
    mock_client = mocker.MagicMock(spec=MlflowClient)
    
    # 2. Configure mock return values and side effects
    mock_client.get_model_version_by_alias.return_value = mocker.MagicMock(version="3")
    
    # 3. Patch module-level dependencies cleanly
    mock_evaluate = mocker.patch(
        "src.python.modules.evaluation.model_governance.evaluate_model_on_holdout",
        return_value={"roc_auc": 0.88},
    )
    
    # Execute code under test
    promote_champion_challenger_alias(client=mock_client, uc_model_name="dev.ml_models.churn_xgb", ...)
    
    # Verify interactions
    mock_client.set_registered_model_alias.assert_called_once_with(
        name="dev.ml_models.churn_xgb", alias="Champion", version="3"
    )
    mock_evaluate.assert_called_once()
```

---

## 5. Local SparkSession Fixture (`tests/conftest.py`)

A session-scoped, worker-isolated local `SparkSession` minimizes JVM startup overhead by launching only once per worker under `pytest-xdist`:

```python
import pytest
from pyspark.sql import SparkSession

@pytest.fixture(scope="session")
def spark(tmp_path_factory: pytest.TempPathFactory, worker_id: str):
    warehouse_dir = tmp_path_factory.mktemp(f"spark_warehouse_{worker_id}")
    local_dir = tmp_path_factory.mktemp(f"spark_local_{worker_id}")
    
    session = (
        SparkSession.builder
        .master("local[1]")
        .appName(f"pytest-spark-{worker_id}")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.driver.memory", "1g")
        .config("spark.sql.warehouse.dir", warehouse_dir.as_uri())
        .config("spark.local.dir", str(local_dir))
        .config("spark.sql.shuffle.partitions", "1")
        .config("spark.default.parallelism", "1")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    try:
        yield session
    finally:
        session.stop()
```

---

## 6. Running Local Tests

```bash
# Run complete test suite with verbose output
uv run pytest -v

# Run tests in parallel across CPU cores with worker load grouping
uv run pytest -n auto --dist=loadgroup -v

# Run specific module tests mirroring python modules
uv run pytest tests/modules/evaluation/test_model_governance.py -v

# Measure coverage across python modules
uv run pytest --cov=src/python/modules --cov-report=term-missing
```
