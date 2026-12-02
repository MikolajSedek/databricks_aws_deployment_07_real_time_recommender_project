---
name: databricks-spark-declarative-pipelines
description: "Authoritative skill and patterns for authoring, configuring, validating, running, and testing Databricks Lakeflow Spark Declarative Pipelines (SDP/LDP) on serverless compute and Spark Connect. Covers pyspark.pipelines (@dp.table, @dp.materialized_view, @dp.temporary_view), Spark Connect DataflowGraph execution, Enzyme incremental Materialized Views, automatic flow checkpointing, spark-pipelines CLI (init, dry-run, run), Auto Loader ingestion from Volumes, AUTO CDC (SCD Type 1/2), expectations, and Liquid Clustering."
compatibility: "Databricks Runtime (DBR >= 16.0), Apache Spark 4.1+ (pyspark.pipelines), Lakeflow Declarative Pipelines, Delta Lake, Unity Catalog"
metadata:
  version: "1.2.0"
  category: Data Engineering
tags:
  - databricks
  - lakeflow
  - declarative-pipelines
  - spark-connect
  - enzyme
  - streaming-tables
  - materialized-views
  - cdc
  - scd2
---

# Databricks Lakeflow Spark Declarative Pipelines (SDP)

This skill provides authoritative patterns, architectural internals, and production recipes for building **Lakeflow Spark Declarative Pipelines (SDP)** (the open Apache Spark 4.1+ evolution of Delta Live Tables / DLT) using modern PySpark declarative APIs (`pyspark.pipelines`) and Databricks SQL on serverless compute.

### Authoritative References
- [Lakeflow Spark Declarative Pipelines: Streaming and Batch ETL Deep Dive (Jacek Laskowski)](https://www.youtube.com/watch?v=M0DJCER2Rl4)
- [The Internals of Spark Declarative Pipelines (`books.japila.pl`)](https://books.japila.pl/spark-declarative-pipelines)
- [A Comprehensive Guide to Streaming on the Data Intelligence Platform — Enzyme & DLT (Indrajit Roy & Ray Zhu)](https://www.youtube.com/watch?v=gxipnXaR09Y)

---

## 1. Golden Rules of Lakeflow Pipelines

1. **Syntax: `CREATE OR REFRESH` (Never `CREATE OR REPLACE`)**:
   - Streaming Tables: `CREATE OR REFRESH STREAMING TABLE <name>`
   - Materialized Views: `CREATE OR REFRESH MATERIALIZED VIEW <name>`
   - `CREATE OR REPLACE` is interactive DDL and will fail inside declarative pipeline execution.
2. **Modern Unified API: `pyspark.pipelines` (Never Legacy `import dlt`)**:
   - Always import: `from pyspark import pipelines as dp`
   - Dataset decorators: `@dp.table()`, `@dp.materialized_view()`, `@dp.temporary_view()` (or `@dp.view()`)
   - Multi-flow & CDC APIs: `dp.append_flow()`, `dp.create_streaming_table()`, `dp.create_auto_cdc_flow()`
3. **Never Manage Streaming Checkpoints Manually Inside SDP**:
   - Do **not** pass `.option("checkpointLocation", ...)` inside `@dp.table` streaming definitions.
   - SDP automatically manages durable per-flow checkpoints under `${storage}/_checkpoints/${table}/${flow_name}` via `SystemMetadata` / `FlowSystemMetadata`, ensuring seamless recovery across restarts and graph updates.
4. **Data Ingestion: `read_files()` with `STREAM` Keyword**:
   - In SQL: `FROM STREAM read_files('/Volumes/catalog/schema/volume/path', format => 'json')`
   - In Python: `spark.readStream.format("cloudFiles").option("cloudFiles.format", "json").load("/Volumes/...")`
   - Always target a directory path, never a single file.
5. **Liquid Clustering (Never Hive Partitioning + Z-Order)**:
   - Always specify `CLUSTER BY (col1, col2)` (or `cluster_by=["col1", "col2"]` in Python) on tables and materialized views.
6. **Data Quality Expectations**:
   - Enforce data contracts declaratively at ingestion and Silver boundaries:
     - SQL: `CONSTRAINT valid_key EXPECT (key IS NOT NULL) ON VIOLATION DROP ROW`
     - Python: `@dp.expect_or_drop("valid_key", "key IS NOT NULL")`, `@dp.expect_or_fail("non_negative_price", "price >= 0")`
7. **Always Validate the Dataflow Graph with `dry-run` Before Running**:
   - Use `spark-pipelines dry-run` (or `databricks bundle validate`) in CI/CD to resolve the full `DataflowGraph` over Spark Connect gRPC—catching SQL/schema resolution errors, cyclic dependencies, and `[RUN_EMPTY_PIPELINE]` without reading or writing data.
8. **Declarative Module Imports via `root_path` & `environment.dependencies` (Never Mutate `sys.path`)**:
   - Configure `root_path: "${workspace.file_path}"` (or the relevant bundle source root) on `resources.pipelines.<name>` in `databricks.yml` so Lakeflow SDP natively appends that directory to `sys.path` before executing pipeline Python files.
   - Declare third-party Python packages or wheels under `environment.dependencies` (never in `libraries`, which is strictly for pipeline source definitions).
   - **Never** add runtime `sys.path` crawlers, `Path(__file__).parents` probes, custom `pipeline.bundle_files_root` Spark conf workarounds, or `# noqa: E402` deferred imports inside pipeline `.py` files.
9. **Keep Dataset Definitions Thin, Composable & Low-Complexity**:
   - Keep pipeline modules in the **100–500 line** sweet spot (**≤ 1,000-line** Pylint `C0302` warning ceiling; cohesion beats line count) and keep `@dp.table` / `@dp.materialized_view` / `@dp.temporary_view` functions concise (**0–3 parameters**, **≤ 5** `PLR0913` ceiling via `@dataclass`/`NamedTuple` or keyword-only `*`; target **15–35 lines**, **≤ 50 statements**, **McCabe CC < 10**, **cognitive complexity ≤ 15**; enforced by `ruff check`, `complexipy`, and Pylint `C0302`).
   - Delegate multi-step cleansing, joins, feature derivations, and schema contracts to pure, unit-testable functions in `src/python/modules/` composed via `.transform()`.

---

## 2. Under the Hood: Spark Connect Execution & Automatic Checkpointing

Understanding how SDP executes prevents common anti-patterns (like imperative side effects at module import time):
1. **Declarative Graph Registration via Spark Connect gRPC**:
   - Importing pipeline Python modules executes `@dp.table` / `@dp.materialized_view` decorators in `SparkConnectGraphElementRegistry`, transmitting `proto.PipelineCommand` requests (`CREATE_DATAFLOW_GRAPH`, `DEFINE_OUTPUT`, `DEFINE_FLOW`, `DEFINE_SQL_GRAPH_ELEMENTS`) to `PipelinesHandler` on the Spark Connect server.
   - **Rule**: Never call `.collect()`, `.count()`, or side-effecting writes inside a `@dp.table` function—functions must strictly return a lazy `DataFrame` (streaming or static) so `DataflowGraph` can analyze cross-table lineage first.
2. **Writer Resolution (`START_RUN`)**:
   - **Streaming Flows (`StreamingTableWrite`)**: Automatically resolves flow-specific checkpoint paths, binds `Append` output mode with `AvailableNow` (triggered pipelines) or continuous micro-batch triggers, and launches Structured Streaming queries concurrently according to topological DAG order.
   - **Materialized Views (Enzyme Engine on Databricks Serverless)**: Analyzes upstream Delta change sets and maintains hidden intermediate state (sums, counts, partition lineage) to incrementally update batch SQL views without full table recomputations whenever incrementalization is supported.

---

## 3. Ingestion from Unity Catalog Managed Volumes

Reading raw events from a Unity Catalog managed volume using Auto Loader (`cloudFiles`):

### SQL Pattern:
```sql
CREATE OR REFRESH STREAMING TABLE bronze.raw_events (
    CONSTRAINT valid_event_id EXPECT (event_id IS NOT NULL) ON VIOLATION DROP ROW
)
CLUSTER BY (event_date, event_type)
COMMENT "Raw event stream ingested from UC Managed Volume via Auto Loader"
AS
SELECT
    *,
    to_date(timestamp) AS event_date,
    _metadata.file_path AS source_file_path,
    _metadata.file_name AS source_file_name,
    _metadata.file_modification_time AS source_file_time,
    current_timestamp() AS _ingested_at
FROM STREAM read_files(
    '/Volumes/lakehouse_dev/raw_data/event_landing/',
    format => 'json',
    schemaHints => 'event_id STRING, timestamp TIMESTAMP, user_id STRING, event_type STRING'
);
```

### PySpark Pattern:
```python
from pyspark import pipelines as dp
from pyspark.sql import DataFrame, functions as F


@dp.table(
    name="bronze.raw_events",
    comment="Raw event stream ingested from UC Managed Volume",
    cluster_by=["event_type", "event_date"],
)
@dp.expect_or_drop("valid_event_id", "event_id IS NOT NULL")
def raw_events() -> DataFrame:
    volume_path = "/Volumes/lakehouse_dev/raw_data/event_landing/"
    return (
        spark.readStream.format("cloudFiles")
        .option("cloudFiles.format", "json")
        .option("cloudFiles.inferColumnTypes", "true")
        .load(volume_path)
        .withColumns(
            {
                "event_date": F.to_date(F.col("timestamp")),
                "source_file_path": F.col("_metadata.file_path"),
                "source_file_time": F.col("_metadata.file_modification_time"),
                "_ingested_at": F.current_timestamp(),
            }
        )
    )
```

---

## 4. Streaming Tables vs. Materialized Views

| Feature | Streaming Table (`@dp.table`) | Materialized View (`@dp.materialized_view`) |
|---|---|---|
| **Underlying Engine** | Structured Streaming (`StreamingTableWrite`) | Enzyme Incremental Batch Engine (Serverless) |
| **Data Processing** | Incremental forward-only stream per flow | Incrementalized batch semantics (auto-repairs late/updated data; falls back to full refresh only if non-incrementalizable) |
| **Checkpoint Management** | Automatic per-flow (`${storage}/_checkpoints/${table}/${flow}`) | Managed automatically via Enzyme state / Delta versions |
| **Source Requirements** | Must read from a stream (`spark.readStream`, `STREAM`) | Reads static/batch tables, views, or streaming tables |
| **Aggregations** | Windowed aggregations with watermark (`window()`) | Arbitrary SQL aggregations (`GROUP BY`, `COUNT(DISTINCT)`, joins) |
| **Best For** | Bronze append ingestion, Silver `AUTO CDC` (SCD1/SCD2) | Silver/Gold star-schema joins, KPI rollups, ML feature views |

---

## 5. Change Data Capture (CDC) & Slowly Changing Dimensions

Lakeflow SDP provides native declarative CDC via `dp.create_auto_cdc_flow` in Python and `AUTO CDC INTO` in SQL (supported across Databricks Lakeflow and Apache Spark 4.x).

### 5.1 SCD Type 1 (Merge In-Place)
```python
dp.create_streaming_table(
    name="silver.dim_user_current",
    comment="SCD Type 1 current user state",
    cluster_by=["user_id"],
)

dp.create_auto_cdc_flow(
    target="silver.dim_user_current",
    source="bronze.stg_users",
    keys=["user_id"],
    sequence_by="updated_at",
    apply_as_deletes="operation = 'DELETE'",
    stored_as_scd_type=1,
)
```

### 5.2 SCD Type 2 (Historical Tracking)
Lakeflow automatically maintains `__START_AT` and `__END_AT` validity columns:
```python
dp.create_streaming_table(
    name="gold.dim_user_scd2",
    comment="SCD Type 2 historical user dimension",
    cluster_by=["user_id"],
)

dp.create_auto_cdc_flow(
    target="gold.dim_user_scd2",
    source="silver.stg_users",
    keys=["user_id"],
    sequence_by="updated_at",
    apply_as_deletes="operation = 'DELETE'",
    stored_as_scd_type=2,
    track_history_column_list=["email", "status", "loyalty_tier"],
)
```

---

## 6. CLI Validation (`spark-pipelines` & Databricks Asset Bundles)

### Apache Spark `spark-pipelines` CLI (Local & Remote Spark Connect):
```bash
# Scaffold a declarative pipeline project specification (pipeline.yml)
spark-pipelines init --name recommender_sdp

# Pre-flight validation: analyzes full DataflowGraph & SQL schemas WITHOUT reading/writing data
spark-pipelines dry-run --spec pipeline.yml

# Execute pipeline locally or against a remote Spark Connect server
spark-pipelines run --spec pipeline.yml --remote "sc://localhost:15002"
```

### Databricks Asset Bundles (Lakeflow Deployment & Python Module Imports):
```bash
databricks bundle validate --target dev
databricks bundle deploy --target dev
databricks bundle run recommender_lakeflow_pipeline --target dev
```

Configure `root_path` on the pipeline resource (Databricks CLI `>= 0.253.0`) so Lakeflow automatically puts the bundle source root on `sys.path`, allowing standard top-level imports (e.g., `from src.python.modules...`) without mutating `sys.path` inside Python files. Declare third-party packages or built wheels under `environment.dependencies` (Databricks CLI `>= 0.258.0`; `>= 0.294.0` when setting `environment_version`):

```yaml
resources:
  pipelines:
    recommender_silver_events_sdp:
      name: "[${bundle.target}] Real-Time Recommender Silver Events SDP"
      catalog: "${var.catalog}"
      schema: "silver"
      # Automatically appended to sys.path before executing pipeline Python sources
      root_path: "${workspace.file_path}"
      libraries:
        - file:
            path: "./src/python/pipelines/lakeflow_silver_events_sdp.py"
      # Optional: declare third-party PyPI packages or built wheels (never put wheels in `libraries`)
      # environment:
      #   dependencies:
      #     - "loguru>=0.7.2,<1.0.0"
      #     - "${workspace.root_path}/artifacts/.internal/${var.wheel_filename}"
      configuration:
        pipeline.catalog: "${var.catalog}"
```

**Important rules for pipeline imports and dependencies:**
- **Local repo modules (`src.*`)**: Set `root_path: "${workspace.file_path}"` (absolute `/Workspace/...` path without trailing slash, or relative path from the YAML file). Do **not** inspect `__file__`, `Path.cwd()`, `sys.path`, or custom `pipeline.bundle_files_root` Spark conf keys in Python.
- **`libraries` vs. `environment.dependencies`**: Pipeline `libraries` only lists pipeline source definitions (`file`, `notebook`, or `glob`; `glob` cannot be mixed with `file`/`notebook`). External packages and `.whl` artifacts belong in `environment.dependencies` (pipelines do not support `%pip install` in `.py` files or `dbutils.library.restartPython()`).
- **Non-SDP job scripts (`python_wheel_task`)**: Package shared modules via `artifacts` (`uv build --wheel`) and attach `libraries: [{whl: "${workspace.root_path}/artifacts/.internal/${var.wheel_filename}"}]` on the job task so entrypoints use standard top-level imports.

Access multi-environment parameters injected via `databricks.yml` `configuration`:
```python
catalog_name = spark.conf.get("pipeline.catalog", "data_engineering_dev")


@dp.materialized_view(name=f"{catalog_name}.gold.mv_product_metrics")
def mv_product_metrics() -> DataFrame:
    ...
```

---

## 7. Local Unit Testing Strategy (`pytest` Fixtures + Pure Functions)

Decouple pure `DataFrame -> DataFrame` transformations from `@dp.table` decorators so business logic can be unit tested locally in `pytest` without a live pipeline runtime:

```python
# src/python/modules/features/event_transforms.py
from pyspark.sql import DataFrame, functions as F


def clean_events_df(df: DataFrame) -> DataFrame:
    """Filter null event types and project event_date in a single batch projection."""
    return (
        df.filter(F.col("event_type").isNotNull())
        .withColumns({"event_date": F.to_date(F.col("timestamp"))})
    )


# tests/modules/features/test_event_transforms.py
import pytest
from pyspark.sql import DataFrame, SparkSession


@pytest.fixture()
def raw_events_sample_df(spark: SparkSession) -> DataFrame:
    return spark.createDataFrame(
        [("evt-1", "CLICK", "2026-11-03 10:00:00"), ("evt-2", None, "2026-11-03 10:05:00")],
        ["event_id", "event_type", "timestamp"],
    )


def test_clean_events_df_filters_nulls_and_adds_date(raw_events_sample_df: DataFrame) -> None:
    result_df = clean_events_df(raw_events_sample_df)
    assert result_df.count() == 1
    assert "event_date" in result_df.columns
```
