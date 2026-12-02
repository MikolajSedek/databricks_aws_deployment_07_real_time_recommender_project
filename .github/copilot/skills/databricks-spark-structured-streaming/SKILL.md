---
name: databricks-spark-structured-streaming
description: "Authoritative skill and production patterns for Apache Spark Structured Streaming on Databricks Lakehouse: Real-Time Mode (RTM, trigger(realTime=...)), Enzyme-backed Materialized Views vs Streaming decision matrix, micro-batch processing (availableNow, processingTime), Auto Loader ingestion from UC Volumes, native Lakebase Postgres sink (format('postgresql')), durable checkpointing, event-time watermarking, and arbitrary stateful streaming with transformWithState (StatefulProcessor)."
compatibility: "Databricks Runtime (DBR >= 16.4 LTS for Real-Time Mode & transformWithState, DBR 18.3+ for native Lakebase sink), Apache Spark 4.x, Delta Lake, Unity Catalog"
metadata:
  version: "1.1.0"
  category: Stream Processing
tags:
  - databricks
  - structured-streaming
  - real-time-mode
  - rtm
  - micro-batch
  - enzyme
  - lakebase-sink
  - checkpoints
  - watermarking
  - transformWithState
---

# Apache Spark Structured Streaming on Databricks

This skill provides authoritative patterns, architectural best practices, and recipes for building production streaming applications using **Apache Spark Structured Streaming** (Project Lightspeed) on the Databricks Data Intelligence Platform. It covers engine selection across Medallion layers, **Real-Time Mode (RTM)** for operational sub-second pipelines, micro-batch analytical pipelines, `transformWithState` arbitrary stateful processing, checkpointing best practices, event-time watermarking, and streaming sinks to **Databricks Lakebase Postgres**.

### Authoritative References
- [Databricks Structured Streaming Concepts](https://docs.databricks.com/aws/en/structured-streaming/concepts)
- [A Comprehensive Guide to Streaming on the Data Intelligence Platform (Indrajit Roy & Ray Zhu, Data + AI Summit)](https://www.youtube.com/watch?v=gxipnXaR09Y)
- [Databricks' Zerobus Event Data Ingestion Deep-Dive Demo — Zerobus vs. Real-Time Mode (Josue Bogran & Scott Haines)](https://www.youtube.com/watch?v=UNxJor_w8yE)

---

## 1. Golden Rules of Structured Streaming

1. **Choose the Right Engine Across Medallion Layers (Expressiveness vs. Ease of Use)**:
   - **Bronze (Raw Ingestion)**: Use **Zerobus Ingest** (brokerless push direct-to-Delta, ~5s query readiness) or **Structured Streaming / Auto Loader (`cloudFiles`)** to incrementally append raw events without reprocessing.
   - **Silver / Gold (Declarative SQL + Minutes/Hours SLA)**: Prefer **Lakeflow Materialized Views powered by the Enzyme Engine** on Serverless compute. Enzyme automatically maintains hidden intermediate state (counts, sums, partition lineage) to incrementally apply late-arriving data, updates, and backfills under simple batch SQL semantics—eliminating manual watermark and checkpoint tuning.
   - **Silver / Gold / Operational Serving (Sub-Second SLA or Custom Event-Driven State)**: Use **Structured Streaming** (`transformWithState` + **Real-Time Mode**) or **Lakeflow Streaming Tables** when per-record operational actions (e.g., live fraud scoring, real-time recommendation session triggers) or custom stateful timers are required.
2. **Select the Right Structured Streaming Trigger & Execution Mode**:
   - **Real-Time Mode (RTM)**: Concurrent, long-running task scheduling with streaming network shuffle (eliminating disk-bound micro-batch shuffle barriers) for consistent sub-second (~5ms–500ms) operational latency. Activated via `.trigger(realTime="5 minutes")` and `.outputMode("update")`. **Never** use `.trigger(continuous=...)` (legacy Apache Spark Continuous Processing is unsupported on Databricks).
   - **Micro-Batch Mode**: Default execution mode for analytical ETL pipelines. Use `.trigger(availableNow=True)` for cost-effective incremental batch catch-up or `.trigger(processingTime="10 seconds")` for steady continuous micro-batches.
3. **Persistent, Governed Checkpoint Locations**:
   - Always specify a dedicated, persistent `checkpointLocation` inside Unity Catalog Managed Volumes:
     `"/Volumes/<catalog>/<schema>/<volume>/checkpoints/<pipeline_stream_name>"`
   - Never write checkpoints to ephemeral DBFS paths or share checkpoints across distinct streaming queries.
4. **Mandatory Event-Time Watermarking**:
   - Every stateful streaming operation (windowed aggregations, stream-stream joins, event-time `transformWithState`) **MUST** define an event-time watermark using `.withWatermark("event_timestamp", "10 minutes")`.
   - Watermarks bound state store size in RocksDB and prevent unbounded executor memory exhaustion.
5. **Modern Arbitrary Stateful Processing (`transformWithState`)**:
   - Always use `transformWithState` (row-based `Iterator[Row]`, minimal serialization overhead for high key cardinality) or `transformWithStateInPandas` (`Iterator[pd.DataFrame]`) via `StatefulProcessor`.
   - Deprecate legacy `flatMapGroupsWithState` and `applyInPandasWithState`. Leverage composite state handles (`ValueState`, `ListState`, `MapState`), native TTL (`ttlDurationMs`), timers (`handleExpiredTimer`), state schema evolution without wiping checkpoints, and multi-operator chaining.
6. **Native Lakebase Postgres Sink (DBR 18.3+)**:
   - Write real-time scored recommendations or aggregated online features directly into Databricks Lakebase Postgres using `format("postgresql")` with workspace-managed OAuth tokens.
7. **Production Cluster & State Store Configuration**:
   - Stateful and Real-Time Mode streaming queries require **fixed-size clusters** (disable cluster autoscaling) to prevent executor churn and state-store partition reassignment stalls.
   - Always enable RocksDB State Store (with asynchronous checkpointing where applicable):
     `spark.conf.set("spark.sql.streaming.stateStore.providerClass", "org.apache.spark.sql.execution.streaming.state.RocksDBStateStoreProvider")`
8. **Keep Streaming Processors, `foreachBatch` Sinks & Wiring Functions Small & Modular**:
   - Keep streaming modules in the **100–500 line** sweet spot (**≤ 1,000-line** Pylint `C0302` warning ceiling; cohesion beats line count), keep function signatures at **0–3 parameters** (**≤ 5** `PLR0913` ceiling — bundle connection/sink/stream options into frozen `@dataclass`/`NamedTuple` configs or use keyword-only `*`), and keep `StatefulProcessor.handleInputRows`, `foreachBatch` writers, and stream-wiring orchestrators concise (target **15–35 lines**, **≤ 50 statements**, **McCabe CC < 10**, **cognitive complexity ≤ 15**; enforced by `ruff check`, `complexipy`, and Pylint `C0302`).
   - Extract payload decoding, state mutation, candidate scoring, guard clauses, and idempotent batch upserts into pure, unit-testable helper functions.

---

## 2. Engine Selection Matrix

| Workload Pattern | Recommended Engine | Latency Profile | State & Out-of-Order Handling |
|---|---|---|---|
| **Push telemetry / app events straight to UC Delta** | **Zerobus Ingest** | ~150ms durability, ~5s SQL queryable | Stateless WAL buffering into Delta (no broker ops) |
| **Silver/Gold SQL aggregations, joins, KPIs** | **Materialized Views (Enzyme)** | Minutes to hours (Serverless) | Automatic incremental state, late data & backfill repair |
| **Incremental append/CDC pipelines in SQL/Python** | **Lakeflow Streaming Tables (`@dp.table`)** | Seconds to minutes | Managed flow checkpoints & `AUTO CDC` (SCD1/SCD2) |
| **Custom sessionization, state machines, timers** | **Structured Streaming (`transformWithState`)** | Seconds (micro-batch) or sub-second (RTM) | Explicit `ValueState`/`ListState`/`MapState`, TTL & watermarks |
| **Ultra-low-latency operational scoring / alerts** | **Structured Streaming Real-Time Mode (RTM)** | ~5ms–500ms end-to-end | Streaming network shuffle + periodic background checkpoints |

---

## 3. Ingestion with Auto Loader from Unity Catalog Volumes

```python
from pyspark.sql import SparkSession
from pyspark.sql.types import DoubleType, StringType, StructField, StructType, TimestampType

spark = SparkSession.builder.getOrCreate()

event_schema = StructType([
    StructField("event_id", StringType(), False),
    StructField("user_id", StringType(), False),
    StructField("product_id", StringType(), False),
    StructField("action", StringType(), False),
    StructField("event_timestamp", TimestampType(), False),
    StructField("price", DoubleType(), True),
])

# Stream from UC Managed Volume using Auto Loader
stream_df = (
    spark.readStream
    .format("cloudFiles")
    .option("cloudFiles.format", "json")
    .option("cloudFiles.schemaLocation", "/Volumes/data_engineering_dev/bronze/schemas/events")
    .schema(event_schema)
    .load("/Volumes/data_engineering_dev/bronze/landing_zone/events/")
)
```

---

## 4. Stateful Real-Time Aggregation with Watermarking

Calculate rolling 10-minute user interaction counts for real-time recommendations:

```python
from pyspark.sql.functions import col, count, window

windowed_features = (
    stream_df
    .withWatermark("event_timestamp", "10 minutes")
    .groupBy(
        window(col("event_timestamp"), "10 minutes", "5 minutes"),
        col("user_id"),
    )
    .agg(count("event_id").alias("interactions_last_10m"))
    .select(
        col("window.end").alias("window_end"),
        col("user_id"),
        col("interactions_last_10m"),
    )
)
```

---

## 5. Arbitrary Stateful Processing with `transformWithState` (`StatefulProcessor`)

Use `StatefulProcessor` with RocksDB for rich per-key state (`ValueState`, `ListState`, `MapState`), automatic TTL expiration, timers, and schema evolution without wiping checkpoints:

```python
from collections.abc import Iterator
from pyspark.sql import Row
from pyspark.sql.streaming import StatefulProcessor, StatefulProcessorHandle
from pyspark.sql.streaming.stateful_processor import TimerValues
from pyspark.sql.types import IntegerType, StringType, StructField, StructType

spark.conf.set(
    "spark.sql.streaming.stateStore.providerClass",
    "org.apache.spark.sql.execution.streaming.state.RocksDBStateStoreProvider",
)

session_output_schema = StructType([
    StructField("user_id", StringType(), False),
    StructField("recent_click_count", IntegerType(), False),
    StructField("last_product_id", StringType(), False),
])


class UserSessionProcessor(StatefulProcessor):
    """Tracks per-user click counts and most recent product with automatic 30-minute TTL eviction."""

    def init(self, handle: StatefulProcessorHandle) -> None:
        state_schema = StructType([
            StructField("click_count", IntegerType(), False),
            StructField("last_product_id", StringType(), False),
        ])
        self._session_state = handle.getValueState(
            stateName="userSessionState",
            schema=state_schema,
            ttlDurationMs=30 * 60 * 1000,
        )

    def handleInputRows(
        self,
        key: tuple[str, ...],
        rows: Iterator[Row],
        timer_values: TimerValues,
    ) -> Iterator[Row]:
        _ = timer_values
        click_count, last_product = (
            self._session_state.get() if self._session_state.exists() else (0, "")
        )
        for row in rows:
            click_count += 1
            last_product = row.product_id

        self._session_state.update((click_count, last_product))
        yield Row(
            user_id=key[0],
            recent_click_count=click_count,
            last_product_id=last_product,
        )

    def close(self) -> None:
        pass


session_features_df = (
    stream_df
    .groupBy("user_id")
    .transformWithState(
        statefulProcessor=UserSessionProcessor(),
        outputStructType=session_output_schema,
        outputMode="Update",
        timeMode="ProcessingTime",
    )
)
```

---

## 6. Writing Streams to Lakebase Postgres Sink (Low-Latency Serving)

Write real-time aggregated streaming features straight into Lakebase Postgres using workspace secret-scoped OAuth tokens:

```python
def write_stream_to_lakebase(df, checkpoint_path: str, endpoint_host: str):
    """Writes streaming DataFrame into Lakebase Postgres using native connector and OAuth token."""
    return (
        df.writeStream
        .format("postgresql")
        .option("host", endpoint_host)
        .option("port", "5432")
        .option("database", "databricks_postgres")
        .option("dbtable", "public.user_streaming_features_online")
        .option("user", "token")
        .option("password", dbutils.secrets.get("mlops-scope", "lakebase-oauth-token"))
        .option("sslmode", "require")
        .option("checkpointLocation", checkpoint_path)
        .outputMode("update")
        .trigger(processingTime="10 seconds")
        .start()
    )
```

---

## 7. Real-Time Mode (RTM) Configuration (Sub-Second Latency)

Real-Time Mode schedules stages concurrently and streams records over the network immediately without waiting for micro-batch boundaries.
- **Prerequisites**: DBR 16.4 LTS+, classic compute with fixed worker count (autoscaling disabled), Photon disabled, `spark.databricks.streaming.realTimeMode.enabled = true`, and `.outputMode("update")`.
- **Trigger Duration Semantics**: In `.trigger(realTime="5 minutes")`, the duration string is required in PySpark and governs **how frequently background checkpoints commit**, NOT per-record latency (records are processed immediately in milliseconds).

```python
spark.conf.set("spark.databricks.streaming.realTimeMode.enabled", "true")

rtm_query = (
    session_features_df
    .writeStream
    .format("kafka")
    .option("kafka.bootstrap.servers", bootstrap_servers)
    .option("topic", "realtime_recommendation_triggers")
    .option("checkpointLocation", "/Volumes/data_engineering_dev/ml_features/checkpoints/rtm_rec_triggers")
    .outputMode("update")
    .trigger(realTime="5 minutes")  # Commits checkpoints every 5m while streaming records in milliseconds
    .start()
)
```

---

## 8. Production Operational Checklist

- [ ] Engine matched to SLA: Enzyme Materialized Views for SQL batch semantics; Structured Streaming / RTM for sub-second or custom stateful workloads.
- [ ] Checkpoint location resides in a persistent Unity Catalog Volume (never DBFS).
- [ ] Real-Time Mode uses `.trigger(realTime="5 minutes")` + `.outputMode("update")` (never unsupported `.trigger(continuous=...)`).
- [ ] RocksDB state store enabled (`RocksDBStateStoreProvider`) for all stateful queries and `transformWithState` processors.
- [ ] Explicit event-time watermarking (`withWatermark`) or `ttlDurationMs` applied to bound state growth.
- [ ] Cluster compute uses a fixed worker count (autoscaling disabled for stateful/RTM streaming).
- [ ] Alerting and query progress listeners attached via `spark.streams.addListener()`.
