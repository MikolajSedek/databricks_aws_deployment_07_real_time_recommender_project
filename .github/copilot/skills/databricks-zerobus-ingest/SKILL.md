---
name: databricks-zerobus-ingest
description: "Authoritative skill and patterns for Databricks Zerobus Ingest: push-based direct streaming ingestion into Unity Catalog Delta tables at high scale with no message bus (Kafka/Kinesis) required. Covers Zerobus vs Kafka vs Real-Time Mode architecture, explicit catalog MANAGED LOCATION constraints, Protobuf FileDescriptorSet single root-message and validated-string enum rules, multi-language gRPC SDKs, REST API, OpenTelemetry OTLP, MQTT v5, and Kafka-compatible adapters."
compatibility: "Databricks CLI (>= v1.0.0), Lakeflow Connect, Unity Catalog Managed Delta Lake"
metadata:
  version: "1.1.0"
  category: Data Ingestion & Streaming
tags:
  - databricks
  - zerobus
  - ingestion
  - streaming
  - delta-lake
  - unity-catalog
  - protobuf
  - grpc
  - opentelemetry
  - mqtt
---

# Databricks Zerobus Ingest

This skill provides authoritative patterns, architectural best practices, and recipes for streaming data directly into **Unity Catalog Managed Delta tables** using **Zerobus Ingest** (part of Lakeflow Connect)—eliminating the need to manage intermediate message brokers, Kafka topics, or dedicated ingestion clusters.

### Authoritative References
- [Databricks Zerobus Ingest Overview](https://docs.databricks.com/aws/en/ingestion/zerobus-overview)
- [Databricks Zerobus Ingest API & SDK Guide](https://docs.databricks.com/aws/en/ingestion/zerobus-ingest)
- [Databricks' Zerobus Event Data Ingestion Deep-Dive Demo (Josue Bogran & Scott Haines)](https://www.youtube.com/watch?v=UNxJor_w8yE)
- [Zerobus Companion Reference (`newfront/zerobus-flow`)](https://github.com/newfront/zerobus-flow)

---

## 1. Golden Rules of Zerobus Ingest

1. **Direct-to-Delta Serverless Architecture (Skip the Message Bus)**:
   - Use Zerobus when Unity Catalog Delta Lake is the primary destination for real-time events, telemetry, clickstreams, or e-commerce order flows.
   - Stateless ingestion nodes and write-ahead logs (WAL) buffer incoming events to prevent the Delta "small file problem" while delivering ~150ms durability acknowledgments, ~5s SQL query readiness, up to 100 MB/s per gRPC client stream, and 10+ GB/s aggregate throughput per table.
   - Retain an intermediate broker (Kafka/Kinesis/PubSub) **only** when multiple independent non-Lakehouse consumer groups require pub/sub fan-out replay; otherwise, push straight to Delta.
2. **Explicit Catalog `MANAGED LOCATION` (`storage_root`) Required**:
   - Do **not** rely on default serverless workspace storage. Target Unity Catalog catalogs **MUST** be created with an explicit external managed storage root (`CREATE CATALOG <name> MANAGED LOCATION 's3://<bucket>/<prefix>'`).
3. **Pre-Create the Target Managed Delta Table**:
   - Zerobus never automatically creates or alters target table schemas at runtime.
   - Pre-create the target managed Delta table in Unity Catalog (via SQL, Terraform, or Protobuf descriptor bootstrap tooling) with explicit column types prior to streaming records.
4. **Explicit Service Principal Grants**:
   - Grant privileges directly to the producing Service Principal on the catalog, schema, and target table (plus `WRITE VOLUME` / external location privileges when bootstrapping descriptors):
     ```sql
     GRANT USE CATALOG ON CATALOG data_engineering_dev TO `sp-recommender-ingest`;
     GRANT USE SCHEMA ON SCHEMA data_engineering_dev.bronze TO `sp-recommender-ingest`;
     GRANT SELECT, MODIFY ON TABLE data_engineering_dev.bronze.raw_user_clickstream TO `sp-recommender-ingest`;
     ```
   - Workspace admin or inherited `ALL PRIVILEGES` alone is insufficient; `SELECT` and `MODIFY` must be granted explicitly on the target table.
5. **Always Write Non-Blocking gRPC Producers**:
   - Official language SDKs (Python, Rust, Go, Java, TypeScript, .NET, C++) stream over high-throughput **gRPC**.
   - Enqueue records asynchronously via `ingest_record_offset()` or `ingest_records_offset()` with an `AckCallback` (`on_ack`, `on_error`).
   - Call `flush()` **only** at batch or application shutdown boundaries; never block per record on `wait_for_offset()`.
6. **Protobuf Schema Engineering Rules (Single Root Message & String Enums)**:
   - **Single Root-Message Rule (`FileDescriptorSet`)**: Zerobus resolves schemas from a compiled `.bin` `FileDescriptorSet` (`buf build` / `protoc --descriptor_set_out`) targeting one root message name. Every nested `message` and `enum` **MUST** be declared *inside* that single root `message` so the descriptor is self-contained.
   - **Enum-as-Validated-String Rule**: Native protobuf `enum` wire fields land in Delta tables as opaque integers rather than readable string names. Declare wire fields as `string` constrained via `buf.validate` (`string.in`) while keeping nested `enum` definitions inside the root message for documentation and client typing.
7. **Zero Credential Hardcoding**:
   - Supply OAuth `DATABRICKS_CLIENT_ID`, `DATABRICKS_CLIENT_SECRET`, and Zerobus endpoints exclusively via secure runtime environment variables or secret managers.

---

## 2. Zerobus vs. Apache Kafka vs. Spark Real-Time Mode

| Dimension | Zerobus Ingest | Apache Kafka / Kinesis | Spark Real-Time Mode (RTM) |
|---|---|---|---|
| **Primary Role** | Serverless single-sink push ingestion into UC Delta | Multi-consumer pub/sub broker & replay log | Ultra-low-latency stateful stream processing |
| **Operational Overhead** | Zero (serverless gRPC/REST endpoint, auto-compacted) | High (broker sizing, partitions, retention, connectors) | Fixed-size classic compute cluster management |
| **End-to-End Latency** | ~150ms durability ack; ~5s queryable in Delta SQL | Milliseconds in broker; seconds/minutes to Lakehouse | ~5ms–500ms per-record operational actions |
| **Best Fit** | App telemetry, clickstreams, IoT, OTLP traces to Delta | Cross-system event bus with non-Databricks consumers | Live fraud blocking, per-event stateful triggers |

---

## 3. Decision Tree & Protocol Selection

```
Need to ingest data into Unity Catalog Delta?
 ├── System already emits OpenTelemetry? ──> OTLP / OpenTelemetry Collector
 ├── Existing MQTT v5 IoT devices?        ──> Zerobus MQTT Endpoint
 ├── Existing Apache Kafka producer code? ──> Zerobus Kafka-Compatible API
 ├── Columnar batch data (Parquet/Arrow)? ──> Arrow Flight Endpoint
 ├── Lightweight edge devices / webhooks  ──> Zerobus REST API
 └── Application / Microservice streaming ──> Zerobus Native gRPC SDK (Protobuf recommended)
```

---

## 4. Protobuf Schema Pattern (`FileDescriptorSet` + Validated String Enums)

Follow the single root-message rule and store enum values as `buf.validate`-constrained `string` fields so Delta columns land as human-readable strings rather than integers:

```protobuf
syntax = "proto3";
package recommender.v1;

import "buf/validate/validate.proto";

// Single self-contained root message compiled via `buf build -o descriptor.bin`
message UserInteractionEvent {
  // Nested enum kept for IDE/client documentation
  enum ActionType {
    ACTION_TYPE_UNSPECIFIED = 0;
    ACTION_TYPE_PAGE_VIEW   = 1;
    ACTION_TYPE_ADD_TO_CART = 2;
    ACTION_TYPE_PURCHASE    = 3;
  }

  // Nested sub-message (MUST live inside root message, not top-level)
  message DeviceContext {
    string os_family = 1;
    string app_version = 2;
  }

  string event_id = 1;
  string user_id = 2;
  string product_id = 3;

  // Wire field stored as validated string so Delta lands readable string names
  string action_type = 4 [(buf.validate.field).string = {
    in: [
      "ACTION_TYPE_UNSPECIFIED",
      "ACTION_TYPE_PAGE_VIEW",
      "ACTION_TYPE_ADD_TO_CART",
      "ACTION_TYPE_PURCHASE"
    ]
  }];

  DeviceContext device = 5;
  int64 event_timestamp_ms = 6;
}
```

---

## 5. Python SDK Non-Blocking Producer Pattern

High-throughput streaming producer with asynchronous acknowledgment callbacks and runtime environment variable authentication:

```python
import os
import time
from zerobus.sdk.shared import AckCallback, StreamConfigurationOptions, TableProperties
from zerobus.sdk.sync import ZerobusSdk


class RecommenderEventCallback(AckCallback):
    """Asynchronous callback running on an SDK background thread to track Delta durability."""

    def on_ack(self, offset: int) -> None:
        # Offset acknowledged as durable in Zerobus WAL / Delta Lake
        pass

    def on_error(self, offset: int, error_message: str) -> None:
        # Route failed offsets to dead-letter handling or structured error telemetry
        print(f"[Zerobus Error] Offset {offset} failed: {error_message}")


def run_telemetry_stream() -> None:
    server_endpoint = os.environ["ZEROBUS_SERVER_ENDPOINT"]
    workspace_url = os.environ["DATABRICKS_WORKSPACE_URL"]
    # OAuth Service Principal credentials injected strictly at runtime (never hardcoded)
    client_id = os.environ["DATABRICKS_CLIENT_ID"]
    client_secret = os.environ["DATABRICKS_CLIENT_SECRET"]

    sdk = ZerobusSdk(server_endpoint, workspace_url)
    table_props = TableProperties("data_engineering_dev.bronze.raw_user_clickstream")
    options = StreamConfigurationOptions(callback=RecommenderEventCallback())

    stream = sdk.create_stream(client_id, client_secret, table_props, options=options)

    try:
        for i in range(1000):
            record = {
                "event_id": f"evt-{i}",
                "user_id": f"user-{i % 50}",
                "product_id": f"prod-{i % 10}",
                "action_type": "ACTION_TYPE_PAGE_VIEW",
                "event_timestamp_ms": int(time.time() * 1000),
            }
            # Non-blocking enqueue over gRPC stream
            stream.ingest_record_offset(record)

        # Durability boundary: flush remaining buffer once before closing
        stream.flush()
    finally:
        stream.close()
```

---

## 6. OpenTelemetry (OTLP) Ingestion Pattern

Configure standard OpenTelemetry collectors to export traces and spans directly to Zerobus Ingest (supplying OAuth tokens strictly via runtime environment variables):

```yaml
exporters:
  otlphttp/zerobus:
    endpoint: "https://<workspace-id>.zerobus.<region>.cloud.databricks.com/otlp/v1"
    headers:
      # Inject OAuth bearer token at runtime; never place plaintext tokens in YAML configs
      Authorization: "Bearer ${DATABRICKS_OAUTH_TOKEN}"
      X-Databricks-Table: "data_engineering_dev.ml_traces.otel_spans"

service:
  pipelines:
    traces:
      receivers: [otlp]
      processors: [batch]
      exporters: [otlphttp/zerobus]
```
