"""Native Lakebase Structured Streaming sink projections, option builders, and psycopg sink re-exports."""

from __future__ import annotations

from pydantic.dataclasses import dataclass
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql import types as T

from src.python.modules.streaming.lakebase_psycopg_sink import (
    DEFAULT_DIM_SYNC_CHUNK_SIZE,
    DEFAULT_SEED_CHUNK_SIZE,
    LakebaseConnectionSpec,
    LakebaseSyncOptions,
    _ensure_lakebase_schema,
    _extract_dim_product_row,
    _extract_dim_user_row,
    _extract_recent_event_row,
    _normalize_timestamp,
    _open_lakebase_connection,
    _prepare_snapshot_upsert_payload,
    _transpose_rows_to_unnest_columns,
    _upsert_dimension_chunks,
    _upsert_single_snapshot,
    _upsert_snapshot_records_in_transaction,
    seed_lakebase_initial_state,
    sync_dimensions_to_lakebase,
    upsert_batch_to_lakebase,
)
from src.python.modules.utils.config import RECENT_EVENTS_WINDOW_SIZE

# Native Databricks Structured Streaming Lakebase sink constants (DBR 18 LTS+)
LAKEBASE_NATIVE_SINK_FORMAT: str = "postgresql"
DEFAULT_LAKEBASE_DATABASE: str = "databricks_postgres"
DEFAULT_LAKEBASE_RECS_TABLE: str = "public.user_realtime_recommendations"
DEFAULT_LAKEBASE_RECENT_EVENTS_TABLE: str = "public.user_recent_events_20"
DEFAULT_NATIVE_SINK_BATCH_SIZE: int = 500
DEFAULT_NATIVE_SINK_BATCH_INTERVAL: str = "100 milliseconds"
_EXPECTED_ENDPOINT_PARTS: int = 3

# Explicit Spark JSONB schemas matching DBR 18 LTS native Lakebase sink type mapping:
# MapType / ArrayType / StructType -> Postgres JSONB; TimestampType -> TIMESTAMPTZ; ShortType -> SMALLINT.
_EXCLUDED_COUNTS_JSON_SCHEMA = T.MapType(T.StringType(), T.IntegerType(), valueContainsNull=False)

_CAROUSEL_ITEM_JSON_SCHEMA = T.StructType(
    [
        T.StructField("rank", T.IntegerType(), nullable=True),
        T.StructField("product_id", T.StringType(), nullable=True),
        T.StructField("product_name", T.StringType(), nullable=True),
        T.StructField("brand", T.StringType(), nullable=True),
        T.StructField("product_description", T.StringType(), nullable=True),
        T.StructField("category", T.StringType(), nullable=True),
        T.StructField("subcategory", T.StringType(), nullable=True),
        T.StructField("target_gender", T.StringType(), nullable=True),
        T.StructField("target_age_group", T.StringType(), nullable=True),
        T.StructField("unit_price_usd", T.DoubleType(), nullable=True),
        T.StructField("price_category", T.StringType(), nullable=True),
        T.StructField("image_volume_path", T.StringType(), nullable=True),
        T.StructField("score", T.DoubleType(), nullable=True),
        T.StructField("provenance_tier", T.StringType(), nullable=True),
        T.StructField("explanation", T.StringType(), nullable=True),
        T.StructField("is_new", T.BooleanType(), nullable=True),
        T.StructField("rank_delta", T.IntegerType(), nullable=True),
    ]
)

_RECENT_EVENT_JSON_SCHEMA = T.StructType(
    [
        T.StructField("event_id", T.StringType(), nullable=True),
        T.StructField("product_id", T.StringType(), nullable=True),
        T.StructField("product_name", T.StringType(), nullable=True),
        T.StructField("brand", T.StringType(), nullable=True),
        T.StructField("product_description", T.StringType(), nullable=True),
        T.StructField("category", T.StringType(), nullable=True),
        T.StructField("subcategory", T.StringType(), nullable=True),
        T.StructField("target_gender", T.StringType(), nullable=True),
        T.StructField("target_age_group", T.StringType(), nullable=True),
        T.StructField("unit_price_usd", T.DoubleType(), nullable=True),
        T.StructField("price_category", T.StringType(), nullable=True),
        T.StructField("image_volume_path", T.StringType(), nullable=True),
        T.StructField("event_type", T.StringType(), nullable=True),
        T.StructField("event_points", T.DoubleType(), nullable=True),
        T.StructField("event_timestamp_ms", T.LongType(), nullable=True),
    ]
)


@dataclass(frozen=True)
class NativeLakebaseSinkConfig:
    """Validated DBR 18 LTS native `format('postgresql')` Lakebase sink endpoint and batching options."""

    endpoint_ref: str
    database: str = DEFAULT_LAKEBASE_DATABASE
    dbtable: str = DEFAULT_LAKEBASE_RECS_TABLE
    upsert_key: str = "user_id"
    batch_size: int = DEFAULT_NATIVE_SINK_BATCH_SIZE
    batch_interval: str = DEFAULT_NATIVE_SINK_BATCH_INTERVAL


def build_native_lakebase_sink_options(config: NativeLakebaseSinkConfig) -> dict[str, str]:
    """Build validated options dictionary for the native DBR 18 LTS Lakebase `format('postgresql')` sink.

    Returns only officially documented options so Spark's strict option validator never raises
    `JDBC_STREAMING_SINK_INVALID_OPTIONS`.
    """
    cleaned_endpoint = config.endpoint_ref.strip()
    if len([part for part in cleaned_endpoint.split(".") if part.strip()]) != _EXPECTED_ENDPOINT_PARTS:
        raise ValueError(
            "Native Lakebase sink requires endpoint '<project-id>.<branch-id>.<endpoint-id>'; "
            f"got '{config.endpoint_ref}'."
        )
    if not config.database.strip() or not config.dbtable.strip():
        raise ValueError("Native Lakebase sink requires non-empty database and dbtable options.")
    if config.batch_size <= 0:
        raise ValueError(f"Native Lakebase sink batch_size must be positive; got {config.batch_size}.")
    cleaned_interval = config.batch_interval.strip()
    if not cleaned_interval:
        raise ValueError("Native Lakebase sink batch_interval must be a Spark duration (e.g. '100 milliseconds').")

    options: dict[str, str] = {
        "endpoint": cleaned_endpoint,
        "database": config.database.strip(),
        "dbtable": config.dbtable.strip(),
        "batchsize": str(int(config.batch_size)),
        "batchinterval": cleaned_interval,
    }
    if config.upsert_key.strip():
        options["upsertkey"] = config.upsert_key.strip()
    return options


def project_carousel_stream_for_lakebase_sink(carousel_stream_df: DataFrame) -> DataFrame:
    """Project `transformWithState` output onto native Lakebase `public.user_realtime_recommendations` types.

    Converts JSON-encoded strings into native Spark `MapType` / `ArrayType<StructType>` so DBR 18 LTS
    maps them directly into Postgres `JSONB`, and converts `updated_at_ms` into `TimestampType` (`TIMESTAMPTZ`).
    """
    empty_map_col = F.create_map().cast(_EXCLUDED_COUNTS_JSON_SCHEMA)
    empty_carousel_col = F.array().cast(T.ArrayType(_CAROUSEL_ITEM_JSON_SCHEMA, containsNull=False))
    empty_events_col = F.array().cast(T.ArrayType(_RECENT_EVENT_JSON_SCHEMA, containsNull=False))

    parsed_df = carousel_stream_df.withColumns(
        {
            "updated_at": F.timestamp_millis(F.col("updated_at_ms").cast("bigint")),
            "excluded_counts": F.coalesce(
                F.from_json(F.col("excluded_counts_json"), _EXCLUDED_COUNTS_JSON_SCHEMA),
                empty_map_col,
            ),
            "top_10_carousel": F.coalesce(
                F.from_json(
                    F.col("top_10_carousel_json"),
                    T.ArrayType(_CAROUSEL_ITEM_JSON_SCHEMA, containsNull=False),
                ),
                empty_carousel_col,
            ),
            "recent_events_20": F.coalesce(
                F.from_json(
                    F.col("recent_events_20_json"),
                    T.ArrayType(_RECENT_EVENT_JSON_SCHEMA, containsNull=False),
                ),
                empty_events_col,
            ),
        }
    )

    return parsed_df.select(
        F.col("user_id").cast("string").alias("user_id"),
        F.col("carousel_version").cast("bigint").alias("carousel_version"),
        F.col("last_trigger_event_id").cast("string").alias("last_trigger_event_id"),
        F.col("updated_at"),
        F.col("excluded_counts"),
        F.col("top_10_carousel"),
        F.col("recent_events_20"),
    )


def project_recent_events_for_lakebase_sink(carousel_stream_df: DataFrame) -> DataFrame:
    """Explode `recent_events_20_json` onto native Lakebase `public.user_recent_events_20` column types."""
    parsed_events = carousel_stream_df.withColumns(
        {
            "_events_array": F.slice(
                F.coalesce(
                    F.from_json(
                        F.col("recent_events_20_json"),
                        T.ArrayType(_RECENT_EVENT_JSON_SCHEMA, containsNull=False),
                    ),
                    F.array().cast(T.ArrayType(_RECENT_EVENT_JSON_SCHEMA, containsNull=False)),
                ),
                1,
                RECENT_EVENTS_WINDOW_SIZE,
            )
        }
    )

    exploded_events = parsed_events.select(
        F.col("user_id").cast("string").alias("user_id"),
        F.posexplode(F.col("_events_array")).alias("_event_pos", "_evt"),
    )

    return exploded_events.select(
        F.col("user_id"),
        (F.col("_event_pos") + F.lit(1)).cast("smallint").alias("event_rank"),
        F.col("_evt.event_id").cast("string").alias("event_id"),
        F.col("_evt.product_id").cast("string").alias("product_id"),
        F.coalesce(F.col("_evt.product_name"), F.col("_evt.product_id")).cast("string").alias("product_name"),
        F.coalesce(F.col("_evt.brand"), F.lit("")).cast("string").alias("brand"),
        F.coalesce(F.col("_evt.product_description"), F.lit("")).cast("string").alias("product_description"),
        F.coalesce(F.col("_evt.category"), F.lit("")).cast("string").alias("category"),
        F.coalesce(F.col("_evt.subcategory"), F.lit("")).cast("string").alias("subcategory"),
        F.coalesce(F.col("_evt.target_gender"), F.lit("UNISEX")).cast("string").alias("target_gender"),
        F.coalesce(F.col("_evt.target_age_group"), F.lit("ALL_ADULT")).cast("string").alias("target_age_group"),
        F.coalesce(F.col("_evt.unit_price_usd"), F.lit(0.0)).cast("double").alias("unit_price_usd"),
        F.coalesce(F.col("_evt.price_category"), F.lit("MID_RANGE")).cast("string").alias("price_category"),
        F.coalesce(F.col("_evt.image_volume_path"), F.lit("")).cast("string").alias("image_volume_path"),
        F.col("_evt.event_type").cast("string").alias("event_type"),
        F.coalesce(F.col("_evt.event_points"), F.lit(0.0)).cast("double").alias("event_points"),
        F.timestamp_millis(F.col("_evt.event_timestamp_ms").cast("bigint")).alias("event_timestamp"),
    )


__all__ = [
    "DEFAULT_DIM_SYNC_CHUNK_SIZE",
    "DEFAULT_LAKEBASE_DATABASE",
    "DEFAULT_LAKEBASE_RECENT_EVENTS_TABLE",
    "DEFAULT_LAKEBASE_RECS_TABLE",
    "DEFAULT_NATIVE_SINK_BATCH_INTERVAL",
    "DEFAULT_NATIVE_SINK_BATCH_SIZE",
    "DEFAULT_SEED_CHUNK_SIZE",
    "LAKEBASE_NATIVE_SINK_FORMAT",
    "LakebaseConnectionSpec",
    "LakebaseSyncOptions",
    "NativeLakebaseSinkConfig",
    "_ensure_lakebase_schema",
    "_extract_dim_product_row",
    "_extract_dim_user_row",
    "_extract_recent_event_row",
    "_normalize_timestamp",
    "_open_lakebase_connection",
    "_prepare_snapshot_upsert_payload",
    "_transpose_rows_to_unnest_columns",
    "_upsert_dimension_chunks",
    "_upsert_single_snapshot",
    "_upsert_snapshot_records_in_transaction",
    "build_native_lakebase_sink_options",
    "project_carousel_stream_for_lakebase_sink",
    "project_recent_events_for_lakebase_sink",
    "seed_lakebase_initial_state",
    "sync_dimensions_to_lakebase",
    "upsert_batch_to_lakebase",
]
