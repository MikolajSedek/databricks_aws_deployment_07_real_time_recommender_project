"""Native Lakebase Structured Streaming sink projections, foreachBatch fallback, warm-seeder, and dim sync."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import psycopg
from loguru import logger
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql import types as T

from src.python.modules.utils.config import RECENT_EVENTS_WINDOW_SIZE, classify_price_category
from src.python.modules.utils.lakebase_auth import LakebaseTokenProvider
from src.python.modules.utils.metadata import build_lakebase_serving_ddls
from src.python.modules.utils.progress import ProgressTracker, iter_with_progress

# Native Databricks Structured Streaming Lakebase sink constants (DBR 18 LTS+)
LAKEBASE_NATIVE_SINK_FORMAT: str = "postgresql"
DEFAULT_LAKEBASE_DATABASE: str = "databricks_postgres"
DEFAULT_LAKEBASE_RECS_TABLE: str = "public.user_realtime_recommendations"
DEFAULT_LAKEBASE_RECENT_EVENTS_TABLE: str = "public.user_recent_events_20"
DEFAULT_NATIVE_SINK_BATCH_SIZE: int = 500
DEFAULT_NATIVE_SINK_BATCH_INTERVAL: str = "100 milliseconds"
_DEFAULT_STATEMENT_TIMEOUT_MS: int = 30_000
_MIN_STATEMENT_TIMEOUT_MS: int = 1_000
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

_UPSERT_RECOMMENDATIONS_SQL = """
INSERT INTO public.user_realtime_recommendations (
    user_id,
    carousel_version,
    last_trigger_event_id,
    updated_at,
    excluded_counts,
    top_10_carousel,
    recent_events_20
)
VALUES (%s, %s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb)
ON CONFLICT (user_id) DO UPDATE SET
    carousel_version = EXCLUDED.carousel_version,
    last_trigger_event_id = EXCLUDED.last_trigger_event_id,
    updated_at = EXCLUDED.updated_at,
    excluded_counts = EXCLUDED.excluded_counts,
    top_10_carousel = EXCLUDED.top_10_carousel,
    recent_events_20 = EXCLUDED.recent_events_20
WHERE EXCLUDED.carousel_version >= public.user_realtime_recommendations.carousel_version
RETURNING user_id
"""

_UPSERT_RECENT_EVENTS_UNNEST_SQL = """
INSERT INTO public.user_recent_events_20 (
    user_id,
    event_rank,
    event_id,
    product_id,
    product_name,
    brand,
    product_description,
    category,
    subcategory,
    target_gender,
    target_age_group,
    unit_price_usd,
    price_category,
    image_volume_path,
    event_type,
    event_points,
    event_timestamp
)
SELECT * FROM UNNEST(
    %s::text[],
    %s::smallint[],
    %s::text[],
    %s::text[],
    %s::text[],
    %s::text[],
    %s::text[],
    %s::text[],
    %s::text[],
    %s::text[],
    %s::text[],
    %s::double precision[],
    %s::text[],
    %s::text[],
    %s::text[],
    %s::double precision[],
    %s::timestamptz[]
)
ON CONFLICT (user_id, event_rank) DO UPDATE SET
    event_id = EXCLUDED.event_id,
    product_id = EXCLUDED.product_id,
    product_name = EXCLUDED.product_name,
    brand = EXCLUDED.brand,
    product_description = EXCLUDED.product_description,
    category = EXCLUDED.category,
    subcategory = EXCLUDED.subcategory,
    target_gender = EXCLUDED.target_gender,
    target_age_group = EXCLUDED.target_age_group,
    unit_price_usd = EXCLUDED.unit_price_usd,
    price_category = EXCLUDED.price_category,
    image_volume_path = EXCLUDED.image_volume_path,
    event_type = EXCLUDED.event_type,
    event_points = EXCLUDED.event_points,
    event_timestamp = EXCLUDED.event_timestamp
"""

_DELETE_STALE_EVENT_RANKS_SQL = """
DELETE FROM public.user_recent_events_20
WHERE user_id = %s AND event_rank > %s
"""

_UPSERT_DIM_USERS_UNNEST_SQL = """
INSERT INTO public.dim_users_online (
    user_id,
    gender,
    age_group,
    persona_segment,
    budget_tier
)
SELECT * FROM UNNEST(
    %s::text[],
    %s::text[],
    %s::text[],
    %s::text[],
    %s::text[]
)
ON CONFLICT (user_id) DO UPDATE SET
    gender = EXCLUDED.gender,
    age_group = EXCLUDED.age_group,
    persona_segment = EXCLUDED.persona_segment,
    budget_tier = EXCLUDED.budget_tier
"""

_UPSERT_DIM_PRODUCTS_UNNEST_SQL = """
INSERT INTO public.dim_products_online (
    product_id,
    product_name,
    brand,
    product_description,
    category,
    subcategory,
    target_gender,
    target_age_group,
    unit_price_usd,
    price_category,
    color_palette_hex,
    image_volume_path
)
SELECT * FROM UNNEST(
    %s::text[],
    %s::text[],
    %s::text[],
    %s::text[],
    %s::text[],
    %s::text[],
    %s::text[],
    %s::text[],
    %s::double precision[],
    %s::text[],
    %s::text[],
    %s::text[]
)
ON CONFLICT (product_id) DO UPDATE SET
    product_name = EXCLUDED.product_name,
    brand = EXCLUDED.brand,
    product_description = EXCLUDED.product_description,
    category = EXCLUDED.category,
    subcategory = EXCLUDED.subcategory,
    target_gender = EXCLUDED.target_gender,
    target_age_group = EXCLUDED.target_age_group,
    unit_price_usd = EXCLUDED.unit_price_usd,
    price_category = EXCLUDED.price_category,
    color_palette_hex = EXCLUDED.color_palette_hex,
    image_volume_path = EXCLUDED.image_volume_path
"""


def build_native_lakebase_sink_options(
    *,
    endpoint_ref: str,
    database: str = DEFAULT_LAKEBASE_DATABASE,
    dbtable: str = DEFAULT_LAKEBASE_RECS_TABLE,
    upsert_key: str = "user_id",
    batch_size: int = DEFAULT_NATIVE_SINK_BATCH_SIZE,
    batch_interval: str = DEFAULT_NATIVE_SINK_BATCH_INTERVAL,
) -> dict[str, str]:
    """Build validated options dictionary for the native DBR 18 LTS Lakebase `format('postgresql')` sink.

    Returns only officially documented options so Spark's strict option validator never raises
    `JDBC_STREAMING_SINK_INVALID_OPTIONS`.
    """
    cleaned_endpoint = endpoint_ref.strip()
    if len([part for part in cleaned_endpoint.split(".") if part.strip()]) != _EXPECTED_ENDPOINT_PARTS:
        raise ValueError(
            f"Native Lakebase sink requires endpoint '<project-id>.<branch-id>.<endpoint-id>'; got '{endpoint_ref}'."
        )
    if not database.strip() or not dbtable.strip():
        raise ValueError("Native Lakebase sink requires non-empty database and dbtable options.")
    if batch_size <= 0:
        raise ValueError(f"Native Lakebase sink batch_size must be positive; got {batch_size}.")
    cleaned_interval = batch_interval.strip()
    if not cleaned_interval:
        raise ValueError("Native Lakebase sink batch_interval must be a Spark duration (e.g. '100 milliseconds').")

    options: dict[str, str] = {
        "endpoint": cleaned_endpoint,
        "database": database.strip(),
        "dbtable": dbtable.strip(),
        "batchsize": str(int(batch_size)),
        "batchinterval": cleaned_interval,
    }
    if upsert_key.strip():
        options["upsertkey"] = upsert_key.strip()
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


def _open_lakebase_connection(
    lakebase_host: str,
    database_name: str,
    token_provider: LakebaseTokenProvider,
    db_user: str | None = None,
    port: int = 5432,
    sslmode: str | None = None,
    statement_timeout_ms: int = _DEFAULT_STATEMENT_TIMEOUT_MS,
) -> Any:
    """Open a TLS-enforced psycopg v3 connection authenticated with a 45m auto-refreshed OAuth bearer."""
    resolved_user = (db_user or os.environ.get("PGUSER") or os.environ.get("DATABRICKS_CLIENT_ID") or "").strip()
    if not resolved_user:
        raise ValueError(
            "Lakebase Postgres database identity is required via db_user, PGUSER, or DATABRICKS_CLIENT_ID."
        )
    resolved_sslmode = (sslmode or os.environ.get("PGSSLMODE", "verify-full")).strip() or "verify-full"
    oauth_bearer = token_provider.get_oauth_bearer()
    return psycopg.connect(
        host=lakebase_host,
        port=port,
        dbname=database_name,
        user=resolved_user,
        password=oauth_bearer,
        sslmode=resolved_sslmode,
        connect_timeout=10,
        application_name="recommender_streaming_sink",
        options=f"-c statement_timeout={max(_MIN_STATEMENT_TIMEOUT_MS, int(statement_timeout_ms))}",
    )


def _normalize_timestamp(value: Any) -> datetime:
    """Convert epoch milliseconds, datetime, or ISO timestamp string into timezone-aware UTC datetime.

    Raises ValueError for missing or unsupported values rather than fabricating `datetime.now(UTC)`.
    """
    if isinstance(value, datetime):
        return value.astimezone(UTC) if value.tzinfo else value.replace(tzinfo=UTC)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return datetime.fromtimestamp(float(value) / 1000.0, tz=UTC)
    if isinstance(value, str) and value.strip():
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        return parsed.astimezone(UTC) if parsed.tzinfo else parsed.replace(tzinfo=UTC)
    raise ValueError(f"Unsupported or missing timestamp value in Lakebase snapshot: {value!r}")


def _transpose_rows_to_unnest_columns(rows: list[tuple[Any, ...]]) -> tuple[list[Any], ...]:
    """Transpose a non-empty list of row tuples into column lists suitable for Postgres UNNEST."""
    return tuple(list(col) for col in zip(*rows, strict=True))


def _prepare_snapshot_upsert_payload(
    snap: dict[str, Any],
) -> tuple[tuple[Any, ...], str, int, list[dict[str, Any]]]:
    """Normalize a single user recommendation snapshot into SQL parameters and bounded recent events."""
    user_id = str(snap["user_id"])
    carousel_version = int(snap.get("carousel_version", 1))
    last_event_id = snap.get("last_trigger_event_id")
    raw_updated_at = snap["updated_at"] if snap.get("updated_at") is not None else snap.get("updated_at_ms")
    updated_at = _normalize_timestamp(raw_updated_at)

    excl_raw = snap.get("excluded_counts_json")
    excl_json = excl_raw if isinstance(excl_raw, str) else json.dumps(snap.get("excluded_counts") or {})

    carousel_raw = snap.get("top_10_carousel_json")
    carousel_json = carousel_raw if isinstance(carousel_raw, str) else json.dumps(snap.get("top_10_carousel") or [])

    events_raw = snap.get("recent_events_20_json")
    recent_events: list[dict[str, Any]] = (
        json.loads(events_raw) if isinstance(events_raw, str) else list(snap.get("recent_events_20") or [])
    )[:RECENT_EVENTS_WINDOW_SIZE]
    events_json = json.dumps(recent_events)

    params = (user_id, carousel_version, last_event_id, updated_at, excl_json, carousel_json, events_json)
    return params, user_id, carousel_version, recent_events


def _extract_recent_event_row(user_id: str, rank: int, event: dict[str, Any]) -> tuple[Any, ...]:
    """Extract a 17-column parameter tuple for one `user_recent_events_20` UNNEST row."""
    unit_price = float(event.get("unit_price_usd", 0.0))
    price_cat = str(event.get("price_category") or classify_price_category(unit_price))
    raw_ts = event["event_timestamp"] if event.get("event_timestamp") is not None else event.get("event_timestamp_ms")
    return (
        user_id,
        rank,
        str(event["event_id"]),
        str(event["product_id"]),
        str(event.get("product_name", event["product_id"])),
        str(event.get("brand", "")),
        str(event.get("product_description", "")),
        str(event.get("category", "")),
        str(event.get("subcategory", "")),
        str(event.get("target_gender", "UNISEX")),
        str(event.get("target_age_group", "ALL_ADULT")),
        unit_price,
        price_cat,
        str(event.get("image_volume_path", "")),
        str(event["event_type"]),
        float(event.get("event_points", 0.0)),
        _normalize_timestamp(raw_ts),
    )


def _upsert_single_snapshot(cur: Any, snap: dict[str, Any], batch_id: int | None) -> bool:
    """Apply one version-guarded recommendation upsert and its recent-events UNNEST sync."""
    params, user_id, carousel_version, recent_events = _prepare_snapshot_upsert_payload(snap)
    cur.execute(_UPSERT_RECOMMENDATIONS_SQL, params)
    if cur.fetchone() is None:
        logger.info(
            "Skipped stale Lakebase snapshot for user_id={} carousel_version={} (batch_id={}).",
            user_id,
            carousel_version,
            batch_id,
        )
        return False

    if recent_events:
        event_rows = [
            _extract_recent_event_row(user_id, rank, event) for rank, event in enumerate(recent_events, start=1)
        ]
        cur.execute(_UPSERT_RECENT_EVENTS_UNNEST_SQL, _transpose_rows_to_unnest_columns(event_rows))
    cur.execute(_DELETE_STALE_EVENT_RANKS_SQL, (user_id, len(recent_events)))
    return True


def _upsert_snapshot_records_in_transaction(
    conn: Any,
    snapshots: list[dict[str, Any]],
    *,
    batch_id: int | None = None,
    track_progress: bool = False,
) -> int:
    """Atomically upsert version-guarded `user_realtime_recommendations` and `user_recent_events_20` in one tx."""
    if not snapshots:
        return 0

    iter_snapshots = (
        iter_with_progress(snapshots, desc=f"Upserting Lakebase batch {batch_id}", unit="user")
        if track_progress
        else snapshots
    )
    applied_count = 0
    with conn.transaction(), conn.cursor() as cur:
        for snap in iter_snapshots:
            if _upsert_single_snapshot(cur, snap, batch_id=batch_id):
                applied_count += 1
    return applied_count


def upsert_batch_to_lakebase(
    batch_df: DataFrame,
    batch_id: int,
    lakebase_host: str,
    database_name: str,
    token_provider: LakebaseTokenProvider,
    connection_factory: Callable[[], Any] | None = None,
    connection_pool: Any | None = None,
) -> int:
    """Atomically upsert user_realtime_recommendations and UNNEST user_recent_events_20 in one transaction.

    Used as the optional `--sink-mode foreachbatch` fallback when DBR 18 LTS native Lakebase sink is not active.
    Driver `.collect()` is bounded by micro-batch changed-user cardinality (<= 2,000 catalog users).
    """
    rows = [r.asDict(recursive=True) for r in batch_df.collect()]
    if not rows:
        return 0

    if connection_pool is not None:
        with connection_pool.connection() as conn:
            applied = _upsert_snapshot_records_in_transaction(conn, rows, batch_id=batch_id, track_progress=True)
        logger.info("Committed Lakebase micro-batch batch_id={} ({}/{} applied).", batch_id, applied, len(rows))
        return applied

    conn = (
        connection_factory()
        if connection_factory is not None
        else _open_lakebase_connection(lakebase_host, database_name, token_provider)
    )
    try:
        applied = _upsert_snapshot_records_in_transaction(conn, rows, batch_id=batch_id, track_progress=True)
        logger.info("Committed Lakebase micro-batch batch_id={} ({}/{} applied).", batch_id, applied, len(rows))
        return applied
    finally:
        if hasattr(conn, "close"):
            conn.close()


def _ensure_lakebase_schema(conn: Any) -> None:
    """Execute idempotent Lakebase serving table and index DDLs in a single transaction."""
    with conn.transaction(), conn.cursor() as cur:
        for ddl in build_lakebase_serving_ddls():
            cur.execute(ddl)


def _extract_dim_user_row(user: dict[str, Any]) -> tuple[Any, ...]:
    """Extract parameter tuple for one `dim_users_online` UNNEST row."""
    return (
        str(user["user_id"]),
        str(user.get("gender", "UNISEX")),
        str(user.get("age_group", "ALL_ADULT")),
        str(user.get("persona_segment", "GENERAL")),
        str(user.get("budget_tier", "MID")),
    )


def _extract_dim_product_row(product: dict[str, Any]) -> tuple[Any, ...]:
    """Extract parameter tuple for one `dim_products_online` UNNEST row."""
    unit_price = float(product.get("unit_price_usd", 0.0))
    price_cat = str(product.get("price_category") or classify_price_category(unit_price))
    return (
        str(product["product_id"]),
        str(product.get("product_name", product["product_id"])),
        str(product.get("brand", "")),
        str(product.get("product_description", "")),
        str(product.get("category", "")),
        str(product.get("subcategory", "")),
        str(product.get("target_gender", "UNISEX")),
        str(product.get("target_age_group", "ALL_ADULT")),
        unit_price,
        price_cat,
        str(product.get("color_palette_hex", "#334155")),
        str(product.get("image_volume_path", "")),
    )


def _upsert_dimension_chunks(
    conn: Any,
    rows: list[dict[str, Any]],
    *,
    sql: str,
    row_extractor: Callable[[dict[str, Any]], tuple[Any, ...]],
    step: int,
    desc: str,
    unit: str,
) -> int:
    """Upsert dimension records into Lakebase in bounded UNNEST transaction chunks."""
    if not rows:
        return 0

    synced = 0
    with ProgressTracker(desc=desc, total=len(rows), unit=unit) as progress:
        for start in range(0, len(rows), step):
            chunk = rows[start : start + step]
            extracted = [row_extractor(row) for row in chunk]
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(sql, _transpose_rows_to_unnest_columns(extracted))
            synced += len(chunk)
            progress.update(len(chunk))
    return synced


def sync_dimensions_to_lakebase(
    *,
    dim_users_rows: list[dict[str, Any]],
    dim_products_rows: list[dict[str, Any]],
    lakebase_host: str,
    database_name: str,
    token_provider: LakebaseTokenProvider,
    chunk_size: int = 500,
    ensure_schema: bool = True,
    connection_factory: Callable[[], Any] | None = None,
) -> dict[str, int]:
    """Upsert `public.dim_users_online` and `public.dim_products_online` so the Dash WebUI is self-contained."""
    conn = (
        connection_factory()
        if connection_factory is not None
        else _open_lakebase_connection(lakebase_host, database_name, token_provider)
    )
    step = max(1, chunk_size)

    try:
        if ensure_schema:
            _ensure_lakebase_schema(conn)

        if dim_users_rows:
            logger.info("Syncing {} dim_users_online rows to Lakebase '{}'...", len(dim_users_rows), lakebase_host)
        users_synced = _upsert_dimension_chunks(
            conn,
            dim_users_rows,
            sql=_UPSERT_DIM_USERS_UNNEST_SQL,
            row_extractor=_extract_dim_user_row,
            step=step,
            desc="Syncing dim_users_online to Lakebase",
            unit="user",
        )

        if dim_products_rows:
            logger.info(
                "Syncing {} dim_products_online rows to Lakebase '{}'...",
                len(dim_products_rows),
                lakebase_host,
            )
        products_synced = _upsert_dimension_chunks(
            conn,
            dim_products_rows,
            sql=_UPSERT_DIM_PRODUCTS_UNNEST_SQL,
            row_extractor=_extract_dim_product_row,
            step=step,
            desc="Syncing dim_products_online to Lakebase",
            unit="sku",
        )
        logger.info(
            "Lakebase dimension sync complete: users_synced={}, products_synced={}.",
            users_synced,
            products_synced,
        )
    finally:
        if hasattr(conn, "close"):
            conn.close()

    return {"users_synced": users_synced, "products_synced": products_synced}


def seed_lakebase_initial_state(
    initial_snapshots: list[dict[str, Any]],
    lakebase_host: str,
    database_name: str,
    token_provider: LakebaseTokenProvider,
    chunk_size: int = 200,
    ensure_schema: bool = True,
    connection_factory: Callable[[], Any] | None = None,
) -> int:
    """Warm-seed Lakebase for all 2,000 users from the 30d historical backfill prior to live streaming."""
    conn = (
        connection_factory()
        if connection_factory is not None
        else _open_lakebase_connection(lakebase_host, database_name, token_provider)
    )
    total_seeded = 0
    try:
        if ensure_schema:
            logger.info("Ensuring Lakebase serving tables DDLs exist on host '{}'...", lakebase_host)
            _ensure_lakebase_schema(conn)

        logger.info("Warm-seeding {} snapshots in chunks of {}...", len(initial_snapshots), chunk_size)
        step = max(1, chunk_size)
        with ProgressTracker(
            desc="Warm-seeding Lakebase snapshots",
            total=len(initial_snapshots),
            unit="user",
        ) as progress:
            for start in range(0, len(initial_snapshots), step):
                chunk = initial_snapshots[start : start + step]
                seeded = _upsert_snapshot_records_in_transaction(conn, chunk, batch_id=0)
                total_seeded += seeded
                progress.update(len(chunk))
        logger.info("Warm-seeding complete: {} total snapshots applied to Lakebase.", total_seeded)
    finally:
        if hasattr(conn, "close"):
            conn.close()

    return total_seeded
