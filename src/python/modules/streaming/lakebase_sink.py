"""Atomic 2-table single-transaction Lakebase Postgres upsert sink and 2,000-user warm-seeder."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import psycopg
from pyspark.sql import DataFrame

from src.python.modules.utils.config import classify_price_category
from src.python.modules.utils.lakebase_auth import LakebaseTokenProvider
from src.python.modules.utils.metadata import build_lakebase_serving_ddls

logger = logging.getLogger(__name__)

_DEFAULT_STATEMENT_TIMEOUT_MS = 30_000

_UPSERT_RECOMMENDATIONS_SQL = """
INSERT INTO public.user_realtime_recommendations (
    user_id,
    carousel_version,
    last_trigger_event_id,
    updated_at,
    excluded_counts,
    top_10_carousel
)
VALUES (%s, %s, %s, %s, %s::jsonb, %s::jsonb)
ON CONFLICT (user_id) DO UPDATE SET
    carousel_version = EXCLUDED.carousel_version,
    last_trigger_event_id = EXCLUDED.last_trigger_event_id,
    updated_at = EXCLUDED.updated_at,
    excluded_counts = EXCLUDED.excluded_counts,
    top_10_carousel = EXCLUDED.top_10_carousel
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
        options=f"-c statement_timeout={max(1000, int(statement_timeout_ms))}",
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


def _upsert_snapshot_records_in_transaction(
    conn: Any,
    snapshots: list[dict[str, Any]],
    *,
    batch_id: int | None = None,
) -> int:
    """Atomically upsert version-guarded `user_realtime_recommendations` and `user_recent_events_20` in one tx."""
    if not snapshots:
        return 0

    applied_count = 0
    with conn.transaction(), conn.cursor() as cur:
        for snap in snapshots:
            user_id = str(snap["user_id"])
            carousel_version = int(snap.get("carousel_version", 1))
            last_event_id = snap.get("last_trigger_event_id")
            raw_updated_at = snap["updated_at"] if snap.get("updated_at") is not None else snap.get("updated_at_ms")
            updated_at = _normalize_timestamp(raw_updated_at)

            excl_raw = snap.get("excluded_counts_json")
            excl_json = excl_raw if isinstance(excl_raw, str) else json.dumps(snap.get("excluded_counts") or {})

            carousel_raw = snap.get("top_10_carousel_json")
            carousel_json = (
                carousel_raw if isinstance(carousel_raw, str) else json.dumps(snap.get("top_10_carousel") or [])
            )

            cur.execute(
                _UPSERT_RECOMMENDATIONS_SQL,
                (user_id, carousel_version, last_event_id, updated_at, excl_json, carousel_json),
            )
            if cur.fetchone() is None:
                logger.info(
                    "Skipped stale Lakebase snapshot for user_id=%s carousel_version=%s (batch_id=%s).",
                    user_id,
                    carousel_version,
                    batch_id,
                )
                continue

            events_raw = snap.get("recent_events_20_json")
            recent_events: list[dict[str, Any]] = (
                json.loads(events_raw) if isinstance(events_raw, str) else list(snap.get("recent_events_20") or [])
            )[:20]

            if recent_events:
                user_ids_arr = [user_id] * len(recent_events)
                ranks_arr = list(range(1, len(recent_events) + 1))
                event_ids_arr = [str(e["event_id"]) for e in recent_events]
                product_ids_arr = [str(e["product_id"]) for e in recent_events]
                product_names_arr = [str(e.get("product_name", e["product_id"])) for e in recent_events]
                brands_arr = [str(e.get("brand", "")) for e in recent_events]
                descriptions_arr = [str(e.get("product_description", "")) for e in recent_events]
                categories_arr = [str(e.get("category", "")) for e in recent_events]
                subcats_arr = [str(e.get("subcategory", "")) for e in recent_events]
                genders_arr = [str(e.get("target_gender", "UNISEX")) for e in recent_events]
                ages_arr = [str(e.get("target_age_group", "ALL_ADULT")) for e in recent_events]
                prices_arr = [float(e.get("unit_price_usd", 0.0)) for e in recent_events]
                price_cats_arr = [
                    str(e.get("price_category") or classify_price_category(float(e.get("unit_price_usd", 0.0))))
                    for e in recent_events
                ]
                img_paths_arr = [str(e.get("image_volume_path", "")) for e in recent_events]
                event_types_arr = [str(e["event_type"]) for e in recent_events]
                points_arr = [float(e.get("event_points", 0.0)) for e in recent_events]
                timestamps_arr = [
                    _normalize_timestamp(
                        e["event_timestamp"] if e.get("event_timestamp") is not None else e.get("event_timestamp_ms")
                    )
                    for e in recent_events
                ]

                cur.execute(
                    _UPSERT_RECENT_EVENTS_UNNEST_SQL,
                    (
                        user_ids_arr,
                        ranks_arr,
                        event_ids_arr,
                        product_ids_arr,
                        product_names_arr,
                        brands_arr,
                        descriptions_arr,
                        categories_arr,
                        subcats_arr,
                        genders_arr,
                        ages_arr,
                        prices_arr,
                        price_cats_arr,
                        img_paths_arr,
                        event_types_arr,
                        points_arr,
                        timestamps_arr,
                    ),
                )
            cur.execute(_DELETE_STALE_EVENT_RANKS_SQL, (user_id, len(recent_events)))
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

    Driver `.collect()` is bounded by micro-batch changed-user cardinality (<= 2,000 catalog users).
    """
    rows = [r.asDict(recursive=True) for r in batch_df.collect()]
    if not rows:
        return 0

    if connection_pool is not None:
        with connection_pool.connection() as conn:
            applied = _upsert_snapshot_records_in_transaction(conn, rows, batch_id=batch_id)
        logger.info("Committed Lakebase micro-batch batch_id=%s (%s/%s applied).", batch_id, applied, len(rows))
        return applied

    conn = (
        connection_factory()
        if connection_factory is not None
        else _open_lakebase_connection(lakebase_host, database_name, token_provider)
    )
    try:
        applied = _upsert_snapshot_records_in_transaction(conn, rows, batch_id=batch_id)
        logger.info("Committed Lakebase micro-batch batch_id=%s (%s/%s applied).", batch_id, applied, len(rows))
        return applied
    finally:
        if hasattr(conn, "close"):
            conn.close()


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
            with conn.transaction(), conn.cursor() as cur:
                for ddl in build_lakebase_serving_ddls():
                    cur.execute(ddl)

        for start in range(0, len(initial_snapshots), max(1, chunk_size)):
            chunk = initial_snapshots[start : start + max(1, chunk_size)]
            total_seeded += _upsert_snapshot_records_in_transaction(conn, chunk, batch_id=0)
    finally:
        if hasattr(conn, "close"):
            conn.close()

    return total_seeded
