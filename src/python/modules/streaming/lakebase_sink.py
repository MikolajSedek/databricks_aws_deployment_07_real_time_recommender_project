"""Atomic 2-table single-transaction Lakebase Postgres upsert sink and 2,000-user warm-seeder."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import psycopg
from pyspark.sql import DataFrame

from src.python.modules.utils.lakebase_auth import LakebaseTokenProvider
from src.python.modules.utils.metadata import build_lakebase_serving_ddls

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
"""

_UPSERT_RECENT_EVENTS_UNNEST_SQL = """
INSERT INTO public.user_recent_events_20 (
    user_id,
    event_rank,
    event_id,
    product_id,
    product_name,
    product_description,
    category,
    subcategory,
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
    %s::double precision[],
    %s::timestamptz[]
)
ON CONFLICT (user_id, event_rank) DO UPDATE SET
    event_id = EXCLUDED.event_id,
    product_id = EXCLUDED.product_id,
    product_name = EXCLUDED.product_name,
    product_description = EXCLUDED.product_description,
    category = EXCLUDED.category,
    subcategory = EXCLUDED.subcategory,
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
) -> Any:
    """Open a TLS-enforced psycopg v3 connection authenticated with a 45m auto-refreshed OAuth bearer."""
    resolved_user = db_user or os.environ.get("PGUSER") or os.environ.get("DATABRICKS_CLIENT_ID") or "token"
    oauth_bearer = token_provider.get_oauth_bearer()
    return psycopg.connect(
        host=lakebase_host,
        port=port,
        dbname=database_name,
        user=resolved_user,
        password=oauth_bearer,
        sslmode="require",
        connect_timeout=10,
    )


def _normalize_timestamp(value: Any) -> datetime:
    """Convert epoch milliseconds or ISO timestamp string into timezone-aware UTC datetime."""
    if isinstance(value, datetime):
        return value.astimezone(UTC) if value.tzinfo else value.replace(tzinfo=UTC)
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(float(value) / 1000.0, tz=UTC)
    if isinstance(value, str):
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed.astimezone(UTC) if parsed.tzinfo else parsed.replace(tzinfo=UTC)
    return datetime.now(UTC)


def _upsert_snapshot_records_in_transaction(conn: Any, snapshots: list[dict[str, Any]]) -> int:
    """Atomically upsert both `user_realtime_recommendations` and `user_recent_events_20` in one Postgres tx."""
    if not snapshots:
        return 0

    with conn.transaction(), conn.cursor() as cur:
        for snap in snapshots:
            user_id = str(snap["user_id"])
            carousel_version = int(snap.get("carousel_version", 1))
            last_event_id = snap.get("last_trigger_event_id")
            updated_at = _normalize_timestamp(snap.get("updated_at") or snap.get("updated_at_ms"))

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
                descriptions_arr = [str(e.get("product_description", "")) for e in recent_events]
                categories_arr = [str(e.get("category", "")) for e in recent_events]
                subcats_arr = [str(e.get("subcategory", "")) for e in recent_events]
                img_paths_arr = [str(e.get("image_volume_path", "")) for e in recent_events]
                event_types_arr = [str(e["event_type"]) for e in recent_events]
                points_arr = [float(e.get("event_points", 0.0)) for e in recent_events]
                timestamps_arr = [
                    _normalize_timestamp(e.get("event_timestamp") or e.get("event_timestamp_ms")) for e in recent_events
                ]

                cur.execute(
                    _UPSERT_RECENT_EVENTS_UNNEST_SQL,
                    (
                        user_ids_arr,
                        ranks_arr,
                        event_ids_arr,
                        product_ids_arr,
                        product_names_arr,
                        descriptions_arr,
                        categories_arr,
                        subcats_arr,
                        img_paths_arr,
                        event_types_arr,
                        points_arr,
                        timestamps_arr,
                    ),
                )
            cur.execute(_DELETE_STALE_EVENT_RANKS_SQL, (user_id, len(recent_events)))

    return len(snapshots)


def upsert_batch_to_lakebase(
    batch_df: DataFrame,
    batch_id: int,
    lakebase_host: str,
    database_name: str,
    token_provider: LakebaseTokenProvider,
    connection_factory: Callable[[], Any] | None = None,
) -> int:
    """Atomically upsert user_realtime_recommendations and UNNEST user_recent_events_20 in one transaction."""
    _ = batch_id
    rows = [r.asDict(recursive=True) for r in batch_df.collect()]
    if not rows:
        return 0

    conn = (
        connection_factory()
        if connection_factory is not None
        else _open_lakebase_connection(lakebase_host, database_name, token_provider)
    )
    try:
        return _upsert_snapshot_records_in_transaction(conn, rows)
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
            total_seeded += _upsert_snapshot_records_in_transaction(conn, chunk)
    finally:
        if hasattr(conn, "close"):
            conn.close()

    return total_seeded
