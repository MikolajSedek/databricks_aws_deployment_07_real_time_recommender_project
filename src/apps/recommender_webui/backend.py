"""Production data access layer connecting private Dash WebUI to Lakebase Postgres, UC Volumes, and Zerobus."""

from __future__ import annotations

import dataclasses
import os
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from backend_helpers import (
    _DEFAULT_IMAGE_CACHE_ENTRIES,
    RecommenderBackend,
    ZerobusEventPayloadInput,
    _build_user_snapshot,
    _build_zerobus_test_event_payload,
    _load_image_from_dir,
    _load_image_from_volume,
    _parse_catalog_product_row,
    _parse_embedded_event_item,
    _parse_user_event_row,
    _PerUserRateLimiter,
    _resolve_optional,
    _resolve_sslmode,
    _ThreadSafeImageCache,
    normalize_uc_volume_path,
)
from loguru import logger
from models import UserEventCard, UserProfile, UserRealtimeSnapshot
from runtime_clients import (
    VALID_EVENT_TYPES,
    AppLakebaseTokenProvider,
    AppVolumeFileReader,
    escape_like_pattern,
    publish_zerobus_test_event,
    render_app_fallback_svg,
    resolve_app_db_user,
)

__all__ = [
    "LakebaseBackend",
    "LakebaseBackendConfig",
    "LakebaseBackendRuntime",
    "RecommenderBackend",
    "ZerobusEventPayloadInput",
    "_PerUserRateLimiter",
    "_ThreadSafeImageCache",
    "_build_zerobus_test_event_payload",
    "_load_image_from_dir",
    "create_backend_from_env",
    "normalize_uc_volume_path",
]

_DEFAULT_STATEMENT_TIMEOUT_MS: int = 15_000
_MIN_STATEMENT_TIMEOUT_MS: int = 1_000
_DEFAULT_POOL_MAX_LIFETIME_SEC: int = 40 * 60
_RECENT_EVENTS_LIMIT: int = 20

_SELECT_SNAPSHOTS_SQL = """
SELECT r.user_id, r.carousel_version, r.updated_at, r.excluded_counts, r.top_10_carousel,
       COALESCE(u.gender, 'UNISEX'), COALESCE(u.age_group, 'ALL_ADULT'),
       COALESCE(u.persona_segment, 'GENERAL'), COALESCE(u.budget_tier, 'MID'),
       COALESCE(r.recent_events_20, '[]'::jsonb)
FROM public.user_realtime_recommendations r
LEFT JOIN public.dim_users_online u ON u.user_id = r.user_id
WHERE r.user_id = ANY(%s)
"""

_SELECT_FALLBACK_RECENT_EVENTS_SQL = """
SELECT user_id, event_rank, event_id, product_id, product_name, brand, product_description,
       category, subcategory, target_gender, target_age_group, unit_price_usd, price_category,
       event_type, event_points, event_timestamp
FROM public.user_recent_events_20
WHERE user_id = ANY(%s)
ORDER BY user_id ASC, event_rank ASC
"""


@dataclasses.dataclass(frozen=True)
class LakebaseBackendConfig:
    """Connection, volume path, Zerobus target, and timeout configuration for LakebaseBackend."""

    host: str
    database: str = "databricks_postgres"
    port: int = 5432
    images_volume_path: str = ""
    target_events_table_fqn: str = ""
    db_user: str | None = None
    sslmode: str | None = None
    statement_timeout_ms: int = _DEFAULT_STATEMENT_TIMEOUT_MS


@dataclasses.dataclass(frozen=True)
class LakebaseBackendRuntime:
    """Optional injectable runtime collaborators (pools, token provider, caches, clocks) for LakebaseBackend."""

    token_provider: Any | None = None
    pool: Any | None = None
    clock: Callable[[], datetime] | None = None
    image_cache: _ThreadSafeImageCache | None = None
    rate_limiter: _PerUserRateLimiter | None = None
    volume_file_reader: Callable[[str], bytes | None] | None = None


class LakebaseBackend:
    """Production Lakebase Postgres + UC Volume + Zerobus backend for Databricks Apps (zero `src.python` deps)."""

    def __init__(
        self,
        config: LakebaseBackendConfig,
        runtime: LakebaseBackendRuntime | None = None,
    ) -> None:
        """Initialize 45m OAuth-refreshing psycopg3 pool, UC Volume Files API reader, image cache, and rate limiter."""
        rt = runtime or LakebaseBackendRuntime()
        self._host = config.host
        self._database = config.database
        self._port = config.port
        normalized_vol = normalize_uc_volume_path(config.images_volume_path)
        self._images_volume_posix = normalized_vol.rstrip("/")
        self._images_dir = Path(normalized_vol) if normalized_vol else Path("/Volumes/unset")
        self._volume_file_reader: Callable[[str], bytes | None] = _resolve_optional(
            rt.volume_file_reader,
            lambda: AppVolumeFileReader().read_bytes,
        )
        self._target_events_table_fqn = config.target_events_table_fqn
        self._token_provider = _resolve_optional(rt.token_provider, AppLakebaseTokenProvider)
        self._db_user = resolve_app_db_user(config.db_user)
        self._sslmode = _resolve_sslmode(config.sslmode)
        self._statement_timeout_ms = max(_MIN_STATEMENT_TIMEOUT_MS, int(config.statement_timeout_ms))
        self._clock: Callable[[], datetime] = _resolve_optional(rt.clock, lambda: lambda: datetime.now(UTC))
        self._image_cache: _ThreadSafeImageCache = _resolve_optional(
            rt.image_cache,
            lambda: _ThreadSafeImageCache(max_entries=_DEFAULT_IMAGE_CACHE_ENTRIES),
        )
        self._rate_limiter: _PerUserRateLimiter = _resolve_optional(rt.rate_limiter, _PerUserRateLimiter)
        self._make_conninfo = self._build_conninfo
        self._pool = _resolve_optional(rt.pool, self._create_connection_pool)
        logger.info(
            "Initialized LakebaseBackend (host='{}', db='{}', images_vol='{}', target_table='{}', sslmode='{}').",
            self._host,
            self._database,
            self._images_volume_posix or "<unset>",
            self._target_events_table_fqn or "<unset>",
            self._sslmode,
        )

    def _create_connection_pool(self) -> Any:
        """Open the default OAuth-refreshing psycopg3 ConnectionPool for Lakebase Postgres."""
        from psycopg_pool import ConnectionPool

        return ConnectionPool(
            conninfo=self._make_conninfo,
            min_size=1,
            max_size=8,
            max_lifetime=_DEFAULT_POOL_MAX_LIFETIME_SEC,
            open=True,
        )

    def _build_conninfo(self) -> str:
        """Build a fresh OAuth-authenticated psycopg3 connection string for pool connections."""
        from psycopg.conninfo import make_conninfo

        return make_conninfo(
            host=self._host,
            port=self._port,
            dbname=self._database,
            user=self._db_user,
            password=self._token_provider.get_oauth_bearer(),
            sslmode=self._sslmode,
            application_name="recommender_webui",
            options=f"-c statement_timeout={self._statement_timeout_ms}",
        )

    def _set_session_viewer(self, cur: Any, viewer_email: str | None) -> None:
        """Stamp the authenticated Databricks workspace user onto the current Postgres transaction."""
        if viewer_email:
            cur.execute("SELECT set_config('app.user', %s, true)", (viewer_email,))

    def _user_exists(self, user_id: str) -> bool:
        """Return True if `user_id` is registered in `public.dim_users_online`."""
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT 1 FROM public.dim_users_online WHERE user_id = %s LIMIT 1", (user_id,))
            return cur.fetchone() is not None

    def list_all_users(self, search: str | None = None, limit: int = 200) -> list[UserProfile]:
        """Return searchable users from `public.dim_users_online` with wildcard-escaped ILIKE filtering."""
        with self._pool.connection() as conn, conn.cursor() as cur:
            if search and search.strip():
                pattern = escape_like_pattern(search)
                cur.execute(
                    """
                    SELECT user_id, gender, age_group, persona_segment, budget_tier
                    FROM public.dim_users_online
                    WHERE user_id ILIKE %s ESCAPE '\\' OR persona_segment ILIKE %s ESCAPE '\\'
                    ORDER BY user_id ASC
                    LIMIT %s
                    """,
                    (pattern, pattern, limit),
                )
            else:
                cur.execute(
                    """
                    SELECT user_id, gender, age_group, persona_segment, budget_tier
                    FROM public.dim_users_online
                    ORDER BY user_id ASC
                    LIMIT %s
                    """,
                    (limit,),
                )
            profiles = [
                UserProfile(
                    user_id=row[0],
                    gender=row[1],
                    age_group=row[2],
                    persona_segment=row[3],
                    budget_tier=row[4],
                )
                for row in cur.fetchall()
            ]
        logger.debug("Listed {} user profiles from Lakebase (search={}).", len(profiles), bool(search))
        return profiles

    def list_catalog_products(self, limit: int = 360) -> list[dict[str, Any]]:
        """Return product choices from `public.dim_products_online`."""
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT product_id, product_name, brand, category, subcategory,
                       target_gender, target_age_group, unit_price_usd, price_category, product_description
                FROM public.dim_products_online
                ORDER BY product_id ASC
                LIMIT %s
                """,
                (limit,),
            )
            products = [_parse_catalog_product_row(r) for r in cur.fetchall()]
        logger.debug("Listed {} catalog products from Lakebase.", len(products))
        return products

    def fetch_live_active_user_ids(self, limit: int = 10) -> list[str]:
        """Return top-N most recently updated `user_id` values via `idx_user_recs_updated_at`."""
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT user_id
                FROM public.user_realtime_recommendations
                ORDER BY updated_at DESC
                LIMIT %s
                """,
                (limit,),
            )
            return [str(row[0]) for row in cur.fetchall()]

    def fetch_random_user_ids(self, limit: int = 10) -> list[str]:
        """Return N randomly sampled `user_id` values from Lakebase."""
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT user_id
                FROM public.user_realtime_recommendations
                ORDER BY RANDOM()
                LIMIT %s
                """,
                (limit,),
            )
            return [str(row[0]) for row in cur.fetchall()]

    def fetch_watermarks(self, user_ids: list[str]) -> dict[str, int]:
        """Return `{user_id: carousel_version}` in <2ms for Smart Watermark Delta Polling."""
        if not user_ids:
            return {}
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT user_id, carousel_version
                FROM public.user_realtime_recommendations
                WHERE user_id = ANY(%s)
                """,
                (user_ids,),
            )
            return {str(r[0]): int(r[1]) for r in cur.fetchall()}

    def _parse_embedded_events_by_user(
        self,
        rec_rows: dict[str, tuple[Any, ...]],
    ) -> tuple[dict[str, list[UserEventCard]], list[str]]:
        """Parse embedded `recent_events_20` JSONB arrays and identify users needing fallback table lookup."""
        events_by_user: dict[str, list[UserEventCard]] = {}
        missing_uids: list[str] = []
        for uid, rec in rec_rows.items():
            embedded_raw = list(rec[9] or []) if len(rec) > 9 else []
            if embedded_raw:
                fallback_ts = rec[2] if isinstance(rec[2], datetime) else self._clock()
                events_by_user[uid] = [
                    _parse_embedded_event_item(evt, rank=idx, fallback_ts=fallback_ts)
                    for idx, evt in enumerate(embedded_raw[:_RECENT_EVENTS_LIMIT], start=1)
                ]
            else:
                missing_uids.append(uid)
        return events_by_user, missing_uids

    def _populate_fallback_recent_events(
        self,
        cur: Any,
        missing_uids: list[str],
        events_by_user: dict[str, list[UserEventCard]],
    ) -> None:
        """Query `public.user_recent_events_20` for users whose embedded JSONB array was empty."""
        if not missing_uids:
            return
        cur.execute(_SELECT_FALLBACK_RECENT_EVENTS_SQL, (missing_uids,))
        for row in cur.fetchall():
            uid, card = _parse_user_event_row(row)
            events_by_user.setdefault(uid, []).append(card)

    def fetch_user_snapshots(
        self,
        user_ids: list[str],
        viewer_email: str | None = None,
    ) -> list[UserRealtimeSnapshot]:
        """Fetch atomic snapshots combining user profiles, last-20 events, and 10-item carousels.

        Reads `recent_events_20` JSONB written atomically by the native Lakebase Structured Streaming sink,
        falling back to `public.user_recent_events_20` for any user whose embedded JSONB array is empty.
        """
        if not user_ids:
            return []

        with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            self._set_session_viewer(cur, viewer_email)
            cur.execute(_SELECT_SNAPSHOTS_SQL, (user_ids,))
            rec_rows = {str(r[0]): r for r in cur.fetchall()}
            events_by_user, missing_uids = self._parse_embedded_events_by_user(rec_rows)
            self._populate_fallback_recent_events(cur, missing_uids, events_by_user)

        snapshots = [
            _build_user_snapshot(uid, rec_rows[uid], events_by_user.get(uid, [])) for uid in user_ids if uid in rec_rows
        ]
        logger.debug(
            "Fetched {} user snapshots from Lakebase (requested={}, fallback_events_queried={}).",
            len(snapshots),
            len(user_ids),
            len(missing_uids),
        )
        return snapshots

    def _validate_dev_trigger_request(
        self,
        user_id: str,
        product_id: str,
        event_type: str,
        triggered_by_email: str,
    ) -> dict[str, Any]:
        """Validate environment flag, event type, rate limit, user existence, and product catalog entry."""
        if os.getenv("ENABLE_TEST_EVENT_TRIGGER", "false").lower() != "true":
            logger.warning(
                "AUDIT dev_test_event status=denied reason=disabled triggered_by={} user_id={} product_id={}",
                triggered_by_email,
                user_id,
                product_id,
            )
            raise PermissionError("Interactive dev test-event trigger is disabled in this environment.")

        if event_type not in VALID_EVENT_TYPES:
            raise ValueError(f"Invalid event_type: {event_type!r}. Allowed: {sorted(VALID_EVENT_TYPES)}")
        if not self._target_events_table_fqn:
            raise ValueError("ZEROBUS_TARGET_TABLE or RECOMMENDER_CATALOG must be configured to dispatch events.")

        self._rate_limiter.check_and_record(triggered_by_email)

        if not self._user_exists(user_id):
            raise ValueError(f"Unknown user_id: {user_id}")

        products = {p["product_id"]: p for p in self.list_catalog_products()}
        prod = products.get(product_id)
        if prod is None:
            raise ValueError(f"Unknown product_id: {product_id}")
        return prod

    def trigger_dev_test_event(
        self,
        user_id: str,
        product_id: str,
        event_type: str,
        triggered_by_email: str,
    ) -> dict[str, Any]:
        """Dispatch a validated, rate-limited, audited dev test event into Zerobus."""
        prod = self._validate_dev_trigger_request(user_id, product_id, event_type, triggered_by_email)
        event_id, payload = _build_zerobus_test_event_payload(
            ZerobusEventPayloadInput(
                user_id=user_id,
                product_id=product_id,
                prod=prod,
                event_type=event_type,
                triggered_by_email=triggered_by_email,
                now_utc=self._clock(),
            )
        )
        t0 = time.monotonic()
        _acked, error_count = publish_zerobus_test_event(payload, target_table_fqn=self._target_events_table_fqn)
        ack_ms = int((time.monotonic() - t0) * 1000)
        status = "acked" if error_count == 0 else "error"
        logger.info(
            "AUDIT dev_test_event backend=lakebase status={} triggered_by={} user_id={} "
            "product_id={} event_type={} event_id={} ack_ms={}",
            status,
            triggered_by_email,
            user_id,
            product_id,
            event_type,
            event_id,
            ack_ms,
        )
        return {
            "event_id": event_id,
            "status": status,
            "ack_ms": ack_ms,
            "message": f"Sent {event_type} on {product_id} to Zerobus (ack {ack_ms}ms) — awaiting stream update.",
        }

    def load_product_image_bytes(self, product_id: str) -> tuple[bytes, str, str]:
        """Resolve `.webp` or `.svg` bytes from local/FUSE disk or UC Managed Volume with LRU caching."""
        cached = self._image_cache.get(product_id)
        if cached is not None:
            return cached

        result, is_fallback = _load_image_from_volume(
            self._images_dir,
            self._images_volume_posix,
            product_id,
            render_app_fallback_svg,
            volume_file_reader=self._volume_file_reader,
        )
        if not is_fallback:
            self._image_cache.put(product_id, result)
        return result


def create_backend_from_env() -> RecommenderBackend:
    """Instantiate LakebaseBackend in Databricks Apps, failing closed unless USE_MOCK_BACKEND=true."""
    use_mock = (
        os.getenv("USE_MOCK_BACKEND", "false").strip().lower() == "true"
        or os.getenv("LOCAL_MOCK", "false").strip().lower() == "true"
    )
    if use_mock:
        from mock_backend import LocalMockBackend

        logger.info("Using LocalMockBackend for local WebUI development/testing.")
        return cast(RecommenderBackend, LocalMockBackend())

    pghost = os.getenv("PGHOST", "").strip()
    if not pghost:
        logger.error("Refusing startup: PGHOST is unset and USE_MOCK_BACKEND is false.")
        raise RuntimeError(
            "PGHOST environment variable is required for LakebaseBackend. "
            "Bind the Lakebase database resource in databricks.yml or explicitly set "
            "USE_MOCK_BACKEND=true for local dev."
        )

    catalog = os.getenv("RECOMMENDER_CATALOG", "").strip()
    raw_images_path = os.getenv("PRODUCT_IMAGES_VOLUME_PATH", "").strip() or (
        f"/Volumes/{catalog}/gold/product_images" if catalog else ""
    )
    images_volume_path = normalize_uc_volume_path(raw_images_path)
    target_events_table = os.getenv("ZEROBUS_TARGET_TABLE", "").strip() or (
        f"{catalog}.bronze.raw_user_events" if catalog else ""
    )
    if not images_volume_path:
        logger.error("Refusing startup: neither PRODUCT_IMAGES_VOLUME_PATH nor RECOMMENDER_CATALOG is set.")
        raise RuntimeError("PRODUCT_IMAGES_VOLUME_PATH or RECOMMENDER_CATALOG must be set for LakebaseBackend.")

    return LakebaseBackend(
        LakebaseBackendConfig(
            host=pghost,
            database=os.getenv("PGDATABASE", "databricks_postgres"),
            port=int(os.getenv("PGPORT", "5432")),
            images_volume_path=images_volume_path,
            target_events_table_fqn=target_events_table,
        )
    )
