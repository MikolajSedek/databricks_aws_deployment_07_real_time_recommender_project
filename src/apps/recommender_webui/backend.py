"""Production data access layer connecting private Dash WebUI to Lakebase Postgres, UC Volumes, and Zerobus."""

from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
import uuid
from collections import OrderedDict, deque
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, cast

from models import CarouselRecommendation, UserEventCard, UserProfile, UserRealtimeSnapshot
from runtime_clients import (
    VALID_EVENT_TYPES,
    AppLakebaseTokenProvider,
    escape_like_pattern,
    publish_zerobus_test_event,
    render_app_fallback_svg,
    resolve_app_db_user,
)

logger = logging.getLogger(__name__)

_DEV_TRIGGER_MAX_PER_MIN = 10
_DEFAULT_STATEMENT_TIMEOUT_MS = 15_000


class RecommenderBackend(Protocol):
    """Protocol implemented by both LakebaseBackend and LocalMockBackend."""

    def list_all_users(self, search: str | None = None, limit: int = 200) -> list[UserProfile]:
        """Return searchable users from `public.dim_users_online`."""
        ...

    def list_catalog_products(self, limit: int = 360) -> list[dict[str, Any]]:
        """Return product options for the optional dev 'Trigger Test Event' product picker."""
        ...

    def fetch_live_active_user_ids(self, limit: int = 10) -> list[str]:
        """Return top-N most recently updated `user_id` values ordered by `updated_at DESC`."""
        ...

    def fetch_random_user_ids(self, limit: int = 10) -> list[str]:
        """Return N randomly sampled `user_id` values."""
        ...

    def fetch_watermarks(self, user_ids: list[str]) -> dict[str, int]:
        """Return `{user_id: carousel_version}` for zero-flicker Smart Watermark Delta Polling."""
        ...

    def fetch_user_snapshots(
        self,
        user_ids: list[str],
        viewer_email: str | None = None,
    ) -> list[UserRealtimeSnapshot]:
        """Fetch atomic snapshots from `user_realtime_recommendations` and `user_recent_events_20`."""
        ...

    def trigger_dev_test_event(
        self,
        user_id: str,
        product_id: str,
        event_type: str,
        triggered_by_email: str,
    ) -> dict[str, Any]:
        """Emit an audited dev test event into Zerobus when `ENABLE_TEST_EVENT_TRIGGER=true`."""
        ...

    def load_product_image_bytes(self, product_id: str) -> tuple[bytes, str, str]:
        """Resolve `.webp` (or `.svg` fallback) bytes, MIME type, and ETag from UC Managed Volume."""
        ...


class _ThreadSafeImageCache:
    """Thread-safe bounded LRU byte cache with ETag computation for product thumbnails."""

    def __init__(self, max_entries: int = 512) -> None:
        """Initialize bounded LRU cache."""
        self._max_entries = max(16, max_entries)
        self._lock = threading.Lock()
        self._items: OrderedDict[str, tuple[bytes, str, str]] = OrderedDict()

    def get(self, key: str) -> tuple[bytes, str, str] | None:
        """Return cached (bytes, mime_type, etag) if present and mark as recently used."""
        with self._lock:
            val = self._items.get(key)
            if val is not None:
                self._items.move_to_end(key)
            return val

    def put(self, key: str, value: tuple[bytes, str, str]) -> None:
        """Store (bytes, mime_type, etag) evicting the least recently used item when full."""
        with self._lock:
            self._items[key] = value
            self._items.move_to_end(key)
            while len(self._items) > self._max_entries:
                self._items.popitem(last=False)


class _PerUserRateLimiter:
    """Sliding 60-second per-user rate limiter guarding the dev Zerobus test-event endpoint."""

    def __init__(self, max_per_minute: int = _DEV_TRIGGER_MAX_PER_MIN) -> None:
        """Initialize per-email timestamp queues."""
        self._max_per_minute = max(1, max_per_minute)
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = {}

    def check_and_record(self, user_email: str) -> None:
        """Raise ValueError if `user_email` exceeded the 60-second rate limit."""
        now = time.monotonic()
        with self._lock:
            q = self._hits.setdefault(user_email, deque())
            while q and (now - q[0]) > 60.0:
                q.popleft()
            if len(q) >= self._max_per_minute:
                raise ValueError(
                    f"Rate limit exceeded for {user_email}: max {self._max_per_minute} test events per minute."
                )
            q.append(now)


def _compute_etag(payload: bytes) -> str:
    """Return a quoted SHA-256 ETag header value for conditional browser revalidation."""
    return f'"{hashlib.sha256(payload).hexdigest()[:20]}"'


def _load_image_from_dir(volume_dir: Path, product_id: str, fallback_svg_fn: Any) -> tuple[bytes, str, str]:
    """Read `<product_id>.webp` or `<product_id>.svg` from disk, else synthesize deterministic SVG."""
    safe_id = Path(product_id).name
    webp_path = volume_dir / f"{safe_id}.webp"
    if webp_path.is_file():
        data = webp_path.read_bytes()
        return data, "image/webp", _compute_etag(data)

    svg_path = volume_dir / f"{safe_id}.svg"
    if svg_path.is_file():
        data = svg_path.read_bytes()
        return data, "image/svg+xml", _compute_etag(data)

    svg_bytes = fallback_svg_fn(safe_id).encode("utf-8")
    return svg_bytes, "image/svg+xml", _compute_etag(svg_bytes)


def _parse_catalog_product_row(r: tuple[Any, ...]) -> dict[str, Any]:
    """Parse a SELECT dim_products row into a dictionary."""
    return {
        "product_id": str(r[0]),
        "product_name": str(r[1]),
        "brand": str(r[2] or ""),
        "category": str(r[3]),
        "subcategory": str(r[4]),
        "target_gender": str(r[5] or "UNISEX"),
        "target_age_group": str(r[6] or "ALL_ADULT"),
        "unit_price_usd": float(r[7] or 0.0),
        "price_category": str(r[8] or "MID_RANGE"),
        "product_description": str(r[9] or ""),
    }


def _parse_user_event_row(row: tuple[Any, ...]) -> tuple[str, UserEventCard]:
    """Parse a SELECT user_recent_events_20 row into (user_id, UserEventCard)."""
    uid = str(row[0])
    pid = str(row[3])
    card = UserEventCard(
        event_id=str(row[2]),
        event_rank=int(row[1]),
        product_id=pid,
        product_name=str(row[4]),
        brand=str(row[5] or ""),
        product_description=str(row[6]),
        category=str(row[7]),
        subcategory=str(row[8]),
        target_gender=str(row[9] or "UNISEX"),
        target_age_group=str(row[10] or "ALL_ADULT"),
        unit_price_usd=float(row[11] or 0.0),
        price_category=str(row[12] or "MID_RANGE"),
        image_url=f"/api/product-image/{pid}",
        event_type=str(row[13]),
        event_points=float(row[14]),
        event_timestamp=row[15],
    )
    return uid, card


def _parse_carousel_item(item: dict[str, Any]) -> CarouselRecommendation:
    """Parse a single JSON carousel dict into a typed CarouselRecommendation."""
    pid = str(item["product_id"])
    return CarouselRecommendation(
        rank=int(item["rank"]),
        product_id=pid,
        product_name=str(item.get("product_name", pid)),
        brand=str(item.get("brand", "")),
        product_description=str(item.get("product_description", "")),
        category=str(item.get("category", "")),
        subcategory=str(item.get("subcategory", "")),
        target_gender=str(item.get("target_gender", "UNISEX")),
        target_age_group=str(item.get("target_age_group", "ALL_ADULT")),
        unit_price_usd=float(item.get("unit_price_usd", 0.0)),
        price_category=str(item.get("price_category", "MID_RANGE")),
        image_url=f"/api/product-image/{pid}",
        score=float(item.get("score", 0.0)),
        provenance_tier=str(item.get("provenance_tier", "P2P_LGBM")),
        explanation=str(item.get("explanation", "")),
        is_new=bool(item.get("is_new", False)),
        rank_delta=item.get("rank_delta"),
    )


class LakebaseBackend:
    """Production Lakebase Postgres + UC Volume + Zerobus backend for Databricks Apps (zero `src.python` deps)."""

    def __init__(
        self,
        host: str,
        database: str = "databricks_postgres",
        port: int = 5432,
        images_volume_path: str = "",
        target_events_table_fqn: str = "",
        db_user: str | None = None,
        sslmode: str | None = None,
        statement_timeout_ms: int = _DEFAULT_STATEMENT_TIMEOUT_MS,
        token_provider: Any | None = None,
        pool: Any | None = None,
        clock: Callable[[], datetime] | None = None,
        image_cache: _ThreadSafeImageCache | None = None,
        rate_limiter: _PerUserRateLimiter | None = None,
    ) -> None:
        """Initialize 45m OAuth-refreshing psycopg3 pool, image cache, and rate limiter."""
        from psycopg.conninfo import make_conninfo
        from psycopg_pool import ConnectionPool

        self._host = host
        self._database = database
        self._port = port
        self._images_dir = Path(images_volume_path) if images_volume_path else Path("/Volumes/unset")
        self._target_events_table_fqn = target_events_table_fqn
        self._token_provider = token_provider or AppLakebaseTokenProvider()
        self._db_user = resolve_app_db_user(db_user)
        self._sslmode = (sslmode or os.getenv("PGSSLMODE") or "verify-full").strip() or "verify-full"
        self._statement_timeout_ms = max(1000, int(statement_timeout_ms))
        self._clock: Callable[[], datetime] = clock or (lambda: datetime.now(UTC))
        self._image_cache = image_cache or _ThreadSafeImageCache(max_entries=512)
        self._rate_limiter = rate_limiter or _PerUserRateLimiter()

        def _make_conninfo() -> str:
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

        self._make_conninfo = _make_conninfo
        self._pool = pool or ConnectionPool(
            conninfo=_make_conninfo,
            min_size=1,
            max_size=8,
            max_lifetime=40 * 60,
            open=True,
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
            return [
                UserProfile(
                    user_id=row[0],
                    gender=row[1],
                    age_group=row[2],
                    persona_segment=row[3],
                    budget_tier=row[4],
                )
                for row in cur.fetchall()
            ]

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
            return [_parse_catalog_product_row(r) for r in cur.fetchall()]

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

    def fetch_user_snapshots(
        self,
        user_ids: list[str],
        viewer_email: str | None = None,
    ) -> list[UserRealtimeSnapshot]:
        """Fetch atomic snapshots combining user profiles, last-20 events, and 10-item carousels."""
        if not user_ids:
            return []

        with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            self._set_session_viewer(cur, viewer_email)
            cur.execute(
                """
                SELECT r.user_id, r.carousel_version, r.updated_at, r.excluded_counts, r.top_10_carousel,
                       COALESCE(u.gender, 'UNISEX'), COALESCE(u.age_group, 'ALL_ADULT'),
                       COALESCE(u.persona_segment, 'GENERAL'), COALESCE(u.budget_tier, 'MID')
                FROM public.user_realtime_recommendations r
                LEFT JOIN public.dim_users_online u ON u.user_id = r.user_id
                WHERE r.user_id = ANY(%s)
                """,
                (user_ids,),
            )
            rec_rows = {str(r[0]): r for r in cur.fetchall()}

            cur.execute(
                """
                SELECT user_id, event_rank, event_id, product_id, product_name, brand, product_description,
                       category, subcategory, target_gender, target_age_group, unit_price_usd, price_category,
                       event_type, event_points, event_timestamp
                FROM public.user_recent_events_20
                WHERE user_id = ANY(%s)
                ORDER BY user_id ASC, event_rank ASC
                """,
                (user_ids,),
            )
            events_by_user: dict[str, list[UserEventCard]] = {}
            for row in cur.fetchall():
                uid, card = _parse_user_event_row(row)
                events_by_user.setdefault(uid, []).append(card)

            snapshots: list[UserRealtimeSnapshot] = []
        for uid in user_ids:
            rec = rec_rows.get(uid)
            if rec is None:
                continue
            excl = dict(rec[3] or {})
            raw_carousel = list(rec[4] or [])
            carousel_cards = [_parse_carousel_item(item) for item in raw_carousel]
            snapshots.append(
                UserRealtimeSnapshot(
                    profile=UserProfile(
                        user_id=uid,
                        gender=str(rec[5]),
                        age_group=str(rec[6]),
                        persona_segment=str(rec[7]),
                        budget_tier=str(rec[8]),
                    ),
                    carousel_version=int(rec[1]),
                    updated_at=rec[2],
                    excluded_30m_count=int(excl.get("excluded_30m", 0)),
                    excluded_cart_wishlist_count=int(excl.get("excluded_cart_wishlist", 0)),
                    excluded_90d_purchased_count=int(excl.get("excluded_90d_purchased", 0)),
                    recent_events=events_by_user.get(uid, []),
                    carousel=carousel_cards,
                )
            )
        return snapshots

    def trigger_dev_test_event(
        self,
        user_id: str,
        product_id: str,
        event_type: str,
        triggered_by_email: str,
    ) -> dict[str, Any]:
        """Dispatch a validated, rate-limited, audited dev test event into Zerobus."""
        if os.getenv("ENABLE_TEST_EVENT_TRIGGER", "false").lower() != "true":
            logger.warning(
                "AUDIT dev_test_event status=denied reason=disabled triggered_by=%s user_id=%s product_id=%s",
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

        now_utc = self._clock()
        event_id = str(uuid.uuid4())
        payload = {
            "event_id": event_id,
            "user_id": user_id,
            "session_id": f"WEBUI-{uuid.uuid4().hex[:8]}",
            "product_id": product_id,
            "category": prod["category"],
            "subcategory": prod["subcategory"],
            "event_type": event_type,
            "search_query": "",
            "unit_price_usd": float(prod["unit_price_usd"]),
            "device": {
                "channel": "WEBUI_TEST_TRIGGER",
                "geo_country": "US",
                "triggered_by": triggered_by_email,
            },
            "event_timestamp_ms": int(now_utc.timestamp() * 1000),
            "event_date": now_utc.strftime("%Y-%m-%d"),
        }
        t0 = time.monotonic()
        _acked, error_count = publish_zerobus_test_event(payload, target_table_fqn=self._target_events_table_fqn)
        ack_ms = int((time.monotonic() - t0) * 1000)
        status = "acked" if error_count == 0 else "error"
        logger.info(
            "AUDIT dev_test_event backend=lakebase status=%s triggered_by=%s user_id=%s "
            "product_id=%s event_type=%s event_id=%s ack_ms=%d",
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
        """Resolve `.webp` or `.svg` bytes from UC Managed Volume with thread-safe LRU caching."""
        cached = self._image_cache.get(product_id)
        if cached is not None:
            return cached

        result = _load_image_from_dir(self._images_dir, product_id, render_app_fallback_svg)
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

        return cast(RecommenderBackend, LocalMockBackend())

    pghost = os.getenv("PGHOST", "").strip()
    if not pghost:
        raise RuntimeError(
            "PGHOST environment variable is required for LakebaseBackend. "
            "Bind the Lakebase database resource in databricks.yml or explicitly set "
            "USE_MOCK_BACKEND=true for local dev."
        )

    catalog = os.getenv("RECOMMENDER_CATALOG", "").strip()
    images_volume_path = os.getenv("PRODUCT_IMAGES_VOLUME_PATH", "").strip() or (
        f"/Volumes/{catalog}/gold/product_images" if catalog else ""
    )
    target_events_table = os.getenv("ZEROBUS_TARGET_TABLE", "").strip() or (
        f"{catalog}.bronze.raw_user_events" if catalog else ""
    )
    if not images_volume_path:
        raise RuntimeError("PRODUCT_IMAGES_VOLUME_PATH or RECOMMENDER_CATALOG must be set for LakebaseBackend.")

    return LakebaseBackend(
        host=pghost,
        database=os.getenv("PGDATABASE", "databricks_postgres"),
        port=int(os.getenv("PGPORT", "5432")),
        images_volume_path=images_volume_path,
        target_events_table_fqn=target_events_table,
    )
