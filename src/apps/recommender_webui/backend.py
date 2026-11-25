"""Data access layer connecting private Dash WebUI to Lakebase Postgres, UC Volumes, and Zerobus."""

from __future__ import annotations

import hashlib
import os
import random
import threading
import time
import uuid
from collections import OrderedDict, deque
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

from models import CarouselRecommendation, UserEventCard, UserProfile, UserRealtimeSnapshot

_DEV_TRIGGER_MAX_PER_MIN = 10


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
    """Return a quoted SHA-256 ETag header value for immutable browser caching."""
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


class LakebaseBackend:
    """Production Lakebase Postgres + UC Volume + Zerobus backend for Databricks Apps."""

    def __init__(
        self,
        host: str,
        database: str = "databricks_postgres",
        port: int = 5432,
        images_volume_path: str = "/Volumes/recommender_dev/gold/product_images",
        target_events_table_fqn: str = "recommender_dev.bronze.raw_user_events",
        token_provider: Any | None = None,
    ) -> None:
        """Initialize 45m OAuth-refreshing psycopg3 pool, image cache, and rate limiter."""
        from psycopg_pool import ConnectionPool

        from src.python.modules.utils.lakebase_auth import LakebaseTokenProvider

        self._host = host
        self._database = database
        self._port = port
        self._images_dir = Path(images_volume_path)
        self._target_events_table_fqn = target_events_table_fqn
        self._token_provider = token_provider or LakebaseTokenProvider()
        self._db_user = os.environ.get("PGUSER") or os.environ.get("DATABRICKS_CLIENT_ID") or "token"
        self._image_cache = _ThreadSafeImageCache(max_entries=512)
        self._rate_limiter = _PerUserRateLimiter()

        def _make_conninfo() -> str:
            return (
                f"host={self._host} port={self._port} dbname={self._database} "
                f"user={self._db_user} password={self._token_provider.get_oauth_bearer()} sslmode=require"
            )

        self._pool = ConnectionPool(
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

    def list_all_users(self, search: str | None = None, limit: int = 200) -> list[UserProfile]:
        """Return searchable users from `public.dim_users_online`."""
        with self._pool.connection() as conn, conn.cursor() as cur:
            if search:
                pattern = f"%{search.strip()}%"
                cur.execute(
                    """
                    SELECT user_id, gender, age_group, persona_segment, budget_tier
                    FROM public.dim_users_online
                    WHERE user_id ILIKE %s OR persona_segment ILIKE %s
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
                SELECT product_id, product_name, category, subcategory, unit_price_usd
                FROM public.dim_products_online
                ORDER BY product_id ASC
                LIMIT %s
                """,
                (limit,),
            )
            return [
                {
                    "product_id": r[0],
                    "product_name": r[1],
                    "category": r[2],
                    "subcategory": r[3],
                    "unit_price_usd": float(r[4]),
                }
                for r in cur.fetchall()
            ]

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
                SELECT user_id, event_rank, event_id, product_id, product_name, product_description,
                       category, subcategory, event_type, event_points, event_timestamp
                FROM public.user_recent_events_20
                WHERE user_id = ANY(%s)
                ORDER BY user_id ASC, event_rank ASC
                """,
                (user_ids,),
            )
            events_by_user: dict[str, list[UserEventCard]] = {}
            for row in cur.fetchall():
                uid = str(row[0])
                pid = str(row[3])
                events_by_user.setdefault(uid, []).append(
                    UserEventCard(
                        event_id=str(row[2]),
                        event_rank=int(row[1]),
                        product_id=pid,
                        product_name=str(row[4]),
                        product_description=str(row[5]),
                        category=str(row[6]),
                        subcategory=str(row[7]),
                        image_url=f"/api/product-image/{pid}",
                        event_type=str(row[8]),
                        event_points=float(row[9]),
                        event_timestamp=row[10],
                    )
                )

        snapshots: list[UserRealtimeSnapshot] = []
        for uid in user_ids:
            rec = rec_rows.get(uid)
            if rec is None:
                continue
            excl = dict(rec[3] or {})
            raw_carousel = list(rec[4] or [])
            carousel_cards = [
                CarouselRecommendation(
                    rank=int(item["rank"]),
                    product_id=str(item["product_id"]),
                    product_name=str(item.get("product_name", item["product_id"])),
                    product_description=str(item.get("product_description", "")),
                    category=str(item.get("category", "")),
                    subcategory=str(item.get("subcategory", "")),
                    unit_price_usd=float(item.get("unit_price_usd", 0.0)),
                    image_url=f"/api/product-image/{item['product_id']}",
                    score=float(item.get("score", 0.0)),
                    provenance_tier=str(item.get("provenance_tier", "P2P_LGBM")),
                    explanation=str(item.get("explanation", "")),
                    is_new=bool(item.get("is_new", False)),
                    rank_delta=item.get("rank_delta"),
                )
                for item in raw_carousel
            ]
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
        """Dispatch an audited dev test event into Zerobus when `ENABLE_TEST_EVENT_TRIGGER=true`."""
        if os.getenv("ENABLE_TEST_EVENT_TRIGGER", "false").lower() != "true":
            raise PermissionError("Interactive dev test-event trigger is disabled in this environment.")
        self._rate_limiter.check_and_record(triggered_by_email)

        from src.python.modules.ingestion.zerobus_producer import publish_events_via_zerobus

        products = {p["product_id"]: p for p in self.list_catalog_products()}
        prod = products.get(product_id)
        if prod is None:
            raise ValueError(f"Unknown product_id: {product_id}")

        now_utc = datetime.now(UTC)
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
        stats = publish_events_via_zerobus([payload], target_table_fqn=self._target_events_table_fqn, flush_interval=1)
        ack_ms = int((time.monotonic() - t0) * 1000)
        return {
            "event_id": event_id,
            "status": "acked" if stats.error_count == 0 else "error",
            "ack_ms": ack_ms,
            "message": f"Sent {event_type} on {product_id} to Zerobus (ack {ack_ms}ms) — awaiting stream update.",
        }

    def load_product_image_bytes(self, product_id: str) -> tuple[bytes, str, str]:
        """Resolve `.webp` or `.svg` bytes from UC Managed Volume with thread-safe LRU caching."""
        cached = self._image_cache.get(product_id)
        if cached is not None:
            return cached

        from src.python.modules.ingestion.catalog_generator import render_fallback_product_svg

        result = _load_image_from_dir(
            self._images_dir,
            product_id,
            lambda pid: render_fallback_product_svg({"product_id": pid, "product_name": pid}),
        )
        self._image_cache.put(product_id, result)
        return result


class LocalMockBackend:
    """In-memory mock backend running the real 360-SKU catalog & 4-tier cascade for local UI dev/tests."""

    def __init__(self, num_users: int = 40, seed: int = 42, images_dir: Path | None = None) -> None:
        """Seed realistic mock users, last-20 events, exclusions, and live 10-item carousels."""
        from src.python.modules.ingestion.catalog_generator import (
            generate_product_catalog,
            generate_user_personas,
            render_fallback_product_svg,
        )
        from src.python.modules.ingestion.event_simulator import simulate_historical_events
        from src.python.modules.streaming.carousel_cascade import build_top_10_carousel
        from src.python.modules.utils.config import EVENT_POINTS

        self._render_svg = render_fallback_product_svg
        self._build_carousel = build_top_10_carousel
        self._event_points = EVENT_POINTS
        self._lock = threading.Lock()
        self._rate_limiter = _PerUserRateLimiter()
        self._image_cache = _ThreadSafeImageCache(max_entries=512)
        self._images_dir = images_dir or (Path(__file__).resolve().parents[3] / "assets" / "sliced_thumbnails")

        self._products = generate_product_catalog()
        self._products_by_id = {p["product_id"]: p for p in self._products}
        self._users_raw = generate_user_personas(num_users=num_users, seed=seed)
        self._profiles = {
            u["user_id"]: UserProfile(
                user_id=u["user_id"],
                gender=u["gender"],
                age_group=u["age_group"],
                persona_segment=u["persona_segment"],
                budget_tier=u["budget_tier"],
            )
            for u in self._users_raw
        }

        # Build compact P2P / Subcategory / Category / Bestseller lookups directly from catalog taxonomy
        self._p2p_candidates: dict[str, list[dict[str, Any]]] = {}
        self._subcat_sim: dict[str, list[tuple[str, float]]] = {}
        self._cat_sim: dict[str, list[tuple[str, float]]] = {}
        self._bestsellers: dict[str, list[dict[str, Any]]] = {"__GLOBAL__": []}

        by_subcat: dict[str, list[dict[str, Any]]] = {}
        for idx, prod in enumerate(self._products):
            enriched = {**prod, "bestseller_score": float(len(self._products) - idx)}
            by_subcat.setdefault(prod["subcategory"], []).append(enriched)
            self._bestsellers.setdefault(f"subcat:{prod['subcategory']}", []).append(enriched)
            self._bestsellers.setdefault(f"cat:{prod['category']}", []).append(enriched)
            self._bestsellers["__GLOBAL__"].append(enriched)
            for comp_sc in prod["complementary_subcategories"]:
                self._subcat_sim.setdefault(prod["subcategory"], [])
                if all(existing_sc != comp_sc for existing_sc, _ in self._subcat_sim[prod["subcategory"]]):
                    self._subcat_sim[prod["subcategory"]].append((comp_sc, 0.85))

        for prod in self._products:
            pid = prod["product_id"]
            neighbors: list[dict[str, Any]] = []
            for peer in by_subcat[prod["subcategory"]]:
                if peer["product_id"] != pid:
                    neighbors.append({**peer, "score": 0.90, "complementary_flag": 0.0})
            for comp_sc in prod["complementary_subcategories"]:
                for comp_item in by_subcat.get(comp_sc, [])[:6]:
                    neighbors.append({**comp_item, "score": 0.82, "complementary_flag": 1.0})
            self._p2p_candidates[pid] = neighbors[:30]

        now_utc = datetime.now(UTC)
        hist_events = simulate_historical_events(
            users=self._users_raw,
            products=self._products,
            reference_time=now_utc,
            lookback_days=7,
            purchase_seed_days=35,
            sessions_per_user=4,
            seed=seed,
        )

        self._user_state: dict[str, dict[str, Any]] = {}
        events_by_user: dict[str, list[dict[str, Any]]] = {}
        for evt in hist_events:
            events_by_user.setdefault(evt["user_id"], []).append(evt)

        for idx, user in enumerate(self._users_raw):
            uid = user["user_id"]
            u_events = sorted(events_by_user.get(uid, []), key=lambda e: int(e["event_timestamp_ms"]), reverse=True)
            recent_20: list[dict[str, Any]] = []
            excl_30m: set[str] = set()
            excl_cw: set[str] = set()
            excl_90d: set[str] = set()
            for evt in u_events:
                pid = evt["product_id"]
                etype = evt["event_type"]
                if etype == "PRODUCT_PURCHASED":
                    excl_90d.add(pid)
                elif etype in ("PRODUCT_ADDED_TO_CART", "PRODUCT_ADD_TO_WISHLIST") and pid not in excl_90d:
                    excl_cw.add(pid)

            for evt in u_events[:20]:
                prod = self._products_by_id[evt["product_id"]]
                recent_20.append(
                    {
                        "event_id": evt["event_id"],
                        "product_id": evt["product_id"],
                        "product_name": prod["product_name"],
                        "product_description": prod["product_description"],
                        "category": prod["category"],
                        "subcategory": prod["subcategory"],
                        "event_type": evt["event_type"],
                        "event_points": float(EVENT_POINTS.get(evt["event_type"], 15.0)),
                        "event_timestamp": datetime.fromtimestamp(evt["event_timestamp_ms"] / 1000.0, tz=UTC),
                    }
                )

            carousel = build_top_10_carousel(
                recent_events=recent_20,
                p2p_candidates=self._p2p_candidates,
                subcat_sim_lookup=self._subcat_sim,
                cat_sim_lookup=self._cat_sim,
                bestsellers_lookup=self._bestsellers,
                excluded_30m=excl_30m,
                excluded_cart_wishlist=excl_cw,
                excluded_90d_purchased=excl_90d,
                previous_rank_map={},
                previous_version=0,
            )
            self._user_state[uid] = {
                "carousel_version": carousel.carousel_version,
                "updated_at": now_utc - timedelta(seconds=idx * 15),
                "excluded_30m": excl_30m,
                "excluded_cw": excl_cw,
                "excluded_90d": excl_90d,
                "prev_ranks": carousel.next_rank_map,
                "recent_events": recent_20,
                "carousel_items": list(carousel.items),
            }

    def list_all_users(self, search: str | None = None, limit: int = 200) -> list[UserProfile]:
        """Return searchable mock user profiles."""
        profiles = list(self._profiles.values())
        if search:
            q = search.strip().lower()
            profiles = [p for p in profiles if q in p.user_id.lower() or q in p.persona_segment.lower()]
        return profiles[:limit]

    def list_catalog_products(self, limit: int = 360) -> list[dict[str, Any]]:
        """Return catalog products for the interactive dev trigger picker."""
        return self._products[:limit]

    def fetch_live_active_user_ids(self, limit: int = 10) -> list[str]:
        """Return top-N most recently updated mock user IDs."""
        with self._lock:
            ordered = sorted(self._user_state.items(), key=lambda kv: kv[1]["updated_at"], reverse=True)
            return [uid for uid, _ in ordered[:limit]]

    def fetch_random_user_ids(self, limit: int = 10) -> list[str]:
        """Return N randomly sampled mock user IDs."""
        with self._lock:
            all_ids = list(self._user_state.keys())
            return random.sample(all_ids, k=min(limit, len(all_ids)))

    def fetch_watermarks(self, user_ids: list[str]) -> dict[str, int]:
        """Return `{user_id: carousel_version}` from in-memory state."""
        with self._lock:
            return {uid: int(self._user_state[uid]["carousel_version"]) for uid in user_ids if uid in self._user_state}

    def fetch_user_snapshots(
        self,
        user_ids: list[str],
        viewer_email: str | None = None,
    ) -> list[UserRealtimeSnapshot]:
        """Return atomic mock snapshots for requested user IDs."""
        _ = viewer_email
        snapshots: list[UserRealtimeSnapshot] = []
        with self._lock:
            for uid in user_ids:
                state = self._user_state.get(uid)
                profile = self._profiles.get(uid)
                if state is None or profile is None:
                    continue
                event_cards = [
                    UserEventCard(
                        event_id=e["event_id"],
                        event_rank=rank,
                        product_id=e["product_id"],
                        product_name=e["product_name"],
                        product_description=e["product_description"],
                        category=e["category"],
                        subcategory=e["subcategory"],
                        image_url=f"/api/product-image/{e['product_id']}",
                        event_type=e["event_type"],
                        event_points=e["event_points"],
                        event_timestamp=e["event_timestamp"],
                    )
                    for rank, e in enumerate(state["recent_events"][:20], start=1)
                ]
                carousel_cards = [
                    CarouselRecommendation(
                        rank=item["rank"],
                        product_id=item["product_id"],
                        product_name=item["product_name"],
                        product_description=item["product_description"],
                        category=item["category"],
                        subcategory=item["subcategory"],
                        unit_price_usd=item["unit_price_usd"],
                        image_url=f"/api/product-image/{item['product_id']}",
                        score=item["score"],
                        provenance_tier=item["provenance_tier"],
                        explanation=item["explanation"],
                        is_new=item["is_new"],
                        rank_delta=item["rank_delta"],
                    )
                    for item in state["carousel_items"]
                ]
                snapshots.append(
                    UserRealtimeSnapshot(
                        profile=profile,
                        carousel_version=int(state["carousel_version"]),
                        updated_at=state["updated_at"],
                        excluded_30m_count=len(state["excluded_30m"]),
                        excluded_cart_wishlist_count=len(state["excluded_cw"]),
                        excluded_90d_purchased_count=len(state["excluded_90d"]),
                        recent_events=event_cards,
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
        """Apply a live event directly through the 4-tier cascade so local UI immediately shows rank deltas."""
        if os.getenv("ENABLE_TEST_EVENT_TRIGGER", "true").lower() != "true":
            raise PermissionError("Interactive dev test-event trigger is disabled in this environment.")
        self._rate_limiter.check_and_record(triggered_by_email)

        prod = self._products_by_id.get(product_id)
        if prod is None:
            raise ValueError(f"Unknown product_id: {product_id}")

        with self._lock:
            state = self._user_state.get(user_id)
            if state is None:
                raise ValueError(f"Unknown user_id: {user_id}")

            prev_version = int(state["carousel_version"])
            now_utc = datetime.now(UTC)
            event_id = str(uuid.uuid4())

            state["excluded_30m"].add(product_id)
            if event_type in ("PRODUCT_ADDED_TO_CART", "PRODUCT_ADD_TO_WISHLIST"):
                state["excluded_cw"].add(product_id)
            elif event_type == "PRODUCT_PURCHASED":
                state["excluded_cw"].discard(product_id)
                state["excluded_90d"].add(product_id)

            state["recent_events"].insert(
                0,
                {
                    "event_id": event_id,
                    "product_id": product_id,
                    "product_name": prod["product_name"],
                    "product_description": prod["product_description"],
                    "category": prod["category"],
                    "subcategory": prod["subcategory"],
                    "event_type": event_type,
                    "event_points": float(self._event_points.get(event_type, 15.0)),
                    "event_timestamp": now_utc,
                },
            )
            state["recent_events"] = state["recent_events"][:20]

            carousel = self._build_carousel(
                recent_events=state["recent_events"],
                p2p_candidates=self._p2p_candidates,
                subcat_sim_lookup=self._subcat_sim,
                cat_sim_lookup=self._cat_sim,
                bestsellers_lookup=self._bestsellers,
                excluded_30m=state["excluded_30m"],
                excluded_cart_wishlist=state["excluded_cw"],
                excluded_90d_purchased=state["excluded_90d"],
                previous_rank_map=state["prev_ranks"],
                previous_version=prev_version,
            )
            state["carousel_version"] = carousel.carousel_version
            state["prev_ranks"] = carousel.next_rank_map
            state["carousel_items"] = list(carousel.items)
            state["updated_at"] = now_utc

        return {
            "event_id": event_id,
            "status": "updated",
            "ack_ms": 12,
            "message": (
                f"Carousel v{prev_version} -> v{carousel.carousel_version} updated! "
                f"{product_id} excluded after {event_type} & complementary items promoted."
            ),
        }

    def load_product_image_bytes(self, product_id: str) -> tuple[bytes, str, str]:
        """Serve local sliced WebP/SVG thumbnails or synthesize deterministic SVG fallback."""
        cached = self._image_cache.get(product_id)
        if cached is not None:
            return cached

        prod = self._products_by_id.get(product_id, {"product_id": product_id, "product_name": product_id})
        result = _load_image_from_dir(self._images_dir, product_id, lambda _pid: self._render_svg(prod))
        self._image_cache.put(product_id, result)
        return result


def create_backend_from_env() -> RecommenderBackend:
    """Instantiate LakebaseBackend in Databricks Apps or LocalMockBackend for local development."""
    use_mock = os.getenv("USE_MOCK_BACKEND", "false").lower() == "true"
    pghost = os.getenv("PGHOST", "").strip()
    if use_mock or not pghost:
        return LocalMockBackend()

    return LakebaseBackend(
        host=pghost,
        database=os.getenv("PGDATABASE", "databricks_postgres"),
        port=int(os.getenv("PGPORT", "5432")),
        images_volume_path=os.getenv("PRODUCT_IMAGES_VOLUME_PATH", "/Volumes/recommender_dev/gold/product_images"),
        target_events_table_fqn=os.getenv("ZEROBUS_TARGET_TABLE", "recommender_dev.bronze.raw_user_events"),
    )
