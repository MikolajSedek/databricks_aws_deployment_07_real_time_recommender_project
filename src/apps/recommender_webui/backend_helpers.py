"""Pure helpers, caches, rate limiting, and row parsers for the private Databricks Apps Dash WebUI."""

from __future__ import annotations

import dataclasses
import hashlib
import os
import threading
import time
import uuid
from collections import OrderedDict, deque
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from loguru import logger
from models import CarouselRecommendation, UserEventCard, UserProfile, UserRealtimeSnapshot

_DEV_TRIGGER_MAX_PER_MIN: int = 10
_DEFAULT_IMAGE_CACHE_ENTRIES: int = 512
_DEFAULT_PG_SSLMODE: str = "require"
_PRODUCT_IMAGE_URL_VERSION: str = "2"


@dataclasses.dataclass(frozen=True)
class ZerobusEventPayloadInput:
    """Validated inputs required to construct a dev UI Zerobus test event payload."""

    user_id: str
    product_id: str
    prod: dict[str, Any]
    event_type: str
    triggered_by_email: str
    now_utc: datetime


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
        """Fetch atomic snapshots from `user_realtime_recommendations` (and fallback `user_recent_events_20`)."""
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

    def __init__(self, max_entries: int = _DEFAULT_IMAGE_CACHE_ENTRIES) -> None:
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
                logger.warning("Rate limit exceeded for user '{}' (limit={}/min).", user_email, self._max_per_minute)
                raise ValueError(
                    f"Rate limit exceeded for {user_email}: max {self._max_per_minute} test events per minute."
                )
            q.append(now)


def _compute_etag(payload: bytes) -> str:
    """Return a quoted SHA-256 ETag header value for conditional browser revalidation."""
    return f'"{hashlib.sha256(payload).hexdigest()[:20]}"'


def normalize_uc_volume_path(raw_path: str) -> str:
    """Normalize Databricks Apps `valueFrom` UC Volume binding (`cat.schema.vol`) into `/Volumes/cat/schema/vol`."""
    cleaned = raw_path.strip()
    if not cleaned:
        return ""
    if cleaned.lower().startswith("dbfs:/"):
        cleaned = cleaned[5:]
    cleaned = cleaned.rstrip("/") or cleaned
    if cleaned.startswith("/") or ":\\" in cleaned or ":/" in cleaned:
        return cleaned
    parts = [part.strip() for part in cleaned.split(".") if part.strip()]
    if len(parts) == 3:
        return f"/Volumes/{parts[0]}/{parts[1]}/{parts[2]}"
    return cleaned


def _resolve_sslmode(sslmode: str | None) -> str:
    """Resolve Postgres TLS sslmode, defaulting to `require` for Lakebase Autoscaling."""
    raw = sslmode if sslmode is not None else os.getenv("PGSSLMODE", _DEFAULT_PG_SSLMODE)
    return raw.strip() or _DEFAULT_PG_SSLMODE


def _str_field(item: dict[str, Any], key: str, default: str = "") -> str:
    """Return a stringified non-empty field value from a JSONB dict, or `default` when absent/falsy."""
    raw = item.get(key)
    return str(raw) if raw else default


def _float_field(item: dict[str, Any], key: str, default: float = 0.0) -> float:
    """Return a float field value from a JSONB dict, or `default` when absent/falsy."""
    raw = item.get(key)
    return float(raw) if raw else default


def _try_load_local_image(volume_dir: Path, safe_id: str) -> tuple[bytes, str, str] | None:
    """Read `<safe_id>.webp` or `<safe_id>.svg` from local/FUSE disk when present."""
    for ext, mime_type in ((".webp", "image/webp"), (".svg", "image/svg+xml")):
        candidate = volume_dir / f"{safe_id}{ext}"
        if candidate.is_file():
            data = candidate.read_bytes()
            return data, mime_type, _compute_etag(data)
    return None


def _try_load_remote_volume_image(
    volume_posix: str,
    safe_id: str,
    volume_file_reader: Callable[[str], bytes | None] | None,
) -> tuple[bytes, str, str] | None:
    """Download `<safe_id>.webp` or `<safe_id>.svg` from UC Volume via Databricks SDK Files API."""
    if volume_file_reader is None or not volume_posix.startswith("/Volumes/"):
        return None
    for ext, mime_type in ((".webp", "image/webp"), (".svg", "image/svg+xml")):
        data = volume_file_reader(f"{volume_posix}/{safe_id}{ext}")
        if data:
            return data, mime_type, _compute_etag(data)
    return None


def _load_image_from_dir(volume_dir: Path, product_id: str, fallback_svg_fn: Any) -> tuple[bytes, str, str]:
    """Read `<product_id>.webp` or `<product_id>.svg` from local disk, else synthesize deterministic SVG."""
    safe_id = Path(product_id).name
    local_hit = _try_load_local_image(volume_dir, safe_id)
    if local_hit is not None:
        return local_hit
    svg_bytes = fallback_svg_fn(safe_id).encode("utf-8")
    return svg_bytes, "image/svg+xml", _compute_etag(svg_bytes)


def _load_image_from_volume(
    volume_dir: Path,
    volume_posix: str,
    product_id: str,
    fallback_svg_fn: Any,
    volume_file_reader: Callable[[str], bytes | None] | None = None,
) -> tuple[tuple[bytes, str, str], bool]:
    """Load product thumbnail from local/FUSE disk or UC Volume Files API, else synthesize SVG.

    Returns `((payload_bytes, mime_type, etag), is_fallback)` so transient failures are not cached forever.
    """
    safe_id = Path(product_id).name
    local_hit = _try_load_local_image(volume_dir, safe_id)
    if local_hit is not None:
        return local_hit, False

    remote_hit = _try_load_remote_volume_image(volume_posix, safe_id, volume_file_reader)
    if remote_hit is not None:
        return remote_hit, False

    logger.warning(
        "Product image '{}' unavailable from local dir '{}' and UC Volume '{}'; synthesizing fallback SVG.",
        safe_id,
        volume_dir,
        volume_posix,
    )
    svg_bytes = fallback_svg_fn(safe_id).encode("utf-8")
    return (svg_bytes, "image/svg+xml", _compute_etag(svg_bytes)), True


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


def _parse_event_timestamp(raw_ts: Any, fallback_ts: datetime) -> datetime:
    """Parse an event timestamp from datetime, epoch-ms, or ISO string with a deterministic fallback."""
    if isinstance(raw_ts, datetime):
        return raw_ts.astimezone(UTC) if raw_ts.tzinfo else raw_ts.replace(tzinfo=UTC)
    if isinstance(raw_ts, (int, float)) and not isinstance(raw_ts, bool):
        return datetime.fromtimestamp(float(raw_ts) / 1000.0, tz=UTC)
    if isinstance(raw_ts, str) and raw_ts.strip():
        parsed = datetime.fromisoformat(raw_ts.strip().replace("Z", "+00:00"))
        return parsed.astimezone(UTC) if parsed.tzinfo else parsed.replace(tzinfo=UTC)
    return fallback_ts


def _parse_embedded_event_item(item: dict[str, Any], rank: int, fallback_ts: datetime) -> UserEventCard:
    """Parse one embedded JSONB `recent_events_20` object (written by native Lakebase sink) into a UserEventCard."""
    pid = _str_field(item, "product_id")
    raw_ts = item["event_timestamp"] if item.get("event_timestamp") is not None else item.get("event_timestamp_ms")
    raw_rank = item.get("event_rank")
    return UserEventCard(
        event_id=str(item.get("event_id", f"evt-{rank}")),
        event_rank=int(raw_rank) if raw_rank else rank,
        product_id=pid,
        product_name=_str_field(item, "product_name", pid),
        brand=_str_field(item, "brand"),
        product_description=_str_field(item, "product_description"),
        category=_str_field(item, "category"),
        subcategory=_str_field(item, "subcategory"),
        target_gender=_str_field(item, "target_gender", "UNISEX"),
        target_age_group=_str_field(item, "target_age_group", "ALL_ADULT"),
        unit_price_usd=_float_field(item, "unit_price_usd"),
        price_category=_str_field(item, "price_category", "MID_RANGE"),
        image_url=f"/api/product-image/{pid}?v={_PRODUCT_IMAGE_URL_VERSION}",
        event_type=_str_field(item, "event_type", "PRODUCT_CLICK"),
        event_points=_float_field(item, "event_points"),
        event_timestamp=_parse_event_timestamp(raw_ts, fallback_ts),
    )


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
        image_url=f"/api/product-image/{pid}?v={_PRODUCT_IMAGE_URL_VERSION}",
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
        image_url=f"/api/product-image/{pid}?v={_PRODUCT_IMAGE_URL_VERSION}",
        score=float(item.get("score", 0.0)),
        provenance_tier=str(item.get("provenance_tier", "P2P_LGBM")),
        explanation=str(item.get("explanation", "")),
        is_new=bool(item.get("is_new", False)),
        rank_delta=item.get("rank_delta"),
    )


def _build_user_snapshot(
    uid: str,
    rec: tuple[Any, ...],
    recent_events: list[UserEventCard],
) -> UserRealtimeSnapshot:
    """Assemble a typed `UserRealtimeSnapshot` from a recommendation row and event cards."""
    excl = dict(rec[3] or {})
    raw_carousel = list(rec[4] or [])
    carousel_cards = [_parse_carousel_item(item) for item in raw_carousel]
    return UserRealtimeSnapshot(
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
        recent_events=recent_events,
        carousel=carousel_cards,
    )


def _build_zerobus_test_event_payload(req: ZerobusEventPayloadInput) -> tuple[str, dict[str, Any]]:
    """Construct a Zerobus event payload dictionary and event_id for a dev UI trigger."""
    event_id = str(uuid.uuid4())
    payload = {
        "event_id": event_id,
        "user_id": req.user_id,
        "session_id": f"WEBUI-{uuid.uuid4().hex[:8]}",
        "product_id": req.product_id,
        "category": req.prod["category"],
        "subcategory": req.prod["subcategory"],
        "event_type": req.event_type,
        "search_query": "",
        "unit_price_usd": float(req.prod["unit_price_usd"]),
        "device": {
            "channel": "WEBUI_TEST_TRIGGER",
            "geo_country": "US",
            "triggered_by": req.triggered_by_email,
        },
        "event_timestamp_ms": int(req.now_utc.timestamp() * 1000),
        "event_date": req.now_utc.strftime("%Y-%m-%d"),
    }
    return event_id, payload


def _resolve_optional(value: Any | None, default_factory: Callable[[], Any]) -> Any:
    """Return `value` when explicitly injected, otherwise instantiate via `default_factory`."""
    return value if value is not None else default_factory()
