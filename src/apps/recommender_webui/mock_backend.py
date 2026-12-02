"""Dev-only in-memory mock backend for local Dash WebUI development and unit testing."""

from __future__ import annotations

import dataclasses
import os
import random
import threading
import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

from backend_helpers import _load_image_from_dir, _PerUserRateLimiter, _ThreadSafeImageCache
from loguru import logger
from models import CarouselRecommendation, UserEventCard, UserProfile, UserRealtimeSnapshot
from runtime_clients import VALID_EVENT_TYPES

# Mock backend constants and defaults
DEFAULT_MOCK_IMAGE_CACHE_ENTRIES: int = 512  # Maximum in-memory LRU cache entries for image thumbnails
DEFAULT_MOCK_COMPLEMENTARY_SIM_WEIGHT: float = 0.85  # Subcategory similarity weight for complementary outfit items
DEFAULT_MOCK_PEER_SIM_WEIGHT: float = 0.90  # P2P candidate score for same-subcategory peer items
DEFAULT_MOCK_COMPLEMENTARY_NEIGHBOR_WEIGHT: float = 0.82  # P2P candidate score for complementary outfit items
DEFAULT_MOCK_MAX_COMP_NEIGHBORS: int = 6  # Maximum complementary neighbor candidates sampled per subcat
DEFAULT_MOCK_MAX_P2P_CANDIDATES: int = 30  # Maximum Stage-2 P2P candidates retained per anchor SKU
DEFAULT_MOCK_ACK_MS: int = 12  # Synthetic acknowledgement latency in milliseconds
_MOCK_RECENT_EVENTS_LIMIT: int = 20
_MOCK_DEFAULT_EVENT_POINTS: float = 15.0
_MOCK_LOOKBACK_DAYS: int = 7
_MOCK_PURCHASE_SEED_DAYS: int = 35
_MOCK_SESSIONS_PER_USER: int = 4
_MOCK_STAGGER_SECONDS: int = 15


@dataclasses.dataclass(frozen=True)
class MockP2PGraphConfig:
    """Weights and neighbor caps governing the synthetic P2P candidate graph."""

    peer_weight: float = DEFAULT_MOCK_PEER_SIM_WEIGHT
    comp_weight: float = DEFAULT_MOCK_COMPLEMENTARY_NEIGHBOR_WEIGHT
    max_comp: int = DEFAULT_MOCK_MAX_COMP_NEIGHBORS
    max_candidates: int = DEFAULT_MOCK_MAX_P2P_CANDIDATES


_DEFAULT_MOCK_P2P_CONFIG = MockP2PGraphConfig()


@dataclasses.dataclass(frozen=True)
class MockBackendRuntime:
    """Optional injectable runtime collaborators for LocalMockBackend."""

    images_dir: Path | None = None
    clock: Callable[[], datetime] | None = None
    image_cache: _ThreadSafeImageCache | None = None
    rate_limiter: _PerUserRateLimiter | None = None


def _build_mock_lookups(
    products: list[dict[str, Any]],
    complementary_weight: float = DEFAULT_MOCK_COMPLEMENTARY_SIM_WEIGHT,
) -> tuple[
    dict[str, list[dict[str, Any]]],
    dict[str, list[dict[str, Any]]],
    dict[str, list[tuple[str, float]]],
]:
    """Build mock bestsellers and subcategory similarity lookups from the product catalog."""
    by_subcat: dict[str, list[dict[str, Any]]] = {}
    bestsellers: dict[str, list[dict[str, Any]]] = {"__GLOBAL__": []}
    subcat_sim: dict[str, list[tuple[str, float]]] = {}

    for idx, prod in enumerate(products):
        enriched = {**prod, "bestseller_score": float(len(products) - idx)}
        by_subcat.setdefault(prod["subcategory"], []).append(enriched)
        bestsellers.setdefault(f"subcat:{prod['subcategory']}", []).append(enriched)
        bestsellers.setdefault(f"cat:{prod['category']}", []).append(enriched)
        bestsellers["__GLOBAL__"].append(enriched)
        for comp_sc in prod["complementary_subcategories"]:
            subcat_sim.setdefault(prod["subcategory"], [])
            if all(existing_sc != comp_sc for existing_sc, _ in subcat_sim[prod["subcategory"]]):
                subcat_sim[prod["subcategory"]].append((comp_sc, complementary_weight))
    return by_subcat, bestsellers, subcat_sim


def _collect_complementary_neighbors(
    complementary_subcategories: list[str],
    by_subcat: dict[str, list[dict[str, Any]]],
    comp_weight: float,
    max_comp: int,
) -> list[dict[str, Any]]:
    """Gather weighted complementary-subcategory neighbor entries for a single product."""
    return [
        {**comp_item, "score": comp_weight, "complementary_flag": 1.0}
        for comp_sc in complementary_subcategories
        for comp_item in by_subcat.get(comp_sc, [])[:max_comp]
    ]


def _build_mock_p2p_candidates(
    products: list[dict[str, Any]],
    by_subcat: dict[str, list[dict[str, Any]]],
    config: MockP2PGraphConfig = _DEFAULT_MOCK_P2P_CONFIG,
) -> dict[str, list[dict[str, Any]]]:
    """Construct synthetic Stage-1 & Stage-2 P2P candidate graph with peer and complementary links."""
    p2p_candidates: dict[str, list[dict[str, Any]]] = {}
    for prod in products:
        pid = prod["product_id"]
        neighbors: list[dict[str, Any]] = [
            {**peer, "score": config.peer_weight, "complementary_flag": 0.0}
            for peer in by_subcat[prod["subcategory"]]
            if peer["product_id"] != pid
        ]
        neighbors.extend(
            _collect_complementary_neighbors(
                prod["complementary_subcategories"],
                by_subcat,
                config.comp_weight,
                config.max_comp,
            )
        )
        p2p_candidates[pid] = neighbors[: config.max_candidates]
    return p2p_candidates


def _update_mock_exclusions(
    state: dict[str, Any],
    product_id: str,
    event_type: str,
) -> None:
    """Update 30m, cart/wishlist, and 90d purchase exclusion sets in mock user state."""
    state["excluded_30m"].add(product_id)
    if event_type in ("PRODUCT_ADDED_TO_CART", "PRODUCT_ADD_TO_WISHLIST"):
        state["excluded_cw"].add(product_id)
    elif event_type == "PRODUCT_PURCHASED":
        state["excluded_cw"].discard(product_id)
        state["excluded_90d"].add(product_id)


def _build_mock_event_entry(
    *,
    event_id: str,
    prod: dict[str, Any],
    event_type: str,
    event_points: float,
    event_timestamp: datetime,
) -> dict[str, Any]:
    """Build a normalized mock event record enriched with product merchandising attributes."""
    return {
        "event_id": event_id,
        "product_id": prod["product_id"],
        "product_name": prod["product_name"],
        "brand": prod["brand"],
        "product_description": prod["product_description"],
        "category": prod["category"],
        "subcategory": prod["subcategory"],
        "target_gender": prod["target_gender"],
        "target_age_group": prod["target_age_group"],
        "unit_price_usd": prod["unit_price_usd"],
        "price_category": prod["price_category"],
        "event_type": event_type,
        "event_points": event_points,
        "event_timestamp": event_timestamp,
    }


def _extract_historical_exclusions(user_events: list[dict[str, Any]]) -> tuple[set[str], set[str]]:
    """Derive active cart/wishlist and 90d purchased exclusion sets from descending historical events."""
    excl_cw: set[str] = set()
    excl_90d: set[str] = set()
    for evt in user_events:
        pid = evt["product_id"]
        etype = evt["event_type"]
        if etype == "PRODUCT_PURCHASED":
            excl_90d.add(pid)
        elif etype in ("PRODUCT_ADDED_TO_CART", "PRODUCT_ADD_TO_WISHLIST") and pid not in excl_90d:
            excl_cw.add(pid)
    return excl_cw, excl_90d


def _build_mock_event_card(rank: int, evt: dict[str, Any]) -> UserEventCard:
    """Convert one in-memory mock event dict into a typed `UserEventCard`."""
    return UserEventCard(
        event_id=evt["event_id"],
        event_rank=rank,
        product_id=evt["product_id"],
        product_name=evt["product_name"],
        brand=evt.get("brand", ""),
        product_description=evt["product_description"],
        category=evt["category"],
        subcategory=evt["subcategory"],
        target_gender=evt.get("target_gender", "UNISEX"),
        target_age_group=evt.get("target_age_group", "ALL_ADULT"),
        unit_price_usd=float(evt.get("unit_price_usd", 0.0)),
        price_category=evt.get("price_category", "MID_RANGE"),
        image_url=f"/api/product-image/{evt['product_id']}",
        event_type=evt["event_type"],
        event_points=evt["event_points"],
        event_timestamp=evt["event_timestamp"],
    )


def _build_mock_carousel_card(item: dict[str, Any]) -> CarouselRecommendation:
    """Convert one in-memory mock carousel dict into a typed `CarouselRecommendation`."""
    return CarouselRecommendation(
        rank=item["rank"],
        product_id=item["product_id"],
        product_name=item["product_name"],
        brand=item.get("brand", ""),
        product_description=item["product_description"],
        category=item["category"],
        subcategory=item["subcategory"],
        target_gender=item.get("target_gender", "UNISEX"),
        target_age_group=item.get("target_age_group", "ALL_ADULT"),
        unit_price_usd=item["unit_price_usd"],
        price_category=item.get("price_category", "MID_RANGE"),
        image_url=f"/api/product-image/{item['product_id']}",
        score=item["score"],
        provenance_tier=item["provenance_tier"],
        explanation=item["explanation"],
        is_new=item["is_new"],
        rank_delta=item["rank_delta"],
    )


class LocalMockBackend:
    """In-memory mock backend running the real 360-SKU catalog & 4-tier cascade for local UI dev/tests."""

    def __init__(
        self,
        num_users: int = 40,
        seed: int = 42,
        *,
        runtime: MockBackendRuntime | None = None,
    ) -> None:
        """Seed realistic mock users, last-20 events, exclusions, and live 10-item carousels."""
        from src.python.modules.ingestion.catalog_generator import render_fallback_product_svg
        from src.python.modules.streaming.carousel_cascade import (
            CarouselExclusionSets,
            CarouselSnapshotContext,
            build_top_10_carousel,
        )
        from src.python.modules.utils.config import EVENT_POINTS

        rt = runtime or MockBackendRuntime()
        self._render_svg = render_fallback_product_svg
        self._build_carousel = build_top_10_carousel
        self._exclusions_cls = CarouselExclusionSets
        self._snapshot_ctx_cls = CarouselSnapshotContext
        self._event_points = EVENT_POINTS
        self._clock: Callable[[], datetime] = rt.clock if rt.clock is not None else (lambda: datetime.now(UTC))
        self._lock = threading.Lock()
        self._rate_limiter = rt.rate_limiter if rt.rate_limiter is not None else _PerUserRateLimiter()
        self._image_cache = (
            rt.image_cache
            if rt.image_cache is not None
            else _ThreadSafeImageCache(max_entries=DEFAULT_MOCK_IMAGE_CACHE_ENTRIES)
        )
        self._images_dir = (
            rt.images_dir
            if rt.images_dir is not None
            else (Path(__file__).resolve().parents[3] / "assets" / "sliced_thumbnails")
        )
        self._init_catalog_and_lookups(num_users=num_users, seed=seed)
        self._user_state: dict[str, dict[str, Any]] = {}

        simulated_count = self._initialize_user_states(seed=seed, now_utc=self._clock())
        logger.info(
            "Initialized LocalMockBackend (users={}, products={}, simulated_events={}).",
            len(self._user_state),
            len(self._products),
            simulated_count,
        )

    def _init_catalog_and_lookups(self, *, num_users: int, seed: int) -> None:
        """Generate synthetic 360-SKU catalog, user personas, and in-memory cascade lookup tables."""
        from src.python.modules.ingestion.catalog_generator import generate_product_catalog, generate_user_personas
        from src.python.modules.streaming.carousel_cascade import CarouselLookupTables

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
        self._cat_sim: dict[str, list[tuple[str, float]]] = {}
        by_subcat, self._bestsellers, self._subcat_sim = _build_mock_lookups(self._products)
        self._p2p_candidates = _build_mock_p2p_candidates(self._products, by_subcat)
        self._lookups = CarouselLookupTables(
            p2p_candidates=self._p2p_candidates,
            subcat_sim_lookup=self._subcat_sim,
            cat_sim_lookup=self._cat_sim,
            bestsellers_lookup=self._bestsellers,
        )

    def _seed_single_user_state(
        self,
        idx: int,
        user_events: list[dict[str, Any]],
        now_utc: datetime,
    ) -> dict[str, Any]:
        """Compute initial exclusions, top-20 event buffer, and carousel state for one mock user."""
        ordered_events = sorted(user_events, key=lambda e: int(e["event_timestamp_ms"]), reverse=True)
        excl_30m: set[str] = set()
        excl_cw, excl_90d = _extract_historical_exclusions(ordered_events)
        recent_20 = [
            _build_mock_event_entry(
                event_id=evt["event_id"],
                prod=self._products_by_id[evt["product_id"]],
                event_type=evt["event_type"],
                event_points=float(self._event_points.get(evt["event_type"], _MOCK_DEFAULT_EVENT_POINTS)),
                event_timestamp=datetime.fromtimestamp(evt["event_timestamp_ms"] / 1000.0, tz=UTC),
            )
            for evt in ordered_events[:_MOCK_RECENT_EVENTS_LIMIT]
        ]
        carousel = self._build_carousel(
            recent_events=recent_20,
            lookups=self._lookups,
            exclusions=self._exclusions_cls(
                excluded_30m=excl_30m,
                excluded_cart_wishlist=excl_cw,
                excluded_90d_purchased=excl_90d,
            ),
            snapshot=self._snapshot_ctx_cls(previous_rank_map={}, previous_version=0),
        )
        return {
            "carousel_version": carousel.carousel_version,
            "updated_at": now_utc - timedelta(seconds=idx * _MOCK_STAGGER_SECONDS),
            "excluded_30m": excl_30m,
            "excluded_cw": excl_cw,
            "excluded_90d": excl_90d,
            "prev_ranks": carousel.next_rank_map,
            "recent_events": recent_20,
            "carousel_items": list(carousel.items),
        }

    def _initialize_user_states(self, *, seed: int, now_utc: datetime) -> int:
        """Simulate historical interactions and populate initial per-user state dicts."""
        from src.python.modules.ingestion.event_simulator import (
            HistoricalSimulationConfig,
            simulate_historical_events,
        )

        hist_events = simulate_historical_events(
            users=self._users_raw,
            products=self._products,
            reference_time=now_utc,
            config=HistoricalSimulationConfig(
                lookback_days=_MOCK_LOOKBACK_DAYS,
                purchase_seed_days=_MOCK_PURCHASE_SEED_DAYS,
                sessions_per_user=_MOCK_SESSIONS_PER_USER,
                seed=seed,
            ),
        )
        events_by_user: dict[str, list[dict[str, Any]]] = {}
        for evt in hist_events:
            events_by_user.setdefault(evt["user_id"], []).append(evt)

        for idx, user in enumerate(self._users_raw):
            uid = user["user_id"]
            self._user_state[uid] = self._seed_single_user_state(idx, events_by_user.get(uid, []), now_utc)
        return len(hist_events)

    def list_all_users(self, search: str | None = None, limit: int = 200) -> list[UserProfile]:
        """Return searchable mock user profiles."""
        profiles = list(self._profiles.values())
        if search:
            q = search.strip()[:100].lower()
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
                    _build_mock_event_card(rank, evt)
                    for rank, evt in enumerate(state["recent_events"][:_MOCK_RECENT_EVENTS_LIMIT], start=1)
                ]
                carousel_cards = [_build_mock_carousel_card(item) for item in state["carousel_items"]]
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

    def _validate_mock_trigger(self, product_id: str, event_type: str, triggered_by_email: str) -> dict[str, Any]:
        """Validate dev trigger env flag, event type, rate limit, and catalog product existence."""
        if os.getenv("ENABLE_TEST_EVENT_TRIGGER", "false").lower() != "true":
            raise PermissionError("Interactive dev test-event trigger is disabled in this environment.")
        if event_type not in VALID_EVENT_TYPES:
            raise ValueError(f"Invalid event_type: {event_type!r}. Allowed: {sorted(VALID_EVENT_TYPES)}")
        self._rate_limiter.check_and_record(triggered_by_email)

        prod = self._products_by_id.get(product_id)
        if prod is None:
            raise ValueError(f"Unknown product_id: {product_id}")
        return prod

    def _apply_mock_event_to_state(
        self,
        state: dict[str, Any],
        prod: dict[str, Any],
        event_type: str,
        now_utc: datetime,
    ) -> tuple[str, int, int]:
        """Update mock user exclusions, recent-events buffer, and carousel in place."""
        prev_version = int(state["carousel_version"])
        event_id = str(uuid.uuid4())
        _update_mock_exclusions(state, prod["product_id"], event_type)

        new_entry = _build_mock_event_entry(
            event_id=event_id,
            prod=prod,
            event_type=event_type,
            event_points=float(self._event_points.get(event_type, _MOCK_DEFAULT_EVENT_POINTS)),
            event_timestamp=now_utc,
        )
        state["recent_events"].insert(0, new_entry)
        state["recent_events"] = state["recent_events"][:_MOCK_RECENT_EVENTS_LIMIT]

        carousel = self._build_carousel(
            recent_events=state["recent_events"],
            lookups=self._lookups,
            exclusions=self._exclusions_cls(
                excluded_30m=state["excluded_30m"],
                excluded_cart_wishlist=state["excluded_cw"],
                excluded_90d_purchased=state["excluded_90d"],
            ),
            snapshot=self._snapshot_ctx_cls(
                previous_rank_map=state["prev_ranks"],
                previous_version=prev_version,
            ),
        )
        state["carousel_version"] = carousel.carousel_version
        state["prev_ranks"] = carousel.next_rank_map
        state["carousel_items"] = list(carousel.items)
        state["updated_at"] = now_utc
        return event_id, prev_version, carousel.carousel_version

    def trigger_dev_test_event(
        self,
        user_id: str,
        product_id: str,
        event_type: str,
        triggered_by_email: str,
    ) -> dict[str, Any]:
        """Apply a validated live event through the 4-tier cascade so local UI immediately shows rank deltas."""
        prod = self._validate_mock_trigger(product_id, event_type, triggered_by_email)
        with self._lock:
            state = self._user_state.get(user_id)
            if state is None:
                raise ValueError(f"Unknown user_id: {user_id}")
            event_id, prev_version, new_version = self._apply_mock_event_to_state(
                state, prod, event_type, self._clock()
            )

        logger.info(
            "AUDIT dev_test_event backend=mock status=updated triggered_by={} user_id={} "
            "product_id={} event_type={} event_id={}",
            triggered_by_email,
            user_id,
            product_id,
            event_type,
            event_id,
        )
        return {
            "event_id": event_id,
            "status": "updated",
            "ack_ms": DEFAULT_MOCK_ACK_MS,
            "message": (
                f"Carousel v{prev_version} -> v{new_version} updated! "
                f"{product_id} excluded after {event_type} & complementary items promoted."
            ),
        }

    def load_product_image_bytes(self, product_id: str) -> tuple[bytes, str, str]:
        """Serve local sliced WebP/SVG thumbnails or synthesize deterministic SVG fallback."""
        cached = self._image_cache.get(product_id)
        if cached is not None:
            return cast(tuple[bytes, str, str], cached)

        prod = self._products_by_id.get(product_id, {"product_id": product_id, "product_name": product_id})
        result = cast(
            tuple[bytes, str, str],
            _load_image_from_dir(self._images_dir, product_id, lambda _pid: self._render_svg(prod)),
        )
        self._image_cache.put(product_id, result)
        return result
