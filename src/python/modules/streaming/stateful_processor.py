"""PySpark Structured Streaming StatefulProcessor (RocksDB transformWithState) with 10m TTL lookup hot-reload."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator, Mapping
from typing import Any

import pandas as pd
from loguru import logger
from pydantic.dataclasses import dataclass
from pyspark.sql import DataFrame
from pyspark.sql.types import LongType, StringType, StructField, StructType

from src.python.modules.streaming.carousel_cascade import (
    CarouselExclusionSets,
    CarouselLookupTables,
    CarouselSnapshotContext,
    build_top_10_carousel,
)
from src.python.modules.utils.config import (
    ACTIVE_CART_WISHLIST_TTL_MS,
    CAROUSEL_SIZE,
    EVENT_POINTS,
    PURCHASED_EXCLUSION_TTL_MS,
    RECENT_EVENTS_WINDOW_SIZE,
    RECENT_INTERACTION_EXCL_MS,
    classify_price_category,
)

try:
    from pyspark.sql.streaming.stateful_processor import StatefulProcessor as _BaseStatefulProcessor
    from pyspark.sql.streaming.stateful_processor import StatefulProcessorHandle as _StatefulProcessorHandle
except ImportError:  # pragma: no cover - fallback for older PySpark stubs
    _BaseStatefulProcessor = object  # type: ignore[misc, assignment]
    _StatefulProcessorHandle = Any  # type: ignore[misc, assignment]

_CART_WISHLIST_EVENT_TYPES: frozenset[str] = frozenset({"PRODUCT_ADDED_TO_CART", "PRODUCT_ADD_TO_WISHLIST"})
_DEFAULT_EVENT_POINTS: float = 15.0

STREAM_CAROUSEL_OUTPUT_SCHEMA = StructType(
    [
        StructField("user_id", StringType(), nullable=False),
        StructField("carousel_version", LongType(), nullable=False),
        StructField("last_trigger_event_id", StringType(), nullable=True),
        StructField("updated_at_ms", LongType(), nullable=False),
        StructField("excluded_counts_json", StringType(), nullable=False),
        StructField("top_10_carousel_json", StringType(), nullable=False),
        StructField("recent_events_20_json", StringType(), nullable=False),
    ]
)

_STATE_SINGLE_STR_SCHEMA = StructType([StructField("payload", StringType(), nullable=False)])
_MAP_KEY_SCHEMA = StructType([StructField("product_id", StringType(), nullable=False)])
_MAP_TS_VAL_SCHEMA = StructType([StructField("ts_ms", LongType(), nullable=False)])
_MAP_STATUS_VAL_SCHEMA = StructType([StructField("status", StringType(), nullable=False)])


def _is_missing_scalar(value: Any) -> bool:
    """Return True for None or scalar NaN/pd.NA values without triggering NumPy array truthiness errors."""
    if value is None:
        return True
    if isinstance(value, (list, tuple, set, dict)):
        return False
    if hasattr(value, "__len__") and not isinstance(value, (str, bytes)):
        return False
    return bool(pd.isna(value))


def _coerce_id_list(raw_values: Any) -> list[str]:
    """Convert Arrow/NumPy arrays, Python sequences, or nulls safely into a list of string IDs."""
    if _is_missing_scalar(raw_values):
        return []
    return [str(item) for item in list(raw_values) if not _is_missing_scalar(item)]


def _parse_packed_candidates(packed_raw: Any) -> list[dict[str, Any]] | None:
    """Unpack Stage-2 P2P candidates attached by the 1:1 stream-static join (Arrow/NumPy safe)."""
    if _is_missing_scalar(packed_raw):
        return None
    parsed_cands = json.loads(packed_raw) if isinstance(packed_raw, str) else list(packed_raw)
    return [c if isinstance(c, dict) else dict(c) for c in parsed_cands if c is not None]


def _build_recent_event_record(
    rec: Mapping[Any, Any],
    *,
    event_id: str,
    pid: str,
    evt_type: str,
    ts_ms: int,
) -> dict[str, Any]:
    """Build a normalized recent-event dictionary for RocksDB and Lakebase serving."""
    unit_price_raw = rec.get("unit_price_usd")
    unit_price = round(
        0.0 if unit_price_raw is None or _is_missing_scalar(unit_price_raw) else float(unit_price_raw), 2
    )
    price_cat_raw = rec.get("price_category")
    price_category = (
        classify_price_category(unit_price)
        if _is_missing_scalar(price_cat_raw) or not str(price_cat_raw)
        else str(price_cat_raw)
    )
    points_raw = rec.get("event_points")
    event_points = (
        float(EVENT_POINTS.get(evt_type, _DEFAULT_EVENT_POINTS))
        if points_raw is None or _is_missing_scalar(points_raw)
        else float(points_raw)
    )
    return {
        "event_id": event_id,
        "product_id": pid,
        "product_name": str(rec.get("product_name", pid)),
        "brand": str(rec.get("brand", "")),
        "product_description": str(rec.get("product_description", "")),
        "category": str(rec.get("category", "")),
        "subcategory": str(rec.get("subcategory", "")),
        "target_gender": str(rec.get("target_gender", "UNISEX")),
        "target_age_group": str(rec.get("target_age_group", "ALL_ADULT")),
        "unit_price_usd": unit_price,
        "price_category": price_category,
        "image_volume_path": str(rec.get("image_volume_path", "")),
        "event_type": evt_type,
        "event_points": event_points,
        "event_timestamp_ms": ts_ms,
    }


@dataclass
class FallbackLookupBundle:
    """Compact in-memory fallback tables reloaded every 10 minutes on streaming workers (<250KB)."""

    subcat_sim_lookup: dict[str, list[tuple[str, float]]]
    cat_sim_lookup: dict[str, list[tuple[str, float]]]
    bestsellers_lookup: dict[str, list[dict[str, Any]]]


class FallbackLookupCache:
    """Thread-safe TTL cache enabling zero-restart hot-reloading of daily batch similarity/bestseller tables."""

    def __init__(
        self,
        initial_bundle: FallbackLookupBundle,
        refresh_seconds: int = 600,
        reload_fn: Callable[[], FallbackLookupBundle] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Initialize the TTL cache with a starting fallback bundle and optional reloader callable."""
        self._bundle = initial_bundle
        self._refresh_seconds = max(1, refresh_seconds)
        self._reload_fn = reload_fn
        self._clock = clock
        self._loaded_at = clock()

    def get(self) -> FallbackLookupBundle:
        """Return the cached lookup bundle, reloading transparently when the TTL expires."""
        if self._reload_fn is not None and (self._clock() - self._loaded_at) >= self._refresh_seconds:
            logger.info("FallbackLookupCache TTL ({}s) expired; hot-reloading fallback tables.", self._refresh_seconds)
            self._bundle = self._reload_fn()
            self._loaded_at = self._clock()
        return self._bundle


class UserRecommenderStatefulProcessor(_BaseStatefulProcessor):  # type: ignore[misc]
    """StatefulProcessor managing 30m/30d/90d exclusions, last-20 events, and rank-delta carousels."""

    def __init__(
        self,
        config: dict[str, Any],
        fallback_bundle: FallbackLookupBundle | None = None,
        reload_fn: Callable[[], FallbackLookupBundle] | None = None,
    ) -> None:
        """Store serializable streaming config and compact fallback lookups for RocksDB workers."""
        self.config = dict(config)
        self._initial_bundle = fallback_bundle or FallbackLookupBundle({}, {}, {})
        self._reload_fn = reload_fn
        self._lookup_cache: FallbackLookupCache | None = None
        self._recent_30m_state: Any = None
        self._cart_wishlist_state: Any = None
        self._purchased_90d_state: Any = None
        self._recent_events_state: Any = None
        self._carousel_meta_state: Any = None

    def init(self, handle: _StatefulProcessorHandle) -> None:
        """Register bounded RocksDB MapState and ValueState handles on worker initialization."""
        refresh_s = int(self.config.get("fallback_refresh_seconds", 600))
        logger.info(
            "Initializing UserRecommenderStatefulProcessor RocksDB state handles "
            "(fallback_refresh_seconds={}, carousel_size={}).",
            refresh_s,
            int(self.config.get("carousel_size", CAROUSEL_SIZE)),
        )
        self._lookup_cache = FallbackLookupCache(
            initial_bundle=self._initial_bundle,
            refresh_seconds=refresh_s,
            reload_fn=self._reload_fn,
        )
        self._recent_30m_state = handle.getMapState(
            "recent_interactions_30m",
            _MAP_KEY_SCHEMA,
            _MAP_TS_VAL_SCHEMA,
            ttlDurationMs=RECENT_INTERACTION_EXCL_MS,
        )
        self._cart_wishlist_state = handle.getMapState(
            "active_cart_wishlist",
            _MAP_KEY_SCHEMA,
            _MAP_STATUS_VAL_SCHEMA,
            ttlDurationMs=ACTIVE_CART_WISHLIST_TTL_MS,
        )
        self._purchased_90d_state = handle.getMapState(
            "purchased_90d",
            _MAP_KEY_SCHEMA,
            _MAP_TS_VAL_SCHEMA,
            ttlDurationMs=PURCHASED_EXCLUSION_TTL_MS,
        )
        self._recent_events_state = handle.getValueState("recent_events_20", _STATE_SINGLE_STR_SCHEMA)
        self._carousel_meta_state = handle.getValueState("previous_carousel_meta", _STATE_SINGLE_STR_SCHEMA)

    def handleInitialState(self, key: tuple[str], initialState: Any, timerValues: Any) -> None:  # noqa: N802, N803
        """Hydrate RocksDB state handles from `user_initial_state_seed` on fresh checkpoints."""
        _ = timerValues
        if initialState.empty:
            return
        row = initialState.iloc[0]

        seed_ts_raw = row.get("seed_ts_ms", 0)
        seed_ts_ms = 0 if _is_missing_scalar(seed_ts_raw) else int(seed_ts_raw)

        purchased_ids = _coerce_id_list(row.get("purchased_90d_product_ids"))
        for pid in purchased_ids:
            self._purchased_90d_state.updateValue((pid,), (seed_ts_ms,))

        cart_wl_ids = _coerce_id_list(row.get("active_cart_wishlist_product_ids"))
        for pid in cart_wl_ids:
            self._cart_wishlist_state.updateValue((pid,), ("ACTIVE",))

        recent_raw = row.get("recent_events_20_json")
        recent_json = "[]" if _is_missing_scalar(recent_raw) or not str(recent_raw) else str(recent_raw)
        self._recent_events_state.update((recent_json,))

        meta_raw = row.get("initial_carousel_meta_json")
        meta_json = (
            json.dumps({"version": 1, "prev_ranks": {}})
            if _is_missing_scalar(meta_raw) or not str(meta_raw)
            else str(meta_raw)
        )
        self._carousel_meta_state.update((meta_json,))
        logger.debug(
            "Hydrated RocksDB initialState for user_id='{}' (purchased_90d={}, cart_wishlist={}).",
            key[0],
            len(purchased_ids),
            len(cart_wl_ids),
        )

    def _collect_map_keys(self, map_state: Any, cutoff_ts_ms: int | None = None) -> set[str]:
        """Collect active product IDs from a RocksDB MapState, optionally pruning expired timestamps."""
        active: set[str] = set()
        for key_tuple, val_tuple in map_state.iterator():
            pid = str(key_tuple[0])
            if cutoff_ts_ms is not None and isinstance(val_tuple[0], (int, float)) and int(val_tuple[0]) < cutoff_ts_ms:
                continue
            active.add(pid)
        return active

    def _update_exclusion_states(self, pid: str, evt_type: str, ts_ms: int) -> None:
        """Update RocksDB 30m, cart/wishlist, and 90d purchase MapStates for a single user event."""
        self._recent_30m_state.updateValue((pid,), (ts_ms,))
        if evt_type in _CART_WISHLIST_EVENT_TYPES:
            self._cart_wishlist_state.updateValue((pid,), (evt_type,))
        elif evt_type == "PRODUCT_PURCHASED":
            if self._cart_wishlist_state.containsKey((pid,)):
                self._cart_wishlist_state.removeKey((pid,))
            self._purchased_90d_state.updateValue((pid,), (ts_ms,))

    def _ingest_batch_events(
        self,
        batch_df: pd.DataFrame,
        recent_events: list[dict[str, Any]],
    ) -> tuple[dict[str, list[dict[str, Any]]], int, str | None, bool]:
        """Deduplicate incoming user events, update RocksDB states, and collect P2P candidates."""
        seen_event_ids = {str(e.get("event_id", "")) for e in recent_events}
        p2p_candidates: dict[str, list[dict[str, Any]]] = {}
        latest_ts_ms = 0
        last_trigger_event_id: str | None = None
        processed_any = False

        for rec in batch_df.to_dict(orient="records"):
            event_id = str(rec["event_id"])
            if event_id in seen_event_ids:
                # At-least-once Zerobus retry deduplication
                continue
            seen_event_ids.add(event_id)
            processed_any = True

            pid = str(rec["product_id"])
            evt_type = str(rec["event_type"])
            ts_ms = int(rec["event_timestamp_ms"])
            latest_ts_ms = max(latest_ts_ms, ts_ms)
            last_trigger_event_id = event_id

            self._update_exclusion_states(pid, evt_type, ts_ms)
            parsed_cands = _parse_packed_candidates(rec.get("top_30_candidates"))
            if parsed_cands is not None:
                p2p_candidates[pid] = parsed_cands

            recent_events.insert(
                0,
                _build_recent_event_record(rec, event_id=event_id, pid=pid, evt_type=evt_type, ts_ms=ts_ms),
            )

        return p2p_candidates, latest_ts_ms, last_trigger_event_id, processed_any

    def _collect_active_exclusions(self, latest_ts_ms: int) -> tuple[set[str], set[str], set[str]]:
        """Collect active 30m, cart/wishlist, and 90d purchase product exclusions."""
        excluded_30m = self._collect_map_keys(
            self._recent_30m_state, cutoff_ts_ms=latest_ts_ms - RECENT_INTERACTION_EXCL_MS
        )
        excluded_cart_wl = self._collect_map_keys(self._cart_wishlist_state)
        excluded_90d = self._collect_map_keys(
            self._purchased_90d_state, cutoff_ts_ms=latest_ts_ms - PURCHASED_EXCLUSION_TTL_MS
        )
        return excluded_30m, excluded_cart_wl, excluded_90d

    def _load_previous_carousel_meta(self) -> tuple[int, dict[str, int]]:
        """Load the prior carousel version and product rank map from RocksDB ValueState."""
        prev_meta: dict[str, Any] = (
            json.loads(self._carousel_meta_state.get()[0])
            if self._carousel_meta_state.exists()
            else {"version": 0, "prev_ranks": {}}
        )
        prev_ranks_raw = prev_meta.get("prev_ranks", {})
        prev_ranks_map = {str(k): int(v) for k, v in prev_ranks_raw.items()} if isinstance(prev_ranks_raw, dict) else {}
        return int(prev_meta.get("version", 0)), prev_ranks_map

    def handleInputRows(  # noqa: N802
        self,
        key: tuple[str],
        rows: Iterator[Any],
        timerValues: Any,  # noqa: N803
    ) -> Iterator[pd.DataFrame]:
        """Process micro-batch events for one user, enforce exclusions, build top-10 carousel, and emit delta."""
        _ = timerValues
        user_id = str(key[0])
        frames = [df for df in rows if not df.empty]
        if not frames:
            return
        batch_df = pd.concat(frames, ignore_index=True).sort_values("event_timestamp_ms", ascending=True)

        recent_events: list[dict[str, Any]] = (
            json.loads(self._recent_events_state.get()[0]) if self._recent_events_state.exists() else []
        )
        p2p_candidates, latest_ts_ms, last_trigger_event_id, processed_any = self._ingest_batch_events(
            batch_df, recent_events
        )
        if not processed_any:
            return

        # Keep exact top-20 most recent events sorted descending by timestamp
        recent_events.sort(key=lambda e: int(e["event_timestamp_ms"]), reverse=True)
        recent_events = recent_events[:RECENT_EVENTS_WINDOW_SIZE]
        self._recent_events_state.update((json.dumps(recent_events),))

        excluded_30m, excluded_cart_wl, excluded_90d = self._collect_active_exclusions(latest_ts_ms)
        prev_version, prev_ranks_map = self._load_previous_carousel_meta()
        lookup_bundle = self._lookup_cache.get() if self._lookup_cache is not None else self._initial_bundle

        carousel = build_top_10_carousel(
            recent_events=recent_events,
            lookups=CarouselLookupTables(
                p2p_candidates=p2p_candidates,
                subcat_sim_lookup=lookup_bundle.subcat_sim_lookup,
                cat_sim_lookup=lookup_bundle.cat_sim_lookup,
                bestsellers_lookup=lookup_bundle.bestsellers_lookup,
            ),
            exclusions=CarouselExclusionSets(
                excluded_30m=excluded_30m,
                excluded_cart_wishlist=excluded_cart_wl,
                excluded_90d_purchased=excluded_90d,
            ),
            snapshot=CarouselSnapshotContext(
                previous_rank_map=prev_ranks_map,
                previous_version=prev_version,
                carousel_size=int(self.config.get("carousel_size", CAROUSEL_SIZE)),
            ),
        )
        self._carousel_meta_state.update(
            (json.dumps({"version": carousel.carousel_version, "prev_ranks": carousel.next_rank_map}),)
        )

        yield pd.DataFrame(
            [
                {
                    "user_id": user_id,
                    "carousel_version": int(carousel.carousel_version),
                    "last_trigger_event_id": last_trigger_event_id,
                    "updated_at_ms": int(latest_ts_ms),
                    "excluded_counts_json": json.dumps(carousel.excluded_counts),
                    "top_10_carousel_json": json.dumps(list(carousel.items)),
                    "recent_events_20_json": json.dumps(recent_events),
                }
            ]
        )

    def close(self) -> None:
        """Release worker-side resources when the streaming partition closes."""
        return None


def apply_user_recommender_stateful_transform(
    enriched_stream_df: DataFrame,
    fallback_bundle: FallbackLookupBundle | None = None,
    initial_state_df: DataFrame | None = None,
    fallback_refresh_seconds: int = 600,
    carousel_size: int = CAROUSEL_SIZE,
) -> DataFrame:
    """Attach UserRecommenderStatefulProcessor via transformWithState with optional initialState hydration."""
    logger.info(
        "Attaching UserRecommenderStatefulProcessor via transformWithStateInPandas "
        "(initial_state={}, fallback_refresh_seconds={}, carousel_size={}).",
        initial_state_df is not None,
        fallback_refresh_seconds,
        carousel_size,
    )
    processor = UserRecommenderStatefulProcessor(
        config={
            "fallback_refresh_seconds": fallback_refresh_seconds,
            "carousel_size": carousel_size,
        },
        fallback_bundle=fallback_bundle,
    )
    grouped = enriched_stream_df.groupBy("user_id")
    kwargs: dict[str, Any] = {
        "statefulProcessor": processor,
        "outputStructType": STREAM_CAROUSEL_OUTPUT_SCHEMA,
        "outputMode": "update",
        "timeMode": "ProcessingTime",
    }
    if initial_state_df is not None:
        kwargs["initialState"] = initial_state_df.groupBy("user_id")
    return grouped.transformWithStateInPandas(**kwargs)
