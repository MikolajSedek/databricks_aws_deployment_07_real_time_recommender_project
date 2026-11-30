"""Unit tests for UserRecommenderStatefulProcessor, RocksDB state transitions, and 10m TTL cache."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.python.modules.streaming.stateful_processor import (
    FallbackLookupBundle,
    FallbackLookupCache,
    UserRecommenderStatefulProcessor,
)


class _InMemoryMapState:
    """Minimal in-memory test double mimicking PySpark RocksDB MapState."""

    def __init__(self) -> None:
        self._data: dict[tuple[Any, ...], tuple[Any, ...]] = {}

    def updateValue(self, key: tuple[Any, ...], val: tuple[Any, ...]) -> None:  # noqa: N802
        self._data[key] = val

    def containsKey(self, key: tuple[Any, ...]) -> bool:  # noqa: N802
        return key in self._data

    def removeKey(self, key: tuple[Any, ...]) -> None:  # noqa: N802
        self._data.pop(key, None)

    def iterator(self) -> Any:
        return iter(self._data.items())


class _InMemoryValueState:
    """Minimal in-memory test double mimicking PySpark RocksDB ValueState."""

    def __init__(self) -> None:
        self._val: tuple[Any, ...] | None = None

    def exists(self) -> bool:
        return self._val is not None

    def get(self) -> tuple[Any, ...]:
        assert self._val is not None
        return self._val

    def update(self, val: tuple[Any, ...]) -> None:
        self._val = val


class _FakeStatefulProcessorHandle:
    """In-memory StatefulProcessorHandle providing MapState and ValueState handles."""

    def __init__(self) -> None:
        self.map_states: dict[str, _InMemoryMapState] = {}
        self.value_states: dict[str, _InMemoryValueState] = {}

    def getMapState(self, name: str, *_args: Any, **_kwargs: Any) -> _InMemoryMapState:  # noqa: N802
        self.map_states[name] = _InMemoryMapState()
        return self.map_states[name]

    def getValueState(self, name: str, *_args: Any, **_kwargs: Any) -> _InMemoryValueState:  # noqa: N802
        self.value_states[name] = _InMemoryValueState()
        return self.value_states[name]


@pytest.fixture()
def fallback_bundle() -> FallbackLookupBundle:
    """Provide compact global bestsellers bundle for StatefulProcessor unit tests."""
    global_items = [
        {
            "product_id": f"PRD-{i:03d}",
            "product_name": f"Item {i}",
            "brand": "Alder & Loom",
            "product_description": f"Desc {i}",
            "category": "Men_Apparel",
            "subcategory": "Men_Chinos_Trousers",
            "target_gender": "Men",
            "target_age_group": "Adult_25_44",
            "unit_price_usd": 79.0,
            "price_category": "MID_RANGE",
            "image_volume_path": f"/Volumes/recommender_dev/gold/product_images/PRD-{i:03d}.webp",
            "bestseller_score": float(100 - i),
        }
        for i in range(1, 16)
    ]
    return FallbackLookupBundle(
        subcat_sim_lookup={},
        cat_sim_lookup={},
        bestsellers_lookup={"__GLOBAL__": global_items},
    )


@pytest.fixture()
def initial_state_df() -> pd.DataFrame:
    """Provide initialState seed DataFrame with 1 active cart SKU and 1 90d purchased SKU."""
    return pd.DataFrame(
        [
            {
                "seed_ts_ms": 1764000000000,
                "purchased_90d_product_ids": ["PRD-002"],
                "active_cart_wishlist_product_ids": ["PRD-001"],
                "recent_events_20_json": "[]",
                "initial_carousel_meta_json": json.dumps({"version": 1, "prev_ranks": {"PRD-003": 1}}),
            }
        ]
    )


@pytest.fixture()
def purchase_retry_batch_df() -> pd.DataFrame:
    """Provide micro-batch DataFrame containing a purchase event and its duplicate Zerobus retry."""
    event_row = {
        "event_id": "evt-100",
        "product_id": "PRD-001",
        "product_name": "Item 1",
        "brand": "Alder & Loom",
        "product_description": "Desc 1",
        "category": "Men_Apparel",
        "subcategory": "Men_Chinos_Trousers",
        "target_gender": "Men",
        "target_age_group": "Adult_25_44",
        "unit_price_usd": 79.0,
        "price_category": "MID_RANGE",
        "image_volume_path": "/Volumes/recommender_dev/gold/product_images/PRD-001.webp",
        "event_type": "PRODUCT_PURCHASED",
        "event_points": 100.0,
        "event_timestamp_ms": 1764000100000,
        "top_30_candidates": None,
    }
    return pd.DataFrame([event_row, dict(event_row)])


def test_fallback_lookup_cache_hot_reloads_after_ttl(fallback_bundle: FallbackLookupBundle) -> None:
    """Verify worker-level lookup cache reloads automatically once refresh_seconds elapse."""
    now = [100.0]
    reloads = [0]

    def _reload() -> FallbackLookupBundle:
        reloads[0] += 1
        return FallbackLookupBundle(subcat_sim_lookup={"A": [("B", 0.9)]}, cat_sim_lookup={}, bestsellers_lookup={})

    cache = FallbackLookupCache(
        initial_bundle=fallback_bundle,
        refresh_seconds=600,
        reload_fn=_reload,
        clock=lambda: now[0],
    )
    assert cache.get().subcat_sim_lookup == {}
    now[0] += 300.0
    assert cache.get().subcat_sim_lookup == {}
    assert reloads[0] == 0

    now[0] += 305.0
    assert "A" in cache.get().subcat_sim_lookup
    assert reloads[0] == 1


def test_stateful_processor_deduplicates_retries_evicts_cart_on_purchase_and_emits_top_10(
    fallback_bundle: FallbackLookupBundle,
    initial_state_df: pd.DataFrame,
    purchase_retry_batch_df: pd.DataFrame,
) -> None:
    """Verify RocksDB processor hydrates initialState, dedups event_id retries, and propagates product properties."""
    handle = _FakeStatefulProcessorHandle()
    processor = UserRecommenderStatefulProcessor(config={"carousel_size": 10}, fallback_bundle=fallback_bundle)
    processor.init(handle)  # type: ignore[arg-type]

    processor.handleInitialState(("USR-00001",), initial_state_df, None)

    outputs = list(processor.handleInputRows(("USR-00001",), iter([purchase_retry_batch_df]), None))
    assert len(outputs) == 1
    out_row = outputs[0].iloc[0]
    assert int(out_row["carousel_version"]) == 2

    carousel = json.loads(str(out_row["top_10_carousel_json"]))
    recent = json.loads(str(out_row["recent_events_20_json"]))
    assert len(carousel) == 10
    assert len(recent) == 1  # duplicate event_id dropped

    # Product properties propagate cleanly into both carousel and recent event payloads
    assert all(
        item["brand"] == "Alder & Loom"
        and item["price_category"] == "MID_RANGE"
        and item["target_gender"] == "Men"
        and item["target_age_group"] == "Adult_25_44"
        for item in carousel
    )
    assert recent[0]["brand"] == "Alder & Loom"
    assert recent[0]["price_category"] == "MID_RANGE"
    assert recent[0]["target_gender"] == "Men"
    assert recent[0]["target_age_group"] == "Adult_25_44"
    assert recent[0]["unit_price_usd"] == 79.0

    carousel_ids = {item["product_id"] for item in carousel}
    assert "PRD-001" not in carousel_ids
    assert "PRD-002" not in carousel_ids
    assert not handle.map_states["active_cart_wishlist"].containsKey(("PRD-001",))
    assert handle.map_states["purchased_90d"].containsKey(("PRD-001",))


def test_stateful_processor_handles_arrow_numpy_arrays_in_initial_state_and_candidates(
    fallback_bundle: FallbackLookupBundle,
) -> None:
    """Verify handleInitialState & handleInputRows safely handle multi-element numpy.ndarray Arrow columns."""
    handle = _FakeStatefulProcessorHandle()
    processor = UserRecommenderStatefulProcessor(config={"carousel_size": 10}, fallback_bundle=fallback_bundle)
    processor.init(handle)  # type: ignore[arg-type]

    arrow_initial_state = pd.DataFrame(
        [
            {
                "seed_ts_ms": 1764000000000,
                "purchased_90d_product_ids": np.array(["PRD-002", "PRD-003"], dtype=object),
                "active_cart_wishlist_product_ids": np.array(["PRD-004", "PRD-005"], dtype=object),
                "recent_events_20_json": "[]",
            }
        ]
    )
    processor.handleInitialState(("USR-00002",), arrow_initial_state, None)

    assert handle.map_states["purchased_90d"].containsKey(("PRD-002",))
    assert handle.map_states["purchased_90d"].containsKey(("PRD-003",))
    assert handle.map_states["active_cart_wishlist"].containsKey(("PRD-004",))
    assert handle.map_states["active_cart_wishlist"].containsKey(("PRD-005",))

    arrow_batch = pd.DataFrame(
        [
            {
                "event_id": "evt-np-1",
                "product_id": "PRD-001",
                "product_name": "Item 1",
                "brand": "Alder & Loom",
                "product_description": "Desc 1",
                "category": "Men_Apparel",
                "subcategory": "Men_Chinos_Trousers",
                "target_gender": "Men",
                "target_age_group": "Adult_25_44",
                "unit_price_usd": 79.0,
                "price_category": "MID_RANGE",
                "image_volume_path": "/Volumes/recommender_dev/gold/product_images/PRD-001.webp",
                "event_type": "PRODUCT_CLICK",
                "event_points": 15.0,
                "event_timestamp_ms": 1764000200000,
                "top_30_candidates": np.array(
                    [
                        {
                            "candidate_product_id": "PRD-006",
                            "product_name": "Item 6",
                            "brand": "Alder & Loom",
                            "product_description": "Desc 6",
                            "category": "Men_Apparel",
                            "subcategory": "Men_Chinos_Trousers",
                            "target_gender": "Men",
                            "target_age_group": "Adult_25_44",
                            "unit_price_usd": 79.0,
                            "price_category": "MID_RANGE",
                            "image_volume_path": "/Volumes/recommender_dev/gold/product_images/PRD-006.webp",
                            "similarity_score": 0.92,
                        }
                    ],
                    dtype=object,
                ),
            }
        ]
    )
    outputs = list(processor.handleInputRows(("USR-00002",), iter([arrow_batch]), None))
    assert len(outputs) == 1
    carousel = json.loads(str(outputs[0].iloc[0]["top_10_carousel_json"]))
    assert len(carousel) == 10
    assert carousel[0]["product_id"] == "PRD-006"
