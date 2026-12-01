"""Unit tests for the pure 4-tier candidate cascade, exclusions, post-purchase boost, and rank deltas."""

from __future__ import annotations

from typing import Any

import pytest

from src.python.modules.streaming.carousel_cascade import (
    CarouselExclusionSets,
    CarouselLookupTables,
    CarouselSnapshotContext,
    build_top_10_carousel,
)


@pytest.fixture()
def cascade_lookup_fixtures() -> dict[str, Any]:
    """Provide compact P2P, subcategory, category, and bestseller lookup fixtures covering all 4 tiers."""

    def _item(pid: str, cat: str, subcat: str, score: float = 0.8, comp: float = 0.0) -> dict[str, Any]:
        return {
            "product_id": pid,
            "product_name": f"Product {pid}",
            "brand": "Alder & Loom",
            "product_description": f"Description {pid}",
            "category": cat,
            "subcategory": subcat,
            "target_gender": "Men",
            "target_age_group": "Adult_25_44",
            "unit_price_usd": 99.0,
            "price_category": "MID_RANGE",
            "image_volume_path": f"/Volumes/recommender_dev/gold/product_images/{pid}.webp",
            "score": score,
            "bestseller_score": score * 100.0,
            "complementary_flag": comp,
        }

    p2p = {
        "PRD-SHOE-1": [
            _item("PRD-SHOE-2", "Men_Footwear", "Men_Dress_Shoes", score=0.95, comp=0.0),
            _item("PRD-CHINO-1", "Men_Apparel", "Men_Chinos_Trousers", score=0.80, comp=1.0),
            _item("PRD-EXCL-30M", "Men_Footwear", "Men_Dress_Shoes", score=0.99, comp=0.0),
            _item("PRD-EXCL-CART", "Men_Footwear", "Men_Dress_Shoes", score=0.98, comp=0.0),
            _item("PRD-EXCL-90D", "Men_Footwear", "Men_Dress_Shoes", score=0.97, comp=0.0),
        ]
    }
    subcat_sim = {"Men_Dress_Shoes": [("Men_Chinos_Trousers", 0.90)]}
    cat_sim = {"Men_Footwear": [("Men_Apparel", 0.85)]}
    bestsellers = {
        "subcat:Men_Dress_Shoes": [
            _item("PRD-SHOE-BS1", "Men_Footwear", "Men_Dress_Shoes", score=0.92),
            _item("PRD-SHOE-BS2", "Men_Footwear", "Men_Dress_Shoes", score=0.88),
        ],
        "subcat:Men_Chinos_Trousers": [
            _item("PRD-CHINO-2", "Men_Apparel", "Men_Chinos_Trousers", score=0.75),
            _item("PRD-CHINO-3", "Men_Apparel", "Men_Chinos_Trousers", score=0.70),
        ],
        "cat:Men_Footwear": [
            _item("PRD-BOOT-1", "Men_Footwear", "Men_Casual_Boots", score=0.72),
        ],
        "cat:Men_Apparel": [
            _item("PRD-SHIRT-1", "Men_Apparel", "Men_Casual_Shirts", score=0.65),
            _item("PRD-SHIRT-2", "Men_Apparel", "Men_Casual_Shirts", score=0.60),
        ],
        "__GLOBAL__": [
            _item(f"PRD-GLOB-{i}", "Activewear", "Running_Shoes", score=0.50 - i * 0.01) for i in range(1, 12)
        ],
    }
    return {"p2p": p2p, "subcat": subcat_sim, "cat": cat_sim, "bestsellers": bestsellers}


def test_build_top_10_carousel_enforces_exclusions_4_tiers_and_post_purchase_boost(
    cascade_lookup_fixtures: dict[str, Any],
) -> None:
    """Verify exclusions (30m/cart/90d), post-purchase complementary boost, 4-tier cascade, and exact 10 items."""
    recent_events = [
        {
            "event_id": "evt-buy-1",
            "product_id": "PRD-SHOE-1",
            "product_name": "Oxford Shoes",
            "brand": "Harbor & Hide",
            "category": "Men_Footwear",
            "subcategory": "Men_Dress_Shoes",
            "target_gender": "Men",
            "target_age_group": "Adult_25_44",
            "unit_price_usd": 145.0,
            "price_category": "PREMIUM",
            "event_type": "PRODUCT_PURCHASED",
            "event_points": 100.0,
        }
    ]
    result = build_top_10_carousel(
        recent_events=recent_events,
        lookups=CarouselLookupTables(
            p2p_candidates=cascade_lookup_fixtures["p2p"],
            subcat_sim_lookup=cascade_lookup_fixtures["subcat"],
            cat_sim_lookup=cascade_lookup_fixtures["cat"],
            bestsellers_lookup=cascade_lookup_fixtures["bestsellers"],
        ),
        exclusions=CarouselExclusionSets(
            excluded_30m={"PRD-SHOE-1", "PRD-EXCL-30M"},
            excluded_cart_wishlist={"PRD-EXCL-CART"},
            excluded_90d_purchased={"PRD-EXCL-90D"},
        ),
        snapshot=CarouselSnapshotContext(
            previous_rank_map={"PRD-CHINO-1": 6, "PRD-SHOE-2": 1},
            previous_version=4,
        ),
    )

    assert result.carousel_version == 5
    assert len(result.items) == 10
    returned_ids = [item["product_id"] for item in result.items]
    assert len(set(returned_ids)) == 10

    # All required merchandising properties propagate onto every carousel card
    for item in result.items:
        assert item["brand"] == "Alder & Loom"
        assert item["price_category"] == "MID_RANGE"
        assert item["target_gender"] == "Men"
        assert item["target_age_group"] == "Adult_25_44"
        assert item["unit_price_usd"] == 99.0
        assert item["product_description"].startswith("Description ")

    # Strict exclusion rules enforced
    for forbidden in ("PRD-SHOE-1", "PRD-EXCL-30M", "PRD-EXCL-CART", "PRD-EXCL-90D"):
        assert forbidden not in returned_ids

    # Post-purchase 1.8x complementary boost puts PRD-CHINO-1 (#1) ahead of dampened 0.3x same-subcat PRD-SHOE-2 (#2)
    assert result.items[0]["product_id"] == "PRD-CHINO-1"
    assert result.items[0]["rank_delta"] == 5  # moved from rank #6 -> #1
    assert result.items[0]["is_new"] is False
    assert result.items[1]["product_id"] == "PRD-SHOE-2"
    assert result.items[1]["rank_delta"] == -1  # moved from rank #1 -> #2

    # Post-purchase skips purchased subcategory bestsellers in Tier 2, cascading directly to related subcategory
    tier2_items = [item for item in result.items if item["provenance_tier"] == "SUBCAT_SIM_BESTSELLER"]
    assert [item["product_id"] for item in tier2_items] == ["PRD-CHINO-2", "PRD-CHINO-3"]

    # Tier 3 prioritizes interacted category before similar categories
    tier3_items = [item for item in result.items if item["provenance_tier"] == "CAT_SIM_BESTSELLER"]
    assert [item["product_id"] for item in tier3_items] == ["PRD-BOOT-1", "PRD-SHIRT-1", "PRD-SHIRT-2"]

    # Newly introduced items carry is_new=True
    assert result.items[2]["is_new"] is True
    assert result.items[2]["rank_delta"] is None

    # All 4 provenance tiers present across the 10-item carousel
    tiers = {item["provenance_tier"] for item in result.items}
    assert tiers == {
        "P2P_LGBM",
        "SUBCAT_SIM_BESTSELLER",
        "CAT_SIM_BESTSELLER",
        "DEMOGRAPHIC_GLOBAL_BESTSELLER",
    }


def test_tier2_prioritizes_interacted_subcategory_bestsellers_before_similar_subcategories(
    cascade_lookup_fixtures: dict[str, Any],
) -> None:
    """Verify non-purchase Tier 2 serves interacted-subcategory bestsellers first, then cascades to similar ones."""
    recent_events = [
        {
            "event_id": "evt-click-1",
            "product_id": "PRD-SHOE-1",
            "product_name": "Oxford Shoes",
            "category": "Men_Footwear",
            "subcategory": "Men_Dress_Shoes",
            "event_type": "PRODUCT_CLICK",
            "event_points": 15.0,
        }
    ]
    result = build_top_10_carousel(
        recent_events=recent_events,
        lookups=CarouselLookupTables(
            p2p_candidates={},
            subcat_sim_lookup=cascade_lookup_fixtures["subcat"],
            cat_sim_lookup=cascade_lookup_fixtures["cat"],
            bestsellers_lookup=cascade_lookup_fixtures["bestsellers"],
        ),
        exclusions=CarouselExclusionSets(excluded_30m={"PRD-SHOE-1"}),
        snapshot=CarouselSnapshotContext(previous_rank_map={}, previous_version=0),
    )

    tier2_items = [item for item in result.items if item["provenance_tier"] == "SUBCAT_SIM_BESTSELLER"]
    assert [item["product_id"] for item in tier2_items] == [
        "PRD-SHOE-BS1",
        "PRD-SHOE-BS2",
        "PRD-CHINO-2",
        "PRD-CHINO-3",
    ]
    assert tier2_items[0]["explanation"] == "Top bestseller in Men_Dress_Shoes"
    assert tier2_items[1]["explanation"] == "Top bestseller in Men_Dress_Shoes"
    assert tier2_items[2]["explanation"] == "Top bestseller in related Men_Chinos_Trousers"

    tier3_items = [item for item in result.items if item["provenance_tier"] == "CAT_SIM_BESTSELLER"]
    assert [item["product_id"] for item in tier3_items] == ["PRD-BOOT-1", "PRD-SHIRT-1", "PRD-SHIRT-2"]
    assert tier3_items[0]["explanation"] == "Popular in Men_Footwear"
    assert tier3_items[1]["explanation"] == "Popular in related department Men_Apparel"
