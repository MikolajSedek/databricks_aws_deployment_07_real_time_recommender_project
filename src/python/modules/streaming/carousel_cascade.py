"""Pure 4-tier candidate cascade, rank-delta diffing, and 30m/cart/wishlist/90d exclusion engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.python.modules.utils.config import CAROUSEL_SIZE, EVENT_POINTS


@dataclass(frozen=True)
class CarouselBuildResult:
    """Immutable 10-item ordered recommendation carousel with server-computed rank deltas."""

    carousel_version: int
    items: tuple[dict[str, Any], ...]
    next_rank_map: dict[str, int]
    excluded_counts: dict[str, int]


def _make_carousel_entry(
    *,
    rank: int,
    candidate: dict[str, Any],
    score: float,
    provenance_tier: str,
    explanation: str,
    previous_rank_map: dict[str, int],
    has_prior_snapshot: bool,
) -> dict[str, Any]:
    """Assemble a single ordered carousel item with deterministic server-computed rank delta."""
    product_id = str(candidate["product_id"])
    if not has_prior_snapshot:
        is_new = False
        rank_delta: int | None = None
    elif product_id not in previous_rank_map:
        is_new = True
        rank_delta = None
    else:
        is_new = False
        rank_delta = int(previous_rank_map[product_id]) - int(rank)

    return {
        "rank": int(rank),
        "product_id": product_id,
        "product_name": str(candidate.get("product_name", product_id)),
        "product_description": str(candidate.get("product_description", "")),
        "category": str(candidate.get("category", "")),
        "subcategory": str(candidate.get("subcategory", "")),
        "unit_price_usd": round(float(candidate.get("unit_price_usd", 0.0)), 2),
        "image_volume_path": str(candidate.get("image_volume_path", "")),
        "score": round(float(score), 4),
        "provenance_tier": provenance_tier,
        "explanation": explanation,
        "is_new": is_new,
        "rank_delta": rank_delta,
    }


def _collect_tier1_p2p_candidates(
    recent_events: list[dict[str, Any]],
    p2p_candidates: dict[str, list[dict[str, Any]]],
    excluded_ids: set[str],
) -> list[tuple[float, dict[str, Any], str]]:
    """Blend Stage-2 P2P candidates across the user's last 5 events with post-purchase cross-sell boost."""
    blended_scores: dict[str, float] = {}
    candidate_meta: dict[str, dict[str, Any]] = {}
    anchor_reason: dict[str, tuple[float, str]] = {}

    for recency_idx, evt in enumerate(recent_events[:5]):
        anchor_pid = str(evt.get("product_id", ""))
        anchor_subcat = str(evt.get("subcategory", ""))
        evt_type = str(evt.get("event_type", "PRODUCT_CLICK"))
        evt_points = float(evt.get("event_points") or EVENT_POINTS.get(evt_type, 15.0))
        recency_weight = evt_points * (0.85**recency_idx)
        is_purchase = evt_type == "PRODUCT_PURCHASED"

        neighbors = p2p_candidates.get(anchor_pid, [])
        for cand in neighbors:
            cand_pid = str(cand.get("product_id", ""))
            if not cand_pid or cand_pid in excluded_ids:
                continue

            base_sim = max(0.01, float(cand.get("score", 0.0)))
            cand_subcat = str(cand.get("subcategory", ""))
            comp_flag = float(cand.get("complementary_flag", 0.0)) > 0.0

            multiplier = 1.0
            if is_purchase:
                if cand_subcat == anchor_subcat:
                    multiplier = 0.30
                elif comp_flag:
                    multiplier = 1.80

            contribution = recency_weight * base_sim * multiplier
            blended_scores[cand_pid] = blended_scores.get(cand_pid, 0.0) + contribution
            candidate_meta[cand_pid] = cand

            prev_best = anchor_reason.get(cand_pid)
            if prev_best is None or contribution > prev_best[0]:
                verb = "Complement to purchase" if is_purchase and comp_flag else "Similar to recent interaction"
                anchor_reason[cand_pid] = (
                    contribution,
                    f"{verb} ({evt.get('product_name') or anchor_pid})",
                )

    ranked = sorted(
        blended_scores.items(),
        key=lambda kv: (-kv[1], kv[0]),
    )
    return [(score, candidate_meta[pid], anchor_reason[pid][1]) for pid, score in ranked]


def build_top_10_carousel(
    recent_events: list[dict[str, Any]],
    p2p_candidates: dict[str, list[dict[str, Any]]],
    subcat_sim_lookup: dict[str, list[tuple[str, float]]],
    cat_sim_lookup: dict[str, list[tuple[str, float]]],
    bestsellers_lookup: dict[str, list[dict[str, Any]]],
    excluded_30m: set[str],
    excluded_cart_wishlist: set[str],
    excluded_90d_purchased: set[str],
    previous_rank_map: dict[str, int],
    previous_version: int,
    carousel_size: int = CAROUSEL_SIZE,
    user_demographic_key: str | None = None,
) -> CarouselBuildResult:
    """Execute 4-tier fallback cascade (P2P -> Subcat -> Cat -> Global) and compute NEW/rank_delta metadata."""
    excluded_ids = excluded_30m | excluded_cart_wishlist | excluded_90d_purchased
    selected_ids: set[str] = set()
    selected_tuples: list[tuple[dict[str, Any], float, str, str]] = []

    def _try_add(cand: dict[str, Any], score: float, tier: str, reason: str) -> bool:
        pid = str(cand.get("product_id", ""))
        if not pid or pid in excluded_ids or pid in selected_ids or len(selected_tuples) >= carousel_size:
            return False
        selected_ids.add(pid)
        selected_tuples.append((cand, score, tier, reason))
        return True

    # Tier 1: Blended Stage-2 Product-to-Product (LGBMRanker) similarity candidates
    for score, cand, reason in _collect_tier1_p2p_candidates(recent_events, p2p_candidates, excluded_ids):
        _try_add(cand, score, "P2P_LGBM", reason)
        if len(selected_tuples) >= carousel_size:
            break

    # Collect ordered anchor subcategories and categories from recent events
    anchor_subcats: list[str] = []
    anchor_cats: list[str] = []
    latest_was_purchase = bool(recent_events and recent_events[0].get("event_type") == "PRODUCT_PURCHASED")
    for evt in recent_events[:5]:
        sc = str(evt.get("subcategory", ""))
        cat = str(evt.get("category", ""))
        if sc and sc not in anchor_subcats:
            anchor_subcats.append(sc)
        if cat and cat not in anchor_cats:
            anchor_cats.append(cat)

    # Tier 2: Subcategory-to-Subcategory similarity -> Bestsellers
    if len(selected_tuples) < carousel_size:
        target_subcats: list[tuple[str, float, str]] = []
        for anchor_sc in anchor_subcats:
            for sim_sc, sim_score in subcat_sim_lookup.get(anchor_sc, []):
                target_subcats.append((sim_sc, float(sim_score), f"Top bestseller in related {sim_sc}"))
            if not latest_was_purchase:
                target_subcats.append((anchor_sc, 0.85, f"Top bestseller in {anchor_sc}"))

        seen_subcats: set[str] = set()
        for sc_name, sc_weight, reason in target_subcats:
            if sc_name in seen_subcats:
                continue
            seen_subcats.add(sc_name)
            for prod in bestsellers_lookup.get(f"subcat:{sc_name}", []):
                bs_score = float(prod.get("bestseller_score", 1.0)) * max(0.1, sc_weight)
                _try_add(prod, bs_score, "SUBCAT_SIM_BESTSELLER", reason)
                if len(selected_tuples) >= carousel_size:
                    break
            if len(selected_tuples) >= carousel_size:
                break

    # Tier 3: Category-to-Category similarity -> Bestsellers
    if len(selected_tuples) < carousel_size:
        target_cats: list[tuple[str, float, str]] = []
        for anchor_cat in anchor_cats:
            for sim_cat, sim_score in cat_sim_lookup.get(anchor_cat, []):
                target_cats.append((sim_cat, float(sim_score), f"Popular in related department {sim_cat}"))
            target_cats.append((anchor_cat, 0.75, f"Popular in {anchor_cat}"))

        seen_cats: set[str] = set()
        for cat_name, cat_weight, reason in target_cats:
            if cat_name in seen_cats:
                continue
            seen_cats.add(cat_name)
            for prod in bestsellers_lookup.get(f"cat:{cat_name}", []):
                bs_score = float(prod.get("bestseller_score", 1.0)) * max(0.1, cat_weight)
                _try_add(prod, bs_score, "CAT_SIM_BESTSELLER", reason)
                if len(selected_tuples) >= carousel_size:
                    break
            if len(selected_tuples) >= carousel_size:
                break

    # Tier 4: Demographic Cohort & Global Bestsellers guarantee (always fills remaining slots to 10)
    if len(selected_tuples) < carousel_size:
        fallback_keys = [
            k for k in (f"demo:{user_demographic_key}" if user_demographic_key else None, "__GLOBAL__") if k
        ]
        for key in fallback_keys:
            for prod in bestsellers_lookup.get(key, []):
                bs_score = float(prod.get("bestseller_score", 1.0)) * 0.5
                _try_add(prod, bs_score, "DEMOGRAPHIC_GLOBAL_BESTSELLER", "Trending demographic bestseller")
                if len(selected_tuples) >= carousel_size:
                    break
            if len(selected_tuples) >= carousel_size:
                break

    has_prior_snapshot = previous_version > 0 and bool(previous_rank_map)
    built_items: list[dict[str, Any]] = []
    next_rank_map: dict[str, int] = {}

    for rank_idx, (cand, score, tier, reason) in enumerate(selected_tuples, start=1):
        entry = _make_carousel_entry(
            rank=rank_idx,
            candidate=cand,
            score=score,
            provenance_tier=tier,
            explanation=reason,
            previous_rank_map=previous_rank_map,
            has_prior_snapshot=has_prior_snapshot,
        )
        built_items.append(entry)
        next_rank_map[entry["product_id"]] = rank_idx

    return CarouselBuildResult(
        carousel_version=int(previous_version) + 1,
        items=tuple(built_items),
        next_rank_map=next_rank_map,
        excluded_counts={
            "excluded_30m": len(excluded_30m),
            "excluded_cart_wishlist": len(excluded_cart_wishlist),
            "excluded_90d_purchased": len(excluded_90d_purchased),
        },
    )
