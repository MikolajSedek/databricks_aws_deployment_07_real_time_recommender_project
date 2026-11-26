"""Pure 4-tier candidate cascade, rank-delta diffing, lookup builders, and 30m/cart/wishlist/90d exclusions."""

from __future__ import annotations

from typing import Any

from pydantic.dataclasses import dataclass

from src.python.modules.utils.config import CAROUSEL_SIZE, EVENT_POINTS, classify_price_category

# Cascade default constants with explanatory rationale
DEFAULT_MAX_ANCHOR_EVENTS: int = 5  # Number of recent user events evaluated for anchor retrieval
DEFAULT_RECENCY_DECAY: float = 0.85  # Exponential decay multiplier per recency event step (0.85^step)
DEFAULT_SAME_SUBCAT_PURCHASE_PENALTY: float = 0.30  # Score dampener for same-subcat items after purchase
DEFAULT_COMPLEMENTARY_PURCHASE_BOOST: float = 1.80  # Score booster for complementary outfit items after purchase
DEFAULT_MIN_BASE_SIM: float = 0.01  # Floor for baseline candidate similarity score
DEFAULT_SAME_SUBCAT_WEIGHT: float = 0.85  # Weight multiplier for direct subcategory bestsellers
DEFAULT_SAME_CAT_WEIGHT: float = 0.75  # Weight multiplier for department/category bestsellers
DEFAULT_GLOBAL_BESTSELLER_WEIGHT: float = 0.50  # Weight multiplier for demographic/global fallback bestsellers
DEFAULT_MIN_SIMILARITY_FLOOR: float = 0.10  # Floor multiplier applied to similarity lookup weights


def build_fallback_lookups_from_rows(
    subcat_rows: list[dict[str, Any]],
    cat_rows: list[dict[str, Any]],
    bestseller_rows: list[dict[str, Any]],
) -> tuple[
    dict[str, list[tuple[str, float]]],
    dict[str, list[tuple[str, float]]],
    dict[str, list[dict[str, Any]]],
]:
    """Convert similarity and bestseller rows into compact in-memory lookup dictionaries for cascade serving."""
    subcat_lookup: dict[str, list[tuple[str, float]]] = {}
    for row in sorted(subcat_rows, key=lambda r: int(r.get("rank_order", 999))):
        subcat_lookup.setdefault(str(row["anchor_subcategory"]), []).append(
            (str(row["candidate_subcategory"]), float(row["similarity_score"]))
        )

    cat_lookup: dict[str, list[tuple[str, float]]] = {}
    for row in sorted(cat_rows, key=lambda r: int(r.get("rank_order", 999))):
        cat_lookup.setdefault(str(row["anchor_category"]), []).append(
            (str(row["candidate_category"]), float(row["similarity_score"]))
        )

    bestsellers_lookup: dict[str, list[dict[str, Any]]] = {"__GLOBAL__": []}
    for row in sorted(bestseller_rows, key=lambda r: (-float(r.get("bestseller_score", 0.0)), str(r["product_id"]))):
        bestsellers_lookup.setdefault(f"subcat:{row['subcategory']}", []).append(row)
        bestsellers_lookup.setdefault(f"cat:{row['category']}", []).append(row)
        demo_key = f"demo:{row.get('target_gender', 'UNISEX')}|{row.get('target_age_group', 'ALL_ADULT')}"
        bestsellers_lookup.setdefault(demo_key, []).append(row)
        bestsellers_lookup["__GLOBAL__"].append(row)

    return subcat_lookup, cat_lookup, bestsellers_lookup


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

    unit_price = round(float(candidate.get("unit_price_usd", 0.0)), 2)
    price_category = str(candidate.get("price_category") or classify_price_category(unit_price))

    return {
        "rank": int(rank),
        "product_id": product_id,
        "product_name": str(candidate.get("product_name", product_id)),
        "brand": str(candidate.get("brand", "")),
        "product_description": str(candidate.get("product_description", "")),
        "category": str(candidate.get("category", "")),
        "subcategory": str(candidate.get("subcategory", "")),
        "target_gender": str(candidate.get("target_gender", "UNISEX")),
        "target_age_group": str(candidate.get("target_age_group", "ALL_ADULT")),
        "unit_price_usd": unit_price,
        "price_category": price_category,
        "image_volume_path": str(candidate.get("image_volume_path", "")),
        "score": round(float(score), 4),
        "provenance_tier": provenance_tier,
        "explanation": explanation,
        "is_new": is_new,
        "rank_delta": rank_delta,
    }


def _calculate_neighbor_contribution(
    *,
    cand: dict[str, Any],
    anchor_subcat: str,
    is_purchase: bool,
    recency_weight: float,
    min_base_sim: float = DEFAULT_MIN_BASE_SIM,
    same_subcat_penalty: float = DEFAULT_SAME_SUBCAT_PURCHASE_PENALTY,
    comp_boost: float = DEFAULT_COMPLEMENTARY_PURCHASE_BOOST,
) -> tuple[float, bool]:
    """Compute single candidate score contribution and complementary status relative to an anchor event."""
    base_sim = max(min_base_sim, float(cand.get("score", 0.0)))
    cand_subcat = str(cand.get("subcategory", ""))
    comp_flag = float(cand.get("complementary_flag", 0.0)) > 0.0

    multiplier = 1.0
    if is_purchase:
        if cand_subcat == anchor_subcat:
            multiplier = same_subcat_penalty
        elif comp_flag:
            multiplier = comp_boost

    contribution = recency_weight * base_sim * multiplier
    return contribution, comp_flag


def _collect_tier1_p2p_candidates(
    recent_events: list[dict[str, Any]],
    p2p_candidates: dict[str, list[dict[str, Any]]],
    excluded_ids: set[str],
    max_anchors: int = DEFAULT_MAX_ANCHOR_EVENTS,
    recency_decay: float = DEFAULT_RECENCY_DECAY,
) -> list[tuple[float, dict[str, Any], str]]:
    """Blend Stage-2 P2P candidates across the user's last 5 events with post-purchase cross-sell boost."""
    blended_scores: dict[str, float] = {}
    candidate_meta: dict[str, dict[str, Any]] = {}
    anchor_reason: dict[str, tuple[float, str]] = {}

    for recency_idx, evt in enumerate(recent_events[:max_anchors]):
        anchor_pid = str(evt.get("product_id", ""))
        anchor_subcat = str(evt.get("subcategory", ""))
        evt_type = str(evt.get("event_type", "PRODUCT_CLICK"))
        evt_points = float(evt.get("event_points") or EVENT_POINTS.get(evt_type, 15.0))
        recency_weight = evt_points * (recency_decay**recency_idx)
        is_purchase = evt_type == "PRODUCT_PURCHASED"

        for cand in p2p_candidates.get(anchor_pid, []):
            cand_pid = str(cand.get("product_id", ""))
            if not cand_pid or cand_pid in excluded_ids:
                continue

            contribution, comp_flag = _calculate_neighbor_contribution(
                cand=cand,
                anchor_subcat=anchor_subcat,
                is_purchase=is_purchase,
                recency_weight=recency_weight,
            )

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


def _extract_recent_anchor_taxonomies(
    recent_events: list[dict[str, Any]],
    max_anchors: int = DEFAULT_MAX_ANCHOR_EVENTS,
) -> tuple[list[str], list[str], bool]:
    """Extract unique ordered anchor subcategories, categories, and purchase state from recent events."""
    anchor_subcats: list[str] = []
    anchor_cats: list[str] = []
    latest_was_purchase = bool(recent_events and recent_events[0].get("event_type") == "PRODUCT_PURCHASED")
    for evt in recent_events[:max_anchors]:
        sc = str(evt.get("subcategory", ""))
        cat = str(evt.get("category", ""))
        if sc and sc not in anchor_subcats:
            anchor_subcats.append(sc)
        if cat and cat not in anchor_cats:
            anchor_cats.append(cat)
    return anchor_subcats, anchor_cats, latest_was_purchase


def _fill_tier2_subcat(
    *,
    try_add_fn: Any,
    is_full_fn: Any,
    anchor_subcats: list[str],
    subcat_sim_lookup: dict[str, list[tuple[str, float]]],
    bestsellers_lookup: dict[str, list[dict[str, Any]]],
    latest_was_purchase: bool,
    same_subcat_weight: float = DEFAULT_SAME_SUBCAT_WEIGHT,
    min_sim_floor: float = DEFAULT_MIN_SIMILARITY_FLOOR,
) -> None:
    """Fill remaining slots using Tier 2 Subcategory similarity bestsellers."""
    target_subcats: list[tuple[str, float, str]] = []
    for anchor_sc in anchor_subcats:
        for sim_sc, sim_score in subcat_sim_lookup.get(anchor_sc, []):
            target_subcats.append((sim_sc, float(sim_score), f"Top bestseller in related {sim_sc}"))
        if not latest_was_purchase:
            target_subcats.append((anchor_sc, same_subcat_weight, f"Top bestseller in {anchor_sc}"))

    seen_subcats: set[str] = set()
    for sc_name, sc_weight, reason in target_subcats:
        if sc_name in seen_subcats:
            continue
        seen_subcats.add(sc_name)
        for prod in bestsellers_lookup.get(f"subcat:{sc_name}", []):
            bs_score = float(prod.get("bestseller_score", 1.0)) * max(min_sim_floor, sc_weight)
            try_add_fn(prod, bs_score, "SUBCAT_SIM_BESTSELLER", reason)
            if is_full_fn():
                return


def _fill_tier3_cat(
    *,
    try_add_fn: Any,
    is_full_fn: Any,
    anchor_cats: list[str],
    cat_sim_lookup: dict[str, list[tuple[str, float]]],
    bestsellers_lookup: dict[str, list[dict[str, Any]]],
    same_cat_weight: float = DEFAULT_SAME_CAT_WEIGHT,
    min_sim_floor: float = DEFAULT_MIN_SIMILARITY_FLOOR,
) -> None:
    """Fill remaining slots using Tier 3 Category similarity bestsellers."""
    target_cats: list[tuple[str, float, str]] = []
    for anchor_cat in anchor_cats:
        for sim_cat, sim_score in cat_sim_lookup.get(anchor_cat, []):
            target_cats.append((sim_cat, float(sim_score), f"Popular in related department {sim_cat}"))
        target_cats.append((anchor_cat, same_cat_weight, f"Popular in {anchor_cat}"))

    seen_cats: set[str] = set()
    for cat_name, cat_weight, reason in target_cats:
        if cat_name in seen_cats:
            continue
        seen_cats.add(cat_name)
        for prod in bestsellers_lookup.get(f"cat:{cat_name}", []):
            bs_score = float(prod.get("bestseller_score", 1.0)) * max(min_sim_floor, cat_weight)
            try_add_fn(prod, bs_score, "CAT_SIM_BESTSELLER", reason)
            if is_full_fn():
                return


def _fill_tier4_global(
    *,
    try_add_fn: Any,
    is_full_fn: Any,
    bestsellers_lookup: dict[str, list[dict[str, Any]]],
    user_demographic_key: str | None,
    global_weight: float = DEFAULT_GLOBAL_BESTSELLER_WEIGHT,
) -> None:
    """Fill remaining slots using Tier 4 Demographic cohort and Global bestsellers."""
    fallback_keys = [k for k in (f"demo:{user_demographic_key}" if user_demographic_key else None, "__GLOBAL__") if k]
    for key in fallback_keys:
        for prod in bestsellers_lookup.get(key, []):
            bs_score = float(prod.get("bestseller_score", 1.0)) * global_weight
            try_add_fn(prod, bs_score, "DEMOGRAPHIC_GLOBAL_BESTSELLER", "Trending demographic bestseller")
            if is_full_fn():
                return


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

    def _is_full() -> bool:
        """Check whether the carousel capacity has been reached."""
        return len(selected_tuples) >= carousel_size

    def _try_add(cand: dict[str, Any], score: float, tier: str, reason: str) -> None:
        """Append a non-excluded, deduplicated candidate up to `carousel_size`."""
        pid = str(cand.get("product_id", ""))
        if not pid or pid in excluded_ids or pid in selected_ids or _is_full():
            return
        selected_ids.add(pid)
        selected_tuples.append((cand, score, tier, reason))

    # Tier 1: Blended Stage-2 Product-to-Product (LGBMRanker) similarity candidates
    for score, cand, reason in _collect_tier1_p2p_candidates(recent_events, p2p_candidates, excluded_ids):
        _try_add(cand, score, "P2P_LGBM", reason)
        if len(selected_tuples) >= carousel_size:
            break

    anchor_subcats, anchor_cats, latest_was_purchase = _extract_recent_anchor_taxonomies(recent_events)

    # Tier 2: Subcategory similarity -> Bestsellers
    if not _is_full():
        _fill_tier2_subcat(
            try_add_fn=_try_add,
            is_full_fn=_is_full,
            anchor_subcats=anchor_subcats,
            subcat_sim_lookup=subcat_sim_lookup,
            bestsellers_lookup=bestsellers_lookup,
            latest_was_purchase=latest_was_purchase,
        )

    # Tier 3: Category similarity -> Bestsellers
    if not _is_full():
        _fill_tier3_cat(
            try_add_fn=_try_add,
            is_full_fn=_is_full,
            anchor_cats=anchor_cats,
            cat_sim_lookup=cat_sim_lookup,
            bestsellers_lookup=bestsellers_lookup,
        )

    # Tier 4: Demographic Cohort & Global Bestsellers guarantee
    if not _is_full():
        _fill_tier4_global(
            try_add_fn=_try_add,
            is_full_fn=_is_full,
            bestsellers_lookup=bestsellers_lookup,
            user_demographic_key=user_demographic_key,
        )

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
