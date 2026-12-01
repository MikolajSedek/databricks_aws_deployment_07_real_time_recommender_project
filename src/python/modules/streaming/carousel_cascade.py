"""Pure 4-tier candidate cascade, rank-delta diffing, lookup builders, and 30m/cart/wishlist/90d exclusions."""

from __future__ import annotations

import dataclasses
from typing import Any

from loguru import logger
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
DEFAULT_FALLBACK_RANK_ORDER: int = 999  # Default sort rank when rank_order is omitted from similarity rows
DEFAULT_EVENT_POINTS: float = 15.0  # Fallback event point weight for unrecognized event types


@dataclasses.dataclass(frozen=True)
class CarouselLookupTables:
    """In-memory Stage-2 P2P, taxonomy similarity, and bestseller tables used by the 4-tier cascade."""

    p2p_candidates: dict[str, list[dict[str, Any]]]
    subcat_sim_lookup: dict[str, list[tuple[str, float]]]
    cat_sim_lookup: dict[str, list[tuple[str, float]]]
    bestsellers_lookup: dict[str, list[dict[str, Any]]]


@dataclasses.dataclass(frozen=True)
class CarouselExclusionSets:
    """Active 30m interaction, cart/wishlist, and 90d purchase exclusion product ID sets."""

    excluded_30m: set[str] = dataclasses.field(default_factory=set)
    excluded_cart_wishlist: set[str] = dataclasses.field(default_factory=set)
    excluded_90d_purchased: set[str] = dataclasses.field(default_factory=set)

    @property
    def all_excluded(self) -> set[str]:
        """Return union of all three active exclusion sets."""
        return self.excluded_30m | self.excluded_cart_wishlist | self.excluded_90d_purchased


@dataclasses.dataclass(frozen=True)
class CarouselSnapshotContext:
    """Prior snapshot metadata, target carousel capacity, and optional demographic cohort key."""

    previous_rank_map: dict[str, int] = dataclasses.field(default_factory=dict)
    previous_version: int = 0
    carousel_size: int = CAROUSEL_SIZE
    user_demographic_key: str | None = None

    @property
    def has_prior_snapshot(self) -> bool:
        """Return True when a prior non-empty carousel snapshot exists for rank-delta diffing."""
        return self.previous_version > 0 and bool(self.previous_rank_map)


@dataclass(frozen=True)
class CarouselScoringConfig:
    """Validated score multipliers and floors governing P2P blending and taxonomy fallbacks."""

    min_base_sim: float = DEFAULT_MIN_BASE_SIM
    same_subcat_penalty: float = DEFAULT_SAME_SUBCAT_PURCHASE_PENALTY
    comp_boost: float = DEFAULT_COMPLEMENTARY_PURCHASE_BOOST
    same_subcat_weight: float = DEFAULT_SAME_SUBCAT_WEIGHT
    same_cat_weight: float = DEFAULT_SAME_CAT_WEIGHT
    global_weight: float = DEFAULT_GLOBAL_BESTSELLER_WEIGHT
    min_sim_floor: float = DEFAULT_MIN_SIMILARITY_FLOOR


_DEFAULT_SCORING = CarouselScoringConfig()


@dataclasses.dataclass(frozen=True)
class _AnchorEventContext:
    """Precomputed recency-weighted metadata for one anchor event during Tier-1 P2P blending."""

    anchor_pid: str
    anchor_subcat: str
    is_purchase: bool
    recency_weight: float
    anchor_label: Any


@dataclasses.dataclass(frozen=True)
class _TaxonomyFillSpec:
    """Bucket key prefix, provenance tier tag, and score floor for taxonomy bestseller fill."""

    bucket_prefix: str
    provenance_tier: str
    min_sim_floor: float = DEFAULT_MIN_SIMILARITY_FLOOR


class _P2PBlendState:
    """Mutable accumulator tracking blended P2P scores, metadata, and top provenance reason per candidate."""

    def __init__(self) -> None:
        """Initialize empty blended score and provenance lookup maps."""
        self.blended_scores: dict[str, float] = {}
        self.candidate_meta: dict[str, dict[str, Any]] = {}
        self.anchor_reason: dict[str, tuple[float, str]] = {}

    def record(
        self,
        cand_pid: str,
        cand: dict[str, Any],
        contribution: float,
        reason: str,
    ) -> None:
        """Accumulate candidate contribution and retain the highest-weight provenance explanation."""
        self.blended_scores[cand_pid] = self.blended_scores.get(cand_pid, 0.0) + contribution
        self.candidate_meta[cand_pid] = cand
        prev_best = self.anchor_reason.get(cand_pid)
        if prev_best is None or contribution > prev_best[0]:
            self.anchor_reason[cand_pid] = (contribution, reason)


def _build_taxonomy_similarity_lookup(
    rows: list[dict[str, Any]],
    anchor_key: str,
    candidate_key: str,
) -> dict[str, list[tuple[str, float]]]:
    """Group sorted taxonomy similarity rows into `anchor -> [(candidate, score), ...]`."""
    lookup: dict[str, list[tuple[str, float]]] = {}
    for row in sorted(rows, key=lambda r: int(r.get("rank_order", DEFAULT_FALLBACK_RANK_ORDER))):
        lookup.setdefault(str(row[anchor_key]), []).append((str(row[candidate_key]), float(row["similarity_score"])))
    return lookup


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
    subcat_lookup = _build_taxonomy_similarity_lookup(subcat_rows, "anchor_subcategory", "candidate_subcategory")
    cat_lookup = _build_taxonomy_similarity_lookup(cat_rows, "anchor_category", "candidate_category")

    bestsellers_lookup: dict[str, list[dict[str, Any]]] = {"__GLOBAL__": []}
    sorted_bestsellers = sorted(
        bestseller_rows,
        key=lambda r: (-float(r.get("bestseller_score", 0.0)), str(r["product_id"])),
    )
    for row in sorted_bestsellers:
        bestsellers_lookup.setdefault(f"subcat:{row['subcategory']}", []).append(row)
        bestsellers_lookup.setdefault(f"cat:{row['category']}", []).append(row)
        demo_key = f"demo:{row.get('target_gender', 'UNISEX')}|{row.get('target_age_group', 'ALL_ADULT')}"
        bestsellers_lookup.setdefault(demo_key, []).append(row)
        bestsellers_lookup["__GLOBAL__"].append(row)

    logger.debug(
        "Built compact cascade fallback lookups: subcat_keys={}, cat_keys={}, bestseller_buckets={}, global_skus={}.",
        len(subcat_lookup),
        len(cat_lookup),
        len(bestsellers_lookup),
        len(bestsellers_lookup["__GLOBAL__"]),
    )
    return subcat_lookup, cat_lookup, bestsellers_lookup


@dataclass(frozen=True)
class CarouselBuildResult:
    """Immutable 10-item ordered recommendation carousel with server-computed rank deltas."""

    carousel_version: int
    items: tuple[dict[str, Any], ...]
    next_rank_map: dict[str, int]
    excluded_counts: dict[str, int]


class _CarouselAccumulator:
    """Bounded, deduplicating accumulator collecting candidates across the 4-tier cascade."""

    def __init__(self, carousel_size: int, excluded_ids: set[str]) -> None:
        """Initialize the accumulator with target capacity and forbidden product IDs."""
        self._carousel_size = carousel_size
        self._excluded_ids = excluded_ids
        self._selected_ids: set[str] = set()
        self.selected: list[tuple[dict[str, Any], float, str, str]] = []

    def is_full(self) -> bool:
        """Return True once the carousel has reached target capacity."""
        return len(self.selected) >= self._carousel_size

    def try_add(self, cand: dict[str, Any], score: float, tier: str, reason: str) -> None:
        """Append a non-excluded, deduplicated candidate when capacity remains."""
        pid = str(cand.get("product_id", ""))
        if not pid or pid in self._excluded_ids or pid in self._selected_ids or self.is_full():
            return
        self._selected_ids.add(pid)
        self.selected.append((cand, score, tier, reason))


def _make_carousel_entry(
    rank: int,
    selected: tuple[dict[str, Any], float, str, str],
    snapshot: CarouselSnapshotContext,
) -> dict[str, Any]:
    """Assemble a single ordered carousel item with deterministic server-computed rank delta."""
    candidate, score, provenance_tier, explanation = selected
    product_id = str(candidate["product_id"])
    if not snapshot.has_prior_snapshot:
        is_new = False
        rank_delta: int | None = None
    elif product_id not in snapshot.previous_rank_map:
        is_new = True
        rank_delta = None
    else:
        is_new = False
        rank_delta = int(snapshot.previous_rank_map[product_id]) - int(rank)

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
    cand: dict[str, Any],
    anchor: _AnchorEventContext,
    scoring: CarouselScoringConfig = _DEFAULT_SCORING,
) -> tuple[float, bool]:
    """Compute single candidate score contribution and complementary status relative to an anchor event."""
    base_sim = max(scoring.min_base_sim, float(cand.get("score", 0.0)))
    cand_subcat = str(cand.get("subcategory", ""))
    comp_flag = float(cand.get("complementary_flag", 0.0)) > 0.0

    multiplier = 1.0
    if anchor.is_purchase:
        if cand_subcat == anchor.anchor_subcat:
            multiplier = scoring.same_subcat_penalty
        elif comp_flag:
            multiplier = scoring.comp_boost

    contribution = anchor.recency_weight * base_sim * multiplier
    return contribution, comp_flag


def _build_anchor_event_context(
    evt: dict[str, Any],
    recency_idx: int,
    recency_decay: float,
) -> _AnchorEventContext:
    """Build recency-weighted anchor event metadata for Tier-1 P2P candidate accumulation."""
    anchor_pid = str(evt.get("product_id", ""))
    evt_type = str(evt.get("event_type", "PRODUCT_CLICK"))
    evt_points = float(evt.get("event_points") or EVENT_POINTS.get(evt_type, DEFAULT_EVENT_POINTS))
    return _AnchorEventContext(
        anchor_pid=anchor_pid,
        anchor_subcat=str(evt.get("subcategory", "")),
        is_purchase=(evt_type == "PRODUCT_PURCHASED"),
        recency_weight=evt_points * (recency_decay**recency_idx),
        anchor_label=evt.get("product_name") or anchor_pid,
    )


def _accumulate_anchor_p2p_candidates(
    anchor: _AnchorEventContext,
    p2p_candidates: dict[str, list[dict[str, Any]]],
    excluded_ids: set[str],
    state: _P2PBlendState,
) -> None:
    """Accumulate P2P candidate scores and top provenance reasons contributed by a single anchor event."""
    for cand in p2p_candidates.get(anchor.anchor_pid, []):
        cand_pid = str(cand.get("product_id", ""))
        if not cand_pid or cand_pid in excluded_ids:
            continue

        contribution, comp_flag = _calculate_neighbor_contribution(cand, anchor)
        verb = "Complement to purchase" if (anchor.is_purchase and comp_flag) else "Similar to recent interaction"
        state.record(cand_pid, cand, contribution, f"{verb} ({anchor.anchor_label})")


def _collect_tier1_p2p_candidates(
    recent_events: list[dict[str, Any]],
    p2p_candidates: dict[str, list[dict[str, Any]]],
    excluded_ids: set[str],
    max_anchors: int = DEFAULT_MAX_ANCHOR_EVENTS,
    recency_decay: float = DEFAULT_RECENCY_DECAY,
) -> list[tuple[float, dict[str, Any], str]]:
    """Blend Stage-2 P2P candidates across the user's last 5 events with post-purchase cross-sell boost."""
    state = _P2PBlendState()
    for recency_idx, evt in enumerate(recent_events[:max_anchors]):
        anchor = _build_anchor_event_context(evt, recency_idx=recency_idx, recency_decay=recency_decay)
        _accumulate_anchor_p2p_candidates(anchor, p2p_candidates, excluded_ids, state)

    ranked = sorted(state.blended_scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return [(score, state.candidate_meta[pid], state.anchor_reason[pid][1]) for pid, score in ranked]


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


def _fill_taxonomy_bestsellers(
    accumulator: _CarouselAccumulator,
    targets: list[tuple[str, float, str]],
    bestsellers_lookup: dict[str, list[dict[str, Any]]],
    spec: _TaxonomyFillSpec,
) -> None:
    """Fill remaining carousel slots from deduplicated taxonomy bestseller buckets."""
    seen_buckets: set[str] = set()
    for bucket_name, bucket_weight, reason in targets:
        if bucket_name in seen_buckets:
            continue
        seen_buckets.add(bucket_name)
        weight_factor = max(spec.min_sim_floor, bucket_weight)
        for prod in bestsellers_lookup.get(f"{spec.bucket_prefix}:{bucket_name}", []):
            bs_score = float(prod.get("bestseller_score", 1.0)) * weight_factor
            accumulator.try_add(prod, bs_score, spec.provenance_tier, reason)
            if accumulator.is_full():
                return


def _fill_tier2_subcat(
    accumulator: _CarouselAccumulator,
    anchor_subcats: list[str],
    lookups: CarouselLookupTables,
    *,
    latest_was_purchase: bool,
    scoring: CarouselScoringConfig = _DEFAULT_SCORING,
) -> None:
    """Fill remaining slots using interacted-subcategory bestsellers first, then similar subcategories.

    When the latest event is `PRODUCT_PURCHASED`, skips the purchased subcategory so post-purchase
    recommendations cascade directly to complementary/similar subcategories.
    """
    target_subcats: list[tuple[str, float, str]] = []
    if not latest_was_purchase:
        for anchor_sc in anchor_subcats:
            target_subcats.append((anchor_sc, scoring.same_subcat_weight, f"Top bestseller in {anchor_sc}"))
    for anchor_sc in anchor_subcats:
        for sim_sc, sim_score in lookups.subcat_sim_lookup.get(anchor_sc, []):
            target_subcats.append((sim_sc, float(sim_score), f"Top bestseller in related {sim_sc}"))

    _fill_taxonomy_bestsellers(
        accumulator,
        target_subcats,
        lookups.bestsellers_lookup,
        _TaxonomyFillSpec(
            bucket_prefix="subcat",
            provenance_tier="SUBCAT_SIM_BESTSELLER",
            min_sim_floor=scoring.min_sim_floor,
        ),
    )


def _fill_tier3_cat(
    accumulator: _CarouselAccumulator,
    anchor_cats: list[str],
    lookups: CarouselLookupTables,
    scoring: CarouselScoringConfig = _DEFAULT_SCORING,
) -> None:
    """Fill remaining slots using interacted-category bestsellers first, then similar categories."""
    target_cats: list[tuple[str, float, str]] = [
        (anchor_cat, scoring.same_cat_weight, f"Popular in {anchor_cat}") for anchor_cat in anchor_cats
    ]
    for anchor_cat in anchor_cats:
        for sim_cat, sim_score in lookups.cat_sim_lookup.get(anchor_cat, []):
            target_cats.append((sim_cat, float(sim_score), f"Popular in related department {sim_cat}"))

    _fill_taxonomy_bestsellers(
        accumulator,
        target_cats,
        lookups.bestsellers_lookup,
        _TaxonomyFillSpec(
            bucket_prefix="cat",
            provenance_tier="CAT_SIM_BESTSELLER",
            min_sim_floor=scoring.min_sim_floor,
        ),
    )


def _fill_tier4_global(
    accumulator: _CarouselAccumulator,
    bestsellers_lookup: dict[str, list[dict[str, Any]]],
    user_demographic_key: str | None,
    global_weight: float = DEFAULT_GLOBAL_BESTSELLER_WEIGHT,
) -> None:
    """Fill remaining slots using Tier 4 Demographic cohort and Global bestsellers."""
    fallback_keys = [k for k in (f"demo:{user_demographic_key}" if user_demographic_key else None, "__GLOBAL__") if k]
    for key in fallback_keys:
        for prod in bestsellers_lookup.get(key, []):
            bs_score = float(prod.get("bestseller_score", 1.0)) * global_weight
            accumulator.try_add(prod, bs_score, "DEMOGRAPHIC_GLOBAL_BESTSELLER", "Trending demographic bestseller")
            if accumulator.is_full():
                return


def _finalize_carousel_entries(
    selected_tuples: list[tuple[dict[str, Any], float, str, str]],
    snapshot: CarouselSnapshotContext,
) -> tuple[tuple[dict[str, Any], ...], dict[str, int]]:
    """Build ordered carousel items with rank deltas and compute the next rank lookup map."""
    built_items: list[dict[str, Any]] = []
    next_rank_map: dict[str, int] = {}

    for rank_idx, selected in enumerate(selected_tuples, start=1):
        entry = _make_carousel_entry(rank_idx, selected, snapshot)
        built_items.append(entry)
        next_rank_map[entry["product_id"]] = rank_idx

    return tuple(built_items), next_rank_map


def build_top_10_carousel(
    recent_events: list[dict[str, Any]],
    lookups: CarouselLookupTables,
    exclusions: CarouselExclusionSets,
    snapshot: CarouselSnapshotContext | None = None,
) -> CarouselBuildResult:
    """Execute 4-tier fallback cascade (P2P -> Subcat -> Cat -> Global) and compute NEW/rank_delta metadata."""
    snap = snapshot or CarouselSnapshotContext()
    excluded_ids = exclusions.all_excluded
    accumulator = _CarouselAccumulator(carousel_size=snap.carousel_size, excluded_ids=excluded_ids)

    # Tier 1: Blended Stage-2 Product-to-Product (LGBMRanker) similarity candidates
    for score, cand, reason in _collect_tier1_p2p_candidates(recent_events, lookups.p2p_candidates, excluded_ids):
        accumulator.try_add(cand, score, "P2P_LGBM", reason)
        if accumulator.is_full():
            break

    anchor_subcats, anchor_cats, latest_was_purchase = _extract_recent_anchor_taxonomies(recent_events)

    if not accumulator.is_full():
        _fill_tier2_subcat(accumulator, anchor_subcats, lookups, latest_was_purchase=latest_was_purchase)
    if not accumulator.is_full():
        _fill_tier3_cat(accumulator, anchor_cats, lookups)
    if not accumulator.is_full():
        _fill_tier4_global(accumulator, lookups.bestsellers_lookup, snap.user_demographic_key)

    built_items, next_rank_map = _finalize_carousel_entries(accumulator.selected, snap)
    return CarouselBuildResult(
        carousel_version=int(snap.previous_version) + 1,
        items=built_items,
        next_rank_map=next_rank_map,
        excluded_counts={
            "excluded_30m": len(exclusions.excluded_30m),
            "excluded_cart_wishlist": len(exclusions.excluded_cart_wishlist),
            "excluded_90d_purchased": len(exclusions.excluded_90d_purchased),
        },
    )
