"""Demographic- and persona-aware Markov-chain session simulator for 30d/90d backfill and live Zerobus streaming."""

from __future__ import annotations

import dataclasses
import math
import random
import time
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

from loguru import logger
from pydantic.dataclasses import dataclass

from src.python.modules.utils.progress import iter_with_progress

_CHANNELS: tuple[str, ...] = ("WEB_DESKTOP", "MOBILE_IOS", "MOBILE_ANDROID")
_CHANNEL_WEIGHTS: tuple[float, ...] = (0.38, 0.34, 0.28)
_POST_PURCHASE_CROSS_SELL_PROB: float = 0.48
_PRIMARY_SUBCAT_ROLL_CUTOFF: float = 0.75
_COMPLEMENTARY_SUBCAT_ROLL_CUTOFF: float = 0.95
_SECONDS_PER_DAY: int = 86_400

# Simulation transition probabilities and dwell second defaults with clear rationale
DEFAULT_PROB_SEARCH: float = 0.72  # Probability that user begins session with explicit search
DEFAULT_PROB_ANCHOR_CLICK: float = 0.68  # Probability of clicking on anchor product
DEFAULT_MIN_SAME_SUBCAT_VIEWS: int = 1  # Minimum peer views in same subcategory
DEFAULT_MAX_SAME_SUBCAT_VIEWS: int = 3  # Maximum peer views in same subcategory
DEFAULT_PROB_COMPLEMENTARY_OUTFIT: float = 0.58  # Probability of cross-viewing complementary subcats
DEFAULT_PROB_WISHLIST_THRESHOLD: float = 0.14  # Cumulative probability cutoff for add-to-wishlist
DEFAULT_PROB_CART_THRESHOLD: float = 0.42  # Cumulative probability cutoff for add-to-cart
DEFAULT_PROB_CART_TO_PURCHASE_START: float = 0.45  # Conditional probability of proceeding from cart to checkout
DEFAULT_PROB_PURCHASE_START_TO_FINISH: float = 0.72  # Conditional probability of finalizing checkout


@dataclass(frozen=True)
class HistoricalSimulationConfig:
    """Validated window and sampling settings for historical Markov-chain event backfill."""

    lookback_days: int = 30
    purchase_seed_days: int = 90
    sessions_per_user: int = 12
    seed: int = 42


@dataclass(frozen=True)
class FunnelTransitionProbs:
    """Probabilities governing discovery, view count, and funnel conversion within a session."""

    prob_search: float = DEFAULT_PROB_SEARCH
    prob_click: float = DEFAULT_PROB_ANCHOR_CLICK
    min_same_subcat_views: int = DEFAULT_MIN_SAME_SUBCAT_VIEWS
    max_same_subcat_views: int = DEFAULT_MAX_SAME_SUBCAT_VIEWS
    prob_complementary_outfit: float = DEFAULT_PROB_COMPLEMENTARY_OUTFIT
    wishlist_threshold: float = DEFAULT_PROB_WISHLIST_THRESHOLD
    cart_threshold: float = DEFAULT_PROB_CART_THRESHOLD
    cart_to_checkout_prob: float = DEFAULT_PROB_CART_TO_PURCHASE_START
    checkout_to_finish_prob: float = DEFAULT_PROB_PURCHASE_START_TO_FINISH


@dataclasses.dataclass
class _SessionState:
    """Mutable per-session state shared across discovery, browsing, and funnel helpers."""

    user: dict[str, Any]
    session_id: str
    channel: str
    budget_mult: float
    cursor_ts: datetime
    rng: random.Random
    seen_ids: set[str]
    viewed_products: list[dict[str, Any]]
    probs: FunnelTransitionProbs = dataclasses.field(default_factory=FunnelTransitionProbs)


@dataclasses.dataclass(frozen=True)
class _HistoryContext:
    """Shared read-only context for per-user historical lookback simulation."""

    products_by_subcat: dict[str, list[dict[str, Any]]]
    ref_utc: datetime
    config: HistoricalSimulationConfig
    hours: list[int]
    hour_weights: list[float]
    rng: random.Random


def _index_products_by_subcategory(products: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Group catalog products by subcategory for O(1) session sampling."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for product in products:
        grouped.setdefault(str(product["subcategory"]), []).append(product)
    return grouped


def _diurnal_hour_weights() -> list[float]:
    """Return 24 realistic diurnal e-commerce hourly traffic weights peaking in afternoon/evening."""
    return [
        0.25 + 0.75 * max(0.0, math.sin(((hour - 7) / 24.0) * 2.0 * math.pi)) + (0.35 if 18 <= hour <= 22 else 0.0)
        for hour in range(24)
    ]


def _pick_product_with_budget_affinity(
    candidates: list[dict[str, Any]],
    budget_multiplier: float,
    rng: random.Random,
    exclude_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Sample a product biased toward the shopper's budget sensitivity."""
    pool = [p for p in candidates if not exclude_ids or str(p["product_id"]) not in exclude_ids] or candidates
    median_price = sum(float(p["unit_price_usd"]) for p in pool) / max(1, len(pool))
    target_price = max(10.0, median_price * budget_multiplier)
    weights = [1.0 / (1.0 + abs(float(p["unit_price_usd"]) - target_price) / max(20.0, target_price)) for p in pool]
    return rng.choices(pool, weights=weights, k=1)[0]


def _try_sample_post_purchase_complementary(
    recent_purchased_subcat: str | None,
    products_by_subcat: dict[str, list[dict[str, Any]]],
    rng: random.Random,
) -> str | None:
    """Optionally pivot to a complementary subcategory after a recent purchase."""
    if not recent_purchased_subcat or recent_purchased_subcat not in products_by_subcat:
        return None
    if rng.random() >= _POST_PURCHASE_CROSS_SELL_PROB:
        return None
    sample_prod = products_by_subcat[recent_purchased_subcat][0]
    comp_targets = [s for s in sample_prod.get("complementary_subcategories", []) if s in products_by_subcat]
    return str(rng.choice(comp_targets)) if comp_targets else None


def _sample_session_anchor_subcategory(
    user: dict[str, Any],
    products_by_subcat: dict[str, list[dict[str, Any]]],
    recent_purchased_subcat: str | None,
    rng: random.Random,
) -> str:
    """Select a session's anchor subcategory respecting persona 75/20/5 weights and post-purchase cross-sell."""
    post_purchase_pick = _try_sample_post_purchase_complementary(recent_purchased_subcat, products_by_subcat, rng)
    if post_purchase_pick is not None:
        return post_purchase_pick

    roll = rng.random()
    tier_pools = (
        (roll < _PRIMARY_SUBCAT_ROLL_CUTOFF, user.get("primary_subcategories", [])),
        (roll < _COMPLEMENTARY_SUBCAT_ROLL_CUTOFF, user.get("complementary_subcategories", [])),
        (True, user.get("exploratory_subcategories", [])),
    )
    for is_eligible, raw_pool in tier_pools:
        valid_pool = [s for s in raw_pool if s in products_by_subcat] if is_eligible else []
        if valid_pool:
            return str(rng.choice(valid_pool))
    return str(rng.choice(list(products_by_subcat.keys())))


def _make_event_record(
    session: _SessionState,
    product: dict[str, Any],
    event_type: str,
    *,
    search_query: str = "",
    triggered_by: str = "",
) -> dict[str, Any]:
    """Construct a Bronze `raw_user_events`-conformant event dictionary."""
    event_ts = session.cursor_ts
    utc_ts = event_ts.astimezone(UTC) if event_ts.tzinfo else event_ts.replace(tzinfo=UTC)
    return {
        "event_id": str(uuid.uuid4()),
        "user_id": str(session.user["user_id"]),
        "session_id": session.session_id,
        "product_id": str(product["product_id"]),
        "category": str(product["category"]),
        "subcategory": str(product["subcategory"]),
        "event_type": event_type,
        "search_query": search_query,
        "unit_price_usd": float(product["unit_price_usd"]),
        "device": {
            "channel": session.channel,
            "geo_country": str(session.user.get("geo_country", "US")),
            "triggered_by": triggered_by,
        },
        "event_timestamp_ms": int(utc_ts.timestamp() * 1000),
        "event_date": utc_ts.strftime("%Y-%m-%d"),
    }


def _simulate_discovery_phase(
    session: _SessionState,
    anchor_product: dict[str, Any],
    anchor_subcat: str,
) -> list[dict[str, Any]]:
    """Simulate initial keyword search and anchor click discovery events."""
    events: list[dict[str, Any]] = []
    query_terms = anchor_subcat.replace("_", " ").lower()
    if session.rng.random() < session.probs.prob_search:
        events.append(_make_event_record(session, anchor_product, "PRODUCT_SEARCH", search_query=query_terms))
        session.cursor_ts += timedelta(seconds=session.rng.randint(8, 35))

    if session.rng.random() < session.probs.prob_click or not events:
        events.append(_make_event_record(session, anchor_product, "PRODUCT_CLICK"))
        session.cursor_ts += timedelta(seconds=session.rng.randint(12, 60))
    return events


def _simulate_substitutable_views(
    session: _SessionState,
    anchor_pool: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Simulate within-session substitutable co-viewing across peer products in same subcategory."""
    events: list[dict[str, Any]] = []
    view_count = session.rng.randint(session.probs.min_same_subcat_views, session.probs.max_same_subcat_views)
    for _ in range(view_count):
        peer = _pick_product_with_budget_affinity(
            anchor_pool, session.budget_mult, session.rng, exclude_ids=session.seen_ids
        )
        session.seen_ids.add(str(peer["product_id"]))
        session.viewed_products.append(peer)
        events.append(_make_event_record(session, peer, "PRODUCT_CLICK"))
        session.cursor_ts += timedelta(seconds=session.rng.randint(15, 75))
    return events


def _simulate_complementary_views(
    session: _SessionState,
    anchor_product: dict[str, Any],
    products_by_subcat: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Simulate complementary outfit co-viewing across related subcategories."""
    events: list[dict[str, Any]] = []
    comp_subcats = [s for s in anchor_product.get("complementary_subcategories", []) if s in products_by_subcat]
    if not comp_subcats or session.rng.random() >= session.probs.prob_complementary_outfit:
        return events

    for _ in range(session.rng.randint(1, 2)):
        comp_subcat = session.rng.choice(comp_subcats)
        comp_item = _pick_product_with_budget_affinity(
            products_by_subcat[comp_subcat], session.budget_mult, session.rng, exclude_ids=session.seen_ids
        )
        session.seen_ids.add(str(comp_item["product_id"]))
        session.viewed_products.append(comp_item)
        events.append(_make_event_record(session, comp_item, "PRODUCT_CLICK"))
        session.cursor_ts += timedelta(seconds=session.rng.randint(15, 65))
    return events


def _simulate_funnel_progression(session: _SessionState) -> tuple[list[dict[str, Any]], str | None]:
    """Simulate funnel progression from views to wishlist, cart, or purchase."""
    chosen_item = session.rng.choice(session.viewed_products)
    funnel_roll = session.rng.random()
    events: list[dict[str, Any]] = []
    purchased_subcat: str | None = None

    if funnel_roll < session.probs.wishlist_threshold:
        events.append(_make_event_record(session, chosen_item, "PRODUCT_ADD_TO_WISHLIST"))
    elif funnel_roll < session.probs.cart_threshold:
        events.append(_make_event_record(session, chosen_item, "PRODUCT_ADDED_TO_CART"))
        session.cursor_ts += timedelta(seconds=session.rng.randint(20, 90))
        if session.rng.random() < session.probs.cart_to_checkout_prob:
            events.append(_make_event_record(session, chosen_item, "PRODUCT_PURCHASE_STARTED"))
            session.cursor_ts += timedelta(seconds=session.rng.randint(15, 60))
            if session.rng.random() < session.probs.checkout_to_finish_prob:
                events.append(_make_event_record(session, chosen_item, "PRODUCT_PURCHASED"))
                purchased_subcat = str(chosen_item["subcategory"])
    return events, purchased_subcat


def simulate_user_session(
    user: dict[str, Any],
    products_by_subcat: dict[str, list[dict[str, Any]]],
    session_start: datetime,
    rng: random.Random,
    recent_purchased_subcat: str | None = None,
) -> tuple[list[dict[str, Any]], str | None]:
    """Simulate a single realistic Markov-chain shopping session by composing discovery, views, and funnel."""
    anchor_subcat = _sample_session_anchor_subcategory(user, products_by_subcat, recent_purchased_subcat, rng)
    budget_mult = float(user.get("budget_multiplier", 1.0))
    anchor_pool = products_by_subcat[anchor_subcat]
    anchor_product = _pick_product_with_budget_affinity(anchor_pool, budget_mult, rng)

    session = _SessionState(
        user=user,
        session_id=f"SES-{uuid.uuid4().hex[:12]}",
        channel=rng.choices(_CHANNELS, weights=_CHANNEL_WEIGHTS, k=1)[0],
        budget_mult=budget_mult,
        cursor_ts=session_start,
        rng=rng,
        seen_ids={str(anchor_product["product_id"])},
        viewed_products=[anchor_product],
    )
    events: list[dict[str, Any]] = []
    events.extend(_simulate_discovery_phase(session, anchor_product, anchor_subcat))
    events.extend(_simulate_substitutable_views(session, anchor_pool))
    events.extend(_simulate_complementary_views(session, anchor_product, products_by_subcat))
    funnel_events, purchased_subcat = _simulate_funnel_progression(session)
    events.extend(funnel_events)
    return events, purchased_subcat


def _simulate_user_prior_purchases(
    user: dict[str, Any],
    ctx: _HistoryContext,
) -> tuple[list[dict[str, Any]], str | None]:
    """Simulate 90d..30d historical purchase seed events so 90-day exclusion is active on day 1."""
    if ctx.config.purchase_seed_days <= ctx.config.lookback_days:
        return [], None

    budget_mult = float(user.get("budget_multiplier", 1.0))
    events: list[dict[str, Any]] = []
    recent_purchased_subcat: str | None = None
    for _ in range(ctx.rng.randint(1, 3)):
        days_ago = ctx.rng.uniform(float(ctx.config.lookback_days) + 0.5, float(ctx.config.purchase_seed_days) - 0.5)
        subcat = _sample_session_anchor_subcategory(user, ctx.products_by_subcat, None, ctx.rng)
        item = _pick_product_with_budget_affinity(ctx.products_by_subcat[subcat], budget_mult, ctx.rng)
        seed_session = _SessionState(
            user=user,
            session_id=f"SEED-{uuid.uuid4().hex[:10]}",
            channel=ctx.rng.choices(_CHANNELS, weights=_CHANNEL_WEIGHTS, k=1)[0],
            budget_mult=budget_mult,
            cursor_ts=ctx.ref_utc - timedelta(days=days_ago),
            rng=ctx.rng,
            seen_ids=set(),
            viewed_products=[],
        )
        events.append(_make_event_record(seed_session, item, "PRODUCT_PURCHASED"))
        recent_purchased_subcat = subcat
    return events, recent_purchased_subcat


def _simulate_user_lookback_sessions(
    user: dict[str, Any],
    ctx: _HistoryContext,
    recent_purchased_subcat: str | None,
) -> list[dict[str, Any]]:
    """Simulate chronologically ordered full-funnel shopping sessions for one user across the lookback window."""
    sessions_target = ctx.config.sessions_per_user
    lookback = ctx.config.lookback_days
    user_session_count = max(2, int(ctx.rng.gauss(sessions_target, max(1.0, sessions_target * 0.3))))
    session_offsets = sorted(
        (ctx.rng.uniform(0.02, float(lookback) - 0.02) for _ in range(user_session_count)),
        reverse=True,
    )
    window_floor = ctx.ref_utc - timedelta(days=lookback) + timedelta(seconds=60)
    window_ceiling = ctx.ref_utc - timedelta(seconds=120)

    user_events: list[dict[str, Any]] = []
    last_purchased = recent_purchased_subcat
    for day_offset in session_offsets:
        base_day = (ctx.ref_utc - timedelta(days=day_offset)).replace(hour=0, minute=0, second=0, microsecond=0)
        chosen_hour = ctx.rng.choices(ctx.hours, weights=ctx.hour_weights, k=1)[0]
        raw_start = base_day + timedelta(
            hours=chosen_hour, minutes=ctx.rng.randint(0, 59), seconds=ctx.rng.randint(0, 59)
        )
        session_start = max(window_floor, min(window_ceiling, raw_start))
        session_events, bought_subcat = simulate_user_session(
            user=user,
            products_by_subcat=ctx.products_by_subcat,
            session_start=session_start,
            rng=ctx.rng,
            recent_purchased_subcat=last_purchased,
        )
        user_events.extend(session_events)
        if bought_subcat is not None:
            last_purchased = bought_subcat
    return user_events


def simulate_historical_events(
    users: list[dict[str, Any]],
    products: list[dict[str, Any]],
    reference_time: datetime,
    *,
    config: HistoricalSimulationConfig | None = None,
) -> list[dict[str, Any]]:
    """Simulate 30 days of full-funnel traffic plus 90-day purchase history for exclusion baselines."""
    if not users or not products:
        logger.warning("Skipping historical event simulation because users or products list is empty.")
        return []

    cfg = config or HistoricalSimulationConfig()
    rng = random.Random(cfg.seed)  # noqa: S311
    ref_utc = reference_time.astimezone(UTC) if reference_time.tzinfo else reference_time.replace(tzinfo=UTC)
    logger.info(
        "Simulating historical events for {} users across {} products "
        "(lookback_days={}, purchase_seed_days={}, sessions_per_user={}, seed={}).",
        len(users),
        len(products),
        cfg.lookback_days,
        cfg.purchase_seed_days,
        cfg.sessions_per_user,
        cfg.seed,
    )
    ctx = _HistoryContext(
        products_by_subcat=_index_products_by_subcategory(products),
        ref_utc=ref_utc,
        config=cfg,
        hours=list(range(24)),
        hour_weights=_diurnal_hour_weights(),
        rng=rng,
    )
    all_events: list[dict[str, Any]] = []
    for user in iter_with_progress(users, "Simulating historical user sessions", total=len(users), unit="user"):
        prior_events, recent_purchased = _simulate_user_prior_purchases(user, ctx)
        all_events.extend(prior_events)
        all_events.extend(_simulate_user_lookback_sessions(user, ctx, recent_purchased))

    all_events.sort(key=lambda e: int(e["event_timestamp_ms"]))
    logger.info("Simulated {} chronologically ordered historical events.", len(all_events))
    return all_events


def iterate_live_session_events(
    users: list[dict[str, Any]],
    products: list[dict[str, Any]],
    seed: int = 42,
) -> Iterator[dict[str, Any]]:
    """Yield continuous realistic Markov-chain user interaction events for live Zerobus ingestion."""
    if not users or not products:
        logger.warning("Cannot yield live session events because users or products list is empty.")
        return

    logger.info(
        "Starting live Markov-chain event generator ({} users, {} products, seed={}).", len(users), len(products), seed
    )
    rng = random.Random(seed)  # noqa: S311
    products_by_subcat = _index_products_by_subcategory(products)
    last_purchased_by_user: dict[str, str] = {}
    cached_day = -1
    cached_date_str = ""

    while True:
        user = rng.choice(users)
        user_id = str(user["user_id"])
        now_utc = datetime.now(UTC)
        session_events, bought_subcat = simulate_user_session(
            user=user,
            products_by_subcat=products_by_subcat,
            session_start=now_utc,
            rng=rng,
            recent_purchased_subcat=last_purchased_by_user.get(user_id),
        )
        if bought_subcat is not None:
            last_purchased_by_user[user_id] = bought_subcat
        for evt in session_events:
            now_ms = time.time_ns() // 1_000_000
            epoch_day = (now_ms // 1000) // _SECONDS_PER_DAY
            if epoch_day != cached_day:
                cached_day = epoch_day
                cached_date_str = datetime.fromtimestamp(now_ms / 1000.0, tz=UTC).strftime("%Y-%m-%d")
            evt["event_timestamp_ms"] = now_ms
            evt["event_date"] = cached_date_str
            yield evt
