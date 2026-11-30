"""Demographic- and persona-aware Markov-chain session simulator for 30d/90d backfill and live Zerobus streaming."""

from __future__ import annotations

import math
import random
import time
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

from loguru import logger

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
    *,
    user: dict[str, Any],
    product: dict[str, Any],
    session_id: str,
    event_type: str,
    event_ts: datetime,
    channel: str,
    search_query: str = "",
    triggered_by: str = "",
) -> dict[str, Any]:
    """Construct a Bronze `raw_user_events`-conformant event dictionary."""
    utc_ts = event_ts.astimezone(UTC) if event_ts.tzinfo else event_ts.replace(tzinfo=UTC)
    return {
        "event_id": str(uuid.uuid4()),
        "user_id": str(user["user_id"]),
        "session_id": session_id,
        "product_id": str(product["product_id"]),
        "category": str(product["category"]),
        "subcategory": str(product["subcategory"]),
        "event_type": event_type,
        "search_query": search_query,
        "unit_price_usd": float(product["unit_price_usd"]),
        "device": {
            "channel": channel,
            "geo_country": str(user.get("geo_country", "US")),
            "triggered_by": triggered_by,
        },
        "event_timestamp_ms": int(utc_ts.timestamp() * 1000),
        "event_date": utc_ts.strftime("%Y-%m-%d"),
    }


def _simulate_discovery_phase(
    *,
    user: dict[str, Any],
    anchor_product: dict[str, Any],
    anchor_subcat: str,
    session_id: str,
    channel: str,
    cursor_ts: datetime,
    rng: random.Random,
    prob_search: float = DEFAULT_PROB_SEARCH,
    prob_click: float = DEFAULT_PROB_ANCHOR_CLICK,
) -> tuple[list[dict[str, Any]], datetime]:
    """Simulate initial keyword search and anchor click discovery events."""
    events: list[dict[str, Any]] = []
    query_terms = anchor_subcat.replace("_", " ").lower()
    if rng.random() < prob_search:
        events.append(
            _make_event_record(
                user=user,
                product=anchor_product,
                session_id=session_id,
                event_type="PRODUCT_SEARCH",
                event_ts=cursor_ts,
                channel=channel,
                search_query=query_terms,
            )
        )
        cursor_ts += timedelta(seconds=rng.randint(8, 35))

    if rng.random() < prob_click or not events:
        events.append(
            _make_event_record(
                user=user,
                product=anchor_product,
                session_id=session_id,
                event_type="PRODUCT_CLICK",
                event_ts=cursor_ts,
                channel=channel,
            )
        )
        cursor_ts += timedelta(seconds=rng.randint(12, 60))
    return events, cursor_ts


def _simulate_substitutable_views(
    *,
    user: dict[str, Any],
    anchor_pool: list[dict[str, Any]],
    budget_mult: float,
    session_id: str,
    channel: str,
    cursor_ts: datetime,
    seen_ids: set[str],
    rng: random.Random,
    min_views: int = DEFAULT_MIN_SAME_SUBCAT_VIEWS,
    max_views: int = DEFAULT_MAX_SAME_SUBCAT_VIEWS,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], datetime]:
    """Simulate within-session substitutable co-viewing across peer products in same subcategory."""
    events: list[dict[str, Any]] = []
    viewed: list[dict[str, Any]] = []
    for _ in range(rng.randint(min_views, max_views)):
        peer = _pick_product_with_budget_affinity(anchor_pool, budget_mult, rng, exclude_ids=seen_ids)
        seen_ids.add(str(peer["product_id"]))
        viewed.append(peer)
        events.append(
            _make_event_record(
                user=user,
                product=peer,
                session_id=session_id,
                event_type="PRODUCT_CLICK",
                event_ts=cursor_ts,
                channel=channel,
            )
        )
        cursor_ts += timedelta(seconds=rng.randint(15, 75))
    return events, viewed, cursor_ts


def _simulate_complementary_views(
    *,
    user: dict[str, Any],
    anchor_product: dict[str, Any],
    products_by_subcat: dict[str, list[dict[str, Any]]],
    budget_mult: float,
    session_id: str,
    channel: str,
    cursor_ts: datetime,
    seen_ids: set[str],
    rng: random.Random,
    prob_comp: float = DEFAULT_PROB_COMPLEMENTARY_OUTFIT,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], datetime]:
    """Simulate complementary outfit co-viewing across related subcategories."""
    events: list[dict[str, Any]] = []
    viewed: list[dict[str, Any]] = []
    comp_subcats = [s for s in anchor_product.get("complementary_subcategories", []) if s in products_by_subcat]
    if comp_subcats and rng.random() < prob_comp:
        for _ in range(rng.randint(1, 2)):
            comp_subcat = rng.choice(comp_subcats)
            comp_item = _pick_product_with_budget_affinity(
                products_by_subcat[comp_subcat], budget_mult, rng, exclude_ids=seen_ids
            )
            seen_ids.add(str(comp_item["product_id"]))
            viewed.append(comp_item)
            events.append(
                _make_event_record(
                    user=user,
                    product=comp_item,
                    session_id=session_id,
                    event_type="PRODUCT_CLICK",
                    event_ts=cursor_ts,
                    channel=channel,
                )
            )
            cursor_ts += timedelta(seconds=rng.randint(15, 65))
    return events, viewed, cursor_ts


def _simulate_funnel_progression(
    *,
    user: dict[str, Any],
    session_viewed_products: list[dict[str, Any]],
    session_id: str,
    channel: str,
    cursor_ts: datetime,
    rng: random.Random,
    wishlist_threshold: float = DEFAULT_PROB_WISHLIST_THRESHOLD,
    cart_threshold: float = DEFAULT_PROB_CART_THRESHOLD,
    cart_to_checkout_prob: float = DEFAULT_PROB_CART_TO_PURCHASE_START,
    checkout_to_finish_prob: float = DEFAULT_PROB_PURCHASE_START_TO_FINISH,
) -> tuple[list[dict[str, Any]], str | None]:
    """Simulate funnel progression from views to wishlist, cart, or purchase."""
    chosen_item = rng.choice(session_viewed_products)
    funnel_roll = rng.random()
    events: list[dict[str, Any]] = []
    purchased_subcat: str | None = None

    if funnel_roll < wishlist_threshold:
        events.append(
            _make_event_record(
                user=user,
                product=chosen_item,
                session_id=session_id,
                event_type="PRODUCT_ADD_TO_WISHLIST",
                event_ts=cursor_ts,
                channel=channel,
            )
        )
    elif funnel_roll < cart_threshold:
        events.append(
            _make_event_record(
                user=user,
                product=chosen_item,
                session_id=session_id,
                event_type="PRODUCT_ADDED_TO_CART",
                event_ts=cursor_ts,
                channel=channel,
            )
        )
        cursor_ts += timedelta(seconds=rng.randint(20, 90))
        if rng.random() < cart_to_checkout_prob:
            events.append(
                _make_event_record(
                    user=user,
                    product=chosen_item,
                    session_id=session_id,
                    event_type="PRODUCT_PURCHASE_STARTED",
                    event_ts=cursor_ts,
                    channel=channel,
                )
            )
            cursor_ts += timedelta(seconds=rng.randint(15, 60))
            if rng.random() < checkout_to_finish_prob:
                events.append(
                    _make_event_record(
                        user=user,
                        product=chosen_item,
                        session_id=session_id,
                        event_type="PRODUCT_PURCHASED",
                        event_ts=cursor_ts,
                        channel=channel,
                    )
                )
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
    channel = rng.choices(_CHANNELS, weights=_CHANNEL_WEIGHTS, k=1)[0]
    session_id = f"SES-{uuid.uuid4().hex[:12]}"

    anchor_pool = products_by_subcat[anchor_subcat]
    anchor_product = _pick_product_with_budget_affinity(anchor_pool, budget_mult, rng)
    seen_ids: set[str] = {str(anchor_product["product_id"])}
    session_viewed_products: list[dict[str, Any]] = [anchor_product]
    events: list[dict[str, Any]] = []

    disc_events, cursor_ts = _simulate_discovery_phase(
        user=user,
        anchor_product=anchor_product,
        anchor_subcat=anchor_subcat,
        session_id=session_id,
        channel=channel,
        cursor_ts=session_start,
        rng=rng,
    )
    events.extend(disc_events)

    sub_events, sub_viewed, cursor_ts = _simulate_substitutable_views(
        user=user,
        anchor_pool=anchor_pool,
        budget_mult=budget_mult,
        session_id=session_id,
        channel=channel,
        cursor_ts=cursor_ts,
        seen_ids=seen_ids,
        rng=rng,
    )
    events.extend(sub_events)
    session_viewed_products.extend(sub_viewed)

    comp_events, comp_viewed, cursor_ts = _simulate_complementary_views(
        user=user,
        anchor_product=anchor_product,
        products_by_subcat=products_by_subcat,
        budget_mult=budget_mult,
        session_id=session_id,
        channel=channel,
        cursor_ts=cursor_ts,
        seen_ids=seen_ids,
        rng=rng,
    )
    events.extend(comp_events)
    session_viewed_products.extend(comp_viewed)

    funnel_events, purchased_subcat = _simulate_funnel_progression(
        user=user,
        session_viewed_products=session_viewed_products,
        session_id=session_id,
        channel=channel,
        cursor_ts=cursor_ts,
        rng=rng,
    )
    events.extend(funnel_events)
    return events, purchased_subcat


def _simulate_user_prior_purchases(
    *,
    user: dict[str, Any],
    products_by_subcat: dict[str, list[dict[str, Any]]],
    ref_utc: datetime,
    lookback_days: int,
    purchase_seed_days: int,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], str | None]:
    """Simulate 90d..30d historical purchase seed events so 90-day exclusion is active on day 1."""
    if purchase_seed_days <= lookback_days:
        return [], None

    budget_mult = float(user.get("budget_multiplier", 1.0))
    events: list[dict[str, Any]] = []
    recent_purchased_subcat: str | None = None
    for _ in range(rng.randint(1, 3)):
        days_ago = rng.uniform(float(lookback_days) + 0.5, float(purchase_seed_days) - 0.5)
        subcat = _sample_session_anchor_subcategory(user, products_by_subcat, None, rng)
        item = _pick_product_with_budget_affinity(products_by_subcat[subcat], budget_mult, rng)
        events.append(
            _make_event_record(
                user=user,
                product=item,
                session_id=f"SEED-{uuid.uuid4().hex[:10]}",
                event_type="PRODUCT_PURCHASED",
                event_ts=ref_utc - timedelta(days=days_ago),
                channel=rng.choices(_CHANNELS, weights=_CHANNEL_WEIGHTS, k=1)[0],
            )
        )
        recent_purchased_subcat = subcat
    return events, recent_purchased_subcat


def _simulate_user_lookback_sessions(
    *,
    user: dict[str, Any],
    products_by_subcat: dict[str, list[dict[str, Any]]],
    ref_utc: datetime,
    lookback_days: int,
    sessions_per_user: int,
    hours: list[int],
    hour_weights: list[float],
    recent_purchased_subcat: str | None,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Simulate chronologically ordered full-funnel shopping sessions for one user across the lookback window."""
    user_session_count = max(2, int(rng.gauss(sessions_per_user, max(1.0, sessions_per_user * 0.3))))
    session_offsets = sorted(
        (rng.uniform(0.02, float(lookback_days) - 0.02) for _ in range(user_session_count)),
        reverse=True,
    )
    window_floor = ref_utc - timedelta(days=lookback_days) + timedelta(seconds=60)
    window_ceiling = ref_utc - timedelta(seconds=120)

    user_events: list[dict[str, Any]] = []
    last_purchased = recent_purchased_subcat
    for day_offset in session_offsets:
        base_day = (ref_utc - timedelta(days=day_offset)).replace(hour=0, minute=0, second=0, microsecond=0)
        chosen_hour = rng.choices(hours, weights=hour_weights, k=1)[0]
        raw_start = base_day + timedelta(hours=chosen_hour, minutes=rng.randint(0, 59), seconds=rng.randint(0, 59))
        session_start = max(window_floor, min(window_ceiling, raw_start))
        session_events, bought_subcat = simulate_user_session(
            user=user,
            products_by_subcat=products_by_subcat,
            session_start=session_start,
            rng=rng,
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
    lookback_days: int = 30,
    purchase_seed_days: int = 90,
    sessions_per_user: int = 12,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Simulate 30 days of full-funnel traffic plus 90-day purchase history for exclusion baselines."""
    if not users or not products:
        logger.warning("Skipping historical event simulation because users or products list is empty.")
        return []

    rng = random.Random(seed)  # noqa: S311
    ref_utc = reference_time.astimezone(UTC) if reference_time.tzinfo else reference_time.replace(tzinfo=UTC)
    logger.info(
        "Simulating historical events for {} users across {} products "
        "(lookback_days={}, purchase_seed_days={}, sessions_per_user={}, seed={}).",
        len(users),
        len(products),
        lookback_days,
        purchase_seed_days,
        sessions_per_user,
        seed,
    )
    products_by_subcat = _index_products_by_subcategory(products)
    hour_weights = _diurnal_hour_weights()
    hours = list(range(24))
    all_events: list[dict[str, Any]] = []

    for user in iter_with_progress(users, "Simulating historical user sessions", total=len(users), unit="user"):
        prior_events, recent_purchased = _simulate_user_prior_purchases(
            user=user,
            products_by_subcat=products_by_subcat,
            ref_utc=ref_utc,
            lookback_days=lookback_days,
            purchase_seed_days=purchase_seed_days,
            rng=rng,
        )
        all_events.extend(prior_events)
        all_events.extend(
            _simulate_user_lookback_sessions(
                user=user,
                products_by_subcat=products_by_subcat,
                ref_utc=ref_utc,
                lookback_days=lookback_days,
                sessions_per_user=sessions_per_user,
                hours=hours,
                hour_weights=hour_weights,
                recent_purchased_subcat=recent_purchased,
                rng=rng,
            )
        )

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
