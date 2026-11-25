"""Demographic- and persona-aware Markov-chain session simulator for 30d/90d backfill and live Zerobus streaming."""

from __future__ import annotations

import math
import random
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

_CHANNELS: tuple[str, ...] = ("WEB_DESKTOP", "MOBILE_IOS", "MOBILE_ANDROID")
_CHANNEL_WEIGHTS: tuple[float, ...] = (0.38, 0.34, 0.28)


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


def _sample_session_anchor_subcategory(
    user: dict[str, Any],
    products_by_subcat: dict[str, list[dict[str, Any]]],
    recent_purchased_subcat: str | None,
    rng: random.Random,
) -> str:
    """Select a session's anchor subcategory respecting persona 75/20/5 weights and post-purchase cross-sell."""
    primary = [s for s in user.get("primary_subcategories", []) if s in products_by_subcat]
    complementary = [s for s in user.get("complementary_subcategories", []) if s in products_by_subcat]
    exploratory = [s for s in user.get("exploratory_subcategories", []) if s in products_by_subcat]
    all_subcats = list(products_by_subcat.keys())

    # Post-purchase complementary boost: e.g., user who recently bought shoes starts browsing trousers
    if recent_purchased_subcat and recent_purchased_subcat in products_by_subcat and rng.random() < 0.48:
        sample_prod = products_by_subcat[recent_purchased_subcat][0]
        comp_targets = [s for s in sample_prod.get("complementary_subcategories", []) if s in products_by_subcat]
        if comp_targets:
            return str(rng.choice(comp_targets))

    roll = rng.random()
    if roll < 0.75 and primary:
        return str(rng.choice(primary))
    if roll < 0.95 and complementary:
        return str(rng.choice(complementary))
    if exploratory:
        return str(rng.choice(exploratory))
    return str(rng.choice(all_subcats))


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


def simulate_user_session(
    user: dict[str, Any],
    products_by_subcat: dict[str, list[dict[str, Any]]],
    session_start: datetime,
    rng: random.Random,
    recent_purchased_subcat: str | None = None,
) -> tuple[list[dict[str, Any]], str | None]:
    """Simulate a single realistic Markov-chain shopping session with co-viewing and cross-sell transitions."""
    anchor_subcat = _sample_session_anchor_subcategory(user, products_by_subcat, recent_purchased_subcat, rng)
    budget_mult = float(user.get("budget_multiplier", 1.0))
    channel = rng.choices(_CHANNELS, weights=_CHANNEL_WEIGHTS, k=1)[0]
    session_id = f"SES-{uuid.uuid4().hex[:12]}"

    anchor_pool = products_by_subcat[anchor_subcat]
    anchor_product = _pick_product_with_budget_affinity(anchor_pool, budget_mult, rng)

    events: list[dict[str, Any]] = []
    cursor_ts = session_start
    seen_ids: set[str] = {str(anchor_product["product_id"])}
    purchased_subcat: str | None = None

    # 1. Initial discovery: Search -> Click on anchor item
    query_terms = anchor_subcat.replace("_", " ").lower()
    if rng.random() < 0.72:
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

    if rng.random() < 0.68 or not events:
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

    # 2. Within-session substitutable co-viewing (2-4 items in same subcategory)
    same_subcat_views = rng.randint(1, 3)
    session_viewed_products: list[dict[str, Any]] = [anchor_product]
    for _ in range(same_subcat_views):
        peer = _pick_product_with_budget_affinity(anchor_pool, budget_mult, rng, exclude_ids=seen_ids)
        seen_ids.add(str(peer["product_id"]))
        session_viewed_products.append(peer)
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

    # 3. Complementary outfit co-viewing (1-2 items in complementary subcategories, e.g. shoes -> trousers)
    comp_subcats = [s for s in anchor_product.get("complementary_subcategories", []) if s in products_by_subcat]
    if comp_subcats and rng.random() < 0.58:
        num_comp = rng.randint(1, 2)
        for _ in range(num_comp):
            comp_subcat = rng.choice(comp_subcats)
            comp_item = _pick_product_with_budget_affinity(
                products_by_subcat[comp_subcat], budget_mult, rng, exclude_ids=seen_ids
            )
            seen_ids.add(str(comp_item["product_id"]))
            session_viewed_products.append(comp_item)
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

    # 4. Funnel progression: Click -> Wishlist/Cart -> Purchase Started -> Purchased
    chosen_item = rng.choice(session_viewed_products)
    funnel_roll = rng.random()
    if funnel_roll < 0.14:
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
    elif funnel_roll < 0.42:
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
        if rng.random() < 0.45:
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
            if rng.random() < 0.72:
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
        return []

    rng = random.Random(seed)  # noqa: S311
    ref_utc = reference_time.astimezone(UTC) if reference_time.tzinfo else reference_time.replace(tzinfo=UTC)
    products_by_subcat = _index_products_by_subcategory(products)
    hour_weights = _diurnal_hour_weights()
    hours = list(range(24))

    all_events: list[dict[str, Any]] = []

    for user in users:
        recent_purchased_subcat: str | None = None
        budget_mult = float(user.get("budget_multiplier", 1.0))

        # Phase A: Historical 90d..30d purchase seed so 90-day purchased exclusion is active on day 1
        if purchase_seed_days > lookback_days:
            prior_purchase_count = rng.randint(1, 3)
            for _ in range(prior_purchase_count):
                days_ago = rng.uniform(float(lookback_days) + 0.5, float(purchase_seed_days) - 0.5)
                purchase_ts = ref_utc - timedelta(days=days_ago)
                subcat = _sample_session_anchor_subcategory(user, products_by_subcat, None, rng)
                item = _pick_product_with_budget_affinity(products_by_subcat[subcat], budget_mult, rng)
                all_events.append(
                    _make_event_record(
                        user=user,
                        product=item,
                        session_id=f"SEED-{uuid.uuid4().hex[:10]}",
                        event_type="PRODUCT_PURCHASED",
                        event_ts=purchase_ts,
                        channel=rng.choices(_CHANNELS, weights=_CHANNEL_WEIGHTS, k=1)[0],
                    )
                )
                recent_purchased_subcat = subcat

        # Phase B: Full-funnel 30-day behavioral traffic ordered chronologically per user
        user_session_count = max(2, int(rng.gauss(sessions_per_user, max(1.0, sessions_per_user * 0.3))))
        session_offsets = sorted(
            (rng.uniform(0.02, float(lookback_days) - 0.02) for _ in range(user_session_count)),
            reverse=True,
        )
        for day_offset in session_offsets:
            base_day = (ref_utc - timedelta(days=day_offset)).replace(hour=0, minute=0, second=0, microsecond=0)
            chosen_hour = rng.choices(hours, weights=hour_weights, k=1)[0]
            raw_start = base_day + timedelta(hours=chosen_hour, minutes=rng.randint(0, 59), seconds=rng.randint(0, 59))
            window_floor = ref_utc - timedelta(days=lookback_days) + timedelta(seconds=60)
            session_start = max(window_floor, min(ref_utc - timedelta(seconds=120), raw_start))
            session_events, bought_subcat = simulate_user_session(
                user=user,
                products_by_subcat=products_by_subcat,
                session_start=session_start,
                rng=rng,
                recent_purchased_subcat=recent_purchased_subcat,
            )
            all_events.extend(session_events)
            if bought_subcat is not None:
                recent_purchased_subcat = bought_subcat

    all_events.sort(key=lambda e: int(e["event_timestamp_ms"]))
    return all_events


def iterate_live_session_events(
    users: list[dict[str, Any]],
    products: list[dict[str, Any]],
    seed: int = 42,
) -> Iterator[dict[str, Any]]:
    """Yield continuous realistic Markov-chain user interaction events for live Zerobus ingestion."""
    if not users or not products:
        return

    rng = random.Random(seed)  # noqa: S311
    products_by_subcat = _index_products_by_subcategory(products)
    last_purchased_by_user: dict[str, str] = {}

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
            # Stamp fresh current wall-clock timestamp so live streaming triggers immediately
            live_now = datetime.now(UTC)
            evt["event_timestamp_ms"] = int(live_now.timestamp() * 1000)
            evt["event_date"] = live_now.strftime("%Y-%m-%d")
            yield evt
