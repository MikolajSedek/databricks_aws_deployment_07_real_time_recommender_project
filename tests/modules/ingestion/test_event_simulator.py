"""Unit tests for the demographic- and persona-aware Markov-chain session simulator."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from src.python.modules.ingestion.catalog_generator import generate_product_catalog, generate_user_personas
from src.python.modules.ingestion.event_simulator import (
    HistoricalSimulationConfig,
    iterate_live_session_events,
    simulate_historical_events,
)
from src.python.modules.utils.config import EVENT_POINTS


@pytest.fixture(scope="module")
def catalog_and_users() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Provide deterministic 360-SKU catalog and 60 synthetic persona users."""
    return generate_product_catalog(), generate_user_personas(num_users=60, seed=7)


def test_simulate_historical_events_respects_personas_and_90d_purchase_seed(
    catalog_and_users: tuple[list[dict[str, Any]], list[dict[str, Any]]],
) -> None:
    """Verify realistic persona taste separation, valid enum event types, and 90d historical purchase seeding."""
    products, users = catalog_and_users
    ref_time = datetime(2026, 11, 25, 12, 0, 0, tzinfo=UTC)
    events = simulate_historical_events(
        users=users,
        products=products,
        reference_time=ref_time,
        config=HistoricalSimulationConfig(
            lookback_days=30,
            purchase_seed_days=90,
            sessions_per_user=6,
            seed=42,
        ),
    )
    assert len(events) > 500
    assert all(e["event_type"] in EVENT_POINTS for e in events)

    # Confirm 90d..30d historical purchases exist for day-1 90-day exclusion baselines
    cutoff_30d_ms = int((ref_time - timedelta(days=30)).timestamp() * 1000)
    older_events = [e for e in events if e["event_timestamp_ms"] < cutoff_30d_ms]
    assert len(older_events) >= len(users)
    assert all(e["event_type"] == "PRODUCT_PURCHASED" for e in older_events)

    # Confirm demographic segregation: parents buying Kids_Baby heavily outweigh Teens buying Kids_Baby
    user_persona = {u["user_id"]: u["persona_segment"] for u in users}
    parent_kids = sum(
        1 for e in events if user_persona[e["user_id"]] == "PARENTS_KIDS_APPAREL" and e["category"] == "Kids_Baby"
    )
    teen_kids = sum(
        1 for e in events if user_persona[e["user_id"]] == "TEEN_YOUTH_STREETWEAR" and e["category"] == "Kids_Baby"
    )
    assert parent_kids > teen_kids * 5


def test_iterate_live_session_events_streams_valid_records(
    catalog_and_users: tuple[list[dict[str, Any]], list[dict[str, Any]]],
) -> None:
    """Verify continuous live session iterator yields schema-compliant Bronze event records."""
    products, users = catalog_and_users
    stream = iterate_live_session_events(users=users[:5], products=products, seed=99)
    sample = [next(stream) for _ in range(15)]
    assert len(sample) == 15
    assert all(e["event_id"] and e["event_type"] in EVENT_POINTS and e["device"]["channel"] for e in sample)
