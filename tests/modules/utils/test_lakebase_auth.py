"""Unit tests for the 45-minute TTL Lakebase OAuth bearer token refresh provider."""

from __future__ import annotations

import pytest

from src.python.modules.utils.lakebase_auth import LakebaseTokenProvider


@pytest.fixture()
def fake_clock() -> list[float]:
    """Mutable monotonic clock fixture for deterministic TTL expiry testing."""
    return [1000.0]


def test_lakebase_token_provider_caches_and_refreshes_after_ttl(fake_clock: list[float]) -> None:
    """Verify bearer is cached within 45m TTL and refreshed once the refresh interval elapses."""
    calls: list[str] = []

    def _fetcher() -> str:
        val = f"oauth-bearer-{len(calls) + 1}"
        calls.append(val)
        return val

    provider = LakebaseTokenProvider(
        refresh_interval_seconds=2700,
        token_fetcher=_fetcher,
        clock=lambda: fake_clock[0],
    )

    assert provider.get_oauth_bearer() == "oauth-bearer-1"
    fake_clock[0] += 1200.0
    assert provider.get_oauth_bearer() == "oauth-bearer-1"
    assert len(calls) == 1

    # Advance past 45-minute TTL
    fake_clock[0] += 1501.0
    assert provider.get_oauth_bearer() == "oauth-bearer-2"
    assert len(calls) == 2

    # Force refresh & invalidate paths
    assert provider.get_oauth_bearer(force_refresh=True) == "oauth-bearer-3"
    provider.invalidate()
    assert provider.get_oauth_bearer() == "oauth-bearer-4"


def test_lakebase_token_provider_rejects_empty_bearer(fake_clock: list[float]) -> None:
    """Verify empty credentials raise a clear RuntimeError instead of failing silently."""
    provider = LakebaseTokenProvider(
        refresh_interval_seconds=60,
        token_fetcher=lambda: "   ",
        clock=lambda: fake_clock[0],
    )
    with pytest.raises(RuntimeError, match="empty OAuth bearer"):
        provider.get_oauth_bearer()
