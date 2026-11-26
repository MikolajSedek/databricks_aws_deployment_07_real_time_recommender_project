"""Unit tests for the 45-minute TTL Lakebase OAuth bearer token refresh provider."""

from __future__ import annotations

import pytest
from pytest_mock import MockerFixture

from src.python.modules.utils.lakebase_auth import LakebaseTokenProvider, _default_databricks_bearer_fetcher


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


@pytest.mark.parametrize(
    ("auth_headers", "env_token", "expected_bearer"),
    [
        ({"Authorization": "Bearer sdk-oauth-token"}, None, "sdk-oauth-token"),
        ({"authorization": "raw-header-token"}, None, "raw-header-token"),
        ({}, "env-fallback-token", "env-fallback-token"),
    ],
    ids=["bearer_prefix_header", "raw_auth_header", "env_fallback_token"],
)
def test_default_databricks_bearer_fetcher_resolves_sdk_and_env_tokens(
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
    auth_headers: dict[str, str],
    env_token: str | None,
    expected_bearer: str,
) -> None:
    """Verify `_default_databricks_bearer_fetcher` parses SDK headers and env fallback cleanly."""
    fake_cfg = mocker.MagicMock()
    fake_cfg.authenticate.return_value = auth_headers
    mocker.patch("databricks.sdk.core.Config", return_value=fake_cfg)
    monkeypatch.delenv("PGPASSWORD", raising=False)
    monkeypatch.delenv("LAKEBASE_OAUTH_TOKEN", raising=False)
    if env_token is not None:
        monkeypatch.setenv("LAKEBASE_OAUTH_TOKEN", env_token)

    assert _default_databricks_bearer_fetcher() == expected_bearer


def test_default_databricks_bearer_fetcher_raises_when_unavailable(
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
) -> None:
    """Verify `_default_databricks_bearer_fetcher` fails closed when neither SDK nor env supplies a token."""
    fake_cfg = mocker.MagicMock()
    fake_cfg.authenticate.return_value = {}
    mocker.patch("databricks.sdk.core.Config", return_value=fake_cfg)
    monkeypatch.delenv("PGPASSWORD", raising=False)
    monkeypatch.delenv("LAKEBASE_OAUTH_TOKEN", raising=False)

    with pytest.raises(RuntimeError, match="Unable to obtain Databricks OAuth bearer token"):
        _default_databricks_bearer_fetcher()
