"""Unit tests for the workspace-private Databricks Apps Dash WebUI auth guard, image cache, and mock backend."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

_WEBUI_DIR = Path(__file__).resolve().parents[3] / "src" / "apps" / "recommender_webui"
if str(_WEBUI_DIR) not in sys.path:
    sys.path.insert(0, str(_WEBUI_DIR))


@pytest.fixture(scope="module")
def mock_backend() -> Any:
    """Create a deterministic LocalMockBackend for private Dash WebUI testing."""
    import backend

    return backend.LocalMockBackend(num_users=12, seed=42)


@pytest.fixture()
def dash_flask_client(mock_backend: Any) -> Any:
    """Create a Flask test client around the full Dash WebUI with workspace auth guard active."""
    import app as webui_app

    dash_instance = webui_app.create_dash_app(backend=mock_backend)
    return dash_instance.server.test_client()


@pytest.mark.parametrize(
    ("path", "headers", "require_auth_env", "expected_status"),
    [
        ("/", {}, "true", 401),
        ("/healthz", {}, "true", 200),
        ("/", {"X-Forwarded-Email": "analyst@example.com"}, "true", 200),
        ("/", {"X-Forwarded-User": "workspace-user"}, "true", 200),
        ("/", {}, "false", 200),
    ],
    ids=[
        "missing_headers_fails_closed_401",
        "healthz_bypasses_auth_200",
        "forwarded_email_allows_200",
        "forwarded_user_allows_200",
        "explicit_local_dev_bypass_allows_200",
    ],
)
def test_workspace_auth_guard_enforces_private_access(
    dash_flask_client: Any,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    headers: dict[str, str],
    require_auth_env: str,
    expected_status: int,
) -> None:
    """Verify the Dash Flask server fails closed without Databricks proxy headers unless explicitly bypassed."""
    monkeypatch.setenv("REQUIRE_DATABRICKS_USER_AUTH", require_auth_env)
    response = dash_flask_client.get(path, headers=headers)
    assert response.status_code == expected_status


def test_product_image_endpoint_sets_immutable_cache_and_handles_etag_304(
    dash_flask_client: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify /api/product-image/<id> returns WebP/SVG with private immutable Cache-Control and ETag 304."""
    monkeypatch.setenv("REQUIRE_DATABRICKS_USER_AUTH", "true")
    auth_headers = {"X-Forwarded-Email": "viewer@example.com"}

    first_resp = dash_flask_client.get("/api/product-image/PRD-001", headers=auth_headers)
    assert first_resp.status_code == 200
    assert first_resp.mimetype in ("image/webp", "image/svg+xml")
    assert "private, max-age=86400, immutable" in first_resp.headers.get("Cache-Control", "")
    etag = first_resp.headers.get("ETag")
    assert etag

    cached_resp = dash_flask_client.get(
        "/api/product-image/PRD-001",
        headers={**auth_headers, "If-None-Match": etag},
    )
    assert cached_resp.status_code == 304


def test_local_mock_backend_live_trigger_updates_version_exclusions_and_rank_deltas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify triggering a live Purchase event excludes the SKU, bumps carousel_version, and emits NEW badge."""
    import backend

    monkeypatch.setenv("ENABLE_TEST_EVENT_TRIGGER", "true")
    local_be = backend.LocalMockBackend(num_users=8, seed=99)

    uid = local_be.fetch_live_active_user_ids(limit=1)[0]
    before_snap = local_be.fetch_user_snapshots([uid])[0]
    assert len(before_snap.carousel) == 10
    target_pid = before_snap.carousel[0].product_id

    result = local_be.trigger_dev_test_event(
        user_id=uid,
        product_id=target_pid,
        event_type="PRODUCT_PURCHASED",
        triggered_by_email="tester@example.com",
    )
    assert result["status"] == "updated"

    after_snap = local_be.fetch_user_snapshots([uid])[0]
    assert after_snap.carousel_version == before_snap.carousel_version + 1
    assert len(after_snap.carousel) == 10
    assert target_pid not in {c.product_id for c in after_snap.carousel}
    assert any(c.is_new for c in after_snap.carousel)
    assert after_snap.recent_events[0].product_id == target_pid
    assert after_snap.recent_events[0].event_type == "PRODUCT_PURCHASED"
