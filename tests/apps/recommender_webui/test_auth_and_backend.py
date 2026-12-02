"""Unit & security tests for the workspace-private Databricks Apps Dash WebUI."""

from __future__ import annotations

import io
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pytest_mock import MockerFixture

from src.python.modules.utils.config import PRICE_CATEGORIES

_REPO_ROOT = Path(__file__).resolve().parents[3]
_WEBUI_DIR = _REPO_ROOT / "src" / "apps" / "recommender_webui"
if str(_WEBUI_DIR) not in sys.path:
    sys.path.insert(0, str(_WEBUI_DIR))


@pytest.fixture(scope="module")
def mock_backend() -> Any:
    """Create a deterministic LocalMockBackend for private Dash WebUI testing."""
    import mock_backend as mock_backend_mod

    return mock_backend_mod.LocalMockBackend(num_users=12, seed=42)


@pytest.fixture()
def dash_flask_client(mock_backend: Any) -> Any:
    """Create a Flask test client around the full Dash WebUI with workspace auth guard active."""
    import app as webui_app

    dash_instance = webui_app.create_dash_app(backend=mock_backend)
    return dash_instance.server.test_client()


def test_databricks_app_imports_cleanly_in_isolation_without_src_python() -> None:
    """Verify the deployed app directory has zero runtime dependency on repo-root `src.python.*` (DB-3)."""
    script = (
        "import sys\n"
        "from pathlib import Path\n"
        f"repo_root = Path({str(_REPO_ROOT)!r}).resolve()\n"
        f"webui_dir = str(Path({str(_WEBUI_DIR)!r}).resolve())\n"
        "sys.path = [webui_dir] + [\n"
        "    p for p in sys.path if p and Path(p).resolve() != repo_root\n"
        "]\n"
        "class _BlockRepoSrc:\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if fullname == 'src' or fullname.startswith('src.'):\n"
        "            raise ModuleNotFoundError(f'Blocked repo import in isolated app runtime: {fullname}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockRepoSrc())\n"
        "import auth, backend_helpers, backend, components, models, runtime_clients, app\n"
        "assert callable(app.create_dash_app)\n"
        "assert callable(app.create_server)\n"
        "assert not any(m == 'src' or m.startswith('src.') for m in sys.modules)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Isolated app import failed: {proc.stderr}"


@pytest.mark.parametrize(
    ("path", "headers", "require_auth_env", "app_env", "expected_status"),
    [
        ("/", {}, "true", "dev", 401),
        ("/healthz", {}, "true", "prod", 200),
        ("/", {"X-Forwarded-Email": "analyst@example.com"}, "true", "prod", 200),
        ("/", {"X-Forwarded-User": "workspace-user"}, "true", "prod", 200),
        ("/", {}, "false", "dev", 200),
        ("/", {}, "false", "prod", 401),
        ("/", {}, "false", "staging", 401),
    ],
    ids=[
        "missing_headers_fails_closed_401",
        "healthz_bypasses_auth_200",
        "forwarded_email_allows_200",
        "forwarded_user_allows_200",
        "explicit_local_dev_bypass_allows_200",
        "prod_cannot_disable_auth_401",
        "staging_cannot_disable_auth_401",
    ],
)
def test_workspace_auth_guard_enforces_private_access(
    dash_flask_client: Any,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    headers: dict[str, str],
    require_auth_env: str,
    app_env: str,
    expected_status: int,
) -> None:
    """Verify the Dash Flask server fails closed without proxy headers and blocks bypasses in staging/prod."""
    monkeypatch.setenv("REQUIRE_DATABRICKS_USER_AUTH", require_auth_env)
    monkeypatch.setenv("APP_ENV", app_env)
    response = dash_flask_client.get(path, headers=headers)
    assert response.status_code == expected_status


def test_product_image_endpoint_revalidates_with_etag_304_without_immutable(
    dash_flask_client: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify /api/product-image/<id> returns private must-revalidate Cache-Control (not immutable) and ETag 304."""
    monkeypatch.setenv("REQUIRE_DATABRICKS_USER_AUTH", "true")
    monkeypatch.setenv("APP_ENV", "prod")
    auth_headers = {"X-Forwarded-Email": "viewer@example.com"}

    first_resp = dash_flask_client.get("/api/product-image/PRD-001", headers=auth_headers)
    assert first_resp.status_code == 200
    assert first_resp.mimetype in ("image/webp", "image/svg+xml")
    cache_control = first_resp.headers.get("Cache-Control", "")
    assert "private, max-age=3600, must-revalidate" in cache_control
    assert "immutable" not in cache_control
    etag = first_resp.headers.get("ETag")
    assert etag

    cached_resp = dash_flask_client.get(
        "/api/product-image/PRD-001",
        headers={**auth_headers, "If-None-Match": etag},
    )
    assert cached_resp.status_code == 304


@pytest.mark.parametrize(
    ("raw_value", "expected_path"),
    [
        ("recommender_dev.gold.product_images", "/Volumes/recommender_dev/gold/product_images"),
        ("/Volumes/recommender_dev/gold/product_images", "/Volumes/recommender_dev/gold/product_images"),
        ("/Volumes/recommender_dev/gold/product_images/", "/Volumes/recommender_dev/gold/product_images"),
        ("dbfs:/Volumes/recommender_dev/gold/product_images/", "/Volumes/recommender_dev/gold/product_images"),
        ("  recommender_prod.gold.product_images  ", "/Volumes/recommender_prod/gold/product_images"),
        ("", ""),
    ],
    ids=[
        "uc_three_part_fqn",
        "already_volumes_path",
        "trailing_slash_stripped",
        "dbfs_prefix_stripped",
        "trimmed_three_part_fqn",
        "empty_string",
    ],
)
def test_normalize_uc_volume_path_converts_valuefrom_binding(raw_value: str, expected_path: str) -> None:
    """Verify Databricks Apps valueFrom UC Volume bindings convert to POSIX /Volumes/... paths."""
    import backend

    assert backend.normalize_uc_volume_path(raw_value) == expected_path


def test_app_volume_file_reader_downloads_via_sdk_and_caches_client(mocker: MockerFixture) -> None:
    """Verify AppVolumeFileReader downloads UC Volume files via WorkspaceClient.files.download()."""
    import runtime_clients

    fake_client = mocker.MagicMock()
    fake_client.files.download.side_effect = lambda _path: SimpleNamespace(contents=io.BytesIO(b"RIFFwebp-bytes"))
    factory = mocker.MagicMock(return_value=fake_client)

    reader = runtime_clients.AppVolumeFileReader(workspace_client_factory=factory)
    first = reader.read_bytes("/Volumes/data_engineering_dev/gold/product_images/PRD-001.webp")
    second = reader.read_bytes("/Volumes/data_engineering_dev/gold/product_images/PRD-002.webp")

    assert first == b"RIFFwebp-bytes"
    assert second == b"RIFFwebp-bytes"
    factory.assert_called_once()
    assert reader.read_bytes("/tmp/not-a-volume.webp") is None


def test_lakebase_backend_loads_images_from_uc_volume_files_api_and_skips_caching_fallback(
    mocker: MockerFixture,
) -> None:
    """Verify LakebaseBackend fetches .webp/.svg via UC Volume Files API and avoids caching fallback SVGs."""
    import backend

    calls: list[str] = []

    def fake_reader(path: str) -> bytes | None:
        calls.append(path)
        if path.endswith("/PRD-001.webp"):
            return b"RIFF-webp-payload"
        if path.endswith("/PRD-002.svg"):
            return b"<svg>ok</svg>"
        return None

    lb = backend.LakebaseBackend(
        backend.LakebaseBackendConfig(
            host="lakebase.example.local",
            db_user="sp-app-client-id",
            images_volume_path="data_engineering_dev.gold.product_images",
            target_events_table_fqn="data_engineering_dev.bronze.raw_user_events",
        ),
        backend.LakebaseBackendRuntime(
            token_provider=mocker.MagicMock(get_oauth_bearer=lambda: "oauth-token"),
            pool=mocker.MagicMock(),
            volume_file_reader=fake_reader,
        ),
    )

    data1, mime1, etag1 = lb.load_product_image_bytes("PRD-001")
    assert data1 == b"RIFF-webp-payload"
    assert mime1 == "image/webp"
    assert etag1
    # Second request served from LRU cache without additional Files API calls
    assert lb.load_product_image_bytes("PRD-001") == (data1, mime1, etag1)
    assert calls == ["/Volumes/data_engineering_dev/gold/product_images/PRD-001.webp"]

    data2, mime2, _ = lb.load_product_image_bytes("PRD-002")
    assert data2 == b"<svg>ok</svg>"
    assert mime2 == "image/svg+xml"

    # Missing image returns fallback SVG and does NOT poison the LRU cache
    missing_data, missing_mime, _ = lb.load_product_image_bytes("PRD-999")
    assert missing_mime == "image/svg+xml"
    assert b"Image Unavailable" in missing_data
    assert lb._image_cache.get("PRD-999") is None


def test_create_backend_from_env_fails_closed_when_pghost_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify create_backend_from_env raises RuntimeError instead of failing open to LocalMockBackend (DB-8)."""
    import backend

    monkeypatch.delenv("PGHOST", raising=False)
    monkeypatch.setenv("USE_MOCK_BACKEND", "false")
    monkeypatch.delenv("LOCAL_MOCK", raising=False)

    with pytest.raises(RuntimeError, match="PGHOST environment variable is required"):
        backend.create_backend_from_env()


@pytest.mark.parametrize(
    ("raw_query", "expected_pattern"),
    [
        ("USR-001", "%USR-001%"),
        ("100%_off\\test", "%100\\%\\_off\\\\test%"),
        ("  " + "a" * 150 + "  ", "%" + "a" * 100 + "%"),
    ],
    ids=["plain_search", "escapes_like_wildcards", "caps_length_to_100"],
)
def test_escape_like_pattern_neutralizes_wildcards_and_caps_length(
    raw_query: str,
    expected_pattern: str,
) -> None:
    """Verify SQL ILIKE search input escapes `%`, `_`, `\\` and bounds string length (SEC-6)."""
    import runtime_clients

    assert runtime_clients.escape_like_pattern(raw_query) == expected_pattern


def test_lakebase_backend_enforces_tls_identity_and_input_validation(
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
) -> None:
    """Verify LakebaseBackend uses TLS require conninfo, requires real DB user, and validates trigger inputs."""
    import backend

    monkeypatch.delenv("PGUSER", raising=False)
    monkeypatch.delenv("PGSSLMODE", raising=False)
    monkeypatch.delenv("DATABRICKS_CLIENT_ID", raising=False)
    fake_pool = mocker.MagicMock()

    with pytest.raises(ValueError, match="PGUSER or DATABRICKS_CLIENT_ID"):
        backend.LakebaseBackend(
            backend.LakebaseBackendConfig(
                host="lakebase.example.local",
                images_volume_path="/Volumes/recommender_prod/gold/product_images",
                target_events_table_fqn="recommender_prod.bronze.raw_user_events",
            ),
            backend.LakebaseBackendRuntime(
                token_provider=mocker.MagicMock(get_oauth_bearer=lambda: "oauth-token"),
                pool=fake_pool,
            ),
        )

    lb = backend.LakebaseBackend(
        backend.LakebaseBackendConfig(
            host="lakebase.example.local",
            db_user="sp-app-client-id",
            images_volume_path="/Volumes/recommender_prod/gold/product_images",
            target_events_table_fqn="recommender_prod.bronze.raw_user_events",
        ),
        backend.LakebaseBackendRuntime(
            token_provider=mocker.MagicMock(get_oauth_bearer=lambda: "oauth-secret-value"),
            pool=fake_pool,
        ),
    )
    conninfo = lb._make_conninfo()
    assert "sslmode=require" in conninfo
    assert "application_name=recommender_webui" in conninfo
    assert "statement_timeout=15000" in conninfo
    assert "user=sp-app-client-id" in conninfo

    # Disabled by default (SEC-4)
    monkeypatch.delenv("ENABLE_TEST_EVENT_TRIGGER", raising=False)
    with pytest.raises(PermissionError, match="disabled"):
        lb.trigger_dev_test_event("USR-00001", "PRD-001", "PRODUCT_CLICK", "viewer@example.com")

    # Invalid event_type rejected (SEC-5)
    monkeypatch.setenv("ENABLE_TEST_EVENT_TRIGGER", "true")
    with pytest.raises(ValueError, match="Invalid event_type"):
        lb.trigger_dev_test_event("USR-00001", "PRD-001", "DROP_TABLE", "viewer@example.com")

    # Unknown user_id rejected (SEC-5)
    fake_cur = mocker.MagicMock()
    fake_cur.fetchone.return_value = None
    fake_conn = mocker.MagicMock()
    fake_conn.cursor.return_value.__enter__.return_value = fake_cur
    fake_pool.connection.return_value.__enter__.return_value = fake_conn

    with pytest.raises(ValueError, match="Unknown user_id"):
        lb.trigger_dev_test_event("USR-99999", "PRD-001", "PRODUCT_CLICK", "viewer@example.com")


def test_lakebase_backend_fetch_user_snapshots_reads_embedded_and_fallback_recent_events(
    mocker: MockerFixture,
) -> None:
    """Verify LakebaseBackend parses native embedded recent_events_20 JSONB and falls back when empty."""
    import backend

    now_utc = datetime(2026, 11, 26, 12, 0, tzinfo=UTC)
    fake_cur = mocker.MagicMock()
    fake_cur.fetchall.side_effect = [
        [
            (
                "USR-00001",
                5,
                now_utc,
                {"excluded_30m": 1, "excluded_cart_wishlist": 0, "excluded_90d_purchased": 1},
                [{"rank": 1, "product_id": "PRD-010", "product_name": "Boot A", "brand": "Velaire"}],
                "FEMALE",
                "ADULT_35_54",
                "WOMEN_FASHION_PROFESSIONAL",
                "HIGH",
                [
                    {
                        "event_id": "evt-native-1",
                        "product_id": "PRD-001",
                        "product_name": "Chelsea Boot",
                        "brand": "Velaire",
                        "event_type": "PRODUCT_CLICK",
                        "event_points": 15.0,
                        "event_timestamp_ms": int(now_utc.timestamp() * 1000),
                    }
                ],
            ),
            (
                "USR-00002",
                2,
                now_utc,
                {"excluded_30m": 0, "excluded_cart_wishlist": 1, "excluded_90d_purchased": 0},
                [{"rank": 1, "product_id": "PRD-020", "product_name": "Sneaker B", "brand": "Northline"}],
                "MALE",
                "YOUNG_ADULT_20_34",
                "MEN_SMART_CASUAL_FOOTWEAR",
                "MID",
                [],  # triggers fallback query to public.user_recent_events_20
            ),
        ],
        [
            (
                "USR-00002",
                1,
                "evt-fallback-1",
                "PRD-005",
                "Oxford Shoe",
                "Alder & Crown",
                "Burnished leather oxford",
                "Men_Footwear",
                "Men_Dress_Shoes",
                "MALE",
                "ADULT_35_54",
                220.0,
                "LUXURY",
                "PRODUCT_ADDED_TO_CART",
                50.0,
                now_utc,
            )
        ],
    ]
    fake_conn = mocker.MagicMock()
    fake_conn.cursor.return_value.__enter__.return_value = fake_cur
    fake_conn.transaction.return_value.__enter__.return_value = None
    fake_pool = mocker.MagicMock()
    fake_pool.connection.return_value.__enter__.return_value = fake_conn

    lb = backend.LakebaseBackend(
        backend.LakebaseBackendConfig(
            host="lakebase.example.local",
            db_user="sp-app-client-id",
            images_volume_path="recommender_dev.gold.product_images",
            target_events_table_fqn="recommender_dev.bronze.raw_user_events",
        ),
        backend.LakebaseBackendRuntime(
            token_provider=mocker.MagicMock(get_oauth_bearer=lambda: "oauth-secret-value"),
            pool=fake_pool,
        ),
    )
    assert lb._images_dir == Path("/Volumes/recommender_dev/gold/product_images")

    snapshots = lb.fetch_user_snapshots(["USR-00001", "USR-00002"])
    assert len(snapshots) == 2
    assert snapshots[0].recent_events[0].event_id == "evt-native-1"
    assert snapshots[1].recent_events[0].event_id == "evt-fallback-1"
    # Fallback table queried ONLY for USR-00002 (whose embedded JSONB was empty)
    fallback_call = next(c for c in fake_cur.execute.call_args_list if "user_recent_events_20" in c.args[0])
    assert fallback_call.args[1] == (["USR-00002"],)


def test_local_mock_backend_live_trigger_updates_version_exclusions_and_rate_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify live trigger updates carousel, rejects invalid event types, and enforces per-user rate limit."""
    import mock_backend as mock_backend_mod

    monkeypatch.setenv("ENABLE_TEST_EVENT_TRIGGER", "true")
    local_be = mock_backend_mod.LocalMockBackend(num_users=8, seed=99)

    uid = local_be.fetch_live_active_user_ids(limit=1)[0]
    before_snap = local_be.fetch_user_snapshots([uid])[0]
    assert len(before_snap.carousel) == 10
    for card in before_snap.carousel:
        assert card.brand
        assert card.price_category in PRICE_CATEGORIES
        assert card.target_gender
        assert card.target_age_group
        assert card.unit_price_usd > 0.0
        assert card.product_description

    target_pid = before_snap.carousel[0].product_id

    with pytest.raises(ValueError, match="Invalid event_type"):
        local_be.trigger_dev_test_event(uid, target_pid, "BOGUS_EVENT", "tester@example.com")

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
    latest_event = after_snap.recent_events[0]
    assert latest_event.product_id == target_pid
    assert latest_event.event_type == "PRODUCT_PURCHASED"
    assert latest_event.brand
    assert latest_event.price_category in PRICE_CATEGORIES

    # Exhaust sliding 60-second rate limit (10 max per user)
    for _ in range(9):
        local_be.trigger_dev_test_event(uid, target_pid, "PRODUCT_CLICK", "tester@example.com")
    with pytest.raises(ValueError, match="Rate limit exceeded"):
        local_be.trigger_dev_test_event(uid, target_pid, "PRODUCT_CLICK", "tester@example.com")
