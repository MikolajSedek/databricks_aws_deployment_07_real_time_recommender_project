"""Unit tests for the 45-minute TTL Lakebase OAuth bearer token refresh provider and host/endpoint resolution."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from pytest_mock import MockerFixture

from src.python.modules.utils.lakebase_auth import (
    LakebaseRoleSpec,
    LakebaseTokenProvider,
    _default_databricks_bearer_fetcher,
    ensure_active_sp_lakebase_role,
    ensure_lakebase_service_principal_role,
    resolve_lakebase_db_user,
    resolve_lakebase_endpoint_ref,
    resolve_lakebase_host,
)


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


def test_lakebase_token_provider_generates_database_credential_for_project(
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
    fake_clock: list[float],
) -> None:
    """Verify LakebaseTokenProvider mints Postgres-scoped credentials via WorkspaceClient when project_id is set."""
    for env_key in ("LAKEBASE_ENDPOINT_PATH", "LAKEBASE_ENDPOINT_REF", "LAKEBASE_PROJECT_ID"):
        monkeypatch.delenv(env_key, raising=False)

    fake_ws = mocker.MagicMock()
    fake_ws.postgres.generate_database_credential.return_value = SimpleNamespace(token="pg-scoped-jwt")
    mocker.patch("databricks.sdk.WorkspaceClient", return_value=fake_ws)

    provider = LakebaseTokenProvider(
        project_id="recommender-oltp-dev",
        branch_id="production",
        endpoint_id="primary",
        clock=lambda: fake_clock[0],
    )
    assert provider.get_oauth_bearer() == "pg-scoped-jwt"
    fake_ws.postgres.generate_database_credential.assert_called_once_with(
        endpoint="projects/recommender-oltp-dev/branches/production/endpoints/primary"
    )


def test_resolve_lakebase_db_user_precedence_and_sdk_fallback(
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
) -> None:
    """Verify DB identity resolves from explicit arg, PGUSER, DATABRICKS_CLIENT_ID, or WorkspaceClient."""
    monkeypatch.delenv("PGUSER", raising=False)
    monkeypatch.delenv("DATABRICKS_CLIENT_ID", raising=False)

    assert resolve_lakebase_db_user("explicit-sp") == "explicit-sp"

    fake_ws = mocker.MagicMock()
    fake_ws.current_user.me.return_value = SimpleNamespace(user_name="sp-from-sdk")
    mocker.patch("databricks.sdk.WorkspaceClient", return_value=fake_ws)
    assert resolve_lakebase_db_user() == "sp-from-sdk"

    fake_ws.current_user.me.side_effect = RuntimeError("unauthenticated")
    with pytest.raises(ValueError, match="db_user, PGUSER, or DATABRICKS_CLIENT_ID"):
        resolve_lakebase_db_user()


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


@pytest.mark.parametrize(
    ("arg_host", "env_host", "sdk_host", "expected"),
    [
        ("explicit.db.local", "env.db.local", "sdk.db.local", "explicit.db.local"),
        (None, "env.db.local", "sdk.db.local", "env.db.local"),
        ("", None, "sdk.db.local", "sdk.db.local"),
        (None, None, None, ""),
    ],
    ids=["explicit_arg", "pghost_env", "workspace_sdk_autodiscovery", "unavailable_returns_empty"],
)
def test_resolve_lakebase_host_precedence(
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
    arg_host: str | None,
    env_host: str | None,
    sdk_host: str | None,
    expected: str,
) -> None:
    """Verify Lakebase host resolution order: explicit arg -> PGHOST -> WorkspaceClient postgres API."""
    monkeypatch.delenv("PGHOST", raising=False)
    if env_host is not None:
        monkeypatch.setenv("PGHOST", env_host)

    fake_ws = mocker.MagicMock()
    if sdk_host is not None:
        fake_ws.postgres.list_endpoints.return_value = [
            SimpleNamespace(status=SimpleNamespace(hosts=SimpleNamespace(host=sdk_host)))
        ]
    else:
        fake_ws.postgres.list_endpoints.side_effect = RuntimeError("no workspace auth")
    mocker.patch("databricks.sdk.WorkspaceClient", return_value=fake_ws)

    assert resolve_lakebase_host(lakebase_host=arg_host, project_id="recommender-oltp-dev") == expected


def test_resolve_lakebase_host_and_ref_rest_api_fallback(
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
) -> None:
    """Verify REST API fallback discovers host and endpoint ref when older databricks-sdk lacks `.postgres`."""
    for env_key in ("PGHOST", "LAKEBASE_ENDPOINT_REF", "LAKEBASE_PROJECT_ID", "LAKEBASE_ENDPOINT_ID"):
        monkeypatch.delenv(env_key, raising=False)

    fake_api_client = mocker.MagicMock()
    fake_api_client.do.return_value = {
        "endpoints": [
            {
                "name": "projects/recommender-oltp-dev/branches/production/endpoints/primary",
                "status": {"hosts": {"host": "ep-rest.database.eu-central-1.cloud.databricks.com"}},
            }
        ]
    }
    fake_ws = SimpleNamespace(api_client=fake_api_client)
    mocker.patch("databricks.sdk.WorkspaceClient", return_value=fake_ws)

    assert resolve_lakebase_host(project_id="recommender-oltp-dev") == (
        "ep-rest.database.eu-central-1.cloud.databricks.com"
    )
    assert resolve_lakebase_endpoint_ref(project_id="recommender-oltp-dev") == (
        "recommender-oltp-dev.production.primary"
    )
    fake_api_client.do.assert_called_with(
        "GET",
        "/api/2.0/postgres/projects/recommender-oltp-dev/branches/production/endpoints",
    )


@pytest.mark.parametrize(
    ("arg_ref", "env_ref", "project_id", "branch_id", "endpoint_id", "sdk_ep", "expected"),
    [
        ("proj.branch.ep1", None, None, None, None, None, "proj.branch.ep1"),
        (
            "projects/recommender-oltp-dev/branches/production/endpoints/primary",
            None,
            None,
            None,
            None,
            None,
            "recommender-oltp-dev.production.primary",
        ),
        (None, "env-proj.env-branch.env-ep", None, None, None, None, "env-proj.env-branch.env-ep"),
        (
            None,
            None,
            "recommender-oltp-dev",
            "production",
            "primary",
            None,
            "recommender-oltp-dev.production.primary",
        ),
        (
            None,
            None,
            "recommender-oltp-dev",
            "production",
            None,
            SimpleNamespace(name="projects/recommender-oltp-dev/branches/production/endpoints/ep-auto"),
            "recommender-oltp-dev.production.ep-auto",
        ),
        (
            None,
            None,
            "recommender-oltp-dev",
            "production",
            None,
            SimpleNamespace(name="", uid="ep-uid-123"),
            "recommender-oltp-dev.production.ep-uid-123",
        ),
        (
            None,
            None,
            "recommender-oltp-dev",
            "production",
            None,
            None,
            "recommender-oltp-dev.production.primary",
        ),
    ],
    ids=[
        "explicit_dotted_ref",
        "explicit_resource_path",
        "env_lakebase_endpoint_ref",
        "composed_project_branch_endpoint",
        "sdk_autodiscovery_by_name",
        "sdk_autodiscovery_by_uid",
        "project_default_endpoint_fallback",
    ],
)
def test_resolve_lakebase_endpoint_ref_precedence(
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
    arg_ref: str | None,
    env_ref: str | None,
    project_id: str | None,
    branch_id: str | None,
    endpoint_id: str | None,
    sdk_ep: SimpleNamespace | None,
    expected: str,
) -> None:
    """Verify native Lakebase sink endpoint ref resolves from arg, env, composed parts, or SDK."""
    for env_key in ("LAKEBASE_ENDPOINT_REF", "LAKEBASE_PROJECT_ID", "LAKEBASE_BRANCH_ID", "LAKEBASE_ENDPOINT_ID"):
        monkeypatch.delenv(env_key, raising=False)
    if env_ref is not None:
        monkeypatch.setenv("LAKEBASE_ENDPOINT_REF", env_ref)

    fake_ws = mocker.MagicMock()
    if sdk_ep is not None:
        fake_ws.postgres.list_endpoints.return_value = [sdk_ep]
    else:
        fake_ws.postgres.list_endpoints.side_effect = RuntimeError("no workspace auth")
    mocker.patch("databricks.sdk.WorkspaceClient", return_value=fake_ws)

    resolved = resolve_lakebase_endpoint_ref(
        endpoint_ref=arg_ref,
        project_id=project_id,
        branch_id=branch_id,
        endpoint_id=endpoint_id,
    )
    assert resolved == expected


@pytest.mark.parametrize(
    "bad_ref",
    [
        "only-two.segments",
        "projects/only/four/parts",
    ],
    ids=["two_dotted_segments", "malformed_resource_path"],
)
def test_resolve_lakebase_endpoint_ref_rejects_invalid_format(bad_ref: str) -> None:
    """Verify malformed endpoint references raise ValueError instead of passing invalid Spark options."""
    with pytest.raises(ValueError, match="Invalid Lakebase endpoint"):
        resolve_lakebase_endpoint_ref(endpoint_ref=bad_ref)


@pytest.mark.parametrize(
    ("project_id", "service_principal_id"),
    [
        ("", "sp-uuid-123"),
        ("recommender-oltp-dev", ""),
    ],
    ids=["missing_project_id", "missing_service_principal_id"],
)
def test_ensure_lakebase_sp_role_skips_when_incomplete(project_id: str, service_principal_id: str) -> None:
    """Verify role provisioning is a no-op when project_id or service_principal_id is blank."""
    assert (
        ensure_lakebase_service_principal_role(
            LakebaseRoleSpec(project_id=project_id, service_principal_id=service_principal_id)
        )
        is False
    )


def test_ensure_lakebase_sp_role_creates_when_missing_via_sdk(mocker: MockerFixture) -> None:
    """Verify missing Service Principal role is created and awaited via WorkspaceClient.postgres."""
    fake_ws = mocker.MagicMock()
    fake_ws.postgres.list_roles.return_value = [
        SimpleNamespace(status=SimpleNamespace(postgres_role="owner@example.com"))
    ]
    fake_op = mocker.MagicMock()
    fake_ws.postgres.create_role.return_value = fake_op

    created = ensure_lakebase_service_principal_role(
        LakebaseRoleSpec(
            project_id="recommender-oltp-dev",
            branch_id="production",
            service_principal_id="00000000-0000-0000-0000-000000000001",
            role_id="deploy-service-principal",
        ),
        client=fake_ws,
    )
    assert created is True
    fake_ws.postgres.list_roles.assert_called_once_with(parent="projects/recommender-oltp-dev/branches/production")
    fake_ws.postgres.create_role.assert_called_once()
    call_kwargs = fake_ws.postgres.create_role.call_args.kwargs
    assert call_kwargs["parent"] == "projects/recommender-oltp-dev/branches/production"
    assert call_kwargs["role_id"] == "deploy-service-principal"
    assert call_kwargs["replace_existing"] is True
    assert call_kwargs["role"].spec.postgres_role == "00000000-0000-0000-0000-000000000001"
    fake_op.wait.assert_called_once()


def test_ensure_lakebase_sp_role_skips_when_already_present(mocker: MockerFixture) -> None:
    """Verify role provisioning is idempotent when a role already exists for the Service Principal."""
    fake_ws = mocker.MagicMock()
    fake_ws.postgres.list_roles.return_value = [SimpleNamespace(status=SimpleNamespace(postgres_role="sp-uuid-123"))]

    created = ensure_lakebase_service_principal_role(
        LakebaseRoleSpec(project_id="recommender-oltp-dev", service_principal_id="sp-uuid-123"),
        client=fake_ws,
    )
    assert created is False
    fake_ws.postgres.create_role.assert_not_called()


def test_ensure_lakebase_sp_role_rest_api_fallback(mocker: MockerFixture) -> None:
    """Verify REST fallback lists and creates the Lakebase SP role when SDK lacks `.postgres`."""
    fake_api = mocker.MagicMock()
    fake_api.do.side_effect = [
        {"roles": [{"spec": {"postgres_role": "other-role"}}]},
        {"name": "projects/recommender-oltp-dev/operations/op-1", "done": False},
        {"name": "projects/recommender-oltp-dev/operations/op-1", "done": True},
    ]
    fake_ws = SimpleNamespace(api_client=fake_api)

    created = ensure_lakebase_service_principal_role(
        LakebaseRoleSpec(project_id="recommender-oltp-dev", service_principal_id="sp-rest-uuid"),
        client=fake_ws,
    )
    assert created is True
    assert fake_api.do.call_count == 3
    post_call = fake_api.do.call_args_list[1]
    assert post_call.args == ("POST", "/api/2.0/postgres/projects/recommender-oltp-dev/branches/production/roles")
    assert post_call.kwargs["query"] == {"role_id": "deploy-service-principal", "replace_existing": True}
    assert post_call.kwargs["body"]["spec"]["postgres_role"] == "sp-rest-uuid"
    poll_call = fake_api.do.call_args_list[2]
    assert poll_call.args == (
        "GET",
        "/api/2.0/postgres/projects/recommender-oltp-dev/operations/op-1",
    )


@pytest.mark.parametrize(
    "error_message",
    [
        "ALREADY_EXISTS: role already exists",
        "PERMISSION_DENIED: caller lacks Lakebase admin privileges",
    ],
    ids=["already_exists_race", "permission_denied_graceful"],
)
def test_ensure_lakebase_sp_role_handles_api_errors_gracefully(
    mocker: MockerFixture,
    error_message: str,
) -> None:
    """Verify ALREADY_EXISTS races and PERMISSION_DENIED errors return False without crashing bootstrap."""
    fake_ws = mocker.MagicMock()
    fake_ws.postgres.list_roles.return_value = []
    fake_ws.postgres.create_role.side_effect = RuntimeError(error_message)

    created = ensure_lakebase_service_principal_role(
        LakebaseRoleSpec(project_id="recommender-oltp-dev", service_principal_id="sp-uuid-123"),
        client=fake_ws,
    )
    assert created is False


@pytest.mark.parametrize(
    ("project_id", "db_user", "should_call"),
    [
        ("recommender-oltp-dev", "00000000-0000-0000-0000-000000000001", True),
        ("recommender-oltp-dev", "owner@example.com", False),
        ("", "00000000-0000-0000-0000-000000000001", False),
    ],
    ids=["service_principal_uuid", "human_email_skipped", "blank_project_skipped"],
)
def test_ensure_active_sp_lakebase_role_filters_identities(
    mocker: MockerFixture,
    project_id: str,
    db_user: str,
    should_call: bool,
) -> None:
    """Verify ensure_active_sp_lakebase_role invokes role creation only for SP UUIDs with a project."""
    mocker.patch("src.python.modules.utils.lakebase_auth.resolve_lakebase_db_user", return_value=db_user)
    ensure_mock = mocker.patch(
        "src.python.modules.utils.lakebase_auth.ensure_lakebase_service_principal_role",
        return_value=True,
    )
    result = ensure_active_sp_lakebase_role(project_id=project_id, branch_id="production")
    assert result is should_call
    assert ensure_mock.call_count == (1 if should_call else 0)
