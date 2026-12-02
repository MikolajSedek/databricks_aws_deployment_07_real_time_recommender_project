"""Shared 45-minute TTL Databricks OAuth bearer provider and Lakebase endpoint/host resolvers."""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from loguru import logger

DEFAULT_LAKEBASE_PROJECT_ID: str = "recommender-oltp-dev"
DEFAULT_LAKEBASE_BRANCH_ID: str = "production"
DEFAULT_LAKEBASE_ENDPOINT_ID: str = "primary"
DEFAULT_LAKEBASE_DEPLOY_ROLE_ID: str = "deploy-service-principal"
DEFAULT_LAKEBASE_SSLMODE: str = "require"
_POSTGRES_CREDENTIALS_API_PATH: str = "/api/2.0/postgres/credentials"
_POSTGRES_API_PREFIX: str = "/api/2.0/postgres"
_LAKEBASE_SP_AUTH_METHOD: str = "LAKEBASE_OAUTH_V1"
_LAKEBASE_SP_IDENTITY_TYPE: str = "SERVICE_PRINCIPAL"
_LAKEBASE_SUPERUSER_ROLE: str = "DATABRICKS_SUPERUSER"
_OPERATION_POLL_INTERVAL_SECONDS: float = 0.5
_OPERATION_WAIT_TIMEOUT_SECONDS: float = 30.0


@dataclass(frozen=True)
class LakebaseRoleSpec:
    """Target Lakebase branch and Service Principal Postgres role attributes."""

    project_id: str
    service_principal_id: str
    branch_id: str = DEFAULT_LAKEBASE_BRANCH_ID
    role_id: str = DEFAULT_LAKEBASE_DEPLOY_ROLE_ID


def _get_field(obj: Any, key: str) -> Any:
    """Read a field from either an SDK dataclass/object or a plain REST JSON dict."""
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


def _default_databricks_bearer_fetcher() -> str:
    """Fetch a fresh OAuth bearer token using Databricks SDK unified authentication."""
    from databricks.sdk.core import Config

    cfg = Config()
    headers = cfg.authenticate()
    auth_header = headers.get("Authorization") or headers.get("authorization") or ""
    if auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    if auth_header.strip():
        return auth_header.strip()

    env_oauth = os.environ.get("PGPASSWORD") or os.environ.get("LAKEBASE_OAUTH_TOKEN") or ""
    if env_oauth.strip():
        return env_oauth.strip()
    raise RuntimeError("Unable to obtain Databricks OAuth bearer token from Config().authenticate().")


def _normalize_lakebase_endpoint_ref(raw_ref: str) -> str:
    """Normalize a Lakebase endpoint resource path or dotted reference to `<project>.<branch>.<endpoint>`."""
    cleaned = raw_ref.strip().strip("/")
    if not cleaned:
        return ""
    if cleaned.startswith("projects/"):
        parts = cleaned.split("/")
        if len(parts) == 6 and parts[0] == "projects" and parts[2] == "branches" and parts[4] == "endpoints":
            return f"{parts[1]}.{parts[3]}.{parts[5]}"
        raise ValueError(
            "Invalid Lakebase endpoint resource path. Expected 'projects/<project>/branches/<branch>/endpoints/<id>'."
        )
    segments = [seg.strip() for seg in cleaned.split(".") if seg.strip()]
    if len(segments) != 3:
        raise ValueError(
            f"Invalid Lakebase endpoint reference '{raw_ref}'. Expected '<project-id>.<branch-id>.<endpoint-id>'."
        )
    return ".".join(segments)


def _format_endpoint_resource_name(raw_ref: str) -> str:
    """Convert a dotted or resource-path Lakebase reference to `projects/<p>/branches/<b>/endpoints/<e>`."""
    dotted = _normalize_lakebase_endpoint_ref(raw_ref)
    if not dotted:
        return ""
    project_id, branch_id, endpoint_id = dotted.split(".")
    return f"projects/{project_id}/branches/{branch_id}/endpoints/{endpoint_id}"


def _resolve_optional_endpoint_resource_name(
    endpoint_resource_name: str | None = None,
    project_id: str | None = None,
    branch_id: str | None = None,
    endpoint_id: str | None = None,
) -> str:
    """Resolve an optional Lakebase endpoint resource path without triggering remote API discovery."""
    explicit_or_env = _resolve_env_value(endpoint_resource_name, "LAKEBASE_ENDPOINT_PATH") or _resolve_env_value(
        None, "LAKEBASE_ENDPOINT_REF"
    )
    if explicit_or_env:
        return _format_endpoint_resource_name(explicit_or_env)

    resolved_project = _resolve_env_value(project_id, "LAKEBASE_PROJECT_ID")
    if not resolved_project:
        return ""
    resolved_branch = _resolve_env_value(branch_id, "LAKEBASE_BRANCH_ID", DEFAULT_LAKEBASE_BRANCH_ID)
    resolved_endpoint = _resolve_env_value(endpoint_id, "LAKEBASE_ENDPOINT_ID", DEFAULT_LAKEBASE_ENDPOINT_ID)
    return f"projects/{resolved_project}/branches/{resolved_branch}/endpoints/{resolved_endpoint}"


def _fetch_lakebase_database_credential(endpoint_resource_name: str) -> str:
    """Mint a Postgres-scoped Lakebase Autoscaling OAuth JWT via SDK or REST API."""
    from databricks.sdk import WorkspaceClient

    client = WorkspaceClient()
    postgres_api = getattr(client, "postgres", None)
    if postgres_api is not None and hasattr(postgres_api, "generate_database_credential"):
        cred = postgres_api.generate_database_credential(endpoint=endpoint_resource_name)
        return str(getattr(cred, "token", "") or "").strip()

    response = client.api_client.do(
        "POST",
        _POSTGRES_CREDENTIALS_API_PATH,
        body={"endpoint": endpoint_resource_name},
    )
    if isinstance(response, dict):
        return str(response.get("token", "") or "").strip()
    return ""


def _resolve_workspace_current_user() -> str:
    """Resolve the active Databricks principal username (SP Application ID on `run_as` jobs or user email)."""
    try:
        from databricks.sdk import WorkspaceClient

        current = WorkspaceClient().current_user.me()
        return str(getattr(current, "user_name", "") or "").strip()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not resolve active Databricks identity via WorkspaceClient: {}", exc)
        return ""


def resolve_lakebase_db_user(db_user: str | None = None) -> str:
    """Resolve Lakebase Postgres role identity from arg, PGUSER, DATABRICKS_CLIENT_ID, or WorkspaceClient."""
    explicit_or_env = (db_user or os.environ.get("PGUSER") or os.environ.get("DATABRICKS_CLIENT_ID") or "").strip()
    if explicit_or_env:
        return explicit_or_env

    sdk_user = _resolve_workspace_current_user()
    if sdk_user:
        logger.debug("Resolved Lakebase Postgres identity via WorkspaceClient: '{}'", sdk_user)
        return sdk_user

    raise ValueError("Lakebase Postgres database identity is required via db_user, PGUSER, or DATABRICKS_CLIENT_ID.")


def _list_lakebase_endpoints(project_id: str, branch_id: str) -> list[Any]:
    """Query Lakebase Autoscaling endpoints for a project/branch via Databricks SDK or REST API."""
    from databricks.sdk import WorkspaceClient

    client = WorkspaceClient()
    parent = f"projects/{project_id}/branches/{branch_id}"
    postgres_api = getattr(client, "postgres", None)
    if postgres_api is not None and hasattr(postgres_api, "list_endpoints"):
        return list(postgres_api.list_endpoints(parent=parent))

    response = client.api_client.do("GET", f"{_POSTGRES_API_PREFIX}/{parent}/endpoints")
    if isinstance(response, dict):
        return list(response.get("endpoints", []) or [])
    return []


def _list_lakebase_roles(client: Any, parent: str) -> list[Any]:
    """List existing Lakebase Postgres roles for a branch via Databricks SDK or REST API."""
    postgres_api = getattr(client, "postgres", None)
    if postgres_api is not None and hasattr(postgres_api, "list_roles"):
        return list(postgres_api.list_roles(parent=parent))

    response = client.api_client.do("GET", f"{_POSTGRES_API_PREFIX}/{parent}/roles")
    if isinstance(response, dict):
        return list(response.get("roles", []) or [])
    return []


def _extract_postgres_role_name(role_obj: Any) -> str:
    """Extract the underlying Postgres role identity from an SDK or REST Role payload."""
    status_role = _get_field(_get_field(role_obj, "status"), "postgres_role")
    if status_role:
        return str(status_role).strip()
    spec_role = _get_field(_get_field(role_obj, "spec"), "postgres_role")
    return str(spec_role or "").strip()


def _wait_for_lakebase_operation(client: Any, response: Any) -> None:
    """Poll a long-running Lakebase REST operation until completion when `done` is initially false."""
    if not isinstance(response, dict) or response.get("done", True):
        return
    op_name = str(response.get("name") or "").strip().lstrip("/")
    if not op_name:
        return
    deadline = time.monotonic() + _OPERATION_WAIT_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        status = client.api_client.do("GET", f"{_POSTGRES_API_PREFIX}/{op_name}")
        if isinstance(status, dict) and status.get("done"):
            err = status.get("error")
            if err:
                raise RuntimeError(f"Lakebase operation '{op_name}' failed: {err}")
            return
        time.sleep(_OPERATION_POLL_INTERVAL_SECONDS)
    raise TimeoutError(f"Timed out waiting for Lakebase operation '{op_name}' to complete.")


def _create_lakebase_sp_role(client: Any, parent: str, spec: LakebaseRoleSpec) -> None:
    """Create a Service Principal Lakebase OAuth superuser role via Databricks SDK or REST API."""
    postgres_api = getattr(client, "postgres", None)
    if postgres_api is not None and hasattr(postgres_api, "create_role"):
        from databricks.sdk.service import postgres as pg_service

        role_payload = pg_service.Role(
            spec=pg_service.RoleRoleSpec(
                identity_type=pg_service.RoleIdentityType.SERVICE_PRINCIPAL,
                postgres_role=spec.service_principal_id,
                auth_method=pg_service.RoleAuthMethod.LAKEBASE_OAUTH_V1,
                membership_roles=[pg_service.RoleMembershipRole.DATABRICKS_SUPERUSER],
            )
        )
        operation = postgres_api.create_role(
            parent=parent,
            role=role_payload,
            role_id=spec.role_id,
            replace_existing=True,
        )
        wait_fn = getattr(operation, "wait", None)
        if callable(wait_fn):
            wait_fn()
        return

    response = client.api_client.do(
        "POST",
        f"{_POSTGRES_API_PREFIX}/{parent}/roles",
        query={"role_id": spec.role_id, "replace_existing": True},
        body={
            "spec": {
                "identity_type": _LAKEBASE_SP_IDENTITY_TYPE,
                "postgres_role": spec.service_principal_id,
                "auth_method": _LAKEBASE_SP_AUTH_METHOD,
                "membership_roles": [_LAKEBASE_SUPERUSER_ROLE],
            }
        },
    )
    _wait_for_lakebase_operation(client, response)


def ensure_lakebase_service_principal_role(
    spec: LakebaseRoleSpec,
    *,
    client: Any | None = None,
) -> bool:
    """Idempotently ensure a Service Principal has a Lakebase OAuth Postgres role on the target branch."""
    project_id = spec.project_id.strip()
    sp_id = spec.service_principal_id.strip()
    branch_id = spec.branch_id.strip() or DEFAULT_LAKEBASE_BRANCH_ID
    if not project_id or not sp_id:
        return False

    from databricks.sdk import WorkspaceClient

    ws_client = client if client is not None else WorkspaceClient()
    parent = f"projects/{project_id}/branches/{branch_id}"
    try:
        existing_roles = _list_lakebase_roles(ws_client, parent)
        if any(_extract_postgres_role_name(role) == sp_id for role in existing_roles):
            logger.debug("Lakebase Postgres role for Service Principal '{}' already exists on '{}'.", sp_id, parent)
            return False
        _create_lakebase_sp_role(ws_client, parent, spec)
    except Exception as exc:  # noqa: BLE001
        if "already exists" in str(exc).lower():
            logger.debug("Lakebase Postgres role '{}' already exists on '{}'.", sp_id, parent)
        else:
            logger.warning(
                "Unable to ensure Lakebase Postgres role for '{}' on '{}' (run `databricks postgres create-role`): {}",
                sp_id,
                parent,
                exc,
            )
        return False

    logger.info(
        "Created Lakebase Postgres Service Principal role '{}' (role_id='{}') on '{}'.",
        sp_id,
        spec.role_id,
        parent,
    )
    return True


def ensure_active_sp_lakebase_role(
    project_id: str | None,
    *,
    branch_id: str = DEFAULT_LAKEBASE_BRANCH_ID,
    role_id: str = DEFAULT_LAKEBASE_DEPLOY_ROLE_ID,
    client: Any | None = None,
) -> bool:
    """Idempotently ensure the active Databricks Service Principal has a Lakebase Postgres role."""
    cleaned_project = (project_id or "").strip()
    if not cleaned_project:
        return False
    try:
        db_user = resolve_lakebase_db_user()
    except ValueError:
        return False
    if "@" in db_user:
        return False
    return ensure_lakebase_service_principal_role(
        LakebaseRoleSpec(
            project_id=cleaned_project,
            branch_id=branch_id,
            service_principal_id=db_user,
            role_id=role_id,
        ),
        client=client,
    )


def _extract_endpoint_ref_from_resource(ep: Any, project_id: str, branch_id: str) -> str:
    """Extract normalized `<project>.<branch>.<endpoint>` reference from one SDK or REST endpoint object."""
    ep_name = str(_get_field(ep, "name") or "").strip()
    if ep_name.startswith("projects/"):
        return _normalize_lakebase_endpoint_ref(ep_name)
    ep_uid = str(_get_field(ep, "uid") or "").strip()
    return f"{project_id}.{branch_id}.{ep_uid}" if ep_uid else ""


def _discover_lakebase_endpoint_ref(project_id: str, branch_id: str) -> str:
    """Auto-discover the first Lakebase endpoint reference via Databricks WorkspaceClient."""
    try:
        for ep in _list_lakebase_endpoints(project_id, branch_id):
            discovered = _extract_endpoint_ref_from_resource(ep, project_id, branch_id)
            if discovered:
                logger.info("Auto-discovered Lakebase endpoint reference via WorkspaceClient: '{}'", discovered)
                return discovered
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not auto-discover Lakebase endpoint reference via WorkspaceClient: {}", exc)
    return ""


def _discover_lakebase_host(project_id: str, branch_id: str) -> str:
    """Auto-discover the first Lakebase Postgres hostname via Databricks WorkspaceClient."""
    try:
        for ep in _list_lakebase_endpoints(project_id, branch_id):
            hosts = _get_field(_get_field(ep, "status"), "hosts")
            discovered = str(_get_field(hosts, "host") or "").strip()
            if discovered:
                logger.info("Auto-discovered Lakebase Postgres host from WorkspaceClient: '{}'", discovered)
                return discovered
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not auto-discover Lakebase endpoint via WorkspaceClient: {}", exc)
    return ""


def _resolve_env_value(explicit: str | None, env_var: str, default: str = "") -> str:
    """Resolve a stripped configuration value from an explicit argument, environment variable, or default."""
    if explicit and explicit.strip():
        return explicit.strip()
    env_val = os.environ.get(env_var, "").strip()
    return env_val if env_val else default


def resolve_lakebase_endpoint_ref(
    endpoint_ref: str | None = None,
    project_id: str | None = None,
    branch_id: str | None = None,
    endpoint_id: str | None = None,
) -> str:
    """Resolve the native Lakebase Structured Streaming sink endpoint (`<project-id>.<branch-id>.<endpoint-id>`).

    Precedence:
    1. Explicit `endpoint_ref` argument (accepts dotted format or `projects/<p>/branches/<b>/endpoints/<e>`).
    2. `LAKEBASE_ENDPOINT_REF` environment variable.
    3. Composed from `project_id` / `branch_id` / `endpoint_id` (falling back to env vars and WorkspaceClient).
    """
    explicit_or_env = _resolve_env_value(endpoint_ref, "LAKEBASE_ENDPOINT_REF")
    if explicit_or_env:
        normalized = _normalize_lakebase_endpoint_ref(explicit_or_env)
        logger.debug("Resolved Lakebase endpoint reference: '{}'", normalized)
        return normalized

    resolved_project = _resolve_env_value(project_id, "LAKEBASE_PROJECT_ID")
    resolved_branch = _resolve_env_value(branch_id, "LAKEBASE_BRANCH_ID", DEFAULT_LAKEBASE_BRANCH_ID)
    resolved_endpoint = _resolve_env_value(endpoint_id, "LAKEBASE_ENDPOINT_ID")

    if all((resolved_project, resolved_branch, resolved_endpoint)):
        composed = f"{resolved_project}.{resolved_branch}.{resolved_endpoint}"
        logger.debug("Composed Lakebase endpoint reference: '{}'", composed)
        return composed

    discovery_project = resolved_project if resolved_project else DEFAULT_LAKEBASE_PROJECT_ID
    discovered = _discover_lakebase_endpoint_ref(discovery_project, resolved_branch)
    if discovered:
        return discovered

    if resolved_project:
        fallback = f"{resolved_project}.{resolved_branch}.{DEFAULT_LAKEBASE_ENDPOINT_ID}"
        logger.info("Using default Lakebase endpoint ID fallback: '{}'", fallback)
        return fallback
    return ""


def resolve_lakebase_host(
    lakebase_host: str | None = None,
    project_id: str | None = None,
    branch_id: str = DEFAULT_LAKEBASE_BRANCH_ID,
) -> str:
    """Resolve Lakebase Postgres host from explicit argument, PGHOST env, or Databricks SDK auto-discovery."""
    explicit_or_env = (lakebase_host or "").strip() or os.environ.get("PGHOST", "").strip()
    if explicit_or_env:
        return explicit_or_env
    resolved_project = project_id or os.environ.get("LAKEBASE_PROJECT_ID", DEFAULT_LAKEBASE_PROJECT_ID)
    return _discover_lakebase_host(resolved_project, branch_id)


@dataclass
class LakebaseTokenProvider:
    """Thread-safe OAuth token refresher preventing 60-minute expiration in streaming and Dash pools."""

    refresh_interval_seconds: int = 45 * 60
    token_fetcher: Callable[[], str] | None = None
    clock: Callable[[], float] = time.monotonic
    endpoint_resource_name: str | None = None
    project_id: str | None = None
    branch_id: str = DEFAULT_LAKEBASE_BRANCH_ID
    endpoint_id: str = DEFAULT_LAKEBASE_ENDPOINT_ID
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _cached_bearer: str | None = field(default=None, init=False, repr=False)
    _expires_at: float = field(default=0.0, init=False, repr=False)

    def _fetch_fresh_bearer(self) -> str:
        """Mint a fresh Lakebase database credential when an endpoint is configured, else fallback to SDK OAuth."""
        if self.token_fetcher is not None:
            return self.token_fetcher().strip()

        ep_path = _resolve_optional_endpoint_resource_name(
            endpoint_resource_name=self.endpoint_resource_name,
            project_id=self.project_id,
            branch_id=self.branch_id,
            endpoint_id=self.endpoint_id,
        )
        if ep_path:
            try:
                pg_token = _fetch_lakebase_database_credential(ep_path)
                if pg_token:
                    return pg_token
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Lakebase database credential generation failed for '{}'; falling back to SDK OAuth: {}",
                    ep_path,
                    exc,
                )

        return _default_databricks_bearer_fetcher().strip()

    def get_oauth_bearer(self, *, force_refresh: bool = False) -> str:
        """Return a valid Databricks OAuth bearer value, refreshing transparently after 45 minutes."""
        now = self.clock()
        with self._lock:
            if not force_refresh and self._cached_bearer and now < self._expires_at:
                return self._cached_bearer

            fresh_bearer = self._fetch_fresh_bearer()
            if not fresh_bearer:
                raise RuntimeError("Fetched empty OAuth bearer token for Lakebase Postgres.")

            self._cached_bearer = fresh_bearer
            self._expires_at = now + max(1, self.refresh_interval_seconds)
            logger.debug("Refreshed Lakebase OAuth bearer token (TTL={}s).", self.refresh_interval_seconds)
            return self._cached_bearer

    def invalidate(self) -> None:
        """Clear the cached bearer token so the next connection request mints a fresh credential."""
        with self._lock:
            self._cached_bearer = None
            self._expires_at = 0.0
