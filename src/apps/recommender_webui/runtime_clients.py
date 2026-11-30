"""Self-contained runtime helpers for the Databricks Apps Dash WebUI (zero `src.python.*` imports)."""

from __future__ import annotations

import html
import importlib
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Final

from loguru import logger

try:
    from zerobus.sdk.shared import AckCallback as _BaseZerobusAckCallback
except ImportError:  # pragma: no cover - optional dependency fallback
    _BaseZerobusAckCallback = object  # type: ignore[misc, assignment]

# Canonical allow-list of valid e-commerce interaction event types accepted by the dev trigger endpoint
VALID_EVENT_TYPES: Final[frozenset[str]] = frozenset(
    {
        "PRODUCT_PURCHASED",
        "PRODUCT_PURCHASE_STARTED",
        "PRODUCT_ADDED_TO_CART",
        "PRODUCT_ADD_TO_WISHLIST",
        "PRODUCT_CLICK",
        "PRODUCT_SEARCH",
    }
)
_POSTGRES_CREDENTIALS_API_PATH: Final[str] = "/api/2.0/postgres/credentials"
_ENDPOINT_PATH_ENV_KEYS: Final[tuple[str, ...]] = ("ENDPOINT_NAME", "PGENDPOINT", "LAKEBASE_ENDPOINT_PATH")


def escape_like_pattern(raw_search: str, *, max_length: int = 100) -> str:
    """Escape SQL LIKE/ILIKE wildcards (`\\`, `%`, `_`) and bound query length before wrapping in `%...%`."""
    trimmed = raw_search.strip()[: max(1, max_length)]
    escaped = trimmed.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def resolve_app_db_user(explicit_user: str | None = None) -> str:
    """Resolve the Databricks Service Principal / Postgres identity, failing closed if unconfigured."""
    resolved = (explicit_user or os.environ.get("PGUSER") or os.environ.get("DATABRICKS_CLIENT_ID") or "").strip()
    if not resolved:
        raise ValueError(
            "Lakebase Postgres database identity is required via PGUSER or DATABRICKS_CLIENT_ID environment variable."
        )
    return resolved


def _find_matching_endpoint_in_project(postgres_api: Any, project_name: str, target_host: str) -> str:
    """Search branches and endpoints of a single Lakebase project for a hostname match."""
    for branch in postgres_api.list_branches(parent=project_name):
        for ep in postgres_api.list_endpoints(parent=branch.name):
            hosts = getattr(getattr(ep, "status", None), "hosts", None)
            if str(getattr(hosts, "host", "") or "").strip() == target_host:
                return str(getattr(ep, "name", "") or "").strip()
    return ""


def _discover_app_lakebase_endpoint_path(target_host: str) -> str:
    """Discover the Lakebase Autoscaling endpoint resource path matching `target_host` via WorkspaceClient."""
    if not target_host:
        return ""
    try:
        from databricks.sdk import WorkspaceClient

        client = WorkspaceClient()
        postgres_api = getattr(client, "postgres", None)
        if postgres_api is None:
            return ""
        for project in postgres_api.list_projects():
            matched = _find_matching_endpoint_in_project(postgres_api, project.name, target_host)
            if matched:
                return matched
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not discover Lakebase endpoint path for host '{}': {}", target_host, exc)
    return ""


def _normalize_endpoint_resource_path(raw_value: str) -> str:
    """Return a valid Lakebase endpoint resource path (`projects/.../endpoints/...`) when recognizable."""
    cleaned = raw_value.strip()
    if "/endpoints/" in cleaned:
        return cleaned
    if "/databases/" in cleaned and cleaned.startswith("projects/"):
        branch_prefix = cleaned.split("/databases/", 1)[0]
        return f"{branch_prefix}/endpoints/primary"
    return ""


def _resolve_app_endpoint_path(explicit_endpoint: str | None = None, pg_host: str | None = None) -> str:
    """Resolve Lakebase Autoscaling endpoint resource path from explicit arg, env vars, or host discovery."""
    if explicit_endpoint and explicit_endpoint.strip():
        return _normalize_endpoint_resource_path(explicit_endpoint) or explicit_endpoint.strip()
    for env_key in _ENDPOINT_PATH_ENV_KEYS:
        normalized = _normalize_endpoint_resource_path(os.environ.get(env_key, ""))
        if normalized:
            return normalized
    resolved_host = (pg_host or os.environ.get("PGHOST", "")).strip()
    if ".database." in resolved_host:
        return _discover_app_lakebase_endpoint_path(resolved_host)
    return ""


def _mint_lakebase_database_credential(endpoint_path: str) -> str:
    """Mint a Postgres-scoped Lakebase Autoscaling JWT using Databricks SDK or REST fallback."""
    from databricks.sdk import WorkspaceClient

    client = WorkspaceClient()
    postgres_api = getattr(client, "postgres", None)
    if postgres_api is not None and hasattr(postgres_api, "generate_database_credential"):
        cred = postgres_api.generate_database_credential(endpoint=endpoint_path)
        return str(getattr(cred, "token", "") or "").strip()

    response = client.api_client.do("POST", _POSTGRES_CREDENTIALS_API_PATH, body={"endpoint": endpoint_path})
    if isinstance(response, dict):
        return str(response.get("token", "") or "").strip()
    return ""


def _fetch_sdk_or_env_bearer() -> str:
    """Fetch an OAuth bearer token from Databricks SDK `Config().authenticate()` or env fallback."""
    from databricks.sdk.core import Config

    headers = Config().authenticate()
    auth_header = headers.get("Authorization") or headers.get("authorization") or ""
    if auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    if auth_header.strip():
        return auth_header.strip()

    env_oauth = os.environ.get("PGPASSWORD") or os.environ.get("LAKEBASE_OAUTH_TOKEN") or ""
    if env_oauth.strip():
        return env_oauth.strip()
    raise RuntimeError("Unable to obtain Databricks OAuth bearer token from Config().authenticate().")


def _default_app_bearer_fetcher(endpoint_path: str | None = None) -> str:
    """Fetch a fresh Lakebase Postgres credential or Databricks SDK OAuth bearer token."""
    resolved_endpoint = _resolve_app_endpoint_path(explicit_endpoint=endpoint_path)
    if resolved_endpoint:
        try:
            pg_token = _mint_lakebase_database_credential(resolved_endpoint)
            if pg_token:
                return pg_token
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Lakebase credential minting failed for '{}'; falling back to SDK OAuth: {}",
                resolved_endpoint,
                exc,
            )
    return _fetch_sdk_or_env_bearer()


@dataclass
class AppLakebaseTokenProvider:
    """Self-contained thread-safe 45-minute TTL Databricks OAuth bearer provider for Databricks Apps."""

    refresh_interval_seconds: int = 45 * 60
    token_fetcher: Callable[[], str] | None = None
    clock: Callable[[], float] = time.monotonic
    endpoint_path: str | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _cached_bearer: str | None = field(default=None, init=False, repr=False)
    _expires_at: float = field(default=0.0, init=False, repr=False)
    _resolved_endpoint_path: str | None = field(default=None, init=False, repr=False)

    def _fetch_bearer(self) -> str:
        """Mint a fresh bearer token, caching any discovered Lakebase endpoint path across refreshes."""
        if self.token_fetcher is not None:
            return self.token_fetcher().strip()
        if self._resolved_endpoint_path is None:
            self._resolved_endpoint_path = _resolve_app_endpoint_path(explicit_endpoint=self.endpoint_path)
        return _default_app_bearer_fetcher(endpoint_path=self._resolved_endpoint_path or None).strip()

    def get_oauth_bearer(self, *, force_refresh: bool = False) -> str:
        """Return a valid Databricks OAuth bearer token, refreshing transparently after 45 minutes."""
        now = self.clock()
        with self._lock:
            if not force_refresh and self._cached_bearer and now < self._expires_at:
                return self._cached_bearer

            fresh_bearer = self._fetch_bearer()
            if not fresh_bearer:
                raise RuntimeError("Fetched empty OAuth bearer token for Lakebase Postgres.")

            self._cached_bearer = fresh_bearer
            self._expires_at = now + max(1, self.refresh_interval_seconds)
            logger.debug("Refreshed app Lakebase OAuth bearer token (TTL={}s).", self.refresh_interval_seconds)
            return self._cached_bearer

    def invalidate(self) -> None:
        """Clear the cached bearer token so the next connection request mints a fresh credential."""
        with self._lock:
            self._cached_bearer = None
            self._expires_at = 0.0
            logger.debug("Invalidated cached app Lakebase OAuth bearer token.")


def _read_stream_bytes(contents: Any) -> bytes | None:
    """Drain and safely close a binary streaming response returned by Databricks SDK Files API."""
    if contents is None:
        return None
    try:
        payload = contents.read()
    finally:
        if hasattr(contents, "close"):
            contents.close()
    return bytes(payload) if payload else None


@dataclass
class AppVolumeFileReader:
    """Thread-safe Unity Catalog Volume binary file reader using Databricks SDK Files API.

    Databricks Apps containers do not FUSE-mount `/Volumes/...` on local POSIX disk;
    all UC Volume reads must use `WorkspaceClient().files.download(path)`.
    """

    workspace_client_factory: Callable[[], Any] | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _client: Any | None = field(default=None, init=False, repr=False)

    def _get_client(self) -> Any:
        """Lazily initialize and reuse one WorkspaceClient across concurrent thumbnail threads."""
        with self._lock:
            if self._client is None:
                if self.workspace_client_factory is not None:
                    self._client = self.workspace_client_factory()
                else:
                    from databricks.sdk import WorkspaceClient

                    self._client = WorkspaceClient()
            return self._client

    def read_bytes(self, volume_file_path: str) -> bytes | None:
        """Download binary bytes from a UC Volume path (`/Volumes/...`), returning None if unavailable."""
        normalized = volume_file_path.strip()
        if not normalized.startswith("/Volumes/"):
            return None
        try:
            response = self._get_client().files.download(normalized)
            return _read_stream_bytes(getattr(response, "contents", None))
        except Exception as exc:  # noqa: BLE001
            logger.warning("UC Volume Files API read failed for '{}': {}", normalized, exc)
            return None


def publish_zerobus_test_event(
    payload: dict[str, Any],
    target_table_fqn: str,
    *,
    stream_factory: Callable[[str, Any], Any] | None = None,
) -> tuple[int, int]:
    """Publish a single audited dev test event directly via the Databricks Zerobus SDK.

    Returns a `(acked_count, error_count)` tuple without importing `src.python.*`.
    """
    resolved_endpoint = os.environ.get("ZEROBUS_SERVER_ENDPOINT", "").strip()
    resolved_workspace = os.environ.get("DATABRICKS_HOST", "").strip()
    client_id = os.environ.get("DATABRICKS_CLIENT_ID", "").strip()
    client_secret = os.environ.get("DATABRICKS_CLIENT_SECRET", "").strip()

    if stream_factory is None and not all((resolved_endpoint, resolved_workspace, client_id, client_secret)):
        raise ValueError(
            "Zerobus test-event dispatch requires ZEROBUS_SERVER_ENDPOINT, DATABRICKS_HOST, "
            "DATABRICKS_CLIENT_ID, and DATABRICKS_CLIENT_SECRET runtime environment variables."
        )

    acked = 0
    errors = 0

    class _SingleEventCallback(_BaseZerobusAckCallback):  # type: ignore[misc]
        """Minimal AckCallback tracking durability outcome for a single dev test event."""

        def on_ack(self, _offset: Any) -> None:
            """Increment durable ack counter."""
            nonlocal acked
            acked += 1

        def on_error(self, offset: Any, error_message: str) -> None:
            """Increment error counter and emit structured warning."""
            nonlocal errors
            errors += 1
            logger.warning("Zerobus dev test event error at offset={}: {}", offset, error_message)

    callback = _SingleEventCallback()
    if stream_factory is not None:
        stream = stream_factory(target_table_fqn, callback)
    else:
        sdk_mod = importlib.import_module("zerobus.sdk.sync")
        sdk = sdk_mod.ZerobusSdk(resolved_endpoint, resolved_workspace)
        table_properties = sdk_mod.TableProperties(target_table_fqn)
        stream_options = sdk_mod.StreamConfigurationOptions(
            record_type=sdk_mod.RecordType.JSON,
            ack_callback=callback,
        )
        stream = sdk.create_stream(client_id, client_secret, table_properties, stream_options)

    try:
        if hasattr(stream, "ingest_record_offset"):
            stream.ingest_record_offset(payload)
        else:
            stream.ingest_record(payload)
        stream.flush()
    finally:
        if hasattr(stream, "close"):
            stream.close()

    resolved_acked = acked if acked > 0 else max(0, 1 - errors)
    logger.debug(
        "Published Zerobus dev test event to '{}' (acked={}, errors={}).",
        target_table_fqn,
        resolved_acked,
        errors,
    )
    return resolved_acked, errors


def render_app_fallback_svg(product_id: str) -> str:
    """Render a lightweight deterministic SVG placeholder thumbnail when a Volume image is missing."""
    safe_pid = html.escape(product_id[:24])
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" viewBox="0 0 256 256">'
        '<rect width="256" height="256" fill="#F8FAFC"/>'
        '<rect x="16" y="16" width="224" height="224" rx="18" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="2"/>'
        '<circle cx="128" cy="108" r="36" fill="#E2E8F0"/>'
        '<text x="128" y="182" text-anchor="middle" font-family="Inter,Arial,sans-serif" '
        f'font-size="16" font-weight="600" fill="#334155">{safe_pid}</text>'
        '<text x="128" y="204" text-anchor="middle" font-family="Inter,Arial,sans-serif" '
        'font-size="11" fill="#64748B">Image Unavailable</text>'
        "</svg>"
    )
