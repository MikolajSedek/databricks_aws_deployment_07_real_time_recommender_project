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


def _default_app_bearer_fetcher() -> str:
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


@dataclass
class AppLakebaseTokenProvider:
    """Self-contained thread-safe 45-minute TTL Databricks OAuth bearer provider for Databricks Apps."""

    refresh_interval_seconds: int = 45 * 60
    token_fetcher: Callable[[], str] | None = None
    clock: Callable[[], float] = time.monotonic
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _cached_bearer: str | None = field(default=None, init=False, repr=False)
    _expires_at: float = field(default=0.0, init=False, repr=False)

    def get_oauth_bearer(self, *, force_refresh: bool = False) -> str:
        """Return a valid Databricks OAuth bearer token, refreshing transparently after 45 minutes."""
        now = self.clock()
        with self._lock:
            if not force_refresh and self._cached_bearer and now < self._expires_at:
                return self._cached_bearer

            fetcher = self.token_fetcher or _default_app_bearer_fetcher
            fresh_bearer = fetcher().strip()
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

    class _SingleEventCallback:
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
