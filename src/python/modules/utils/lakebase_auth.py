"""Shared 45-minute TTL Databricks OAuth bearer provider for Lakebase Postgres connections."""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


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


@dataclass
class LakebaseTokenProvider:
    """Thread-safe OAuth token refresher preventing 60-minute expiration in streaming and Dash pools."""

    refresh_interval_seconds: int = 45 * 60
    token_fetcher: Callable[[], str] | None = None
    clock: Callable[[], float] = time.monotonic
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _cached_bearer: str | None = field(default=None, init=False, repr=False)
    _expires_at: float = field(default=0.0, init=False, repr=False)

    def get_oauth_bearer(self, *, force_refresh: bool = False) -> str:
        """Return a valid Databricks OAuth bearer value, refreshing transparently after 45 minutes."""
        now = self.clock()
        with self._lock:
            if not force_refresh and self._cached_bearer and now < self._expires_at:
                return self._cached_bearer

            fetcher = self.token_fetcher or _default_databricks_bearer_fetcher
            fresh_bearer = fetcher().strip()
            if not fresh_bearer:
                raise RuntimeError("Fetched empty OAuth bearer token for Lakebase Postgres.")

            self._cached_bearer = fresh_bearer
            self._expires_at = now + max(1, self.refresh_interval_seconds)
            logger.debug("Refreshed Lakebase OAuth bearer token (TTL=%ss).", self.refresh_interval_seconds)
            return self._cached_bearer

    def invalidate(self) -> None:
        """Clear the cached bearer token so the next connection request mints a fresh credential."""
        with self._lock:
            self._cached_bearer = None
            self._expires_at = 0.0
