"""Fail-closed Databricks Workspace user identity middleware for the private Dash WebUI."""

from __future__ import annotations

import os
from typing import Any, Final

from flask import Flask, Response, jsonify, request

_LOCKED_AUTH_ENVIRONMENTS: Final[frozenset[str]] = frozenset({"prod", "production", "staging"})


def extract_workspace_user_email() -> str | None:
    """Return the authenticated Databricks workspace user email/name forwarded by the Apps proxy."""
    return request.headers.get("X-Forwarded-Email") or request.headers.get("X-Forwarded-User")


def _is_auth_required() -> bool:
    """Return True unless explicitly disabled in a non-staging/non-production local dev environment."""
    app_env = (os.getenv("APP_ENV") or os.getenv("DATABRICKS_BUNDLE_TARGET") or "").strip().lower()
    if app_env in _LOCKED_AUTH_ENVIRONMENTS:
        return True
    return os.getenv("REQUIRE_DATABRICKS_USER_AUTH", "true").strip().lower() == "true"


def register_workspace_auth_guard(server: Flask) -> None:
    """Attach a fail-closed before_request hook ensuring only authenticated workspace users access the app."""

    @server.before_request
    def _enforce_databricks_workspace_user() -> tuple[Response, int] | None:
        if request.path == "/healthz":
            return None

        if not _is_auth_required():
            return None

        if not extract_workspace_user_email():
            payload: dict[str, Any] = {
                "error": "Unauthorized",
                "detail": "Access restricted to authenticated Databricks workspace users.",
            }
            return jsonify(payload), 401
        return None
