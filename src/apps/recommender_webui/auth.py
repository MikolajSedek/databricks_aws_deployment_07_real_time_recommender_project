"""Fail-closed Databricks Workspace user identity middleware for the private Dash WebUI."""

from __future__ import annotations

import os
from typing import Any

from flask import Flask, Response, jsonify, request


def extract_workspace_user_email() -> str | None:
    """Return the authenticated Databricks workspace user email/name forwarded by the Apps proxy."""
    return request.headers.get("X-Forwarded-Email") or request.headers.get("X-Forwarded-User")


def register_workspace_auth_guard(server: Flask) -> None:
    """Attach a fail-closed before_request hook ensuring only authenticated workspace users access the app."""

    @server.before_request
    def _enforce_databricks_workspace_user() -> tuple[Response, int] | None:
        if request.path == "/healthz":
            return None

        require_auth = os.getenv("REQUIRE_DATABRICKS_USER_AUTH", "true").lower() == "true"
        if not require_auth:
            return None

        if not extract_workspace_user_email():
            payload: dict[str, Any] = {
                "error": "Unauthorized",
                "detail": "Access restricted to authenticated Databricks workspace users.",
            }
            return jsonify(payload), 401
        return None
