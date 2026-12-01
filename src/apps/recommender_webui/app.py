"""Private Databricks Apps Dash WebUI (Gunicorn + Dash Bootstrap Components + Smart Watermark Delta Polling)."""

from __future__ import annotations

import dataclasses
import os
from datetime import UTC, datetime
from typing import Any

import dash
import dash_bootstrap_components as dbc
from auth import extract_workspace_user_email, register_workspace_auth_guard
from backend import RecommenderBackend, create_backend_from_env
from components import (
    DEFAULT_MAX_ACTIVE_USER_INSPECTIONS,
    DEFAULT_POLL_INTERVAL_MS,
    InspectionCardOptions,
    _build_app_layout,
    render_user_inspection_card,
)
from dash import ALL, Input, Output, State, ctx
from flask import Response, jsonify, request
from loguru import logger
from models import UserRealtimeSnapshot

__all__ = [
    "DEFAULT_IMAGE_CACHE_MAX_AGE_SEC",
    "DEFAULT_MAX_ACTIVE_USER_INSPECTIONS",
    "DEFAULT_MAX_DROPDOWN_PRODUCTS",
    "DEFAULT_MAX_DROPDOWN_USERS",
    "DEFAULT_POLL_INTERVAL_MS",
    "DashboardCardRenderOptions",
    "DashboardRefreshRequest",
    "InspectionCardOptions",
    "create_dash_app",
    "create_server",
    "render_user_inspection_card",
]

# App constants and configurable timing/limit defaults
DEFAULT_IMAGE_CACHE_MAX_AGE_SEC: int = 3600  # Browser cache duration for product thumbnail images
DEFAULT_MAX_DROPDOWN_USERS: int = 2000  # Maximum user personas loaded into inspection dropdown
DEFAULT_MAX_DROPDOWN_PRODUCTS: int = 360  # Maximum catalog products loaded into dev event trigger selector
_RESHUFFLE_TRIGGERS: frozenset[str] = frozenset({"reshuffle-btn", "user-count-dropdown", "view-mode-radio"})


@dataclasses.dataclass(frozen=True)
class DashboardRefreshRequest:
    """Bundled callback inputs and UI state for one Smart Watermark Delta Polling cycle."""

    triggered: Any
    view_mode: str
    user_count: int
    specific_users: list[str] | None
    trigger_feedback_map: dict[str, str] | None
    previous_watermarks: dict[str, int] | None
    pinned_random_users: list[str] | None
    enable_dev_trigger: bool
    product_options: list[dict[str, str]]


@dataclasses.dataclass(frozen=True)
class DashboardCardRenderOptions:
    """Shared rendering configuration applied across all user inspection cards in one refresh."""

    now_utc: datetime
    enable_dev_trigger: bool
    product_options: list[dict[str, str]]
    trigger_feedback_map: dict[str, str] | None


def _register_http_routes(server: Any, backend: RecommenderBackend) -> None:
    """Register `/healthz` liveness probe and ETag-cached `/api/product-image/<product_id>` routes."""

    @server.route("/healthz")
    def healthz() -> tuple[Any, int]:
        """Databricks Apps liveness probe endpoint."""
        return jsonify({"status": "healthy", "service": "recommender_webui"}), 200

    @server.route("/api/product-image/<product_id>")
    def product_image(product_id: str) -> Response:
        """Serve cached `.webp` or `.svg` product thumbnails with ETag-revalidated private caching."""
        data, mime_type, etag = backend.load_product_image_bytes(product_id)
        if request.headers.get("If-None-Match") == etag:
            return Response(status=304, headers={"ETag": etag})
        return Response(
            data,
            mimetype=mime_type,
            headers={
                "Cache-Control": f"private, max-age={DEFAULT_IMAGE_CACHE_MAX_AGE_SEC}, must-revalidate",
                "ETag": etag,
            },
        )


def _build_dropdown_options(backend: RecommenderBackend) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Load initial user selector options and dev test-event product dropdown options from the backend."""
    all_users = backend.list_all_users(limit=DEFAULT_MAX_DROPDOWN_USERS)
    user_dropdown_options = [
        {
            "label": f"{u.user_id} | {u.gender} {u.age_group} | {u.persona_segment}",
            "value": u.user_id,
        }
        for u in all_users
    ]
    product_options = [
        {
            "label": (
                f"{p['product_id']} — {p.get('brand', '')} · {p['product_name']} "
                f"(${float(p['unit_price_usd']):.2f} · {p.get('price_category', 'MID_RANGE')})"
            ),
            "value": p["product_id"],
        }
        for p in backend.list_catalog_products(limit=DEFAULT_MAX_DROPDOWN_PRODUCTS)
    ]
    return user_dropdown_options, product_options


def _resolve_triggered_product_id(
    target_uid: str,
    selected_products: list[str | None],
    product_ids_meta: list[dict[str, Any]],
) -> str | None:
    """Locate the currently selected SKU in the product dropdown matching `target_uid`."""
    return next(
        (
            pid
            for pid, meta in zip(selected_products, product_ids_meta, strict=False)
            if str(meta.get("user_id")) == target_uid and pid
        ),
        None,
    )


def _resolve_target_user_ids(
    backend: RecommenderBackend,
    refresh_req: DashboardRefreshRequest,
    count: int,
) -> tuple[list[str], list[str]]:
    """Resolve the active list of user IDs to display and updated random-mode pool."""
    next_random_pool = list(refresh_req.pinned_random_users or [])
    if refresh_req.view_mode == "pinned" and refresh_req.specific_users:
        return list(refresh_req.specific_users), next_random_pool
    if refresh_req.view_mode == "random":
        if refresh_req.triggered in _RESHUFFLE_TRIGGERS or len(next_random_pool) != count:
            next_random_pool = backend.fetch_random_user_ids(limit=count)
        return next_random_pool, next_random_pool
    return backend.fetch_live_active_user_ids(limit=count), next_random_pool


def _build_dashboard_cards(
    snapshots: list[UserRealtimeSnapshot],
    prev_wm: dict[str, int],
    current_wm: dict[str, int],
    options: DashboardCardRenderOptions,
) -> list[dbc.Card]:
    """Render user inspection cards highlighting cards whose carousel version advanced."""
    feedback_lookup = options.trigger_feedback_map or {}
    return [
        render_user_inspection_card(
            snap,
            InspectionCardOptions(
                just_updated=(
                    snap.profile.user_id in prev_wm
                    and current_wm.get(snap.profile.user_id, 0) > prev_wm[snap.profile.user_id]
                ),
                now_utc=options.now_utc,
                enable_dev_trigger=options.enable_dev_trigger,
                product_options=options.product_options,
                trigger_feedback=feedback_lookup.get(snap.profile.user_id),
            ),
        )
        for snap in snapshots
    ]


def _register_polling_callback(dash_app: dash.Dash) -> None:
    """Register the Smart Watermark polling interval toggle callback."""

    @dash_app.callback(
        Output("poll-interval", "interval"),
        Output("poll-interval", "disabled"),
        Input("poll-cadence-dropdown", "value"),
    )
    def _configure_polling(cadence_ms: int) -> tuple[int, bool]:
        """Toggle Smart Watermark polling cadence or pause interval updates."""
        if not cadence_ms or int(cadence_ms) <= 0:
            logger.debug("WebUI Smart Watermark polling paused.")
            return DEFAULT_POLL_INTERVAL_MS, True
        logger.debug("WebUI Smart Watermark polling cadence set to {}ms.", int(cadence_ms))
        return int(cadence_ms), False


def _register_dev_trigger_callback(dash_app: dash.Dash, backend: RecommenderBackend) -> None:
    """Register the pattern-matching callback dispatching audited dev test events."""

    @dash_app.callback(
        Output("trigger-feedback-store", "data"),
        Input({"type": "trigger-btn", "user_id": ALL, "event_type": ALL}, "n_clicks"),
        State({"type": "trigger-product", "user_id": ALL}, "value"),
        State({"type": "trigger-product", "user_id": ALL}, "id"),
        State("trigger-feedback-store", "data"),
        prevent_initial_call=True,
    )
    def _handle_dev_test_trigger(
        n_clicks_list: list[int | None],
        selected_products: list[str | None],
        product_ids_meta: list[dict[str, Any]],
        current_feedback: dict[str, str],
    ) -> dict[str, str]:
        """Dispatch audited dev Zerobus test event for the clicked user card."""
        if not ctx.triggered_id or not any(n_clicks_list):
            return dash.no_update  # type: ignore[return-value]

        trig = ctx.triggered_id
        target_uid = str(trig["user_id"])
        event_type = str(trig["event_type"])
        selected_pid = _resolve_triggered_product_id(target_uid, selected_products, product_ids_meta)
        if not selected_pid:
            return dash.no_update  # type: ignore[return-value]

        viewer = extract_workspace_user_email() or "local-dev@workspace"
        logger.info(
            "UI dev test-event click: viewer={} user_id={} product_id={} event_type={}",
            viewer,
            target_uid,
            selected_pid,
            event_type,
        )
        result = backend.trigger_dev_test_event(
            user_id=target_uid,
            product_id=str(selected_pid),
            event_type=event_type,
            triggered_by_email=viewer,
        )
        updated = dict(current_feedback or {})
        updated[target_uid] = str(result.get("message", "Test event dispatched."))
        return updated


def _execute_dashboard_refresh(
    backend: RecommenderBackend,
    refresh_req: DashboardRefreshRequest,
) -> tuple[Any, Any, Any, Any, Any]:
    """Execute Smart Watermark Delta Polling and build refreshed dashboard outputs."""
    count = max(1, int(refresh_req.user_count or DEFAULT_MAX_ACTIVE_USER_INSPECTIONS))
    prev_wm = dict(refresh_req.previous_watermarks or {})
    target_user_ids, next_random_pool = _resolve_target_user_ids(backend, refresh_req, count)
    current_wm = backend.fetch_watermarks(target_user_ids)
    is_unchanged_poll = (
        refresh_req.triggered == "poll-interval"
        and current_wm == prev_wm
        and set(target_user_ids) == set(prev_wm.keys())
    )
    if is_unchanged_poll:
        return (dash.no_update, dash.no_update, dash.no_update, dash.no_update, dash.no_update)

    viewer_email = extract_workspace_user_email() or "authenticated-workspace-user"
    snapshots = backend.fetch_user_snapshots(target_user_ids, viewer_email=viewer_email)
    now_utc = datetime.now(UTC)
    cards = _build_dashboard_cards(
        snapshots,
        prev_wm,
        current_wm,
        DashboardCardRenderOptions(
            now_utc=now_utc,
            enable_dev_trigger=refresh_req.enable_dev_trigger,
            product_options=refresh_req.product_options,
            trigger_feedback_map=refresh_req.trigger_feedback_map,
        ),
    )
    logger.debug(
        "Dashboard refreshed (trigger={}, mode={}, rendered_cards={}, viewer={}).",
        refresh_req.triggered,
        refresh_req.view_mode,
        len(cards),
        viewer_email,
    )
    status_text = (
        f"Mode: {refresh_req.view_mode.upper()} · Showing {len(cards)} user(s) · "
        f"Last synced {now_utc.strftime('%H:%M:%S UTC')}"
    )
    viewer_pill = dbc.Badge(f"Workspace User: {viewer_email}", color="dark", pill=True, className="px-3 py-2")
    return cards, current_wm, next_random_pool, status_text, viewer_pill


def _register_dashboard_refresh_callback(
    dash_app: dash.Dash,
    backend: RecommenderBackend,
    *,
    enable_dev_trigger: bool,
    product_options: list[dict[str, str]],
) -> None:
    """Register the Smart Watermark Delta Polling callback refreshing rendered user cards."""

    @dash_app.callback(
        Output("user-cards-container", "children"),
        Output("user-version-watermarks", "data"),
        Output("pinned-random-users", "data"),
        Output("live-sync-status-bar", "children"),
        Output("viewer-identity-pill", "children"),
        Input("poll-interval", "n_intervals"),
        Input("view-mode-radio", "value"),
        Input("user-count-dropdown", "value"),
        Input("specific-users-dropdown", "value"),
        Input("reshuffle-btn", "n_clicks"),
        Input("refresh-now-btn", "n_clicks"),
        Input("trigger-feedback-store", "data"),
        State("user-version-watermarks", "data"),
        State("pinned-random-users", "data"),
    )
    def _refresh_dashboard(  # noqa: PLR0913
        _n_intervals: int,
        view_mode: str,
        user_count: int,
        specific_users: list[str] | None,
        _reshuffle_clicks: int | None,
        _refresh_clicks: int | None,
        trigger_feedback_map: dict[str, str] | None,
        previous_watermarks: dict[str, int] | None,
        pinned_random_users: list[str] | None,
    ) -> tuple[Any, Any, Any, Any, Any]:
        """Execute Smart Watermark Delta Polling and render updated user cards with zero DOM flicker."""
        return _execute_dashboard_refresh(
            backend,
            DashboardRefreshRequest(
                triggered=ctx.triggered_id,
                view_mode=view_mode,
                user_count=user_count,
                specific_users=specific_users,
                trigger_feedback_map=trigger_feedback_map,
                previous_watermarks=previous_watermarks,
                pinned_random_users=pinned_random_users,
                enable_dev_trigger=enable_dev_trigger,
                product_options=product_options,
            ),
        )


def create_dash_app(backend: RecommenderBackend | None = None) -> dash.Dash:
    """Create and configure the workspace-private Databricks Apps Dash application."""
    resolved_backend = backend or create_backend_from_env()
    enable_dev_trigger = os.getenv("ENABLE_TEST_EVENT_TRIGGER", "false").lower() == "true"

    dash_app = dash.Dash(
        __name__,
        external_stylesheets=[dbc.themes.BOOTSTRAP],
        title="Real-Time E-Commerce Recommender Inspector",
        suppress_callback_exceptions=True,
    )
    register_workspace_auth_guard(dash_app.server)
    _register_http_routes(dash_app.server, resolved_backend)

    user_dropdown_options, product_options = _build_dropdown_options(resolved_backend)
    logger.info(
        "Initialized Dash WebUI (backend={}, users_loaded={}, products_loaded={}, dev_trigger={}).",
        type(resolved_backend).__name__,
        len(user_dropdown_options),
        len(product_options),
        enable_dev_trigger,
    )

    dash_app.layout = _build_app_layout(user_dropdown_options)
    _register_polling_callback(dash_app)
    _register_dev_trigger_callback(dash_app, resolved_backend)
    _register_dashboard_refresh_callback(
        dash_app,
        resolved_backend,
        enable_dev_trigger=enable_dev_trigger,
        product_options=product_options,
    )
    return dash_app


def create_server() -> Any:
    """WSGI application factory for Gunicorn (`gunicorn 'app:create_server()'`)."""
    logger.info("Creating Gunicorn WSGI server for recommender_webui.")
    return create_dash_app().server


def __getattr__(name: str) -> Any:
    """Lazily materialize module-level `app`/`server` for `gunicorn app:server` without side effects on import."""
    if name in ("app", "server"):
        dash_app = create_dash_app()
        globals()["app"] = dash_app
        globals()["server"] = dash_app.server
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


if __name__ == "__main__":
    # Production runs via Gunicorn (`app.yaml` binds 0.0.0.0:${DATABRICKS_APP_PORT:-8000}).
    host = os.environ.get("DATABRICKS_APP_HOST", "127.0.0.1")
    port = int(os.environ.get("DATABRICKS_APP_PORT", "8000"))
    logger.info("Starting local Dash development server on http://{}:{}", host, port)
    create_dash_app().run(host=host, port=port, debug=False)
