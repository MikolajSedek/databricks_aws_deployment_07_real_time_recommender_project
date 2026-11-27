"""Private Databricks Apps Dash WebUI (Gunicorn + Dash Bootstrap Components + Smart Watermark Delta Polling)."""

from __future__ import annotations

import os
from datetime import UTC, datetime
from typing import Any

import dash
import dash_bootstrap_components as dbc
from auth import extract_workspace_user_email, register_workspace_auth_guard
from backend import RecommenderBackend, create_backend_from_env
from dash import ALL, Input, Output, State, ctx, dcc, html
from flask import Response, jsonify, request
from loguru import logger
from models import CarouselRecommendation, UserEventCard, UserRealtimeSnapshot

_EVENT_BADGE_COLORS: dict[str, str] = {
    "PRODUCT_PURCHASED": "success",
    "PRODUCT_PURCHASE_STARTED": "info",
    "PRODUCT_ADDED_TO_CART": "primary",
    "PRODUCT_ADD_TO_WISHLIST": "warning",
    "PRODUCT_CLICK": "secondary",
    "PRODUCT_SEARCH": "light",
}

_TIER_LABELS: dict[str, tuple[str, str]] = {
    "P2P_LGBM": ("Tier 1: Item2Item LGBM", "primary"),
    "SUBCAT_SIM_BESTSELLER": ("Tier 2: Subcategory Bestseller", "info"),
    "CAT_SIM_BESTSELLER": ("Tier 3: Category Bestseller", "warning"),
    "DEMOGRAPHIC_GLOBAL_BESTSELLER": ("Tier 4: Demographic Bestseller", "secondary"),
}

_PRICE_TIER_COLORS: dict[str, str] = {
    "BUDGET": "success",
    "MID_RANGE": "info",
    "PREMIUM": "warning",
    "LUXURY": "dark",
}

# App constants and configurable timing/limit defaults
DEFAULT_POLL_INTERVAL_MS: int = 2000  # Interval in milliseconds for WebUI client polling
DEFAULT_IMAGE_CACHE_MAX_AGE_SEC: int = 3600  # Browser cache duration for product thumbnail images
DEFAULT_MAX_DROPDOWN_USERS: int = 2000  # Maximum user personas loaded into inspection dropdown
DEFAULT_MAX_DROPDOWN_PRODUCTS: int = 360  # Maximum catalog products loaded into dev event trigger selector
DEFAULT_MAX_ACTIVE_USER_INSPECTIONS: int = 10  # Maximum active user cards displayed simultaneously
_RESHUFFLE_TRIGGERS: frozenset[str] = frozenset({"reshuffle-btn", "user-count-dropdown", "view-mode-radio"})


def _format_freshness_label(updated_at: datetime, now_utc: datetime) -> tuple[str, bool]:
    """Return human-readable age text and True when updated within the last 10 seconds."""
    ts = updated_at.astimezone(UTC) if updated_at.tzinfo else updated_at.replace(tzinfo=UTC)
    delta_s = max(0, int((now_utc - ts).total_seconds()))
    if delta_s < 60:
        return f"Updated {delta_s}s ago", delta_s <= 10
    if delta_s < 3600:
        return f"Updated {delta_s // 60}m ago", False
    return f"Updated {delta_s // 3600}h ago", False


def _render_rank_delta_badge(item: CarouselRecommendation) -> dbc.Badge | None:
    """Render inline real-time movement badge (`NEW`, `▲ +N`, `▼ -N`) or omit when unchanged."""
    if item.is_new:
        return dbc.Badge("NEW", className="badge-delta-new ms-1", pill=True)
    if item.rank_delta is not None and item.rank_delta > 0:
        return dbc.Badge(f"▲ +{item.rank_delta}", className="badge-delta-up ms-1", pill=True)
    if item.rank_delta is not None and item.rank_delta < 0:
        return dbc.Badge(f"▼ {item.rank_delta}", className="badge-delta-down ms-1", pill=True)
    return None


def _render_event_details_column(event: UserEventCard, is_latest_trigger: bool) -> dbc.Col:
    """Render the product metadata, taxonomy, price tier, and description column for an event row."""
    ts_label = event.event_timestamp.strftime("%Y-%m-%d %H:%M:%S UTC")
    price_tier_color = _PRICE_TIER_COLORS.get(event.price_category, "secondary")
    brand_prefix = f"{event.brand} · " if event.brand else ""
    latest_badge = (
        dbc.Badge("LATEST TRIGGER", color="success", className="ms-2", pill=True) if is_latest_trigger else None
    )

    return dbc.Col(
        [
            html.Div(
                [
                    html.Span(f"#{event.event_rank} ", className="text-muted small fw-semibold"),
                    html.Strong(event.product_name, title=event.product_description, className="small"),
                    latest_badge,
                ],
                className="d-flex align-items-center flex-wrap",
            ),
            html.Div(
                [
                    html.Span(
                        f"{brand_prefix}{event.category} / {event.subcategory} · "
                        f"${event.unit_price_usd:.2f} · {ts_label}",
                        className="text-muted me-1",
                    ),
                    dbc.Badge(
                        event.price_category.replace("_", " "),
                        color=price_tier_color,
                        className="me-1",
                        style={"fontSize": "0.62rem"},
                    ),
                    dbc.Badge(
                        f"{event.target_gender} · {event.target_age_group}",
                        color="light",
                        text_color="dark",
                        className="border",
                        style={"fontSize": "0.62rem"},
                    ),
                ],
                className="d-flex align-items-center flex-wrap gap-1",
                style={"fontSize": "0.75rem"},
            ),
            html.Div(
                event.product_description,
                className="text-secondary text-truncate",
                style={"fontSize": "0.75rem", "maxWidth": "460px"},
                title=event.product_description,
            ),
        ]
    )


def _render_event_badges_column(event: UserEventCard) -> dbc.Col:
    """Render the right-aligned event-type and points badge column for an event row."""
    badge_color = _EVENT_BADGE_COLORS.get(event.event_type, "secondary")
    text_color = "dark" if badge_color == "light" else "white"
    return dbc.Col(
        [
            dbc.Badge(
                event.event_type.replace("PRODUCT_", ""),
                color=badge_color,
                text_color=text_color,
                className="me-1",
            ),
            dbc.Badge(f"+{int(event.event_points)} pts", color="dark", pill=True),
        ],
        width="auto",
        className="text-end",
    )


def _render_event_row(event: UserEventCard, is_latest_trigger: bool) -> dbc.ListGroupItem:
    """Render one interaction row inside the user's rolling last-20 events timeline."""
    thumb_col = dbc.Col(
        html.Img(src=event.image_url, className="thumb-sm", alt=event.product_name),
        width="auto",
        className="pe-2",
    )
    return dbc.ListGroupItem(
        dbc.Row(
            [
                thumb_col,
                _render_event_details_column(event, is_latest_trigger=is_latest_trigger),
                _render_event_badges_column(event),
            ],
            className="align-items-center g-1",
        ),
        className="py-2 px-2",
    )


def _render_carousel_item_card(item: CarouselRecommendation) -> dbc.Card:
    """Render a single ranked recommendation card inside the 10-item horizontal carousel."""
    tier_text, tier_color = _TIER_LABELS.get(item.provenance_tier, (item.provenance_tier, "secondary"))
    price_tier_color = _PRICE_TIER_COLORS.get(item.price_category, "secondary")
    delta_badge = _render_rank_delta_badge(item)
    subcat_label = item.subcategory.replace("_", " ")
    brand_subcat = f"{item.brand} · {subcat_label}" if item.brand else subcat_label

    return dbc.Card(
        [
            html.Div(
                [
                    dbc.Badge(f"#{item.rank}", color="dark", className="me-1"),
                    delta_badge,
                    html.Span(f"${item.unit_price_usd:.2f}", className="ms-auto fw-bold small text-success"),
                ],
                className="d-flex align-items-center px-2 pt-2 pb-1",
            ),
            html.Img(src=item.image_url, className="thumb-carousel", alt=item.product_name),
            dbc.CardBody(
                [
                    html.Div(item.product_name, className="fw-semibold small", title=item.product_name),
                    html.Div(brand_subcat, className="text-muted", style={"fontSize": "0.72rem"}),
                    html.Div(
                        [
                            dbc.Badge(
                                item.price_category.replace("_", " "),
                                color=price_tier_color,
                                style={"fontSize": "0.62rem"},
                            ),
                            dbc.Badge(
                                f"{item.target_gender} · {item.target_age_group}",
                                color="light",
                                text_color="dark",
                                className="border",
                                style={"fontSize": "0.62rem"},
                            ),
                        ],
                        className="d-flex flex-wrap gap-1 mt-1",
                    ),
                    html.P(
                        item.product_description,
                        className="text-secondary mb-2 mt-1",
                        style={"fontSize": "0.72rem", "lineHeight": "1.2"},
                        title=item.product_description,
                    ),
                    html.Div(
                        [
                            dbc.Badge(tier_text, color=tier_color, className="me-1", style={"fontSize": "0.65rem"}),
                            dbc.Badge(f"Score {item.score:.2f}", color="light", text_color="dark"),
                        ],
                        className="d-flex flex-wrap gap-1 mt-auto",
                    ),
                ],
                className="p-2 d-flex flex-column",
            ),
        ],
        className="carousel-item-card shadow-sm",
    )


def _render_inspection_card_header(
    snapshot: UserRealtimeSnapshot,
    freshness_text: str,
    is_hot: bool,
    just_updated: bool,
) -> dbc.CardHeader:
    """Render card header displaying user persona attributes and freshness/exclusion stats."""
    uid = snapshot.profile.user_id
    return dbc.CardHeader(
        dbc.Row(
            [
                dbc.Col(
                    [
                        html.Span(uid, className="fw-bold me-2"),
                        dbc.Badge(snapshot.profile.gender, color="secondary", className="me-1"),
                        dbc.Badge(snapshot.profile.age_group, color="secondary", className="me-1"),
                        dbc.Badge(snapshot.profile.persona_segment, color="info", className="me-1"),
                        dbc.Badge(f"Budget: {snapshot.profile.budget_tier}", color="dark", className="me-1"),
                    ],
                    md=7,
                ),
                dbc.Col(
                    [
                        dbc.Badge(f"v{snapshot.carousel_version}", color="primary", className="me-1", pill=True),
                        dbc.Badge(
                            freshness_text,
                            color="success" if (is_hot or just_updated) else "secondary",
                            className="me-2",
                            pill=True,
                        ),
                        dbc.Badge(
                            f"Excl 30m: {snapshot.excluded_30m_count} | "
                            f"Cart/WL: {snapshot.excluded_cart_wishlist_count} | "
                            f"90d Bought: {snapshot.excluded_90d_purchased_count}",
                            color="light",
                            text_color="dark",
                            className="border",
                        ),
                    ],
                    md=5,
                    className="text-md-end",
                ),
            ],
            className="align-items-center g-1",
        )
    )


def _render_dev_trigger_footer(
    uid: str,
    default_pid: str | None,
    product_options: list[dict[str, str]],
    trigger_feedback: str | None,
) -> dbc.CardFooter:
    """Render interactive event simulation footer allowing real-time event triggers for dev testing."""
    return dbc.CardFooter(
        [
            dbc.Row(
                [
                    dbc.Col(
                        dcc.Dropdown(
                            id={"type": "trigger-product", "user_id": uid},
                            options=product_options,
                            value=default_pid,
                            clearable=False,
                            placeholder="Select SKU to simulate event...",
                            style={"fontSize": "0.85rem"},
                        ),
                        md=5,
                    ),
                    dbc.Col(
                        dbc.ButtonGroup(
                            [
                                dbc.Button(
                                    "Click (+15)",
                                    id={"type": "trigger-btn", "user_id": uid, "event_type": "PRODUCT_CLICK"},
                                    color="secondary",
                                    size="sm",
                                ),
                                dbc.Button(
                                    "Wishlist (+35)",
                                    id={"type": "trigger-btn", "user_id": uid, "event_type": "PRODUCT_ADD_TO_WISHLIST"},
                                    color="warning",
                                    size="sm",
                                ),
                                dbc.Button(
                                    "Add to Cart (+50)",
                                    id={"type": "trigger-btn", "user_id": uid, "event_type": "PRODUCT_ADDED_TO_CART"},
                                    color="primary",
                                    size="sm",
                                ),
                                dbc.Button(
                                    "Purchase (+100)",
                                    id={"type": "trigger-btn", "user_id": uid, "event_type": "PRODUCT_PURCHASED"},
                                    color="success",
                                    size="sm",
                                ),
                            ],
                            size="sm",
                        ),
                        md=7,
                        className="d-flex align-items-center justify-content-md-end flex-wrap gap-1",
                    ),
                ],
                className="align-items-center g-2",
            ),
            (
                dbc.Alert(trigger_feedback, color="success", className="mt-2 mb-0 py-1 px-2 small")
                if trigger_feedback
                else None
            ),
        ],
        className="bg-light",
    )


def render_user_inspection_card(
    snapshot: UserRealtimeSnapshot,
    *,
    just_updated: bool,
    now_utc: datetime,
    enable_dev_trigger: bool,
    product_options: list[dict[str, str]],
    trigger_feedback: str | None = None,
) -> dbc.Card:
    """Render a complete split user inspection card with last-20 events, 10-item carousel, and dev trigger."""
    freshness_text, is_hot = _format_freshness_label(snapshot.updated_at, now_utc)
    uid = snapshot.profile.user_id

    default_pid = (
        snapshot.carousel[0].product_id
        if snapshot.carousel
        else (product_options[0]["value"] if product_options else None)
    )
    trigger_bar = (
        _render_dev_trigger_footer(uid, default_pid, product_options, trigger_feedback) if enable_dev_trigger else None
    )
    card_classes = "mb-4 shadow-sm card-just-updated" if just_updated else "mb-4 shadow-sm"
    return dbc.Card(
        [
            _render_inspection_card_header(snapshot, freshness_text, is_hot, just_updated),
            dbc.CardBody(
                [
                    html.H6("Live Top-10 Recommended Product Carousel", className="fw-semibold mb-2"),
                    html.Div(
                        [_render_carousel_item_card(item) for item in snapshot.carousel],
                        className="carousel-strip mb-3",
                    ),
                    html.H6(
                        f"Last {len(snapshot.recent_events)} User Interaction Events (Newest First)",
                        className="fw-semibold mb-2",
                    ),
                    html.Div(
                        dbc.ListGroup(
                            [
                                _render_event_row(evt, is_latest_trigger=(evt.event_rank == 1 and just_updated))
                                for evt in snapshot.recent_events
                            ],
                            flush=True,
                        ),
                        className="events-scroll-panel border rounded",
                    ),
                ]
            ),
            trigger_bar,
        ],
        className=card_classes,
    )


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


def _build_header_row() -> dbc.Row:
    """Build the top-level page title banner and workspace viewer identity badge row."""
    return dbc.Row(
        [
            dbc.Col(
                [
                    html.H3("Real-Time E-Commerce Recommender Inspector", className="mb-0 fw-bold"),
                    html.Small(
                        "Zerobus -> Lakeflow SDP -> MLflow 3 LGBMRanker -> transformWithState -> Lakebase",
                        className="text-muted",
                    ),
                ],
                md=8,
            ),
            dbc.Col(
                html.Div(id="viewer-identity-pill", className="text-md-end mt-2 mt-md-0"),
                md=4,
            ),
        ],
        className="align-items-center mb-3 pb-2 border-bottom",
    )


def _build_mode_and_cadence_cols() -> list[dbc.Col]:
    """Build view-mode radio, user-count dropdown, and smart polling cadence dropdown columns."""
    return [
        dbc.Col(
            [
                dbc.Label("User View Mode", className="small fw-semibold mb-1"),
                dbc.RadioItems(
                    id="view-mode-radio",
                    options=[
                        {"label": "Live Active Feed", "value": "live"},
                        {"label": "Random N Users", "value": "random"},
                        {"label": "Pinned Specific Users", "value": "pinned"},
                    ],
                    value="live",
                    inline=True,
                ),
            ],
            md=4,
        ),
        dbc.Col(
            [
                dbc.Label("Users to Display", className="small fw-semibold mb-1"),
                dcc.Dropdown(
                    id="user-count-dropdown",
                    options=[{"label": f"{n} Users", "value": n} for n in (5, 10, 20, 50)],
                    value=DEFAULT_MAX_ACTIVE_USER_INSPECTIONS,
                    clearable=False,
                ),
            ],
            md=2,
        ),
        dbc.Col(
            [
                dbc.Label("Smart Poll Cadence", className="small fw-semibold mb-1"),
                dcc.Dropdown(
                    id="poll-cadence-dropdown",
                    options=[
                        {"label": "1s (Live)", "value": 1000},
                        {"label": "2s (Default)", "value": DEFAULT_POLL_INTERVAL_MS},
                        {"label": "5s", "value": 5000},
                        {"label": "Paused", "value": 0},
                    ],
                    value=DEFAULT_POLL_INTERVAL_MS,
                    clearable=False,
                ),
            ],
            md=2,
        ),
    ]


def _build_actions_and_pinned_cols(user_dropdown_options: list[dict[str, str]]) -> list[dbc.Col]:
    """Build action buttons and pinned-user multi-select columns."""
    return [
        dbc.Col(
            [
                dbc.Label("Actions", className="small fw-semibold mb-1 d-block"),
                dbc.ButtonGroup(
                    [
                        dbc.Button("Reshuffle Random", id="reshuffle-btn", color="outline-primary", size="sm"),
                        dbc.Button("Refresh Now", id="refresh-now-btn", color="primary", size="sm"),
                    ]
                ),
            ],
            md=4,
            className="text-md-end",
        ),
        dbc.Col(
            [
                dbc.Label("Select Specific Users (Pinned Mode)", className="small fw-semibold mt-2 mb-1"),
                dcc.Dropdown(
                    id="specific-users-dropdown",
                    options=user_dropdown_options,
                    value=[],
                    multi=True,
                    placeholder="Search by user_id or persona segment...",
                ),
            ],
            md=12,
        ),
    ]


def _build_controls_card(user_dropdown_options: list[dict[str, str]]) -> dbc.Card:
    """Build the filter, polling cadence, view mode, and pinned-users control panel."""
    return dbc.Card(
        dbc.CardBody(
            dbc.Row(
                _build_mode_and_cadence_cols() + _build_actions_and_pinned_cols(user_dropdown_options), className="g-2"
            )
        ),
        className="mb-3 shadow-sm",
    )


def _build_app_layout(user_dropdown_options: list[dict[str, str]]) -> dbc.Container:
    """Assemble the complete Dash container layout with client stores, interval timer, and cards slot."""
    return dbc.Container(
        [
            dcc.Store(id="user-version-watermarks", data={}),
            dcc.Store(id="pinned-random-users", data=[]),
            dcc.Store(id="trigger-feedback-store", data={}),
            dcc.Interval(id="poll-interval", interval=DEFAULT_POLL_INTERVAL_MS, n_intervals=0, disabled=False),
            _build_header_row(),
            _build_controls_card(user_dropdown_options),
            html.Div(id="live-sync-status-bar", className="mb-3 small text-muted"),
            html.Div(id="user-cards-container"),
        ],
        fluid=True,
        className="py-3",
    )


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
    *,
    view_mode: str,
    count: int,
    specific_users: list[str] | None,
    triggered: Any,
    pinned_random_users: list[str] | None,
) -> tuple[list[str], list[str]]:
    """Resolve the active list of user IDs to display and updated random-mode pool."""
    next_random_pool = list(pinned_random_users or [])
    if view_mode == "pinned" and specific_users:
        return list(specific_users), next_random_pool
    if view_mode == "random":
        if triggered in _RESHUFFLE_TRIGGERS or len(next_random_pool) != count:
            next_random_pool = backend.fetch_random_user_ids(limit=count)
        return next_random_pool, next_random_pool
    return backend.fetch_live_active_user_ids(limit=count), next_random_pool


def _build_dashboard_cards(
    snapshots: list[UserRealtimeSnapshot],
    prev_wm: dict[str, int],
    current_wm: dict[str, int],
    *,
    now_utc: datetime,
    enable_dev_trigger: bool,
    product_options: list[dict[str, str]],
    trigger_feedback_map: dict[str, str] | None,
) -> list[dbc.Card]:
    """Render user inspection cards highlighting cards whose carousel version advanced."""
    feedback_lookup = trigger_feedback_map or {}
    return [
        render_user_inspection_card(
            snap,
            just_updated=(
                snap.profile.user_id in prev_wm
                and current_wm.get(snap.profile.user_id, 0) > prev_wm[snap.profile.user_id]
            ),
            now_utc=now_utc,
            enable_dev_trigger=enable_dev_trigger,
            product_options=product_options,
            trigger_feedback=feedback_lookup.get(snap.profile.user_id),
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
    *,
    triggered: Any,
    view_mode: str,
    user_count: int,
    specific_users: list[str] | None,
    trigger_feedback_map: dict[str, str] | None,
    previous_watermarks: dict[str, int] | None,
    pinned_random_users: list[str] | None,
    enable_dev_trigger: bool,
    product_options: list[dict[str, str]],
) -> tuple[Any, Any, Any, Any, Any]:
    """Execute Smart Watermark Delta Polling and build refreshed dashboard outputs."""
    count = max(1, int(user_count or DEFAULT_MAX_ACTIVE_USER_INSPECTIONS))
    prev_wm = dict(previous_watermarks or {})
    target_user_ids, next_random_pool = _resolve_target_user_ids(
        backend,
        view_mode=view_mode,
        count=count,
        specific_users=specific_users,
        triggered=triggered,
        pinned_random_users=pinned_random_users,
    )
    current_wm = backend.fetch_watermarks(target_user_ids)
    is_unchanged_poll = (
        triggered == "poll-interval" and current_wm == prev_wm and set(target_user_ids) == set(prev_wm.keys())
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
        now_utc=now_utc,
        enable_dev_trigger=enable_dev_trigger,
        product_options=product_options,
        trigger_feedback_map=trigger_feedback_map,
    )
    logger.debug(
        "Dashboard refreshed (trigger={}, mode={}, rendered_cards={}, viewer={}).",
        triggered,
        view_mode,
        len(cards),
        viewer_email,
    )
    status_text = (
        f"Mode: {view_mode.upper()} · Showing {len(cards)} user(s) · " f"Last synced {now_utc.strftime('%H:%M:%S UTC')}"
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
    def _refresh_dashboard(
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
            triggered=ctx.triggered_id,
            view_mode=view_mode,
            user_count=user_count,
            specific_users=specific_users,
            trigger_feedback_map=trigger_feedback_map,
            previous_watermarks=previous_watermarks,
            pinned_random_users=pinned_random_users,
            enable_dev_trigger=enable_dev_trigger,
            product_options=product_options,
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
