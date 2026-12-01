"""Pure Dash Bootstrap UI components and layout builders for the Real-Time Recommender Inspector."""

from __future__ import annotations

import dataclasses
from datetime import UTC, datetime

import dash_bootstrap_components as dbc
from dash import dcc, html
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

DEFAULT_POLL_INTERVAL_MS: int = 2000  # Interval in milliseconds for WebUI client polling
DEFAULT_MAX_ACTIVE_USER_INSPECTIONS: int = 10  # Maximum active user cards displayed simultaneously


@dataclasses.dataclass(frozen=True)
class InspectionCardOptions:
    """Rendering context for one user inspection card (freshness, dev trigger controls, and feedback)."""

    just_updated: bool
    now_utc: datetime
    enable_dev_trigger: bool
    product_options: list[dict[str, str]]
    trigger_feedback: str | None = None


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
    options: InspectionCardOptions,
) -> dbc.Card:
    """Render a complete split user inspection card with last-20 events, 10-item carousel, and dev trigger."""
    freshness_text, is_hot = _format_freshness_label(snapshot.updated_at, options.now_utc)
    uid = snapshot.profile.user_id

    default_pid = (
        snapshot.carousel[0].product_id
        if snapshot.carousel
        else (options.product_options[0]["value"] if options.product_options else None)
    )
    trigger_bar = (
        _render_dev_trigger_footer(uid, default_pid, options.product_options, options.trigger_feedback)
        if options.enable_dev_trigger
        else None
    )
    card_classes = "mb-4 shadow-sm card-just-updated" if options.just_updated else "mb-4 shadow-sm"
    return dbc.Card(
        [
            _render_inspection_card_header(snapshot, freshness_text, is_hot, options.just_updated),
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
                                _render_event_row(
                                    evt,
                                    is_latest_trigger=(evt.event_rank == 1 and options.just_updated),
                                )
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
                _build_mode_and_cadence_cols() + _build_actions_and_pinned_cols(user_dropdown_options),
                className="g-2",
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
