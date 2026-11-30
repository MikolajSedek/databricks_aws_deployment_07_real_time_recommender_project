"""Pydantic data contracts for the private real-time recommender Dash WebUI."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class UserProfile(BaseModel):
    """Demographic and persona summary for a displayed e-commerce user."""

    user_id: str
    gender: str
    age_group: str
    persona_segment: str
    budget_tier: str


class UserEventCard(BaseModel):
    """Single interaction entry rendered in the user's rolling last-20 events timeline."""

    event_id: str
    event_rank: int = Field(..., ge=1, le=20)
    product_id: str
    product_name: str
    brand: str = ""
    product_description: str
    category: str
    subcategory: str
    target_gender: str = "UNISEX"
    target_age_group: str = "ALL_ADULT"
    unit_price_usd: float = 0.0
    price_category: str = "MID_RANGE"
    image_url: str
    event_type: str
    event_points: float
    event_timestamp: datetime


class CarouselRecommendation(BaseModel):
    """Single ordered recommendation card rendered inside the user's 10-item carousel."""

    rank: int = Field(..., ge=1, le=10)
    product_id: str
    product_name: str
    brand: str = ""
    product_description: str
    category: str
    subcategory: str
    target_gender: str = "UNISEX"
    target_age_group: str = "ALL_ADULT"
    unit_price_usd: float
    price_category: str = "MID_RANGE"
    image_url: str
    score: float
    provenance_tier: str
    explanation: str
    is_new: bool = False
    rank_delta: int | None = None


class UserRealtimeSnapshot(BaseModel):
    """Atomic UI snapshot combining a user's profile, last 20 events, and 10-item carousel."""

    profile: UserProfile
    carousel_version: int = Field(default=1, ge=1)
    updated_at: datetime
    excluded_30m_count: int = 0
    excluded_cart_wishlist_count: int = 0
    excluded_90d_purchased_count: int = 0
    recent_events: list[UserEventCard] = Field(default_factory=list)
    carousel: list[CarouselRecommendation] = Field(default_factory=list)
