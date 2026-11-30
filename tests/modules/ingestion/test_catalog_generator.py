"""Unit tests for the deterministic 360-SKU catalog, product properties, personas, and 40 Gemini 3x3 prompts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.python.modules.ingestion.catalog_generator import (
    build_gemini_grid_prompts,
    export_catalog_manifest_and_prompts,
    generate_product_catalog,
    generate_user_personas,
    render_fallback_product_svg,
)
from src.python.modules.utils.config import (
    CATALOG_NUM_SUBCATEGORIES,
    CATALOG_SKUS_PER_SUBCATEGORY,
    CATALOG_TOTAL_PRODUCTS,
    PRICE_CATEGORIES,
    classify_price_category,
)


@pytest.fixture(scope="module")
def generated_catalog() -> list[dict[str, Any]]:
    """Generate the canonical 360-SKU catalog once per module."""
    return generate_product_catalog()


def test_generate_product_catalog_exact_360_skus_with_all_required_properties(
    generated_catalog: list[dict[str, Any]],
) -> None:
    """Verify 360 SKUs across 20 subcategories carry price, price_category, gender/age, brand, and description."""
    assert len(generated_catalog) == CATALOG_TOTAL_PRODUCTS
    assert len({p["product_id"] for p in generated_catalog}) == CATALOG_TOTAL_PRODUCTS

    by_subcat: dict[str, int] = {}
    brands_by_subcat: dict[str, set[str]] = {}
    observed_price_tiers: set[str] = set()

    for p in generated_catalog:
        subcat = p["subcategory"]
        by_subcat[subcat] = by_subcat.get(subcat, 0) + 1
        brands_by_subcat.setdefault(subcat, set()).add(p["brand"])
        observed_price_tiers.add(p["price_category"])

        assert p["image_volume_path"].endswith(f"/{p['product_id']}.webp")
        assert p["unit_price_usd"] > 0.0
        assert p["price_category"] == classify_price_category(p["unit_price_usd"])
        assert p["price_category"] in PRICE_CATEGORIES
        assert p["brand"] and p["product_name"].startswith(p["brand"])
        assert p["target_gender"] in {"FEMALE", "MALE", "UNISEX", "KIDS_GIRL", "KIDS_BOY"}
        assert p["target_age_group"] in {"CHILD_0_12", "TEEN_13_19", "YOUNG_ADULT_20_34", "ADULT_35_54", "ALL_ADULT"}
        assert p["brand"] in p["product_description"]
        assert len(p["product_description"]) >= 40
        assert len(p["complementary_subcategories"]) >= 2

    assert len(by_subcat) == CATALOG_NUM_SUBCATEGORIES
    assert all(count == CATALOG_SKUS_PER_SUBCATEGORY for count in by_subcat.values())
    assert all(len(brands) == 2 for brands in brands_by_subcat.values())
    assert observed_price_tiers == set(PRICE_CATEGORIES)


def test_build_gemini_grid_prompts_creates_40_property_driven_nine_tile_sheets(
    generated_catalog: list[dict[str, Any]],
) -> None:
    """Verify 40 3x3 Gemini sheets cover all 360 SKUs with brand, price tier, gender/age, and descriptions."""
    prompts = build_gemini_grid_prompts(generated_catalog)
    assert len(prompts) == 40
    all_mapped_ids = [pid for entry in prompts for pid in entry["product_ids"]]
    assert len(all_mapped_ids) == CATALOG_TOTAL_PRODUCTS
    assert len(set(all_mapped_ids)) == CATALOG_TOTAL_PRODUCTS

    for entry in prompts:
        prompt_text = entry["prompt"]
        assert "#FFFFFF" in prompt_text
        assert "Top row left to right:" in prompt_text
        assert "Middle row left to right:" in prompt_text
        assert "Bottom row left to right:" in prompt_text
        assert entry["brand"] in prompt_text
        assert all(tier in prompt_text for tier in entry["price_categories"])
        assert entry["min_price_usd"] <= entry["max_price_usd"]


def test_generate_user_personas_covers_all_five_archetypes() -> None:
    """Verify persona generator creates all 5 demographic cohorts deterministically."""
    users = generate_user_personas(num_users=500, seed=42)
    assert len(users) == 500
    segments = {u["persona_segment"] for u in users}
    assert segments == {
        "WOMEN_FASHION_PROFESSIONAL",
        "MEN_SMART_CASUAL_FOOTWEAR",
        "PARENTS_KIDS_APPAREL",
        "TEEN_YOUTH_STREETWEAR",
        "ATHLETIC_FITNESS_RUNNER",
    }


def test_export_manifest_prompts_and_render_svg(tmp_path: Path, generated_catalog: list[dict[str, Any]]) -> None:
    """Verify manifest JSON v1.1, 40-prompt markdown, and SVG fallback rendering include product metadata."""
    manifest_file = tmp_path / "catalog_manifest.json"
    prompts_file = tmp_path / "gemini_grid_prompts.md"
    products, grids = export_catalog_manifest_and_prompts(manifest_file, prompts_file)
    assert len(products) == 360
    assert len(grids) == 40
    loaded = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert loaded["schema_version"] == "1.1"
    assert loaded["catalog_size"] == 360
    assert loaded["products"][0]["brand"]
    assert loaded["products"][0]["price_category"] in PRICE_CATEGORIES
    assert "## 40." in prompts_file.read_text(encoding="utf-8")

    svg = render_fallback_product_svg(generated_catalog[0])
    assert svg.startswith("<svg")
    assert generated_catalog[0]["product_id"] in svg
    assert generated_catalog[0]["brand"] in svg
    assert generated_catalog[0]["price_category"] in svg
