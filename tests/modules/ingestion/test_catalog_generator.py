"""Unit tests for the deterministic 360-SKU catalog, 2,000-user personas, and 40 Gemini 3x3 prompts."""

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
)


@pytest.fixture(scope="module")
def generated_catalog() -> list[dict[str, Any]]:
    """Generate the canonical 360-SKU catalog once per module."""
    return generate_product_catalog()


def test_generate_product_catalog_exact_360_skus_and_20_subcategories(
    generated_catalog: list[dict[str, Any]],
) -> None:
    """Verify exact 360 unique SKUs across 20 subcategories (18 each) with valid Volume URIs."""
    assert len(generated_catalog) == CATALOG_TOTAL_PRODUCTS
    assert len({p["product_id"] for p in generated_catalog}) == CATALOG_TOTAL_PRODUCTS

    by_subcat: dict[str, int] = {}
    for p in generated_catalog:
        by_subcat[p["subcategory"]] = by_subcat.get(p["subcategory"], 0) + 1
        assert p["image_volume_path"].endswith(f"/{p['product_id']}.webp")
        assert p["unit_price_usd"] > 0.0
        assert len(p["complementary_subcategories"]) >= 2

    assert len(by_subcat) == CATALOG_NUM_SUBCATEGORIES
    assert all(count == CATALOG_SKUS_PER_SUBCATEGORY for count in by_subcat.values())


def test_build_gemini_grid_prompts_creates_40_nine_tile_sheets(
    generated_catalog: list[dict[str, Any]],
) -> None:
    """Verify 40 numbered 3x3 Gemini contact sheets covering all 360 SKUs without overlaps."""
    prompts = build_gemini_grid_prompts(generated_catalog)
    assert len(prompts) == 40
    all_mapped_ids = [pid for entry in prompts for pid in entry["product_ids"]]
    assert len(all_mapped_ids) == CATALOG_TOTAL_PRODUCTS
    assert len(set(all_mapped_ids)) == CATALOG_TOTAL_PRODUCTS
    assert all("#FFFFFF" in entry["prompt"] and "Row 1:" in entry["prompt"] for entry in prompts)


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
    """Verify manifest JSON, 40-prompt markdown, and SVG fallback rendering."""
    manifest_file = tmp_path / "catalog_manifest.json"
    prompts_file = tmp_path / "gemini_grid_prompts.md"
    products, grids = export_catalog_manifest_and_prompts(manifest_file, prompts_file)
    assert len(products) == 360
    assert len(grids) == 40
    loaded = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert loaded["catalog_size"] == 360
    assert "## 40." in prompts_file.read_text(encoding="utf-8")

    svg = render_fallback_product_svg(generated_catalog[0])
    assert svg.startswith("<svg")
    assert generated_catalog[0]["product_id"] in svg
