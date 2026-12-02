"""Deterministic 360-SKU catalog builder, 2,000-user persona generator, 40 Gemini 3x3 prompts, and SVG fallback."""

from __future__ import annotations

import html
import json
import random
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from loguru import logger
from pydantic.dataclasses import dataclass

from src.python.modules.ingestion.catalog_taxonomy import (
    AGE_GROUP_DISPLAY,
    GENDER_DISPLAY,
    GEO_COUNTRIES,
    GRID_ROW_LABELS,
    PERSONA_BLUEPRINTS,
    PRICE_CATEGORY_VISUAL_CUES,
    SUBCATEGORY_SPECS,
    SubcategorySpec,
)
from src.python.modules.utils.config import (
    CATALOG_NUM_SUBCATEGORIES,
    CATALOG_SKUS_PER_SUBCATEGORY,
    CATALOG_TOTAL_PRODUCTS,
    CATALOG_TOTAL_USERS,
    RecommenderProjectConfig,
    classify_price_category,
)
from src.python.modules.utils.progress import iter_with_progress

__all__ = [
    "PERSONA_BLUEPRINTS",
    "SUBCATEGORY_SPECS",
    "SubcategorySpec",
    "build_gemini_grid_prompts",
    "export_catalog_manifest_and_prompts",
    "generate_product_catalog",
    "generate_user_personas",
    "render_fallback_product_svg",
]


@dataclass(frozen=True)
class _EditionContext:
    """Immutable context for generating one 3x3 brand edition grid."""

    spec: SubcategorySpec
    edition_idx: int
    brand_name: str
    grid_batch_name: str
    resolved_volume_base: str
    created_ts: datetime


@dataclass(frozen=True)
class _TilePlacement:
    """Coordinates and visual attributes for one SKU tile within a 3x3 grid."""

    sku_counter: int
    tile_index: int
    sil_idx: int
    silhouette: str
    color_idx: int
    color_name: str
    color_hex: str


def _build_product_record(edition: _EditionContext, tile: _TilePlacement) -> dict[str, Any]:
    """Build a single deterministic catalog SKU dictionary with pricing, description, and grid coordinates."""
    spec = edition.spec
    low_price, high_price = spec.price_range_usd
    gender_label = GENDER_DISPLAY.get(spec.target_gender, spec.target_gender.lower())
    age_label = AGE_GROUP_DISPLAY.get(spec.target_age_group, spec.target_age_group.lower())
    material = spec.materials[(tile.sil_idx + edition.edition_idx) % len(spec.materials)]
    row_num = (tile.tile_index // 3) + 1
    col_num = (tile.tile_index % 3) + 1
    product_id = f"PRD-{tile.sku_counter:03d}"

    price_fraction = ((edition.edition_idx * 9) + (tile.sil_idx * 3) + tile.color_idx) / float(
        CATALOG_SKUS_PER_SUBCATEGORY - 1
    )
    unit_price = round(low_price + (high_price - low_price) * price_fraction, 2)
    price_category = classify_price_category(unit_price)
    price_tier_prose = price_category.lower().replace("_", "-")

    product_name = f"{edition.brand_name} {tile.color_name} {material} {tile.silhouette}"
    product_description = (
        f"{edition.brand_name} {price_tier_prose} {tile.color_name.lower()} {tile.silhouette.lower()} crafted in "
        f"{material.lower()} for {gender_label} ({age_label}), built for {spec.use_case_blurb}."
    )
    return {
        "product_id": product_id,
        "product_name": product_name,
        "brand": edition.brand_name,
        "category": spec.category,
        "subcategory": spec.subcategory,
        "target_gender": spec.target_gender,
        "target_age_group": spec.target_age_group,
        "style_cluster": spec.style_cluster,
        "unit_price_usd": unit_price,
        "price_category": price_category,
        "color_palette_hex": tile.color_hex,
        "complementary_subcategories": list(spec.complementary_subcategories),
        "product_description": product_description,
        "image_volume_path": f"{edition.resolved_volume_base.rstrip('/')}/{product_id}.webp",
        "grid_batch_id": f"{edition.grid_batch_name}:r{row_num}c{col_num}",
        "grid_sheet_name": edition.grid_batch_name,
        "grid_row": row_num,
        "grid_col": col_num,
        "created_at": edition.created_ts,
    }


def _generate_subcategory_edition_products(
    edition: _EditionContext,
    *,
    sku_start: int,
) -> tuple[list[dict[str, Any]], int]:
    """Generate 9 SKUs forming one 3x3 brand edition grid within a subcategory."""
    edition_products: list[dict[str, Any]] = []
    sku_counter = sku_start
    tile_index = 0
    for sil_idx, silhouette in enumerate(edition.spec.silhouettes):
        for color_idx, (color_name, color_hex) in enumerate(edition.spec.colors):
            tile = _TilePlacement(
                sku_counter=sku_counter,
                tile_index=tile_index,
                sil_idx=sil_idx,
                silhouette=silhouette,
                color_idx=color_idx,
                color_name=color_name,
                color_hex=color_hex,
            )
            edition_products.append(_build_product_record(edition, tile))
            sku_counter += 1
            tile_index += 1
    return edition_products, sku_counter


def generate_product_catalog(
    volume_base_path: str | None = None,
    reference_time: datetime | None = None,
) -> list[dict[str, Any]]:
    """Generate 360 curated products across 20 subcategories with price, price tier, gender/age, brand & description."""
    if len(SUBCATEGORY_SPECS) != CATALOG_NUM_SUBCATEGORIES:
        raise ValueError(f"Expected {CATALOG_NUM_SUBCATEGORIES} subcategories, got {len(SUBCATEGORY_SPECS)}.")

    resolved_volume_base = volume_base_path or RecommenderProjectConfig().product_images_volume_path
    created_ts = reference_time or datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)
    products: list[dict[str, Any]] = []
    sku_counter = 1
    grid_counter = 1

    for spec in iter_with_progress(
        SUBCATEGORY_SPECS,
        "Generating product catalog subcategories",
        total=len(SUBCATEGORY_SPECS),
        unit="subcat",
    ):
        # 2 brand editions x 3 silhouettes x 3 colors = 18 unique SKUs per subcategory (2 x 3x3 grids)
        for edition_idx, brand_name in enumerate(spec.brands):
            grid_suffix = "a" if edition_idx == 0 else "b"
            edition = _EditionContext(
                spec=spec,
                edition_idx=edition_idx,
                brand_name=brand_name,
                grid_batch_name=f"grid_{grid_counter:02d}_{spec.subcategory.lower()}_{grid_suffix}",
                resolved_volume_base=resolved_volume_base,
                created_ts=created_ts,
            )
            edition_products, sku_counter = _generate_subcategory_edition_products(edition, sku_start=sku_counter)
            products.extend(edition_products)
            grid_counter += 1

    if len(products) != CATALOG_TOTAL_PRODUCTS:
        raise ValueError(f"Expected {CATALOG_TOTAL_PRODUCTS} products, generated {len(products)}.")
    logger.info(
        "Generated {} catalog products across {} subcategories (volume_base='{}').",
        len(products),
        len(SUBCATEGORY_SPECS),
        resolved_volume_base,
    )
    return products


def generate_user_personas(
    num_users: int = CATALOG_TOTAL_USERS,
    seed: int = 42,
    reference_time: datetime | None = None,
) -> list[dict[str, Any]]:
    """Generate realistic demographic and taste persona profiles for synthetic shoppers."""
    rng = random.Random(seed)  # noqa: S311
    created_ts = reference_time or datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)
    weights = [float(blueprint["weight"]) for blueprint in PERSONA_BLUEPRINTS]

    users: list[dict[str, Any]] = []
    for idx in iter_with_progress(
        range(1, num_users + 1),
        "Generating user personas",
        total=num_users,
        unit="user",
    ):
        blueprint = rng.choices(PERSONA_BLUEPRINTS, weights=weights, k=1)[0]
        budget_tier, budget_mult = rng.choice(blueprint["budget_tiers"])
        users.append(
            {
                "user_id": f"USR-{idx:05d}",
                "gender": rng.choice(blueprint["genders"]),
                "age_group": rng.choice(blueprint["age_groups"]),
                "persona_segment": blueprint["persona_segment"],
                "budget_tier": budget_tier,
                "budget_multiplier": float(budget_mult),
                "primary_subcategories": list(blueprint["primary_subcategories"]),
                "complementary_subcategories": list(blueprint["complementary_subcategories"]),
                "exploratory_subcategories": list(blueprint["exploratory_subcategories"]),
                "geo_country": rng.choice(GEO_COUNTRIES),
                "created_at": created_ts,
            }
        )
    logger.info(
        "Generated {} synthetic user personas across {} blueprints (seed={}).",
        len(users),
        len(PERSONA_BLUEPRINTS),
        seed,
    )
    return users


def _format_grid_row_description(row_label: str, row_slice: list[dict[str, Any]]) -> str:
    """Format a 3-item studio prompt description line for one row of a 3x3 contact sheet."""
    described_items = [
        f"{p['product_name']} ({str(p.get('price_category', 'MID_RANGE'))} tier, "
        f"{PRICE_CATEGORY_VISUAL_CUES.get(str(p.get('price_category', 'MID_RANGE')), 'crisp retail finish')}) "
        f"— {p['product_description']}"
        for p in row_slice
    ]
    return f"{row_label}: {'; '.join(described_items)}."


def _build_single_grid_prompt_entry(sheet_name: str, raw_items: list[dict[str, Any]]) -> dict[str, Any]:
    """Build the structured Gemini contact-sheet prompt entry for a single 9-item 3x3 grid."""
    sheet_items = sorted(raw_items, key=lambda x: (int(x["grid_row"]), int(x["grid_col"])))
    if len(sheet_items) != 9:
        raise ValueError(f"Grid sheet {sheet_name} must contain exactly 9 items, found {len(sheet_items)}.")

    first = sheet_items[0]
    brand = str(first.get("brand", ""))
    gender_label = GENDER_DISPLAY.get(str(first.get("target_gender", "UNISEX")), "unisex")
    age_label = AGE_GROUP_DISPLAY.get(str(first.get("target_age_group", "ALL_ADULT")), "all adults")
    price_tiers = sorted({str(p.get("price_category", "MID_RANGE")) for p in sheet_items})
    rows_text = [
        _format_grid_row_description(GRID_ROW_LABELS[row_idx], sheet_items[row_idx * 3 : (row_idx + 1) * 3])
        for row_idx in range(3)
    ]
    prompt = (
        f"A clean 3x3 e-commerce studio catalog grid on a pure solid white (#FFFFFF) background with even "
        f"margins, strictly aligned 3 columns by 3 rows. Absolutely zero text, zero captions, zero numbers, "
        f"zero price tags, zero labels, zero borders, and zero grid lines anywhere in the image. Pure visual "
        f"product photography only. Collection aesthetic: {brand} {first['subcategory'].replace('_', ' ')} "
        f"for {gender_label} ({age_label}), {'/'.join(price_tiers)} tier positioning. "
        + " ".join(rows_text)
        + " Crisp studio lighting, centered isolated garments or footwear pairs on pure white, "
        "subtle soft natural contact shadow strictly beneath each product."
    )
    return {
        "grid_sheet_name": sheet_name,
        "filename": f"{sheet_name}.png",
        "brand": brand,
        "category": first["category"],
        "subcategory": first["subcategory"],
        "target_gender": first["target_gender"],
        "target_age_group": first["target_age_group"],
        "price_categories": price_tiers,
        "min_price_usd": min(float(p.get("unit_price_usd", 0.0)) for p in sheet_items),
        "max_price_usd": max(float(p.get("unit_price_usd", 0.0)) for p in sheet_items),
        "product_ids": [p["product_id"] for p in sheet_items],
        "prompt": prompt,
    }


def build_gemini_grid_prompts(products: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group 360 products into 40 numbered 3x3 Gemini studio contact-sheet prompts using full product properties."""
    sheets: dict[str, list[dict[str, Any]]] = {}
    for item in products:
        sheet_name = str(item.get("grid_sheet_name") or str(item["grid_batch_id"]).split(":")[0])
        sheets.setdefault(sheet_name, []).append(item)

    sorted_sheet_names = sorted(sheets.keys())
    return [
        _build_single_grid_prompt_entry(sheet_name, sheets[sheet_name])
        for sheet_name in iter_with_progress(
            sorted_sheet_names,
            "Building Gemini 3x3 grid prompts",
            total=len(sorted_sheet_names),
            unit="grid",
        )
    ]


def export_catalog_manifest_and_prompts(
    manifest_path: Path,
    prompts_path: Path,
    volume_base_path: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Write deterministic `catalog_manifest.json` and 40-prompt `gemini_grid_prompts.md` to disk."""
    products = generate_product_catalog(volume_base_path=volume_base_path)
    prompt_entries = build_gemini_grid_prompts(products)

    manifest_payload = {
        "schema_version": "1.1",
        "catalog_size": len(products),
        "grid_count": len(prompt_entries),
        "tiles_per_grid": 9,
        "grids": prompt_entries,
        "products": [
            {**p, "created_at": p["created_at"].isoformat()} if isinstance(p["created_at"], datetime) else p
            for p in products
        ],
    }

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

    md_lines = [
        "# Gemini 3×3 Catalog Grid Prompts (40 Grids → 360 SKUs)",
        "",
        "Generate each square 1:1 image with Gemini using the product properties (brand, price, price category,",
        "gender/age group, and short description) and save to `assets/raw_grids/<filename>`, then run",
        "`python scripts/slice_product_grids.py` to slice all 360 `256×256` WebP thumbnails.",
        "",
    ]
    for idx, entry in enumerate(prompt_entries, start=1):
        sku_range = f"{entry['product_ids'][0]}..{entry['product_ids'][-1]}"
        md_lines.extend(
            [
                f"## {idx:02d}. `{entry['filename']}` — {entry['brand']} · {entry['category']} / "
                f"{entry['subcategory']} ({entry['target_gender']} · {entry['target_age_group']}, {sku_range})",
                "",
                "```text",
                entry["prompt"],
                "```",
                "",
            ]
        )

    prompts_path.parent.mkdir(parents=True, exist_ok=True)
    prompts_path.write_text("\n".join(md_lines), encoding="utf-8")
    logger.info(
        "Exported catalog manifest ({} SKUs) -> '{}' and {} grid prompts -> '{}'.",
        len(products),
        manifest_path,
        len(prompt_entries),
        prompts_path,
    )
    return products, prompt_entries


def render_fallback_product_svg(product: dict[str, Any]) -> str:
    """Render a crisp deterministic 256x256 studio fallback SVG card for a product SKU."""
    product_id = html.escape(str(product.get("product_id", "PRD-000")))
    product_name = html.escape(str(product.get("product_name", "Catalog Item")))
    brand = html.escape(str(product.get("brand", "Catalog")))
    subcategory = html.escape(str(product.get("subcategory", "General")).replace("_", " "))
    gender = html.escape(str(product.get("target_gender", "UNISEX")))
    age_group = html.escape(str(product.get("target_age_group", "ALL_ADULT")))
    price_category = html.escape(str(product.get("price_category", "MID_RANGE")).replace("_", " "))
    accent_hex = html.escape(str(product.get("color_palette_hex", "#1E3A5F")))
    price_usd = float(product.get("unit_price_usd", 0.0))

    short_title = product_name if len(product_name) <= 28 else f"{product_name[:25]}..."
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" viewBox="0 0 256 256">'
        '<rect width="256" height="256" rx="18" fill="#FFFFFF"/>'
        f'<rect x="12" y="12" width="232" height="134" rx="14" fill="{accent_hex}" fill-opacity="0.14"/>'
        f'<circle cx="128" cy="78" r="40" fill="{accent_hex}"/>'
        f'<text x="128" y="84" text-anchor="middle" font-family="Arial, sans-serif" '
        f'font-size="15" font-weight="700" fill="#FFFFFF">{product_id}</text>'
        f'<text x="128" y="166" text-anchor="middle" font-family="Arial, sans-serif" '
        f'font-size="10" font-weight="600" fill="#64748B">{brand} · {subcategory}</text>'
        f'<text x="128" y="186" text-anchor="middle" font-family="Arial, sans-serif" '
        f'font-size="12" font-weight="700" fill="#0F172A">{short_title}</text>'
        f'<text x="128" y="206" text-anchor="middle" font-family="Arial, sans-serif" '
        f'font-size="10" font-weight="600" fill="#475569">{gender} · {age_group}</text>'
        f'<text x="128" y="232" text-anchor="middle" font-family="Arial, sans-serif" '
        f'font-size="13" font-weight="700" fill="{accent_hex}">${price_usd:.2f} · {price_category}</text>'
        "</svg>"
    )
