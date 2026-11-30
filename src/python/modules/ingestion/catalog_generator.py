"""Deterministic 360-SKU taxonomy, 2,000-user persona generator, 40 Gemini 3x3 prompts, and SVG fallback."""

from __future__ import annotations

import html
import json
import random
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from loguru import logger
from pydantic.dataclasses import dataclass

from src.python.modules.utils.config import (
    CATALOG_NUM_SUBCATEGORIES,
    CATALOG_SKUS_PER_SUBCATEGORY,
    CATALOG_TOTAL_PRODUCTS,
    CATALOG_TOTAL_USERS,
    RecommenderProjectConfig,
    classify_price_category,
)
from src.python.modules.utils.progress import iter_with_progress


@dataclass(frozen=True)
class SubcategorySpec:
    """Taxonomic blueprint for one subcategory yielding 18 SKUs (two 3x3 Gemini grids)."""

    category: str
    subcategory: str
    target_gender: str
    target_age_group: str
    style_cluster: str
    price_range_usd: tuple[float, float]
    brands: tuple[str, str]
    complementary_subcategories: tuple[str, ...]
    silhouettes: tuple[str, ...]
    materials: tuple[str, ...]
    colors: tuple[tuple[str, str], ...]
    use_case_blurb: str


SUBCATEGORY_SPECS: tuple[SubcategorySpec, ...] = (
    SubcategorySpec(
        category="Women_Footwear",
        subcategory="Women_Boots",
        target_gender="FEMALE",
        target_age_group="ADULT_35_54",
        style_cluster="FORMAL_TAILORED",
        price_range_usd=(115.0, 295.0),
        brands=("Velaire", "Marlowe Atelier"),
        complementary_subcategories=("Women_Tailored_Trousers", "Women_Blouses_Tops", "Women_Dresses"),
        silhouettes=("Chelsea Ankle Boots", "Knee-High Riding Boots", "Block-Heel Booties"),
        materials=("Italian Calfskin", "Brushed Suede", "Pebbled Leather"),
        colors=(("Chestnut", "#8B4513"), ("Jet Black", "#1F2937"), ("Warm Taupe", "#A89F91")),
        use_case_blurb="polished autumn-to-winter office and evening styling",
    ),
    SubcategorySpec(
        category="Women_Footwear",
        subcategory="Women_Heels_Flats",
        target_gender="FEMALE",
        target_age_group="YOUNG_ADULT_20_34",
        style_cluster="FORMAL_TAILORED",
        price_range_usd=(85.0, 245.0),
        brands=("Sorelle Studio", "Celeste & Co"),
        complementary_subcategories=("Women_Dresses", "Women_Tailored_Trousers", "Women_Blouses_Tops"),
        silhouettes=("Pointed-Toe Pumps", "Slingback Kitten Heels", "Ballet Loafers"),
        materials=("Nappa Leather", "Satin Trim", "Patent Leather"),
        colors=(("Nude Rose", "#D8A79E"), ("Midnight Black", "#111827"), ("Burgundy Wine", "#7F1D1D")),
        use_case_blurb="effortless boardroom elegance and formal occasions",
    ),
    SubcategorySpec(
        category="Women_Apparel",
        subcategory="Women_Tailored_Trousers",
        target_gender="FEMALE",
        target_age_group="ADULT_35_54",
        style_cluster="FORMAL_TAILORED",
        price_range_usd=(78.0, 185.0),
        brands=("Marlowe Atelier", "Atelier Nord"),
        complementary_subcategories=("Women_Blouses_Tops", "Women_Boots", "Women_Heels_Flats"),
        silhouettes=("High-Waist Wide-Leg Trousers", "Pleated Cigarette Pants", "Cropped Ankle Slacks"),
        materials=("Merino Wool Blend", "Stretch Crepe", "Italian Twill"),
        colors=(("Charcoal Slate", "#374151"), ("Oatmeal Sand", "#D6CFC7"), ("Deep Navy", "#1E3A5F")),
        use_case_blurb="crisp tailored drape paired with structured knitwear or blouses",
    ),
    SubcategorySpec(
        category="Women_Apparel",
        subcategory="Women_Blouses_Tops",
        target_gender="FEMALE",
        target_age_group="YOUNG_ADULT_20_34",
        style_cluster="FORMAL_TAILORED",
        price_range_usd=(54.0, 145.0),
        brands=("Lumina Silk", "Sorelle Studio"),
        complementary_subcategories=("Women_Tailored_Trousers", "Women_Heels_Flats", "Women_Boots"),
        silhouettes=("Silk Bow-Tie Blouse", "Draped Satin Shell", "Tailored Poplin Shirt"),
        materials=("Mulberry Silk", "Organic Cotton Poplin", "Fluid Viscose"),
        colors=(("Ivory Pearl", "#F3EFE6"), ("Blush Petal", "#E8B4B8"), ("Emerald Silk", "#0F766E")),
        use_case_blurb="refined desk-to-dinner layering with tailored bottoms",
    ),
    SubcategorySpec(
        category="Women_Apparel",
        subcategory="Women_Dresses",
        target_gender="FEMALE",
        target_age_group="YOUNG_ADULT_20_34",
        style_cluster="FORMAL_TAILORED",
        price_range_usd=(95.0, 265.0),
        brands=("Velaire", "Celeste & Co"),
        complementary_subcategories=("Women_Heels_Flats", "Women_Boots", "Women_Blouses_Tops"),
        silhouettes=("Belted Midi Wrap Dress", "A-Line Pleated Dress", "Structured Sheath Dress"),
        materials=("Silk Georgette", "Ribbed Fine Knit", "Structured Ponte"),
        colors=(("Sapphire Blue", "#1D4ED8"), ("Forest Green", "#166534"), ("Classic Noir", "#18181B")),
        use_case_blurb="flattering silhouette engineered for smart daytime and cocktail events",
    ),
    SubcategorySpec(
        category="Men_Footwear",
        subcategory="Men_Dress_Shoes",
        target_gender="MALE",
        target_age_group="ADULT_35_54",
        style_cluster="FORMAL_TAILORED",
        price_range_usd=(135.0, 349.0),
        brands=("Alder & Crown", "Bramwell Craft"),
        complementary_subcategories=("Men_Chinos_Trousers", "Men_Casual_Shirts", "Men_Denim_Jeans"),
        silhouettes=("Cap-Toe Oxford Shoes", "Goodyear-Welted Derbies", "Penny Dress Loafers"),
        materials=("Full-Grain Calfskin", "Burnished Leather", "Waxed Suede"),
        colors=(("Cognac Tan", "#9A5B25"), ("Espresso Brown", "#4A2C2A"), ("Obsidian Black", "#111827")),
        use_case_blurb="timeless craftsmanship designed for tailored chinos and suiting",
    ),
    SubcategorySpec(
        category="Men_Footwear",
        subcategory="Men_Sneakers",
        target_gender="MALE",
        target_age_group="YOUNG_ADULT_20_34",
        style_cluster="CASUAL_EVERYDAY",
        price_range_usd=(89.0, 215.0),
        brands=("Northline", "Verve Court"),
        complementary_subcategories=("Men_Denim_Jeans", "Men_Chinos_Trousers", "Men_Casual_Shirts"),
        silhouettes=("Minimalist Court Sneakers", "Retro Suede Trainers", "Slip-On Knit Sneakers"),
        materials=("Tumbled Leather", "Suede & Mesh", "Recycled Canvas"),
        colors=(("Optic White", "#E5E7EB"), ("Slate Navy", "#1E3A8A"), ("Olive Stone", "#4D5D53")),
        use_case_blurb="clean everyday comfort complementing selvedge denim or chinos",
    ),
    SubcategorySpec(
        category="Men_Apparel",
        subcategory="Men_Chinos_Trousers",
        target_gender="MALE",
        target_age_group="ADULT_35_54",
        style_cluster="CASUAL_EVERYDAY",
        price_range_usd=(68.0, 158.0),
        brands=("Bramwell Craft", "Harbor & Loom"),
        complementary_subcategories=("Men_Dress_Shoes", "Men_Casual_Shirts", "Men_Sneakers"),
        silhouettes=("Slim-Tapered Chinos", "Stretch Travel Trousers", "Pleated Twill Pants"),
        materials=("Brushed Cotton Twill", "4-Way Tech Stretch", "Organic Gabardine"),
        colors=(("British Khaki", "#B59E7A"), ("Deep Navy", "#1E293B"), ("Stone Grey", "#64748B")),
        use_case_blurb="versatile smart-casual tailoring built for office and weekend travel",
    ),
    SubcategorySpec(
        category="Men_Apparel",
        subcategory="Men_Denim_Jeans",
        target_gender="MALE",
        target_age_group="YOUNG_ADULT_20_34",
        style_cluster="CASUAL_EVERYDAY",
        price_range_usd=(75.0, 195.0),
        brands=("Ironloom Denim", "Northline"),
        complementary_subcategories=("Men_Sneakers", "Men_Casual_Shirts", "Men_Dress_Shoes"),
        silhouettes=("Athletic-Fit Tapered Jeans", "Straight Selvedge Denim", "Slim Stretch Jeans"),
        materials=("Japanese Selvedge", "Organic Comfort Denim", "Midweight Ring-Spun Denim"),
        colors=(("Raw Indigo", "#1D3557"), ("Washed Charcoal", "#334155"), ("Vintage Mid-Blue", "#3B82F6")),
        use_case_blurb="durable everyday denim engineered for modern casual wardrobes",
    ),
    SubcategorySpec(
        category="Men_Apparel",
        subcategory="Men_Casual_Shirts",
        target_gender="MALE",
        target_age_group="ALL_ADULT",
        style_cluster="CASUAL_EVERYDAY",
        price_range_usd=(52.0, 138.0),
        brands=("Harbor & Loom", "Alder & Crown"),
        complementary_subcategories=("Men_Chinos_Trousers", "Men_Denim_Jeans", "Men_Dress_Shoes"),
        silhouettes=("Oxford Button-Down Shirt", "Garment-Dyed Linen Shirt", "Brushed Flannel Overshirt"),
        materials=("Heavyweight Oxford Cotton", "Belgian Linen", "Organic Cotton Flannel"),
        colors=(("Sky Blue", "#60A5FA"), ("Crisp White", "#E2E8F0"), ("Sage Moss", "#4B6B50")),
        use_case_blurb="breathable smart-casual layering from weekday standups to weekend outings",
    ),
    SubcategorySpec(
        category="Kids_Baby",
        subcategory="Toddler_Rompers",
        target_gender="KIDS_GIRL",
        target_age_group="CHILD_0_12",
        style_cluster="KIDS_PLAYWEAR",
        price_range_usd=(22.0, 48.0),
        brands=("MiniSprout", "Pebble & Cub"),
        complementary_subcategories=("Kids_Sneakers", "Kids_Jackets", "Kids_Trousers_Leggings"),
        silhouettes=("Organic Footed Romper", "Snap-Front Dungaree Jumpsuit", "Quilted Play Onesie"),
        materials=("GOTS Organic Cotton", "Soft Bamboo Jersey", "Brushed Interlock Knit"),
        colors=(("Buttercup Yellow", "#FACC15"), ("Sky Mint", "#5EEAD4"), ("Soft Coral", "#FB7185")),
        use_case_blurb="ultra-soft easy-change comfort built for active toddlers",
    ),
    SubcategorySpec(
        category="Kids_Baby",
        subcategory="Kids_Sneakers",
        target_gender="KIDS_BOY",
        target_age_group="CHILD_0_12",
        style_cluster="KIDS_PLAYWEAR",
        price_range_usd=(34.0, 68.0),
        brands=("HopStep Kids", "Pebble & Cub"),
        complementary_subcategories=("Kids_Trousers_Leggings", "Kids_Jackets", "Toddler_Rompers"),
        silhouettes=("Velcro Strap Sneakers", "Cushioned Playground Runners", "Slip-On Canvas Shoes"),
        materials=("Breathable Mesh", "Washable Canvas", "Reinforced Toe Leather"),
        colors=(("Cobalt Blue", "#2563EB"), ("Berry Pink", "#EC4899"), ("Bright Tangerine", "#F97316")),
        use_case_blurb="flexible non-slip grip built for schoolyards and family parks",
    ),
    SubcategorySpec(
        category="Kids_Baby",
        subcategory="Kids_Jackets",
        target_gender="KIDS_GIRL",
        target_age_group="CHILD_0_12",
        style_cluster="KIDS_PLAYWEAR",
        price_range_usd=(42.0, 88.0),
        brands=("TimberTot", "MiniSprout"),
        complementary_subcategories=("Kids_Trousers_Leggings", "Kids_Sneakers", "Toddler_Rompers"),
        silhouettes=("Fleece-Lined Rain Parka", "Packable Puffer Jacket", "Hooded Sherpa Zip Jacket"),
        materials=("Recycled Ripstop Nylon", "Waterproof Shell", "Plush Micro-Fleece"),
        colors=(("Sunshine Yellow", "#EAB308"), ("Ocean Teal", "#0D9488"), ("Crimson Red", "#DC2626")),
        use_case_blurb="weather-ready warmth with reflective trim for school commutes",
    ),
    SubcategorySpec(
        category="Kids_Baby",
        subcategory="Kids_Trousers_Leggings",
        target_gender="KIDS_BOY",
        target_age_group="CHILD_0_12",
        style_cluster="KIDS_PLAYWEAR",
        price_range_usd=(18.0, 44.0),
        brands=("Pebble & Cub", "HopStep Kids"),
        complementary_subcategories=("Kids_Sneakers", "Kids_Jackets", "Toddler_Rompers"),
        silhouettes=("Reinforced-Knee Joggers", "Stretch Jersey Leggings", "Pull-On Corduroy Pants"),
        materials=("Organic French Terry", "Stretch Cotton Jersey", "Soft Baby Corduroy"),
        colors=(("Heather Navy", "#334155"), ("Forest Pine", "#15803D"), ("Berry Plum", "#9333EA")),
        use_case_blurb="pull-on elasticity engineered for all-day play and durability",
    ),
    SubcategorySpec(
        category="Youth_Streetwear",
        subcategory="Teen_Graphic_Hoodies",
        target_gender="UNISEX",
        target_age_group="TEEN_13_19",
        style_cluster="YOUTH_STREETWEAR",
        price_range_usd=(48.0, 115.0),
        brands=("Kinetix Street", "Volt District"),
        complementary_subcategories=("Teen_Cargo_Pants", "Skate_High_Top_Sneakers"),
        silhouettes=("Oversized Boxy Hoodie", "Washed Heavyweight Pullover", "Zip-Up Street Hoodie"),
        materials=("450gsm Heavy Fleece", "Acid-Wash French Terry", "Brushed Cotton Blend"),
        colors=(("Washed Graphite", "#27272A"), ("Electric Violet", "#7C3AED"), ("Acid Lime", "#65A30D")),
        use_case_blurb="dropped-shoulder streetwear silhouette with bold graphic expression",
    ),
    SubcategorySpec(
        category="Youth_Streetwear",
        subcategory="Teen_Cargo_Pants",
        target_gender="UNISEX",
        target_age_group="TEEN_13_19",
        style_cluster="YOUTH_STREETWEAR",
        price_range_usd=(52.0, 118.0),
        brands=("Volt District", "DriftLab"),
        complementary_subcategories=("Teen_Graphic_Hoodies", "Skate_High_Top_Sneakers"),
        silhouettes=("Parachute Wide Cargo Pants", "Multi-Pocket Utility Cargos", "Drawcord Ripstop Pants"),
        materials=("Cotton Ripstop", "Garment-Washed Twill", "Crinkle Tech Nylon"),
        colors=(("Cargo Olive", "#3F6212"), ("Stealth Black", "#18181B"), ("Desert Sand", "#A16207")),
        use_case_blurb="relaxed wide-leg utility silhouette built for skateparks and urban wear",
    ),
    SubcategorySpec(
        category="Youth_Streetwear",
        subcategory="Skate_High_Top_Sneakers",
        target_gender="UNISEX",
        target_age_group="TEEN_13_19",
        style_cluster="YOUTH_STREETWEAR",
        price_range_usd=(68.0, 155.0),
        brands=("DriftLab", "Kinetix Street"),
        complementary_subcategories=("Teen_Cargo_Pants", "Teen_Graphic_Hoodies"),
        silhouettes=("Vulcanized Skate High-Tops", "Chunky Suede Mid-Tops", "Colorblock Court Highs"),
        materials=("Abrasion-Resistant Suede", "Heavy Duck Canvas", "Full-Grain Leather"),
        colors=(("Checkerboard Black", "#0F172A"), ("Crimson Flame", "#B91C1C"), ("Royal Cobalt", "#1D4ED8")),
        use_case_blurb="padded ankle support and grippy waffle outsole for urban street style",
    ),
    SubcategorySpec(
        category="Activewear",
        subcategory="Running_Shoes",
        target_gender="UNISEX",
        target_age_group="ALL_ADULT",
        style_cluster="ATHLETIC_PERFORMANCE",
        price_range_usd=(110.0, 225.0),
        brands=("ApexStride", "AeroPulse"),
        complementary_subcategories=("Athletic_Compression_Socks", "Performance_Leggings_Shorts"),
        silhouettes=("Carbon-Plate Tempo Runners", "Max-Cushion Road Trainers", "All-Terrain Trail Shoes"),
        materials=("Engineered Knit Mesh", "PEBA Foam Midsole", "Ripstop Trail Mesh"),
        colors=(("Neon Volt", "#84CC16"), ("Glacier Cyan", "#06B6D4"), ("Solar Orange", "#EA580C")),
        use_case_blurb="responsive energy return designed for 5K intervals to marathon mileage",
    ),
    SubcategorySpec(
        category="Activewear",
        subcategory="Performance_Leggings_Shorts",
        target_gender="FEMALE",
        target_age_group="YOUNG_ADULT_20_34",
        style_cluster="ATHLETIC_PERFORMANCE",
        price_range_usd=(45.0, 118.0),
        brands=("AeroPulse", "FormFlex"),
        complementary_subcategories=("Running_Shoes", "Athletic_Compression_Socks"),
        silhouettes=("High-Rise Pocket Leggings", "2-in-1 Split Running Shorts", "Seamless Training Tights"),
        materials=("Sweat-Wicking Nylon-Elastane", "Recycled Aero-Mesh", "Four-Way Compression Knit"),
        colors=(("Carbon Black", "#111827"), ("Teal Surge", "#0891B2"), ("Deep Berry", "#9D174D")),
        use_case_blurb="chafe-free compression fit with secure phone pocket for daily training",
    ),
    SubcategorySpec(
        category="Activewear",
        subcategory="Athletic_Compression_Socks",
        target_gender="UNISEX",
        target_age_group="ALL_ADULT",
        style_cluster="ATHLETIC_PERFORMANCE",
        price_range_usd=(14.0, 38.0),
        brands=("ApexStride", "FormFlex"),
        complementary_subcategories=("Running_Shoes", "Performance_Leggings_Shorts"),
        silhouettes=("Arch-Support Quarter Socks", "Graduated Calf Compression Socks", "Cushioned No-Show Tabs"),
        materials=("Merino Performance Blend", "CoolMax Microfiber", "Anti-Blister Technical Yarn"),
        colors=(("Graphite Grey", "#475569"), ("Pure White", "#CBD5E1"), ("Electric Coral", "#F43F5E")),
        use_case_blurb="targeted arch stabilization and moisture control inside running footwear",
    ),
)

_GENDER_DISPLAY: dict[str, str] = {
    "FEMALE": "women",
    "MALE": "men",
    "UNISEX": "unisex",
    "KIDS_GIRL": "girls",
    "KIDS_BOY": "boys",
}

_AGE_GROUP_DISPLAY: dict[str, str] = {
    "CHILD_0_12": "children (ages 0-12)",
    "TEEN_13_19": "teens (ages 13-19)",
    "YOUNG_ADULT_20_34": "young adults (20-34)",
    "ADULT_35_54": "adults (35-54)",
    "ALL_ADULT": "all adults",
}

_PRICE_CATEGORY_VISUAL_CUES: dict[str, str] = {
    "BUDGET": "clean everyday value finish",
    "MID_RANGE": "crisp modern retail finish",
    "PREMIUM": "refined boutique tailoring and rich material texture",
    "LUXURY": "bespoke luxury craftsmanship with supple leather or silk sheen",
}

PERSONA_BLUEPRINTS: tuple[dict[str, Any], ...] = (
    {
        "persona_segment": "WOMEN_FASHION_PROFESSIONAL",
        "weight": 0.24,
        "genders": ("FEMALE",),
        "age_groups": ("YOUNG_ADULT_20_34", "ADULT_35_54"),
        "budget_tiers": (("MID", 1.0), ("HIGH", 1.35)),
        "primary_subcategories": ("Women_Heels_Flats", "Women_Boots", "Women_Blouses_Tops", "Women_Dresses"),
        "complementary_subcategories": ("Women_Tailored_Trousers", "Women_Blouses_Tops", "Women_Dresses"),
        "exploratory_subcategories": ("Running_Shoes", "Performance_Leggings_Shorts"),
    },
    {
        "persona_segment": "MEN_SMART_CASUAL_FOOTWEAR",
        "weight": 0.24,
        "genders": ("MALE",),
        "age_groups": ("YOUNG_ADULT_20_34", "ADULT_35_54"),
        "budget_tiers": (("MID", 1.0), ("HIGH", 1.3)),
        "primary_subcategories": ("Men_Sneakers", "Men_Dress_Shoes", "Men_Casual_Shirts"),
        "complementary_subcategories": ("Men_Chinos_Trousers", "Men_Denim_Jeans", "Men_Casual_Shirts"),
        "exploratory_subcategories": ("Running_Shoes", "Athletic_Compression_Socks"),
    },
    {
        "persona_segment": "PARENTS_KIDS_APPAREL",
        "weight": 0.18,
        "genders": ("FEMALE", "MALE"),
        "age_groups": ("YOUNG_ADULT_20_34", "ADULT_35_54"),
        "budget_tiers": (("LOW", 0.85), ("MID", 1.0)),
        "primary_subcategories": ("Toddler_Rompers", "Kids_Sneakers", "Kids_Jackets", "Kids_Trousers_Leggings"),
        "complementary_subcategories": ("Kids_Sneakers", "Kids_Trousers_Leggings", "Kids_Jackets", "Toddler_Rompers"),
        "exploratory_subcategories": ("Men_Casual_Shirts", "Women_Blouses_Tops"),
    },
    {
        "persona_segment": "TEEN_YOUTH_STREETWEAR",
        "weight": 0.17,
        "genders": ("FEMALE", "MALE", "UNISEX"),
        "age_groups": ("TEEN_13_19",),
        "budget_tiers": (("LOW", 0.8), ("MID", 1.0)),
        "primary_subcategories": ("Teen_Graphic_Hoodies", "Teen_Cargo_Pants", "Skate_High_Top_Sneakers"),
        "complementary_subcategories": ("Teen_Cargo_Pants", "Teen_Graphic_Hoodies", "Skate_High_Top_Sneakers"),
        "exploratory_subcategories": ("Running_Shoes", "Men_Sneakers"),
    },
    {
        "persona_segment": "ATHLETIC_FITNESS_RUNNER",
        "weight": 0.17,
        "genders": ("FEMALE", "MALE"),
        "age_groups": ("YOUNG_ADULT_20_34", "ADULT_35_54"),
        "budget_tiers": (("MID", 1.0), ("HIGH", 1.25)),
        "primary_subcategories": ("Running_Shoes", "Performance_Leggings_Shorts", "Athletic_Compression_Socks"),
        "complementary_subcategories": ("Athletic_Compression_Socks", "Performance_Leggings_Shorts", "Running_Shoes"),
        "exploratory_subcategories": ("Men_Sneakers", "Teen_Graphic_Hoodies"),
    },
)

_GEO_COUNTRIES: tuple[str, ...] = ("US", "UK", "DE", "PL", "FR")
_GRID_ROW_LABELS: tuple[str, ...] = (
    "Top row left to right",
    "Middle row left to right",
    "Bottom row left to right",
)


def _build_product_record(
    *,
    spec: SubcategorySpec,
    sku_counter: int,
    brand_name: str,
    edition_idx: int,
    sil_idx: int,
    silhouette: str,
    color_idx: int,
    color_name: str,
    color_hex: str,
    tile_index: int,
    grid_batch_name: str,
    resolved_volume_base: str,
    created_ts: datetime,
) -> dict[str, Any]:
    """Build a single deterministic catalog SKU dictionary with pricing, description, and grid coordinates."""
    low_price, high_price = spec.price_range_usd
    gender_label = _GENDER_DISPLAY.get(spec.target_gender, spec.target_gender.lower())
    age_label = _AGE_GROUP_DISPLAY.get(spec.target_age_group, spec.target_age_group.lower())
    material = spec.materials[(sil_idx + edition_idx) % len(spec.materials)]
    row_num = (tile_index // 3) + 1
    col_num = (tile_index % 3) + 1
    product_id = f"PRD-{sku_counter:03d}"

    price_fraction = ((edition_idx * 9) + (sil_idx * 3) + color_idx) / float(CATALOG_SKUS_PER_SUBCATEGORY - 1)
    unit_price = round(low_price + (high_price - low_price) * price_fraction, 2)
    price_category = classify_price_category(unit_price)
    price_tier_prose = price_category.lower().replace("_", "-")

    product_name = f"{brand_name} {color_name} {material} {silhouette}"
    product_description = (
        f"{brand_name} {price_tier_prose} {color_name.lower()} {silhouette.lower()} crafted in "
        f"{material.lower()} for {gender_label} ({age_label}), built for {spec.use_case_blurb}."
    )
    return {
        "product_id": product_id,
        "product_name": product_name,
        "brand": brand_name,
        "category": spec.category,
        "subcategory": spec.subcategory,
        "target_gender": spec.target_gender,
        "target_age_group": spec.target_age_group,
        "style_cluster": spec.style_cluster,
        "unit_price_usd": unit_price,
        "price_category": price_category,
        "color_palette_hex": color_hex,
        "complementary_subcategories": list(spec.complementary_subcategories),
        "product_description": product_description,
        "image_volume_path": f"{resolved_volume_base.rstrip('/')}/{product_id}.webp",
        "grid_batch_id": f"{grid_batch_name}:r{row_num}c{col_num}",
        "grid_sheet_name": grid_batch_name,
        "grid_row": row_num,
        "grid_col": col_num,
        "created_at": created_ts,
    }


def _generate_subcategory_edition_products(
    spec: SubcategorySpec,
    *,
    edition_idx: int,
    brand_name: str,
    grid_counter: int,
    sku_start: int,
    resolved_volume_base: str,
    created_ts: datetime,
) -> tuple[list[dict[str, Any]], int]:
    """Generate 9 SKUs forming one 3x3 brand edition grid within a subcategory."""
    grid_suffix = "a" if edition_idx == 0 else "b"
    grid_batch_name = f"grid_{grid_counter:02d}_{spec.subcategory.lower()}_{grid_suffix}"
    edition_products: list[dict[str, Any]] = []
    sku_counter = sku_start
    tile_index = 0
    for sil_idx, silhouette in enumerate(spec.silhouettes):
        for color_idx, (color_name, color_hex) in enumerate(spec.colors):
            edition_products.append(
                _build_product_record(
                    spec=spec,
                    sku_counter=sku_counter,
                    brand_name=brand_name,
                    edition_idx=edition_idx,
                    sil_idx=sil_idx,
                    silhouette=silhouette,
                    color_idx=color_idx,
                    color_name=color_name,
                    color_hex=color_hex,
                    tile_index=tile_index,
                    grid_batch_name=grid_batch_name,
                    resolved_volume_base=resolved_volume_base,
                    created_ts=created_ts,
                )
            )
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
            edition_products, sku_counter = _generate_subcategory_edition_products(
                spec,
                edition_idx=edition_idx,
                brand_name=brand_name,
                grid_counter=grid_counter,
                sku_start=sku_counter,
                resolved_volume_base=resolved_volume_base,
                created_ts=created_ts,
            )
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
                "geo_country": rng.choice(_GEO_COUNTRIES),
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
        f"{_PRICE_CATEGORY_VISUAL_CUES.get(str(p.get('price_category', 'MID_RANGE')), 'crisp retail finish')}) "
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
    gender_label = _GENDER_DISPLAY.get(str(first.get("target_gender", "UNISEX")), "unisex")
    age_label = _AGE_GROUP_DISPLAY.get(str(first.get("target_age_group", "ALL_ADULT")), "all adults")
    price_tiers = sorted({str(p.get("price_category", "MID_RANGE")) for p in sheet_items})
    rows_text = [
        _format_grid_row_description(_GRID_ROW_LABELS[row_idx], sheet_items[row_idx * 3 : (row_idx + 1) * 3])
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
