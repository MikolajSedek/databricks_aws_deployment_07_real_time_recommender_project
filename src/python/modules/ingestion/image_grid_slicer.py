"""Pure Pillow 3x3 Gemini contact-sheet slicer, center-cropper, WebP optimizer, and studio fallback renderer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from loguru import logger
from PIL import Image, ImageChops, ImageDraw
from pydantic.dataclasses import dataclass

from src.python.modules.ingestion.catalog_generator import render_fallback_product_svg
from src.python.modules.utils.progress import iter_with_progress

_RAW_GRID_EXTENSIONS: tuple[str, ...] = (".png", ".webp", ".jpg", ".jpeg")


@dataclass(frozen=True)
class GridSliceSummary:
    """Immutable summary of a full catalog thumbnail slicing and fallback generation run."""

    grids_sliced: int
    webp_from_grids: int
    webp_fallback_cards: int
    svg_fallback_cards: int
    total_products: int


def _center_tile_on_white_canvas(tile: Image.Image, tile_size: int) -> Image.Image:
    """Trim uniform near-white borders and center the subject cleanly on a square #FFFFFF canvas."""
    rgb_tile = tile.convert("RGB")
    white_bg = Image.new("RGB", rgb_tile.size, (255, 255, 255))
    diff = ImageChops.difference(rgb_tile, white_bg).convert("L")
    mask = diff.point(lambda px: 255 if px > 14 else 0)
    bbox = mask.getbbox()
    cropped = rgb_tile.crop(bbox) if bbox else rgb_tile

    target_inner = max(16, int(tile_size * 0.88))
    cropped.thumbnail((target_inner, target_inner), Image.Resampling.LANCZOS)

    canvas = Image.new("RGB", (tile_size, tile_size), (255, 255, 255))
    offset_x = (tile_size - cropped.width) // 2
    offset_y = (tile_size - cropped.height) // 2
    canvas.paste(cropped, (offset_x, offset_y))
    return canvas


def slice_grid_image_to_webp(
    grid_image_path: Path,
    product_ids: list[str],
    output_dir: Path,
    tile_size: int = 256,
    inset_margin_ratio: float = 0.03,
    webp_quality: int = 85,
) -> list[Path]:
    """Slice a single 3x3 square contact sheet into 9 centered WebP product thumbnails."""
    if len(product_ids) != 9:
        raise ValueError(f"A 3x3 contact sheet requires exactly 9 product_ids, got {len(product_ids)}.")
    if not 0.0 <= inset_margin_ratio < 0.25:
        raise ValueError(f"inset_margin_ratio must be in [0.0, 0.25), got {inset_margin_ratio}.")

    output_dir.mkdir(parents=True, exist_ok=True)
    written_paths: list[Path] = []

    with Image.open(grid_image_path) as raw_img:
        img = raw_img.convert("RGB")
        width, height = img.size
        cell_w = width / 3.0
        cell_h = height / 3.0
        inset_x = cell_w * inset_margin_ratio
        inset_y = cell_h * inset_margin_ratio

        for idx, product_id in enumerate(product_ids):
            row = idx // 3
            col = idx % 3
            left = int(round(col * cell_w + inset_x))
            top = int(round(row * cell_h + inset_y))
            right = int(round((col + 1) * cell_w - inset_x))
            bottom = int(round((row + 1) * cell_h - inset_y))

            tile = img.crop((left, top, right, bottom))
            centered = _center_tile_on_white_canvas(tile, tile_size=tile_size)
            out_path = output_dir / f"{product_id}.webp"
            centered.save(out_path, format="WEBP", quality=webp_quality, method=6)
            written_paths.append(out_path)

    return written_paths


# Fallback product thumbnail styling constants and layout proportions
DEFAULT_TILE_SIZE: int = 256  # Standard width/height of sliced product thumbnail
DEFAULT_WEBP_QUALITY: int = 85  # Compression quality factor for WebP thumbnails
DEFAULT_WHITE_RGB: tuple[int, int, int] = (255, 255, 255)
DEFAULT_ACCENT_FALLBACK_RGB: tuple[int, int, int] = (30, 58, 95)  # Navy fallback for invalid hex
DEFAULT_TEXT_COLOR_MUTED: tuple[int, int, int] = (100, 116, 139)  # Slate-500
DEFAULT_TEXT_COLOR_TITLE: tuple[int, int, int] = (15, 23, 42)  # Slate-900
DEFAULT_TEXT_COLOR_SUBTITLE: tuple[int, int, int] = (71, 85, 105)  # Slate-600
DEFAULT_PANEL_TINT_FACTOR: float = 0.14  # Soft tint blend factor for top studio card panel
DEFAULT_PANEL_MARGIN_RATIO: float = 0.05  # Margin relative to tile size
DEFAULT_PANEL_BOTTOM_RATIO: float = 0.56  # Bottom boundary of rounded panel relative to tile size
DEFAULT_CIRCLE_Y_RATIO: float = 0.30  # Vertical center of accent circle
DEFAULT_CIRCLE_RADIUS_RATIO: float = 0.15  # Radius of accent circle relative to tile size
DEFAULT_MAX_NAME_DISPLAY_CHARS: int = 30  # Truncation limit for rendered product title
DEFAULT_MAX_LINE_CHARS: int = 34  # Truncation limit for metadata lines


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    """Convert `#RRGGBB` hex string to an RGB 3-tuple with safe fallback."""
    cleaned = hex_color.strip().lstrip("#")
    if len(cleaned) != 6:
        return DEFAULT_ACCENT_FALLBACK_RGB
    try:
        return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16))
    except ValueError:
        return DEFAULT_ACCENT_FALLBACK_RGB


def render_fallback_product_webp(
    product: dict[str, Any],
    output_path: Path,
    tile_size: int = DEFAULT_TILE_SIZE,
    webp_quality: int = DEFAULT_WEBP_QUALITY,
    tint_factor: float = DEFAULT_PANEL_TINT_FACTOR,
) -> Path:
    """Render a crisp deterministic studio card WebP thumbnail when a Gemini grid is not yet present."""
    accent_rgb = _hex_to_rgb(str(product.get("color_palette_hex", "#1E3A5F")))
    soft_tint = tuple(int(255 - (255 - ch) * tint_factor) for ch in accent_rgb)

    img = Image.new("RGB", (tile_size, tile_size), DEFAULT_WHITE_RGB)
    draw = ImageDraw.Draw(img)

    margin = int(tile_size * DEFAULT_PANEL_MARGIN_RATIO)
    panel_bottom = int(tile_size * DEFAULT_PANEL_BOTTOM_RATIO)
    draw.rounded_rectangle(
        [margin, margin, tile_size - margin, panel_bottom],
        radius=16,
        fill=soft_tint,
        outline=accent_rgb,
        width=2,
    )

    cx = tile_size // 2
    cy = int(tile_size * DEFAULT_CIRCLE_Y_RATIO)
    radius = int(tile_size * DEFAULT_CIRCLE_RADIUS_RATIO)
    draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], fill=accent_rgb)

    sku = str(product.get("product_id", "PRD-000"))
    brand = str(product.get("brand", "Catalog"))
    subcat = str(product.get("subcategory", "Catalog")).replace("_", " ")
    name = str(product.get("product_name", "Item"))
    short_name = (
        name if len(name) <= DEFAULT_MAX_NAME_DISPLAY_CHARS else f"{name[:DEFAULT_MAX_NAME_DISPLAY_CHARS - 3]}..."
    )
    gender = str(product.get("target_gender", "UNISEX"))
    age_group = str(product.get("target_age_group", "ALL_ADULT"))
    price_cat = str(product.get("price_category", "MID_RANGE")).replace("_", " ")
    price_str = f"${float(product.get('unit_price_usd', 0.0)):.2f} · {price_cat}"

    draw.text((cx, cy), sku, fill=DEFAULT_WHITE_RGB, anchor="mm")
    draw.text(
        (cx, int(tile_size * 0.65)),
        f"{brand} · {subcat}"[:DEFAULT_MAX_LINE_CHARS],
        fill=DEFAULT_TEXT_COLOR_MUTED,
        anchor="mm",
    )
    draw.text((cx, int(tile_size * 0.75)), short_name, fill=DEFAULT_TEXT_COLOR_TITLE, anchor="mm")
    draw.text(
        (cx, int(tile_size * 0.84)),
        f"{gender} · {age_group}"[:DEFAULT_MAX_LINE_CHARS],
        fill=DEFAULT_TEXT_COLOR_SUBTITLE,
        anchor="mm",
    )
    draw.text((cx, int(tile_size * 0.93)), price_str, fill=accent_rgb, anchor="mm")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path, format="WEBP", quality=webp_quality, method=6)
    return output_path


def _find_raw_grid_file(raw_grids_dir: Path, sheet_name: str) -> Path | None:
    """Return the first matching raw contact-sheet image file for `sheet_name`, if present."""
    return next(
        (
            raw_grids_dir / f"{sheet_name}{ext}"
            for ext in _RAW_GRID_EXTENSIONS
            if (raw_grids_dir / f"{sheet_name}{ext}").exists()
        ),
        None,
    )


def _unlink_stale_svg_fallbacks(output_dir: Path, product_ids: list[str]) -> None:
    """Remove superseded SVG fallback cards once studio WebP thumbnails have been sliced."""
    for pid in product_ids:
        stale_svg = output_dir / f"{pid}.svg"
        if stale_svg.is_file():
            stale_svg.unlink()


def _render_grid_fallback_cards(
    product_ids: list[str],
    products_by_id: dict[str, dict[str, Any]],
    output_dir: Path,
    *,
    tile_size: int,
    write_svg_fallback: bool,
) -> tuple[int, int]:
    """Render WebP and optional SVG studio fallback cards for products lacking a raw grid sheet."""
    webp_written = 0
    svg_written = 0
    for pid in product_ids:
        product = products_by_id[pid]
        render_fallback_product_webp(product, output_dir / f"{pid}.webp", tile_size=tile_size)
        webp_written += 1
        if write_svg_fallback:
            (output_dir / f"{pid}.svg").write_text(render_fallback_product_svg(product), encoding="utf-8")
            svg_written += 1
    return webp_written, svg_written


def process_catalog_grids_and_fallbacks(
    manifest_path: Path,
    raw_grids_dir: Path,
    output_dir: Path,
    tile_size: int = 256,
    inset_margin_ratio: float = 0.03,
    write_svg_fallback: bool = True,
) -> GridSliceSummary:
    """Slice all available 3x3 raw grid PNG/WebP/JPG sheets and render studio fallbacks for missing grids."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    products_by_id = {p["product_id"]: p for p in manifest["products"]}
    grids: list[dict[str, Any]] = manifest["grids"]

    logger.info(
        "Processing {} catalog grids ({} products) from '{}' -> '{}' (tile_size={}px).",
        len(grids),
        len(products_by_id),
        raw_grids_dir,
        output_dir,
        tile_size,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    grids_sliced = 0
    webp_from_grids = 0
    webp_fallback_cards = 0
    svg_fallback_cards = 0

    for grid in iter_with_progress(grids, desc="Slicing catalog grids", unit="grid"):
        sheet_name = str(grid["grid_sheet_name"])
        product_ids = list(grid["product_ids"])
        candidate_file = _find_raw_grid_file(raw_grids_dir, sheet_name)

        if candidate_file is not None:
            slice_grid_image_to_webp(
                grid_image_path=candidate_file,
                product_ids=product_ids,
                output_dir=output_dir,
                tile_size=tile_size,
                inset_margin_ratio=inset_margin_ratio,
            )
            _unlink_stale_svg_fallbacks(output_dir, product_ids)
            grids_sliced += 1
            webp_from_grids += len(product_ids)
        else:
            logger.debug("Raw grid '{}' not found in '{}'; rendering studio fallback cards.", sheet_name, raw_grids_dir)
            webp_delta, svg_delta = _render_grid_fallback_cards(
                product_ids, products_by_id, output_dir, tile_size=tile_size, write_svg_fallback=write_svg_fallback
            )
            webp_fallback_cards += webp_delta
            svg_fallback_cards += svg_delta

    summary = GridSliceSummary(
        grids_sliced=grids_sliced,
        webp_from_grids=webp_from_grids,
        webp_fallback_cards=webp_fallback_cards,
        svg_fallback_cards=svg_fallback_cards,
        total_products=len(products_by_id),
    )
    logger.info(
        "Completed grid slicing: grids_sliced={}, webp_from_grids={}, fallback_webp={}, fallback_svg={}.",
        summary.grids_sliced,
        summary.webp_from_grids,
        summary.webp_fallback_cards,
        summary.svg_fallback_cards,
    )
    return summary
