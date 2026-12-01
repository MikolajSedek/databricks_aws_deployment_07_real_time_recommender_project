"""Unit tests for the Pillow 3x3 Gemini contact-sheet slicer and studio fallback renderer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from src.python.modules.ingestion.catalog_generator import export_catalog_manifest_and_prompts
from src.python.modules.ingestion.image_grid_slicer import (
    GridSliceConfig,
    process_catalog_grids_and_fallbacks,
    slice_grid_image_to_webp,
)


@pytest.fixture()
def synthetic_3x3_grid_png(tmp_path: Path) -> Path:
    """Render a synthetic 900x900 3x3 colored studio grid PNG on white background."""
    img = Image.new("RGB", (900, 900), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    colors = [
        (220, 38, 38),
        (37, 99, 235),
        (22, 163, 74),
        (234, 88, 12),
        (124, 58, 237),
        (13, 148, 136),
        (202, 138, 4),
        (219, 39, 119),
        (30, 41, 59),
    ]
    for idx, color in enumerate(colors):
        r, c = divmod(idx, 3)
        x0, y0 = c * 300 + 60, r * 300 + 60
        draw.rectangle([x0, y0, x0 + 180, y0 + 180], fill=color)

    grid_path = tmp_path / "grid_01_women_boots_a.png"
    img.save(grid_path, format="PNG")
    return grid_path


def test_slice_grid_image_to_webp_produces_nine_256px_thumbnails(
    synthetic_3x3_grid_png: Path,
    tmp_path: Path,
) -> None:
    """Verify 3x3 grid slicing creates 9 valid 256x256 WebP files centered on white backgrounds."""
    sku_ids = [f"PRD-{i:03d}" for i in range(1, 10)]
    out_dir = tmp_path / "out_tiles"
    written = slice_grid_image_to_webp(
        grid_image_path=synthetic_3x3_grid_png,
        product_ids=sku_ids,
        output_dir=out_dir,
        config=GridSliceConfig(tile_size=256, inset_margin_ratio=0.03),
    )
    assert len(written) == 9
    for path in written:
        assert path.suffix == ".webp"
        with Image.open(path) as thumb:
            assert thumb.size == (256, 256)
            assert thumb.format == "WEBP"


def test_slice_grid_image_rejects_invalid_tile_count(synthetic_3x3_grid_png: Path, tmp_path: Path) -> None:
    """Verify passing fewer or more than 9 product IDs raises a clear ValueError."""
    with pytest.raises(ValueError, match="exactly 9 product_ids"):
        slice_grid_image_to_webp(synthetic_3x3_grid_png, ["PRD-001", "PRD-002"], tmp_path)


@pytest.mark.parametrize(
    ("max_workers",),
    [(1,), (2,)],
    ids=["sequential", "multithreaded"],
)
def test_process_catalog_grids_slices_present_sheet_and_generates_fallbacks(
    synthetic_3x3_grid_png: Path,
    tmp_path: Path,
    max_workers: int,
) -> None:
    """Verify mixed mode slices available PNG sheets and renders WebP/SVG studio cards in single/multi-threaded runs."""
    manifest_path = tmp_path / "manifest.json"
    prompts_path = tmp_path / "prompts.md"
    export_catalog_manifest_and_prompts(manifest_path, prompts_path)

    # Trim manifest to 2 grids (18 SKUs) for sub-second unit test execution
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    data["grids"] = data["grids"][:2]
    kept_ids = {pid for g in data["grids"] for pid in g["product_ids"]}
    data["products"] = [p for p in data["products"] if p["product_id"] in kept_ids]
    manifest_path.write_text(json.dumps(data), encoding="utf-8")

    raw_dir = tmp_path / "raw_grids"
    raw_dir.mkdir()
    (raw_dir / f"{data['grids'][0]['grid_sheet_name']}.png").write_bytes(synthetic_3x3_grid_png.read_bytes())

    out_dir = tmp_path / f"sliced_{max_workers}"
    summary = process_catalog_grids_and_fallbacks(
        manifest_path,
        raw_dir,
        out_dir,
        config=GridSliceConfig(max_workers=max_workers),
    )
    assert summary.grids_sliced == 1
    assert summary.webp_from_grids == 9
    assert summary.webp_fallback_cards == 9
    assert summary.svg_fallback_cards == 9
    assert summary.total_products == 18
    assert len(list(out_dir.glob("*.webp"))) == 18
    assert len(list(out_dir.glob("*.svg"))) == 9


def test_process_catalog_grids_propagates_worker_errors(tmp_path: Path) -> None:
    """Verify corrupt grid decoding failures in worker threads propagate cleanly to the caller."""
    manifest_path = tmp_path / "manifest.json"
    prompts_path = tmp_path / "prompts.md"
    export_catalog_manifest_and_prompts(manifest_path, prompts_path)

    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    data["grids"] = data["grids"][:2]
    kept_ids = {pid for g in data["grids"] for pid in g["product_ids"]}
    data["products"] = [p for p in data["products"] if p["product_id"] in kept_ids]
    manifest_path.write_text(json.dumps(data), encoding="utf-8")

    raw_dir = tmp_path / "raw_grids"
    raw_dir.mkdir()
    (raw_dir / f"{data['grids'][0]['grid_sheet_name']}.png").write_bytes(b"not-a-valid-png")

    with pytest.raises(OSError):
        process_catalog_grids_and_fallbacks(
            manifest_path,
            raw_dir,
            tmp_path / "out_err",
            config=GridSliceConfig(max_workers=2),
        )
