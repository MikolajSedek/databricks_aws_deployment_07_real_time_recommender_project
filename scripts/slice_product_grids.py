"""CLI script to slice 3x3 Gemini PNG grids into 256x256 WebP thumbnails with studio fallback cards."""

from __future__ import annotations

import json
from pathlib import Path

import click
from loguru import logger

from src.python.modules.ingestion.image_grid_slicer import (
    DEFAULT_SLICE_MAX_WORKERS,
    GridSliceConfig,
    process_catalog_grids_and_fallbacks,
)


@click.command()
@click.option("--manifest-path", default="assets/catalog_manifest.json", show_default=True)
@click.option("--raw-grids-dir", default="assets/raw_grids", show_default=True)
@click.option("--output-dir", default="assets/sliced_thumbnails", show_default=True)
@click.option("--tile-size", default=256, type=int, show_default=True)
@click.option("--inset-margin", default=0.03, type=float, show_default=True)
@click.option(
    "--max-workers",
    default=DEFAULT_SLICE_MAX_WORKERS,
    type=int,
    show_default=True,
    help="Maximum worker threads for concurrent Pillow slicing and WebP encoding.",
)
@click.option(
    "--dry-run",
    is_flag=True,
    default=False,
    help="Inspect manifest and raw grids directory and report planned work without writing images.",
)
def main(  # noqa: PLR0913  # Click CLI option parameters
    manifest_path: str,
    raw_grids_dir: str,
    output_dir: str,
    tile_size: int,
    inset_margin: float,
    max_workers: int,
    dry_run: bool,
) -> None:
    """Slice 3x3 catalog contact sheets into 256x256 WebP images and render studio fallbacks for missing grids."""
    manifest_file = Path(manifest_path)
    grids_dir = Path(raw_grids_dir)
    logger.info(
        "Running slice_product_grids (manifest='{}', raw_grids='{}', output='{}', max_workers={}, dry_run={}).",
        manifest_path,
        raw_grids_dir,
        output_dir,
        max_workers,
        dry_run,
    )

    if dry_run:
        payload = json.loads(manifest_file.read_text(encoding="utf-8"))
        grids = payload.get("grids", [])
        present = sum(1 for g in grids if (grids_dir / str(g["filename"])).is_file())
        missing = len(grids) - present
        logger.info(
            "Dry-run inventory: {} products across {} grids ({} present, {} missing).",
            len(payload.get("products", [])),
            len(grids),
            present,
            missing,
        )
        click.echo(
            f"[DRY-RUN] Manifest has {len(payload.get('products', []))} products across {len(grids)} grids: "
            f"{present} present in {raw_grids_dir}, {missing} missing -> target {output_dir}"
        )
        return

    slice_cfg = GridSliceConfig(
        tile_size=tile_size,
        inset_margin_ratio=inset_margin,
        write_svg_fallback=True,
        max_workers=max_workers,
    )
    summary = process_catalog_grids_and_fallbacks(
        manifest_path=manifest_file,
        raw_grids_dir=grids_dir,
        output_dir=Path(output_dir),
        config=slice_cfg,
    )
    logger.info(
        "Finished slicing {} products: {} grids sliced, {} fallback WebP, {} fallback SVG.",
        summary.total_products,
        summary.grids_sliced,
        summary.webp_fallback_cards,
        summary.svg_fallback_cards,
    )
    click.echo(
        f"Processed {summary.total_products} products: {summary.grids_sliced} grids sliced "
        f"({summary.webp_from_grids} AI WebP), {summary.webp_fallback_cards} fallback WebP, "
        f"{summary.svg_fallback_cards} fallback SVG -> {output_dir}"
    )


if __name__ == "__main__":
    main()
