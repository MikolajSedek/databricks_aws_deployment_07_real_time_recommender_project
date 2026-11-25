"""CLI script to slice 3x3 Gemini PNG grids into 256x256 WebP thumbnails with studio fallback cards."""

from __future__ import annotations

from pathlib import Path

import click

from src.python.modules.ingestion.image_grid_slicer import process_catalog_grids_and_fallbacks


@click.command()
@click.option("--manifest-path", default="assets/catalog_manifest.json", show_default=True)
@click.option("--raw-grids-dir", default="assets/raw_grids", show_default=True)
@click.option("--output-dir", default="assets/sliced_thumbnails", show_default=True)
@click.option("--tile-size", default=256, type=int, show_default=True)
@click.option("--inset-margin", default=0.03, type=float, show_default=True)
def main(
    manifest_path: str,
    raw_grids_dir: str,
    output_dir: str,
    tile_size: int,
    inset_margin: float,
) -> None:
    """Slice 3x3 catalog contact sheets into 256x256 WebP images and render studio fallbacks for missing grids."""
    summary = process_catalog_grids_and_fallbacks(
        manifest_path=Path(manifest_path),
        raw_grids_dir=Path(raw_grids_dir),
        output_dir=Path(output_dir),
        tile_size=tile_size,
        inset_margin_ratio=inset_margin,
        write_svg_fallback=True,
    )
    click.echo(
        f"Processed {summary.total_products} products: {summary.grids_sliced} grids sliced "
        f"({summary.webp_from_grids} AI WebP), {summary.webp_fallback_cards} fallback WebP, "
        f"{summary.svg_fallback_cards} fallback SVG -> {output_dir}"
    )


if __name__ == "__main__":
    main()
