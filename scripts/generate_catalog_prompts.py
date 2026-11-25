"""CLI script to generate the 360-SKU catalog manifest and 40 Gemini 3x3 grid prompts."""

from __future__ import annotations

from pathlib import Path

import click

from src.python.modules.ingestion.catalog_generator import export_catalog_manifest_and_prompts


@click.command()
@click.option("--manifest-path", default="assets/catalog_manifest.json", show_default=True)
@click.option("--prompts-path", default="assets/gemini_grid_prompts.md", show_default=True)
@click.option(
    "--volume-base-path",
    default="/Volumes/recommender_dev/gold/product_images",
    show_default=True,
)
def main(manifest_path: str, prompts_path: str, volume_base_path: str) -> None:
    """Generate deterministic 360-product catalog manifest and 40 copy-paste Gemini 3x3 grid prompts."""
    products, grids = export_catalog_manifest_and_prompts(
        manifest_path=Path(manifest_path),
        prompts_path=Path(prompts_path),
        volume_base_path=volume_base_path,
    )
    click.echo(
        f"Generated {len(products)} SKUs across {len(grids)} Gemini 3x3 grids -> {manifest_path} & {prompts_path}"
    )


if __name__ == "__main__":
    main()
