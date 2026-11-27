"""CLI script to generate or drift-check the 360-SKU catalog manifest and 40 Gemini 3x3 grid prompts."""

from __future__ import annotations

import tempfile
from pathlib import Path

import click
from loguru import logger

from src.python.modules.ingestion.catalog_generator import export_catalog_manifest_and_prompts
from src.python.modules.utils.config import RecommenderProjectConfig


def _default_volume_path() -> str:
    """Resolve default UC Managed Volume path from active catalog configuration."""
    return RecommenderProjectConfig().product_images_volume_path


@click.command()
@click.option("--manifest-path", default="assets/catalog_manifest.json", show_default=True)
@click.option("--prompts-path", default="assets/gemini_grid_prompts.md", show_default=True)
@click.option(
    "--volume-base-path",
    default=_default_volume_path,
    show_default="derived from RECOMMENDER_CATALOG",
)
@click.option(
    "--check",
    is_flag=True,
    default=False,
    help="Verify existing manifest and prompts match deterministic output without writing files.",
)
def main(manifest_path: str, prompts_path: str, volume_base_path: str, check: bool) -> None:
    """Generate deterministic 360-product catalog manifest and 40 copy-paste Gemini 3x3 grid prompts."""
    manifest = Path(manifest_path)
    prompts = Path(prompts_path)
    logger.info(
        "Running generate_catalog_prompts (manifest='{}', prompts='{}', check={}).",
        manifest_path,
        prompts_path,
        check,
    )

    if check:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_manifest = Path(tmpdir) / "catalog_manifest.json"
            tmp_prompts = Path(tmpdir) / "gemini_grid_prompts.md"
            export_catalog_manifest_and_prompts(
                manifest_path=tmp_manifest,
                prompts_path=tmp_prompts,
                volume_base_path=volume_base_path,
            )
            if not manifest.is_file() or not prompts.is_file():
                logger.error("Missing generated artifacts: {} or {}", manifest, prompts)
                raise click.ClickException(f"Missing generated artifacts: {manifest} or {prompts}")
            if manifest.read_text(encoding="utf-8") != tmp_manifest.read_text(encoding="utf-8") or prompts.read_text(
                encoding="utf-8"
            ) != tmp_prompts.read_text(encoding="utf-8"):
                logger.error("Catalog manifest or Gemini grid prompts are out of sync.")
                raise click.ClickException(
                    "Catalog manifest or Gemini grid prompts are out of sync; re-run without --check."
                )
        logger.info("Drift check passed for '{}' and '{}'.", manifest_path, prompts_path)
        click.echo(f"Check passed: {manifest_path} and {prompts_path} are up to date.")
        return

    products, grids = export_catalog_manifest_and_prompts(
        manifest_path=manifest,
        prompts_path=prompts,
        volume_base_path=volume_base_path,
    )
    logger.info("Generated {} SKUs across {} Gemini 3x3 grids.", len(products), len(grids))
    click.echo(
        f"Generated {len(products)} SKUs across {len(grids)} Gemini 3x3 grids -> {manifest_path} & {prompts_path}"
    )


if __name__ == "__main__":
    main()
