"""Local CLI script to compute 1D SigLIP visual embeddings for product thumbnails and export to CSV."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import click
from loguru import logger
from pydantic.dataclasses import dataclass

from src.python.modules.features.visual_embeddings import (
    ImageEncoderConfig,
    create_image_encoder,
    embed_stale_product_images,
    identify_stale_product_images,
)
from src.python.modules.features.visual_embeddings_csv import (
    load_embeddings_from_csv,
    save_embeddings_to_csv,
)
from src.python.modules.utils.config import (
    VISUAL_EMBEDDING_DEFAULT_BACKEND,
    VISUAL_EMBEDDING_DEFAULT_MODEL,
    VISUAL_EMBEDDING_DEFAULT_REVISION,
)


@dataclass(frozen=True)
class LocalEmbeddingRunConfig:
    """Validated encoder and cache settings for local CSV visual embedding generation."""

    backend: str = VISUAL_EMBEDDING_DEFAULT_BACKEND
    model_name: str = VISUAL_EMBEDDING_DEFAULT_MODEL
    model_revision: str | None = VISUAL_EMBEDDING_DEFAULT_REVISION
    batch_size: int = 32
    force_recompute: bool = False


def compute_local_embeddings_csv(
    *,
    manifest_path: Path,
    thumbnails_dir: Path,
    output_csv: Path,
    config: LocalEmbeddingRunConfig | None = None,
) -> dict[str, Any]:
    """Compute or incrementally update 1D image embeddings locally and persist to CSV."""
    cfg = config or LocalEmbeddingRunConfig()
    started = time.monotonic()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    product_rows: list[dict[str, Any]] = list(manifest.get("products", []))

    existing_records = []
    if output_csv.is_file() and not cfg.force_recompute:
        existing_records = load_embeddings_from_csv(output_csv)
    existing_by_id = {rec.product_id: rec for rec in existing_records}
    existing_hashes = {rec.product_id: rec.image_sha256 for rec in existing_records}

    stale_records, unchanged_ids = identify_stale_product_images(
        product_rows=product_rows,
        existing_hashes=existing_hashes,
        volume_root_override=thumbnails_dir,
    )
    logger.info(
        "Local embedding scan complete: total={}, stale_or_new={}, cached={}",
        len(product_rows),
        len(stale_records),
        len(unchanged_ids),
    )

    newly_embedded = []
    if stale_records:
        encoder = create_image_encoder(
            ImageEncoderConfig(
                backend=cfg.backend,
                model_name=cfg.model_name,
                batch_size=cfg.batch_size,
                model_revision=cfg.model_revision,
            )
        )
        newly_embedded = embed_stale_product_images(
            stale_records=stale_records,
            encoder=encoder,
            embedded_at=datetime.now(UTC),
        )

    preserved = [existing_by_id[pid] for pid in sorted(unchanged_ids) if pid in existing_by_id]
    all_records = preserved + newly_embedded
    save_embeddings_to_csv(all_records, output_csv)

    elapsed = time.monotonic() - started
    dim = all_records[0].embedding_dim if all_records else 0
    return {
        "total_products": len(product_rows),
        "embedded_new": len(newly_embedded),
        "reused_cached": len(preserved),
        "embedding_dim": dim,
        "output_csv": str(output_csv),
        "elapsed_seconds": round(elapsed, 2),
    }


@click.command()
@click.option("--manifest-path", default="assets/catalog_manifest.json", show_default=True)
@click.option("--thumbnails-dir", default="assets/sliced_thumbnails", show_default=True)
@click.option("--output-csv", default="assets/product_image_embeddings.csv", show_default=True)
@click.option(
    "--backend",
    default=VISUAL_EMBEDDING_DEFAULT_BACKEND,
    show_default=True,
    type=click.Choice(["siglip", "open_clip", "pillow_fallback"], case_sensitive=False),
)
@click.option("--model-name", default=VISUAL_EMBEDDING_DEFAULT_MODEL, show_default=True)
@click.option("--model-revision", default=VISUAL_EMBEDDING_DEFAULT_REVISION, show_default=True)
@click.option("--batch-size", default=32, type=int, show_default=True)
@click.option("--force-recompute", is_flag=True, default=False, help="Re-embed all images ignoring existing CSV cache.")
def main(  # noqa: PLR0913
    manifest_path: str,
    thumbnails_dir: str,
    output_csv: str,
    backend: str,
    model_name: str,
    model_revision: str | None,
    batch_size: int,
    force_recompute: bool,
) -> None:
    """Compute 1D product image embeddings locally on CPU/GPU and save to CSV."""
    summary = compute_local_embeddings_csv(
        manifest_path=Path(manifest_path),
        thumbnails_dir=Path(thumbnails_dir),
        output_csv=Path(output_csv),
        config=LocalEmbeddingRunConfig(
            backend=backend,
            model_name=model_name,
            model_revision=model_revision or None,
            batch_size=batch_size,
            force_recompute=force_recompute,
        ),
    )
    click.echo(f"Local visual embeddings complete: {summary}")


if __name__ == "__main__":
    main()
