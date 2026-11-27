"""CLI script to upload sliced WebP/SVG product thumbnails and optional precomputed CSV embeddings to a UC Volume."""

from __future__ import annotations

from pathlib import Path

import click
from loguru import logger

from src.python.modules.utils.config import RecommenderProjectConfig
from src.python.modules.utils.progress import iter_with_progress


def _default_volume_path() -> str:
    """Resolve default UC Managed Volume path from active catalog configuration."""
    return RecommenderProjectConfig().product_images_volume_path


def _collect_upload_files(source_dir: Path, extra_files: tuple[Path, ...]) -> list[Path]:
    """Collect sorted WebP/SVG assets in source_dir plus any existing extra files."""
    files = sorted(p for p in source_dir.iterdir() if p.is_file() and p.suffix.lower() in {".webp", ".svg"})
    files.extend(extra for extra in extra_files if extra.is_file())
    return files


def upload_directory_to_uc_volume(
    source_dir: Path,
    volume_path: str,
    profile: str | None = None,
    *,
    dry_run: bool = False,
    extra_files: tuple[Path, ...] = (),
) -> int:
    """Upload `.webp`, `.svg`, and optional extra files (e.g. embeddings CSV) into a UC Managed Volume."""
    files = _collect_upload_files(source_dir, extra_files)
    logger.info(
        "Discovered {} files in '{}' for UC Volume '{}' (dry_run={}, profile='{}').",
        len(files),
        source_dir,
        volume_path,
        dry_run,
        profile or "default",
    )
    if dry_run:
        return len(files)

    from databricks.sdk import WorkspaceClient

    client = WorkspaceClient(profile=profile) if profile else WorkspaceClient()
    normalized_volume = volume_path.rstrip("/")

    uploaded = 0
    for file_path in iter_with_progress(files, desc="Uploading assets to UC Volume", unit="file"):
        remote_target = f"{normalized_volume}/{file_path.name}"
        with file_path.open("rb") as handle:
            client.files.upload(remote_target, handle, overwrite=True)
        uploaded += 1
    logger.info("Uploaded {} files to UC Volume '{}'.", uploaded, normalized_volume)
    return uploaded


@click.command()
@click.option("--source-dir", default="assets/sliced_thumbnails", show_default=True)
@click.option(
    "--embeddings-csv",
    default=None,
    type=str,
    help="Optional local precomputed image embeddings CSV to upload alongside thumbnails.",
)
@click.option(
    "--volume-path",
    default=_default_volume_path,
    show_default="derived from RECOMMENDER_CATALOG",
)
@click.option("--profile", default="dev", show_default=True)
@click.option("--dry-run", is_flag=True, default=False, help="Count matching files without uploading.")
def main(source_dir: str, embeddings_csv: str | None, volume_path: str, profile: str, dry_run: bool) -> None:
    """Upload sliced product thumbnails and optional embeddings CSV into the target UC Managed Volume."""
    extra = (Path(embeddings_csv),) if embeddings_csv else ()
    count = upload_directory_to_uc_volume(
        source_dir=Path(source_dir),
        volume_path=volume_path,
        profile=profile,
        dry_run=dry_run,
        extra_files=extra,
    )
    prefix = "[DRY-RUN] Would upload" if dry_run else "Uploaded"
    noun = "files" if any(p.is_file() for p in extra) else "thumbnails"
    click.echo(f"{prefix} {count} {noun} from {source_dir} -> {volume_path} (profile={profile})")


if __name__ == "__main__":
    main()
