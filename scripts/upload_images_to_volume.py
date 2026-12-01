"""CLI script to upload sliced WebP/SVG product thumbnails and optional precomputed CSV embeddings to a UC Volume."""

from __future__ import annotations

import dataclasses
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import click
from loguru import logger

from src.python.modules.utils.config import RecommenderProjectConfig
from src.python.modules.utils.progress import ProgressTracker

DEFAULT_UPLOAD_MAX_WORKERS: int = 8  # Bounded concurrent HTTPS uploads within urllib3 default pool size (10)


@dataclasses.dataclass(frozen=True)
class VolumeUploadOptions:
    """Bundled Databricks CLI profile, extra files, dry-run flag, and thread concurrency for UC Volume uploads."""

    profile: str | None = None
    dry_run: bool = False
    extra_files: tuple[Path, ...] = ()
    max_workers: int = DEFAULT_UPLOAD_MAX_WORKERS


def _default_volume_path() -> str:
    """Resolve default UC Managed Volume path from active catalog configuration."""
    return RecommenderProjectConfig().product_images_volume_path


def _collect_upload_files(source_dir: Path, extra_files: tuple[Path, ...]) -> list[Path]:
    """Collect sorted WebP/SVG assets in source_dir plus any existing extra files."""
    files = sorted(p for p in source_dir.iterdir() if p.is_file() and p.suffix.lower() in {".webp", ".svg"})
    files.extend(extra for extra in extra_files if extra.is_file())
    return files


def _upload_single_file(client: Any, file_path: Path, normalized_volume: str) -> str:
    """Upload one local file into the target UC Managed Volume directory over Databricks Files REST API."""
    remote_target = f"{normalized_volume}/{file_path.name}"
    with file_path.open("rb") as handle:
        client.files.upload(remote_target, handle, overwrite=True)
    return remote_target


def _upload_files_concurrently(
    client: Any,
    files: list[Path],
    normalized_volume: str,
    max_workers: int,
) -> int:
    """Upload files sequentially or via a bounded ThreadPoolExecutor while updating progress on the main thread."""
    workers = max(1, min(int(max_workers), len(files)))
    uploaded = 0
    with ProgressTracker(desc="Uploading assets to UC Volume", total=len(files), unit="file") as progress:
        if workers <= 1:
            for file_path in files:
                _upload_single_file(client, file_path, normalized_volume)
                uploaded += 1
                progress.update(1)
            return uploaded

        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(_upload_single_file, client, file_path, normalized_volume) for file_path in files
            ]
            try:
                for future in as_completed(futures):
                    future.result()
                    uploaded += 1
                    progress.update(1)
            except BaseException:
                for pending in futures:
                    pending.cancel()
                raise
    return uploaded


def upload_directory_to_uc_volume(
    source_dir: Path,
    volume_path: str,
    *,
    options: VolumeUploadOptions | None = None,
) -> int:
    """Upload `.webp`, `.svg`, and optional extra files (e.g. embeddings CSV) into a UC Managed Volume."""
    opts = options or VolumeUploadOptions()
    files = _collect_upload_files(source_dir, opts.extra_files)
    logger.info(
        "Discovered {} files in '{}' for UC Volume '{}' (dry_run={}, profile='{}', max_workers={}).",
        len(files),
        source_dir,
        volume_path,
        opts.dry_run,
        opts.profile or "default",
        opts.max_workers,
    )
    if opts.dry_run or not files:
        return len(files)

    from databricks.sdk import WorkspaceClient

    client = WorkspaceClient(profile=opts.profile) if opts.profile else WorkspaceClient()
    normalized_volume = volume_path.rstrip("/")
    uploaded = _upload_files_concurrently(client, files, normalized_volume, opts.max_workers)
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
@click.option(
    "--max-workers",
    default=DEFAULT_UPLOAD_MAX_WORKERS,
    type=int,
    show_default=True,
    help="Maximum concurrent HTTPS file uploads to Unity Catalog Volume.",
)
@click.option("--dry-run", is_flag=True, default=False, help="Count matching files without uploading.")
def main(  # noqa: PLR0913  # Click CLI option parameters
    source_dir: str,
    embeddings_csv: str | None,
    volume_path: str,
    profile: str,
    max_workers: int,
    dry_run: bool,
) -> None:
    """Upload sliced product thumbnails and optional embeddings CSV into the target UC Managed Volume."""
    extra = (Path(embeddings_csv),) if embeddings_csv else ()
    count = upload_directory_to_uc_volume(
        source_dir=Path(source_dir),
        volume_path=volume_path,
        options=VolumeUploadOptions(
            profile=profile,
            dry_run=dry_run,
            extra_files=extra,
            max_workers=max_workers,
        ),
    )
    prefix = "[DRY-RUN] Would upload" if dry_run else "Uploaded"
    noun = "files" if any(p.is_file() for p in extra) else "thumbnails"
    click.echo(f"{prefix} {count} {noun} from {source_dir} -> {volume_path} (profile={profile})")


if __name__ == "__main__":
    main()
