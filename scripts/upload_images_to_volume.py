"""CLI script to upload sliced WebP/SVG product thumbnails to a Unity Catalog Managed Volume."""

from __future__ import annotations

from pathlib import Path

import click

from src.python.modules.utils.config import RecommenderProjectConfig


def _default_volume_path() -> str:
    """Resolve default UC Managed Volume path from active catalog configuration."""
    return RecommenderProjectConfig().product_images_volume_path


def upload_directory_to_uc_volume(
    source_dir: Path,
    volume_path: str,
    profile: str | None = None,
    *,
    dry_run: bool = False,
) -> int:
    """Upload all `.webp` and `.svg` thumbnails from `source_dir` into a UC Managed Volume via Databricks SDK."""
    files = sorted(p for p in source_dir.iterdir() if p.is_file() and p.suffix.lower() in {".webp", ".svg"})
    if dry_run:
        return len(files)

    from databricks.sdk import WorkspaceClient

    client = WorkspaceClient(profile=profile) if profile else WorkspaceClient()
    normalized_volume = volume_path.rstrip("/")

    uploaded = 0
    for file_path in files:
        remote_target = f"{normalized_volume}/{file_path.name}"
        with file_path.open("rb") as handle:
            client.files.upload(remote_target, handle, overwrite=True)
        uploaded += 1
    return uploaded


@click.command()
@click.option("--source-dir", default="assets/sliced_thumbnails", show_default=True)
@click.option(
    "--volume-path",
    default=_default_volume_path,
    show_default="derived from RECOMMENDER_CATALOG",
)
@click.option("--profile", default="dev", show_default=True)
@click.option("--dry-run", is_flag=True, default=False, help="Count matching image files without uploading.")
def main(source_dir: str, volume_path: str, profile: str, dry_run: bool) -> None:
    """Upload sliced product thumbnails into the target Unity Catalog Managed Volume."""
    count = upload_directory_to_uc_volume(
        source_dir=Path(source_dir),
        volume_path=volume_path,
        profile=profile,
        dry_run=dry_run,
    )
    prefix = "[DRY-RUN] Would upload" if dry_run else "Uploaded"
    click.echo(f"{prefix} {count} thumbnails from {source_dir} -> {volume_path} (profile={profile})")


if __name__ == "__main__":
    main()
