"""CLI script to upload sliced WebP/SVG product thumbnails to a Unity Catalog Managed Volume."""

from __future__ import annotations

from pathlib import Path

import click


def upload_directory_to_uc_volume(
    source_dir: Path,
    volume_path: str,
    profile: str | None = None,
) -> int:
    """Upload all `.webp` and `.svg` thumbnails from `source_dir` into a UC Managed Volume via Databricks SDK."""
    from databricks.sdk import WorkspaceClient

    client = WorkspaceClient(profile=profile) if profile else WorkspaceClient()
    files = sorted(p for p in source_dir.iterdir() if p.is_file() and p.suffix.lower() in {".webp", ".svg"})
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
@click.option("--volume-path", default="/Volumes/recommender_dev/gold/product_images", show_default=True)
@click.option("--profile", default="dev", show_default=True)
def main(source_dir: str, volume_path: str, profile: str) -> None:
    """Upload sliced product thumbnails into the target Unity Catalog Managed Volume."""
    uploaded = upload_directory_to_uc_volume(
        source_dir=Path(source_dir),
        volume_path=volume_path,
        profile=profile,
    )
    click.echo(f"Uploaded {uploaded} thumbnails from {source_dir} -> {volume_path} (profile={profile})")


if __name__ == "__main__":
    main()
