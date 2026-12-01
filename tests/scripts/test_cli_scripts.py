"""Unit tests for asset CLI scripts (`--check`, `--dry-run`, and concurrent UC Volume uploads)."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner
from pytest_mock import MockerFixture

from scripts import generate_catalog_prompts, slice_product_grids, upload_images_to_volume


def test_generate_catalog_prompts_write_and_check_drift(tmp_path: Path) -> None:
    """Verify `--check` passes on up-to-date artifacts and fails cleanly on drift."""
    runner = CliRunner()
    manifest_file = tmp_path / "catalog_manifest.json"
    prompts_file = tmp_path / "gemini_grid_prompts.md"

    gen_res = runner.invoke(
        generate_catalog_prompts.main,
        [
            "--manifest-path",
            str(manifest_file),
            "--prompts-path",
            str(prompts_file),
            "--volume-base-path",
            "/Volumes/recommender_test/gold/product_images",
        ],
    )
    assert gen_res.exit_code == 0, gen_res.output

    check_ok = runner.invoke(
        generate_catalog_prompts.main,
        [
            "--manifest-path",
            str(manifest_file),
            "--prompts-path",
            str(prompts_file),
            "--volume-base-path",
            "/Volumes/recommender_test/gold/product_images",
            "--check",
        ],
    )
    assert check_ok.exit_code == 0, check_ok.output
    assert "Check passed" in check_ok.output

    prompts_file.write_text("# drifted content\n", encoding="utf-8")
    check_drift = runner.invoke(
        generate_catalog_prompts.main,
        [
            "--manifest-path",
            str(manifest_file),
            "--prompts-path",
            str(prompts_file),
            "--volume-base-path",
            "/Volumes/recommender_test/gold/product_images",
            "--check",
        ],
    )
    assert check_drift.exit_code != 0
    assert "out of sync" in check_drift.output


def test_slice_product_grids_dry_run_reports_counts_without_writing(tmp_path: Path) -> None:
    """Verify `slice_product_grids.py --dry-run` inspects grids and creates no thumbnail files."""
    manifest_file = tmp_path / "manifest.json"
    raw_dir = tmp_path / "raw_grids"
    out_dir = tmp_path / "out_thumbs"
    raw_dir.mkdir()
    (raw_dir / "grid_01.png").write_bytes(b"png")
    manifest_file.write_text(
        json.dumps(
            {
                "products": [{"product_id": "PRD-001"}],
                "grids": [{"filename": "grid_01.png"}, {"filename": "grid_02.png"}],
            }
        ),
        encoding="utf-8",
    )

    runner = CliRunner()
    res = runner.invoke(
        slice_product_grids.main,
        [
            "--manifest-path",
            str(manifest_file),
            "--raw-grids-dir",
            str(raw_dir),
            "--output-dir",
            str(out_dir),
            "--dry-run",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "1 present" in res.output
    assert "1 missing" in res.output
    assert not out_dir.exists()


def test_upload_images_to_volume_dry_run_counts_thumbnails_only(tmp_path: Path) -> None:
    """Verify `upload_images_to_volume.py --dry-run` counts `.webp`/`.svg` without network calls."""
    (tmp_path / "PRD-001.webp").write_bytes(b"webp")
    (tmp_path / "PRD-002.svg").write_text("<svg/>", encoding="utf-8")
    (tmp_path / "README.txt").write_text("ignore", encoding="utf-8")

    runner = CliRunner()
    res = runner.invoke(
        upload_images_to_volume.main,
        [
            "--source-dir",
            str(tmp_path),
            "--volume-path",
            "/Volumes/recommender_test/gold/product_images",
            "--dry-run",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "[DRY-RUN] Would upload 2 thumbnails" in res.output


@pytest.mark.parametrize(
    ("max_workers",),
    [(1,), (4,)],
    ids=["sequential", "multithreaded"],
)
def test_upload_directory_to_uc_volume_uploads_assets_and_extra_csv(
    tmp_path: Path,
    mocker: MockerFixture,
    max_workers: int,
) -> None:
    """Verify sequential and multithreaded UC Volume uploads transfer every asset and extra file with overwrite."""
    thumbs_dir = tmp_path / "thumbs"
    thumbs_dir.mkdir()
    (thumbs_dir / "PRD-001.webp").write_bytes(b"webp-1")
    (thumbs_dir / "PRD-002.webp").write_bytes(b"webp-2")
    (thumbs_dir / "PRD-003.svg").write_text("<svg/>", encoding="utf-8")
    (thumbs_dir / "README.txt").write_text("ignored", encoding="utf-8")
    extra_csv = tmp_path / "product_image_embeddings.csv"
    extra_csv.write_bytes(b"product_id\nPRD-001\n")

    uploaded_payloads: dict[str, bytes] = {}
    lock = threading.Lock()

    def _fake_upload(target: str, handle: Any, *, overwrite: bool) -> None:
        assert overwrite is True
        data = handle.read()
        with lock:
            uploaded_payloads[target] = data

    fake_client = mocker.MagicMock()
    fake_client.files.upload.side_effect = _fake_upload
    mocker.patch("databricks.sdk.WorkspaceClient", return_value=fake_client)

    count = upload_images_to_volume.upload_directory_to_uc_volume(
        source_dir=thumbs_dir,
        volume_path="/Volumes/recommender_test/gold/product_images/",
        options=upload_images_to_volume.VolumeUploadOptions(
            profile="dev",
            extra_files=(extra_csv,),
            max_workers=max_workers,
        ),
    )

    assert count == 4
    assert uploaded_payloads == {
        "/Volumes/recommender_test/gold/product_images/PRD-001.webp": b"webp-1",
        "/Volumes/recommender_test/gold/product_images/PRD-002.webp": b"webp-2",
        "/Volumes/recommender_test/gold/product_images/PRD-003.svg": b"<svg/>",
        "/Volumes/recommender_test/gold/product_images/product_image_embeddings.csv": b"product_id\nPRD-001\n",
    }


def test_upload_directory_to_uc_volume_propagates_worker_exception(
    tmp_path: Path,
    mocker: MockerFixture,
) -> None:
    """Verify an upload failure raised in a worker thread propagates cleanly to the caller."""
    (tmp_path / "PRD-001.webp").write_bytes(b"webp-1")
    (tmp_path / "PRD-002.webp").write_bytes(b"webp-2")

    fake_client = mocker.MagicMock()
    fake_client.files.upload.side_effect = RuntimeError("simulated REST 503 failure")
    mocker.patch("databricks.sdk.WorkspaceClient", return_value=fake_client)

    with pytest.raises(RuntimeError, match="simulated REST 503 failure"):
        upload_images_to_volume.upload_directory_to_uc_volume(
            source_dir=tmp_path,
            volume_path="/Volumes/recommender_test/gold/product_images",
            options=upload_images_to_volume.VolumeUploadOptions(max_workers=2),
        )
