"""Unit tests for asset CLI scripts (`--check` and `--dry-run` modes without touching real grids/images)."""

from __future__ import annotations

import json
from pathlib import Path

from click.testing import CliRunner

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
