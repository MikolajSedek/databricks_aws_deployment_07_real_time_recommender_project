"""Unit tests for precomputed 1D visual image embeddings CSV serialization and SHA-256 matching."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
from PIL import Image

from src.python.modules.features.visual_embeddings import VisualEmbeddingRecord, compute_image_sha256
from src.python.modules.features.visual_embeddings_csv import (
    load_embeddings_from_csv,
    partition_precomputed_csv_records,
    save_embeddings_to_csv,
)


@pytest.fixture()
def sample_csv_records_and_images(tmp_path: Path) -> tuple[list[VisualEmbeddingRecord], Path, Path]:
    """Create sample WebP thumbnails and matching VisualEmbeddingRecord objects."""
    images_dir = tmp_path / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    img_1 = images_dir / "PRD-001.webp"
    img_2 = images_dir / "PRD-002.webp"
    Image.new("RGB", (32, 32), color=(180, 40, 40)).save(img_1, format="WEBP")
    Image.new("RGB", (32, 32), color=(40, 60, 200)).save(img_2, format="WEBP")

    ref_ts = datetime(2026, 11, 26, 10, 0, 0, tzinfo=UTC)
    records = [
        VisualEmbeddingRecord(
            product_id="PRD-002",
            image_sha256=compute_image_sha256(img_2),
            model_name="google/siglip-base-patch16-224",
            embedding_dim=4,
            embedding=(0.0, 0.5, 0.5, 0.707107),
            embedded_at=ref_ts,
        ),
        VisualEmbeddingRecord(
            product_id="PRD-001",
            image_sha256=compute_image_sha256(img_1),
            model_name="google/siglip-base-patch16-224",
            embedding_dim=4,
            embedding=(0.5, 0.5, 0.5, 0.5),
            embedded_at=ref_ts,
        ),
    ]
    return records, images_dir, tmp_path / "product_image_embeddings.csv"


def test_save_and_load_embeddings_csv_roundtrip(
    sample_csv_records_and_images: tuple[list[VisualEmbeddingRecord], Path, Path],
) -> None:
    """Verify embeddings round-trip cleanly through CSV sorted by product_id with preserved precision."""
    records, _, csv_path = sample_csv_records_and_images

    written = save_embeddings_to_csv(records, csv_path)
    assert written == csv_path
    assert csv_path.is_file()

    loaded = load_embeddings_from_csv(csv_path)
    assert [r.product_id for r in loaded] == ["PRD-001", "PRD-002"]
    assert loaded[0].embedding_dim == 4
    assert loaded[0].model_name == "google/siglip-base-patch16-224"
    assert loaded[1].embedding == pytest.approx((0.0, 0.5, 0.5, 0.707107), abs=1e-6)


def test_load_embeddings_from_csv_raises_on_missing_file_or_dim_mismatch(tmp_path: Path) -> None:
    """Verify loader fails fast when CSV file is missing or declared dimension disagrees with vector length."""
    with pytest.raises(FileNotFoundError, match="not found"):
        load_embeddings_from_csv(tmp_path / "does_not_exist.csv")

    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text(
        "product_id,image_sha256,model_name,embedding_dim,embedding_json,embedded_at\n"
        'PRD-001,abc123,siglip,8,"[0.1,0.2]",2026-11-26T10:00:00+00:00\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="dimension mismatch"):
        load_embeddings_from_csv(bad_csv)


@pytest.mark.parametrize(
    ("mutate_second_image", "max_workers", "expected_matched_ids", "expected_unmatched_ids"),
    [
        (False, 1, ["PRD-001", "PRD-002"], ["PRD-003"]),
        (False, 4, ["PRD-001", "PRD-002"], ["PRD-003"]),
        (True, 1, ["PRD-001"], ["PRD-002", "PRD-003"]),
        (True, 4, ["PRD-001"], ["PRD-002", "PRD-003"]),
    ],
    ids=[
        "all_hashes_match_sequential",
        "all_hashes_match_multithreaded",
        "stale_hash_sequential",
        "stale_hash_multithreaded",
    ],
)
def test_partition_precomputed_csv_records_verifies_disk_sha256(
    sample_csv_records_and_images: tuple[list[VisualEmbeddingRecord], Path, Path],
    mutate_second_image: bool,
    max_workers: int,
    expected_matched_ids: list[str],
    expected_unmatched_ids: list[str],
) -> None:
    """Verify partition_precomputed_csv_records validates SHA-256 and preserves order sequentially and concurrently."""
    records, images_dir, _ = sample_csv_records_and_images
    if mutate_second_image:
        Image.new("RGB", (32, 32), color=(10, 220, 10)).save(images_dir / "PRD-002.webp", format="WEBP")

    product_rows = [
        {"product_id": "PRD-001", "image_volume_path": "/Volumes/cat/gold/product_images/PRD-001.webp"},
        {"product_id": "PRD-002", "image_volume_path": "/Volumes/cat/gold/product_images/PRD-002.webp"},
        {"product_id": "PRD-003", "image_volume_path": "/Volumes/cat/gold/product_images/PRD-003.webp"},
    ]
    matched, unmatched = partition_precomputed_csv_records(
        product_rows=product_rows,
        csv_records=records,
        volume_root_override=images_dir,
        max_workers=max_workers,
    )
    assert [r.product_id for r in matched] == expected_matched_ids
    assert [str(r["product_id"]) for r in unmatched] == expected_unmatched_ids


def test_partition_precomputed_csv_records_handles_empty_and_skip_hash_check(
    sample_csv_records_and_images: tuple[list[VisualEmbeddingRecord], Path, Path],
) -> None:
    """Verify empty inputs short-circuit and verify_disk_sha256=False bypasses disk hashing."""
    records, _, _ = sample_csv_records_and_images
    assert partition_precomputed_csv_records([], records) == ([], [])

    product_rows = [
        {"product_id": "PRD-001", "image_volume_path": "/Volumes/nonexistent/PRD-001.webp"},
        {"product_id": "PRD-999", "image_volume_path": "/Volumes/nonexistent/PRD-999.webp"},
    ]
    matched, unmatched = partition_precomputed_csv_records(
        product_rows=product_rows,
        csv_records=records,
        verify_disk_sha256=False,
    )
    assert [r.product_id for r in matched] == ["PRD-001"]
    assert [str(r["product_id"]) for r in unmatched] == ["PRD-999"]
