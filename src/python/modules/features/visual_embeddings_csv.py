"""CSV serialization and loading helpers for precomputed 1D product image embeddings."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from loguru import logger

from src.python.modules.features.visual_embeddings import (
    DEFAULT_HASH_SCAN_MAX_WORKERS,
    VisualEmbeddingRecord,
    compute_image_sha256,
    resolve_product_image_path,
)
from src.python.modules.utils.progress import ProgressTracker, iter_with_progress

EMBEDDINGS_CSV_COLUMNS: tuple[str, ...] = (
    "product_id",
    "image_sha256",
    "model_name",
    "embedding_dim",
    "embedding_json",
    "embedded_at",
)
DEFAULT_EMBEDDING_FLOAT_PRECISION: int = 6  # Decimal digits for compact CSV vector serialization (<1e-6 cosine error)


def save_embeddings_to_csv(
    records: Sequence[VisualEmbeddingRecord],
    csv_path: Path,
    *,
    float_precision: int = DEFAULT_EMBEDDING_FLOAT_PRECISION,
) -> Path:
    """Persist immutable 1D visual embedding records to a portable UTF-8 CSV file."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    sorted_records = sorted(records, key=lambda rec: rec.product_id)

    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(EMBEDDINGS_CSV_COLUMNS))
        writer.writeheader()
        for rec in iter_with_progress(sorted_records, desc="Writing image embeddings CSV", unit="sku"):
            rounded = [round(float(val), float_precision) for val in rec.embedding]
            writer.writerow(
                {
                    "product_id": rec.product_id,
                    "image_sha256": rec.image_sha256,
                    "model_name": rec.model_name,
                    "embedding_dim": int(rec.embedding_dim),
                    "embedding_json": json.dumps(rounded, separators=(",", ":")),
                    "embedded_at": rec.embedded_at.astimezone(UTC).isoformat(),
                }
            )

    logger.info("Saved {} image embeddings to CSV '{}'", len(sorted_records), csv_path)
    return csv_path


def _parse_csv_row(row: Mapping[str, str]) -> VisualEmbeddingRecord:
    """Parse one CSV dictionary row into a validated `VisualEmbeddingRecord`."""
    raw_vec = json.loads(row["embedding_json"])
    vector = tuple(float(val) for val in raw_vec)
    declared_dim = int(row["embedding_dim"])
    if len(vector) != declared_dim:
        raise ValueError(
            f"Embedding dimension mismatch for '{row['product_id']}': declared={declared_dim}, actual={len(vector)}"
        )
    parsed_ts = datetime.fromisoformat(row["embedded_at"].strip().replace("Z", "+00:00"))
    utc_ts = parsed_ts.astimezone(UTC) if parsed_ts.tzinfo else parsed_ts.replace(tzinfo=UTC)
    return VisualEmbeddingRecord(
        product_id=str(row["product_id"]).strip(),
        image_sha256=str(row["image_sha256"]).strip(),
        model_name=str(row["model_name"]).strip(),
        embedding_dim=declared_dim,
        embedding=vector,
        embedded_at=utc_ts,
    )


def load_embeddings_from_csv(csv_path: Path) -> list[VisualEmbeddingRecord]:
    """Load precomputed 1D visual embedding records from a UTF-8 CSV file."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Precomputed image embeddings CSV not found: '{csv_path}'")

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        raw_rows = list(csv.DictReader(handle))

    records: list[VisualEmbeddingRecord] = []
    for row in iter_with_progress(raw_rows, desc="Loading precomputed embeddings CSV", unit="sku"):
        records.append(_parse_csv_row(row))

    logger.info("Loaded {} precomputed image embeddings from CSV '{}'", len(records), csv_path)
    return records


def _match_single_csv_product(
    row: Mapping[str, Any],
    by_product_id: Mapping[str, VisualEmbeddingRecord],
    volume_root_override: Path | None,
    verify_disk_sha256: bool,
) -> tuple[VisualEmbeddingRecord | None, Mapping[str, Any] | None]:
    """Validate one catalog product against precomputed CSV embeddings and optional on-disk SHA-256."""
    candidate = by_product_id.get(str(row["product_id"]))
    if candidate is None:
        return None, row

    if verify_disk_sha256:
        image_path = resolve_product_image_path(
            str(row.get("image_volume_path") or ""),
            volume_root_override=volume_root_override,
        )
        if image_path is not None and compute_image_sha256(image_path) != candidate.image_sha256:
            return None, row

    return candidate, None


def _collect_partition_results(
    results: Iterable[tuple[VisualEmbeddingRecord | None, Mapping[str, Any] | None]],
    total: int,
) -> tuple[list[VisualEmbeddingRecord], list[Mapping[str, Any]]]:
    """Consume ordered CSV match outcomes on the main thread while advancing progress telemetry."""
    matched: list[VisualEmbeddingRecord] = []
    unmatched: list[Mapping[str, Any]] = []
    with ProgressTracker(desc="Matching products to CSV embeddings", total=total, unit="sku") as progress:
        for matched_rec, unmatched_row in results:
            if matched_rec is not None:
                matched.append(matched_rec)
            elif unmatched_row is not None:
                unmatched.append(unmatched_row)
            progress.update(1)
    return matched, unmatched


def partition_precomputed_csv_records(
    product_rows: Sequence[Mapping[str, Any]],
    csv_records: Sequence[VisualEmbeddingRecord],
    *,
    volume_root_override: Path | None = None,
    verify_disk_sha256: bool = True,
    max_workers: int = DEFAULT_HASH_SCAN_MAX_WORKERS,
) -> tuple[list[VisualEmbeddingRecord], list[Mapping[str, Any]]]:
    """Match catalog products to precomputed CSV embeddings, returning matched records and uncached rows."""
    if not product_rows:
        return [], []

    by_product_id = {rec.product_id: rec for rec in csv_records}

    def _evaluate(row: Mapping[str, Any]) -> tuple[VisualEmbeddingRecord | None, Mapping[str, Any] | None]:
        return _match_single_csv_product(row, by_product_id, volume_root_override, verify_disk_sha256)

    workers = max(1, min(int(max_workers), len(product_rows))) if verify_disk_sha256 else 1
    if workers <= 1:
        return _collect_partition_results((_evaluate(row) for row in product_rows), total=len(product_rows))

    with ThreadPoolExecutor(max_workers=workers) as executor:
        return _collect_partition_results(executor.map(_evaluate, product_rows), total=len(product_rows))
