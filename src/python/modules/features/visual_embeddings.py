"""Batch 1D product image embedding extraction, SHA-256 incremental caching, and adaptive Exact/HNSW ANN similarity."""

from __future__ import annotations

import hashlib
import importlib
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from pydantic.dataclasses import dataclass
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    ArrayType,
    DoubleType,
    FloatType,
    IntegerType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

from src.python.modules.features.visual_encoders import (
    AIGatewayEncoderConfig,
    DatabricksAIGatewayImageEncoder,
    DeterministicPillowImageEncoder,
    ImageEmbeddingEncoder,
    ImageEncoderConfig,
    OpenClipImageEncoder,
    SiglipImageEncoder,
    create_image_encoder,
    l2_normalize_embeddings,
)
from src.python.modules.utils.config import (
    VISUAL_EMBEDDING_ANN_THRESHOLD,
    VISUAL_SIMILARITY_TOP_K,
)
from src.python.modules.utils.progress import ProgressTracker, iter_with_progress

SUPPORTED_RASTER_SUFFIXES: tuple[str, ...] = (".webp", ".png", ".jpg", ".jpeg")
DEFAULT_HASH_SCAN_MAX_WORKERS: int = 8  # Concurrent threads for UC Volume FUSE stat/read + OpenSSL SHA-256

_HNSW_EF_CONSTRUCTION: int = 128
_HNSW_MIN_EF_SEARCH: int = 64
_NUMPY_CHUNK_SIZE: int = 512

IMAGE_EMBEDDINGS_SCHEMA = StructType(
    [
        StructField("product_id", StringType(), False),
        StructField("image_sha256", StringType(), False),
        StructField("model_name", StringType(), False),
        StructField("embedding_dim", IntegerType(), False),
        StructField("embedding", ArrayType(FloatType(), containsNull=False), False),
        StructField("embedded_at", TimestampType(), False),
    ]
)

VISUAL_SIMILARITY_SCHEMA = StructType(
    [
        StructField("anchor_product_id", StringType(), False),
        StructField("candidate_product_id", StringType(), False),
        StructField("visual_cosine_sim", DoubleType(), False),
        StructField("visual_rank", IntegerType(), False),
        StructField("retrieval_engine", StringType(), False),
        StructField("computed_at", TimestampType(), False),
    ]
)


@dataclass(frozen=True)
class ProductImageRecord:
    """Resolved raster product thumbnail ready for incremental visual embedding."""

    product_id: str
    image_path: Path
    image_sha256: str


@dataclass(frozen=True)
class VisualEmbeddingRecord:
    """Immutable 1D L2-normalized image embedding record persisted in Unity Catalog Delta."""

    product_id: str
    image_sha256: str
    model_name: str
    embedding_dim: int
    embedding: tuple[float, ...]
    embedded_at: datetime


@dataclass(frozen=True)
class VisualSimilarityPair:
    """Immutable visual nearest-neighbor pair emitted by Exact or HNSW ANN retrieval."""

    anchor_product_id: str
    candidate_product_id: str
    visual_cosine_sim: float
    visual_rank: int
    retrieval_engine: str


@dataclass(frozen=True)
class VisualNeighborConfig:
    """Validated top-K, ANN threshold, and FAISS HNSW retrieval settings for visual similarity search."""

    top_k: int = VISUAL_SIMILARITY_TOP_K
    ann_threshold: int = VISUAL_EMBEDDING_ANN_THRESHOLD
    prefer_faiss: bool = True
    hnsw_m: int = 32


@dataclass(frozen=True)
class _FaissSearchParams:
    """Resolved FAISS index parameters passed into `_compute_neighbors_with_faiss`."""

    effective_k: int
    use_ann: bool
    hnsw_m: int


def compute_image_sha256(image_path: Path) -> str:
    """Compute hex-encoded SHA-256 content digest for incremental embedding change detection."""
    hasher = hashlib.sha256()
    with image_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def resolve_product_image_path(
    image_volume_path: str,
    volume_root_override: Path | None = None,
) -> Path | None:
    """Resolve a raster thumbnail path on disk, ignoring non-raster SVG fallback cards."""
    raw_path = Path(image_volume_path)
    candidate = (volume_root_override / raw_path.name) if volume_root_override is not None else raw_path
    if candidate.is_file() and candidate.suffix.lower() in SUPPORTED_RASTER_SUFFIXES:
        return candidate

    stem_parent = candidate.parent
    stem = candidate.stem
    for suffix in SUPPORTED_RASTER_SUFFIXES:
        alt = stem_parent / f"{stem}{suffix}"
        if alt.is_file():
            return alt
    return None


def _hash_single_product_row(
    row: Mapping[str, Any],
    existing_hashes: Mapping[str, str],
    volume_root_override: Path | None,
) -> tuple[ProductImageRecord | None, str | None]:
    """Resolve and SHA-256 hash one product thumbnail, returning `(stale_record, unchanged_id)`."""
    product_id = str(row["product_id"])
    image_volume_path = str(row.get("image_volume_path") or "")
    resolved = resolve_product_image_path(image_volume_path, volume_root_override=volume_root_override)
    if resolved is None:
        return None, None
    digest = compute_image_sha256(resolved)
    if existing_hashes.get(product_id) == digest:
        return None, product_id
    return ProductImageRecord(product_id=product_id, image_path=resolved, image_sha256=digest), None


def _collect_hash_results(
    results: Iterable[tuple[ProductImageRecord | None, str | None]],
    total: int,
) -> tuple[list[ProductImageRecord], set[str]]:
    """Consume ordered per-row hash results on the main thread while advancing progress telemetry."""
    stale_records: list[ProductImageRecord] = []
    unchanged_ids: set[str] = set()
    with ProgressTracker(desc="Hashing product thumbnails", total=total, unit="img") as progress:
        for stale_rec, unchanged_id in results:
            if stale_rec is not None:
                stale_records.append(stale_rec)
            elif unchanged_id is not None:
                unchanged_ids.add(unchanged_id)
            progress.update(1)
    return stale_records, unchanged_ids


def identify_stale_product_images(
    product_rows: Sequence[Mapping[str, Any]],
    existing_hashes: Mapping[str, str],
    volume_root_override: Path | None = None,
    *,
    max_workers: int = DEFAULT_HASH_SCAN_MAX_WORKERS,
) -> tuple[list[ProductImageRecord], set[str]]:
    """Partition catalog products into stale/new raster images requiring inference and unchanged cached SKUs."""
    if not product_rows:
        return [], set()

    def _evaluate(row: Mapping[str, Any]) -> tuple[ProductImageRecord | None, str | None]:
        return _hash_single_product_row(row, existing_hashes, volume_root_override)

    workers = max(1, min(int(max_workers), len(product_rows)))
    if workers <= 1:
        return _collect_hash_results((_evaluate(row) for row in product_rows), total=len(product_rows))

    with ThreadPoolExecutor(max_workers=workers) as executor:
        return _collect_hash_results(executor.map(_evaluate, product_rows), total=len(product_rows))


def _try_import_faiss() -> Any | None:
    """Return the optional `faiss` module when installed, or None for pure-NumPy fallback."""
    try:
        return importlib.import_module("faiss")
    except ImportError:
        return None


def _select_top_k_row_deterministic(
    raw_row_scores: np.ndarray,
    anchor_idx: int,
    id_list: list[str],
    effective_k: int,
) -> list[tuple[float, str]]:
    """Select exact top-K neighbors in O(N) using `np.partition` with deterministic `product_id ASC` tie-breaking."""
    n_items = len(id_list)
    row_scores = np.clip(raw_row_scores.astype(np.float64, copy=True), -1.0, 1.0)
    row_scores[anchor_idx] = -np.inf

    if n_items - 1 <= effective_k:
        selected_indices = [idx for idx in range(n_items) if idx != anchor_idx]
        candidates = [(float(row_scores[idx]), id_list[idx]) for idx in selected_indices]
        candidates.sort(key=lambda item: (-item[0], item[1]))
        return candidates[:effective_k]

    kth_pos = n_items - effective_k
    kth_val = float(np.partition(row_scores, kth_pos)[kth_pos])
    strictly_gt = np.flatnonzero(row_scores > kth_val)
    eq_kth = np.flatnonzero(row_scores == kth_val)

    gt_candidates = [(float(row_scores[int(idx)]), id_list[int(idx)]) for idx in strictly_gt]
    gt_candidates.sort(key=lambda item: (-item[0], item[1]))
    remaining = effective_k - len(gt_candidates)
    if remaining <= 0:
        return gt_candidates[:effective_k]

    eq_candidates = sorted(id_list[int(idx)] for idx in eq_kth)
    return gt_candidates + [(kth_val, cand_id) for cand_id in eq_candidates[:remaining]]


def _build_faiss_index(faiss_mod: Any, dim: int, params: _FaissSearchParams) -> tuple[Any, str]:
    """Build either an exact `IndexFlatIP` or an `IndexHNSWFlat` FAISS inner-product index."""
    if params.use_ann:
        index = faiss_mod.IndexHNSWFlat(dim, int(params.hnsw_m), faiss_mod.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = _HNSW_EF_CONSTRUCTION
        index.hnsw.efSearch = max(_HNSW_MIN_EF_SEARCH, params.effective_k * 2)
        return index, "faiss_hnsw_ip"
    return faiss_mod.IndexFlatIP(dim), "faiss_flat_ip"


def _build_ranked_visual_pairs(
    anchor_id: str,
    ranked_neighbors: Sequence[tuple[float, str]],
    engine_name: str,
) -> list[VisualSimilarityPair]:
    """Wrap ordered `(score, candidate_id)` tuples for one anchor into immutable `VisualSimilarityPair` objects."""
    return [
        VisualSimilarityPair(
            anchor_product_id=anchor_id,
            candidate_product_id=cand_id,
            visual_cosine_sim=sim_score,
            visual_rank=rank_num,
            retrieval_engine=engine_name,
        )
        for rank_num, (sim_score, cand_id) in enumerate(ranked_neighbors, start=1)
    ]


def _compute_neighbors_with_faiss(
    faiss_mod: Any,
    product_ids: Sequence[str],
    normed: np.ndarray,
    params: _FaissSearchParams,
) -> list[VisualSimilarityPair]:
    """Compute top-K visual cosine neighbors using FAISS Exact IP or HNSW ANN."""
    n_items = len(product_ids)
    index, engine_name = _build_faiss_index(faiss_mod, dim=int(normed.shape[1]), params=params)
    index.add(normed)
    scores_mat, indices_mat = index.search(normed, min(n_items, params.effective_k + 1))

    pairs: list[VisualSimilarityPair] = []
    for anchor_idx, anchor_id in enumerate(
        iter_with_progress(product_ids, desc=f"Visual neighbors ({engine_name})", unit="sku")
    ):
        candidates = [
            (float(np.clip(float(raw_score), -1.0, 1.0)), str(product_ids[int(cand_idx)]))
            for raw_score, cand_idx in zip(scores_mat[anchor_idx], indices_mat[anchor_idx], strict=False)
            if 0 <= int(cand_idx) < n_items and int(cand_idx) != anchor_idx
        ]
        candidates.sort(key=lambda item: (-item[0], item[1]))
        pairs.extend(_build_ranked_visual_pairs(str(anchor_id), candidates[: params.effective_k], engine_name))
    return pairs


def _compute_neighbors_with_numpy(
    product_ids: Sequence[str],
    normed: np.ndarray,
    *,
    effective_k: int,
    use_ann: bool,
) -> list[VisualSimilarityPair]:
    """Compute exact inner-product visual neighbors using chunked pure-NumPy `np.partition` selection."""
    n_items = len(product_ids)
    engine_name = "numpy_chunked_ip" if use_ann else "numpy_exact_ip"
    chunk_size = _NUMPY_CHUNK_SIZE if use_ann else n_items
    id_list = [str(pid) for pid in product_ids]

    pairs: list[VisualSimilarityPair] = []
    with ProgressTracker(desc=f"Visual neighbors ({engine_name})", total=n_items, unit="sku") as progress:
        for start in range(0, n_items, chunk_size):
            end = min(n_items, start + chunk_size)
            sim_block = np.matmul(normed[start:end], normed.T)
            for local_idx in range(end - start):
                anchor_idx = start + local_idx
                top_neighbors = _select_top_k_row_deterministic(
                    raw_row_scores=sim_block[local_idx],
                    anchor_idx=anchor_idx,
                    id_list=id_list,
                    effective_k=effective_k,
                )
                pairs.extend(_build_ranked_visual_pairs(id_list[anchor_idx], top_neighbors, engine_name))
                progress.update(1)
    return pairs


def compute_visual_neighbors(
    product_ids: Sequence[str],
    embeddings: np.ndarray,
    *,
    config: VisualNeighborConfig | None = None,
) -> list[VisualSimilarityPair]:
    """Compute top-K visual cosine neighbors using exact IP (<50k SKUs) or FAISS HNSW ANN (>=50k SKUs).

    When `faiss` is unavailable, falls back to pure-NumPy chunked exact inner product using O(N)
    `np.partition` top-K selection (not approximate ANN); install `faiss-cpu` for HNSW scale-out >=50k SKUs.
    """
    cfg = config or VisualNeighborConfig()
    n_items = len(product_ids)
    if n_items < 2 or cfg.top_k <= 0:
        return []

    normed = np.ascontiguousarray(l2_normalize_embeddings(embeddings), dtype=np.float32)
    if normed.shape[0] != n_items:
        raise ValueError(f"Mismatch between product_ids ({n_items}) and embeddings rows ({normed.shape[0]}).")

    effective_k = min(cfg.top_k, n_items - 1)
    use_ann = n_items >= cfg.ann_threshold
    faiss_mod = _try_import_faiss() if cfg.prefer_faiss else None

    if faiss_mod is not None:
        return _compute_neighbors_with_faiss(
            faiss_mod,
            product_ids,
            normed,
            _FaissSearchParams(effective_k=effective_k, use_ann=use_ann, hnsw_m=cfg.hnsw_m),
        )
    return _compute_neighbors_with_numpy(product_ids, normed, effective_k=effective_k, use_ann=use_ann)


def embed_stale_product_images(
    stale_records: Sequence[ProductImageRecord],
    encoder: ImageEmbeddingEncoder,
    embedded_at: datetime | None = None,
) -> list[VisualEmbeddingRecord]:
    """Run batch inference for stale/new product thumbnails and wrap vectors into immutable records."""
    if not stale_records:
        return []
    ts_utc = (embedded_at or datetime.now(UTC)).astimezone(UTC)
    matrix = encoder.encode_images([rec.image_path for rec in stale_records])
    if matrix.shape[0] != len(stale_records):
        raise ValueError(f"Encoder returned {matrix.shape[0]} rows for {len(stale_records)} input images.")
    dim = int(matrix.shape[1])
    return [
        VisualEmbeddingRecord(
            product_id=rec.product_id,
            image_sha256=rec.image_sha256,
            model_name=encoder.model_name,
            embedding_dim=dim,
            embedding=tuple(float(x) for x in matrix[idx].tolist()),
            embedded_at=ts_utc,
        )
        for idx, rec in enumerate(stale_records)
    ]


def build_image_embeddings_df(spark: SparkSession, records: Sequence[VisualEmbeddingRecord]) -> DataFrame:
    """Create an explicit-schema PySpark DataFrame for `product_image_embeddings`."""
    rows = [
        (
            rec.product_id,
            rec.image_sha256,
            rec.model_name,
            int(rec.embedding_dim),
            [float(x) for x in rec.embedding],
            rec.embedded_at.astimezone(UTC).replace(tzinfo=None),
        )
        for rec in records
    ]
    return spark.createDataFrame(rows, schema=IMAGE_EMBEDDINGS_SCHEMA)


def build_visual_similarity_df(
    spark: SparkSession,
    pairs: Sequence[VisualSimilarityPair],
    computed_at: datetime | None = None,
) -> DataFrame:
    """Create an explicit-schema PySpark DataFrame for `product_visual_similarity`."""
    ts_naive = (computed_at or datetime.now(UTC)).astimezone(UTC).replace(tzinfo=None)
    rows = [
        (
            pair.anchor_product_id,
            pair.candidate_product_id,
            float(pair.visual_cosine_sim),
            int(pair.visual_rank),
            pair.retrieval_engine,
            ts_naive,
        )
        for pair in pairs
    ]
    return spark.createDataFrame(rows, schema=VISUAL_SIMILARITY_SCHEMA)


def merge_cached_and_new_embeddings(
    existing_df: DataFrame | None,
    new_df: DataFrame,
    unchanged_product_ids: set[str],
) -> DataFrame:
    """Merge unchanged cached embeddings with newly computed embeddings via pure PySpark union."""
    if existing_df is None or not unchanged_product_ids:
        return new_df.select(*IMAGE_EMBEDDINGS_SCHEMA.fieldNames())

    preserved_df = existing_df.filter(F.col("product_id").isin(sorted(unchanged_product_ids))).select(
        *IMAGE_EMBEDDINGS_SCHEMA.fieldNames()
    )
    return preserved_df.unionByName(new_df.select(*IMAGE_EMBEDDINGS_SCHEMA.fieldNames()))


__all__ = [
    "DEFAULT_HASH_SCAN_MAX_WORKERS",
    "IMAGE_EMBEDDINGS_SCHEMA",
    "SUPPORTED_RASTER_SUFFIXES",
    "VISUAL_SIMILARITY_SCHEMA",
    "AIGatewayEncoderConfig",
    "DatabricksAIGatewayImageEncoder",
    "DeterministicPillowImageEncoder",
    "ImageEmbeddingEncoder",
    "ImageEncoderConfig",
    "OpenClipImageEncoder",
    "ProductImageRecord",
    "SiglipImageEncoder",
    "VisualEmbeddingRecord",
    "VisualNeighborConfig",
    "VisualSimilarityPair",
    "build_image_embeddings_df",
    "build_visual_similarity_df",
    "compute_image_sha256",
    "compute_visual_neighbors",
    "create_image_encoder",
    "embed_stale_product_images",
    "identify_stale_product_images",
    "l2_normalize_embeddings",
    "merge_cached_and_new_embeddings",
    "resolve_product_image_path",
]
