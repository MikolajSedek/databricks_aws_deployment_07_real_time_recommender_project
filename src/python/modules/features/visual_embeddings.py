"""Batch 1D product image embedding extraction, SHA-256 incremental caching, and adaptive Exact/HNSW ANN similarity."""

from __future__ import annotations

import base64
import hashlib
import importlib
import random
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from loguru import logger
from PIL import Image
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

from src.python.modules.utils.config import (
    VISUAL_EMBEDDING_ANN_THRESHOLD,
    VISUAL_EMBEDDING_DEFAULT_BACKEND,
    VISUAL_EMBEDDING_DEFAULT_MODEL,
    VISUAL_EMBEDDING_DEFAULT_REVISION,
    VISUAL_SIMILARITY_TOP_K,
)
from src.python.modules.utils.progress import ProgressTracker, iter_with_progress

SUPPORTED_RASTER_SUFFIXES: tuple[str, ...] = (".webp", ".png", ".jpg", ".jpeg")

_TRANSIENT_ERROR_MARKERS: tuple[str, ...] = (
    "429",
    "500",
    "502",
    "503",
    "504",
    "rate limit",
    "too many requests",
    "temporarily unavailable",
    "timeout",
    "timed out",
    "connection reset",
)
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


class ImageEmbeddingEncoder(Protocol):
    """Protocol for pluggable 1D product image embedding backends."""

    @property
    def model_name(self) -> str:
        """Return canonical model identifier logged into Delta metadata."""
        ...

    def encode_images(self, image_paths: Sequence[Path]) -> np.ndarray:
        """Encode ordered raster image paths into an L2-normalized `(N, D)` float32 matrix."""
        ...


def compute_image_sha256(image_path: Path) -> str:
    """Compute hex-encoded SHA-256 content digest for incremental embedding change detection."""
    hasher = hashlib.sha256()
    with image_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def l2_normalize_embeddings(matrix: np.ndarray) -> np.ndarray:
    """Safely L2-normalize rows of a 2D float32 embedding matrix without producing NaNs."""
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D embedding matrix, received shape {arr.shape}.")
    if arr.shape[0] == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    return np.asarray(arr / safe_norms, dtype=np.float32)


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


def identify_stale_product_images(
    product_rows: Sequence[Mapping[str, Any]],
    existing_hashes: Mapping[str, str],
    volume_root_override: Path | None = None,
) -> tuple[list[ProductImageRecord], set[str]]:
    """Partition catalog products into stale/new raster images requiring inference and unchanged cached SKUs."""
    stale_records: list[ProductImageRecord] = []
    unchanged_ids: set[str] = set()

    for row in iter_with_progress(product_rows, desc="Hashing product thumbnails", unit="img"):
        product_id = str(row["product_id"])
        image_volume_path = str(row.get("image_volume_path") or "")
        resolved = resolve_product_image_path(image_volume_path, volume_root_override=volume_root_override)
        if resolved is None:
            continue
        digest = compute_image_sha256(resolved)
        if existing_hashes.get(product_id) == digest:
            unchanged_ids.add(product_id)
        else:
            stale_records.append(
                ProductImageRecord(
                    product_id=product_id,
                    image_path=resolved,
                    image_sha256=digest,
                )
            )
    return stale_records, unchanged_ids


class SiglipImageEncoder:
    """Serverless CPU/GPU batch encoder powered by Hugging Face SigLIP (`google/siglip-base-patch16-224`).

    Supports pinned Hugging Face commit SHAs (`revision`) for reproducible downloads and local UC Volume
    staged directories (`/Volumes/.../hf_models/...`) loaded offline with `local_files_only=True`.
    """

    def __init__(
        self,
        model_name: str = VISUAL_EMBEDDING_DEFAULT_MODEL,
        batch_size: int = 32,
        revision: str | None = VISUAL_EMBEDDING_DEFAULT_REVISION,
        local_files_only: bool = False,
    ) -> None:
        """Configure Hugging Face SigLIP vision encoder parameters with lazy runtime loading."""
        self._model_name = model_name
        self._batch_size = max(1, int(batch_size))
        self._revision = revision
        self._local_files_only = bool(local_files_only)
        self._processor: Any = None
        self._model: Any = None
        self._device: str = "cpu"

    @property
    def model_name(self) -> str:
        """Return configured Hugging Face SigLIP model identifier (including pinned revision when remote)."""
        if self._revision and not Path(self._model_name).is_dir():
            return f"{self._model_name}@{self._revision[:12]}"
        return self._model_name

    @property
    def revision(self) -> str | None:
        """Return pinned Hugging Face commit revision, if configured."""
        return self._revision

    @staticmethod
    def _extract_feature_tensor(raw_output: Any) -> Any:
        """Safely extract 2D image feature tensor from raw Tensor or Transformers ModelOutput objects."""
        if hasattr(raw_output, "detach"):
            return raw_output
        for attr in ("image_embeds", "pooler_output", "last_hidden_state"):
            candidate = getattr(raw_output, attr, None)
            if candidate is not None and hasattr(candidate, "detach"):
                return candidate
        if isinstance(raw_output, (tuple, list)) and raw_output and hasattr(raw_output[0], "detach"):
            return raw_output[0]
        raise TypeError(f"Unsupported output type returned by SigLIP get_image_features: {type(raw_output)!r}")

    def _ensure_loaded(self) -> None:
        """Lazily load PyTorch and Transformers SigLIP weights on first batch call."""
        if self._model is not None and self._processor is not None:
            return
        torch = importlib.import_module("torch")
        transformers = importlib.import_module("transformers")
        self._device = "cuda" if torch.cuda.is_available() else "cpu"

        is_local_dir = Path(self._model_name).is_dir()
        load_kwargs: dict[str, Any] = {}
        if is_local_dir or self._local_files_only:
            load_kwargs["local_files_only"] = True
        if self._revision and not is_local_dir:
            load_kwargs["revision"] = self._revision

        self._processor = transformers.AutoImageProcessor.from_pretrained(self._model_name, **load_kwargs)
        self._model = transformers.AutoModel.from_pretrained(self._model_name, **load_kwargs).to(self._device)
        self._model.eval()

    def encode_images(self, image_paths: Sequence[Path]) -> np.ndarray:
        """Encode raster product thumbnails into L2-normalized SigLIP 1D float32 vectors."""
        if not image_paths:
            return np.empty((0, 0), dtype=np.float32)
        self._ensure_loaded()
        torch = importlib.import_module("torch")

        batches: list[np.ndarray] = []
        with ProgressTracker(desc="Encoding images (SigLIP)", total=len(image_paths), unit="img") as progress:
            for start in range(0, len(image_paths), self._batch_size):
                batch_paths = image_paths[start : start + self._batch_size]
                pil_images = [Image.open(path).convert("RGB") for path in batch_paths]
                try:
                    inputs = self._processor(images=pil_images, return_tensors="pt")
                    pixel_values = inputs["pixel_values"].to(self._device)
                    with torch.no_grad():
                        raw_features = self._model.get_image_features(pixel_values=pixel_values)
                    feature_tensor = self._extract_feature_tensor(raw_features)
                    feature_arr = feature_tensor.detach().cpu().numpy().astype(np.float32)
                    if feature_arr.ndim == 3:
                        feature_arr = feature_arr.mean(axis=1)
                    batches.append(feature_arr)
                finally:
                    for img in pil_images:
                        img.close()
                progress.update(len(batch_paths))
        return l2_normalize_embeddings(np.vstack(batches))


class OpenClipImageEncoder:
    """Serverless CPU/GPU batch encoder powered by `open_clip` (`ViT-B-32` or `MobileCLIP-S0`)."""

    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "laion2b_s34b_b79k",
        batch_size: int = 32,
    ) -> None:
        """Configure OpenCLIP vision encoder architecture and pretrained checkpoint tag."""
        self._arch = model_name
        self._pretrained = pretrained
        self._batch_size = max(1, int(batch_size))
        self._model: Any = None
        self._preprocess: Any = None
        self._device: str = "cpu"

    @property
    def model_name(self) -> str:
        """Return canonical OpenCLIP architecture and pretrained checkpoint identifier."""
        return f"open_clip:{self._arch}:{self._pretrained}"

    def _ensure_loaded(self) -> None:
        """Lazily load PyTorch and OpenCLIP vision encoder weights."""
        if self._model is not None and self._preprocess is not None:
            return
        torch = importlib.import_module("torch")
        open_clip = importlib.import_module("open_clip")
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        model, _, preprocess = open_clip.create_model_and_transforms(self._arch, pretrained=self._pretrained)
        self._model = model.to(self._device)
        self._model.eval()
        self._preprocess = preprocess

    def encode_images(self, image_paths: Sequence[Path]) -> np.ndarray:
        """Encode raster product thumbnails into L2-normalized OpenCLIP 1D float32 vectors."""
        if not image_paths:
            return np.empty((0, 0), dtype=np.float32)
        self._ensure_loaded()
        torch = importlib.import_module("torch")

        batches: list[np.ndarray] = []
        with ProgressTracker(desc="Encoding images (OpenCLIP)", total=len(image_paths), unit="img") as progress:
            for start in range(0, len(image_paths), self._batch_size):
                batch_paths = image_paths[start : start + self._batch_size]
                tensors: list[Any] = []
                for path in batch_paths:
                    with Image.open(path) as img:
                        tensors.append(self._preprocess(img.convert("RGB")))
                batch_tensor = torch.stack(tensors).to(self._device)
                with torch.no_grad():
                    features = self._model.encode_image(batch_tensor)
                batches.append(features.detach().cpu().numpy().astype(np.float32))
                progress.update(len(batch_paths))
        return l2_normalize_embeddings(np.vstack(batches))


def _is_transient_endpoint_error(exc: Exception) -> bool:
    """Return True for transient throttling/5xx/network exceptions safe to retry with backoff."""
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int) and status_code in {429, 500, 502, 503, 504}:
        return True
    msg = str(exc).lower()
    return any(marker in msg for marker in _TRANSIENT_ERROR_MARKERS)


def _normalize_response_payload(response: Any) -> dict[str, Any]:
    """Convert an SDK or raw mapping response into a plain dictionary payload."""
    if hasattr(response, "as_dict"):
        return dict(response.as_dict())
    if isinstance(response, Mapping):
        return dict(response)
    return {}


def _extract_vector_from_predictions(predictions: Any) -> list[float] | None:
    """Extract a 1D float embedding vector from a `predictions` list payload, if present."""
    if not isinstance(predictions, list) or not predictions:
        return None
    first = predictions[0]
    if isinstance(first, list):
        return [float(v) for v in first]
    if isinstance(first, Mapping) and isinstance(first.get("embedding"), list):
        return [float(v) for v in first["embedding"]]
    return None


class DatabricksAIGatewayImageEncoder:
    """Optional Databricks Model Serving External Model encoder (e.g. AWS Bedrock Titan Multimodal via AI Gateway)."""

    def __init__(
        self,
        endpoint_name: str,
        workspace_client: Any | None = None,
        max_retries: int = 3,
        base_backoff_seconds: float = 0.5,
        max_concurrency: int = 4,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        """Bind to a governed Databricks External Model endpoint with bounded retry/backoff and concurrency."""
        if not endpoint_name.strip():
            raise ValueError("endpoint_name must be a non-empty Databricks Model Serving endpoint name.")
        self._endpoint_name = endpoint_name.strip()
        self._workspace_client = workspace_client
        self._max_retries = max(0, int(max_retries))
        self._base_backoff_seconds = max(0.0, float(base_backoff_seconds))
        self._max_concurrency = max(1, int(max_concurrency))
        self._sleep_fn = sleep_fn

    @property
    def model_name(self) -> str:
        """Return governed Databricks AI Gateway endpoint identifier."""
        return f"databricks_ai_gateway:{self._endpoint_name}"

    def _get_client(self) -> Any:
        """Resolve Databricks WorkspaceClient via runtime OAuth/Config without hardcoded secrets."""
        if self._workspace_client is None:
            sdk = importlib.import_module("databricks.sdk")
            self._workspace_client = sdk.WorkspaceClient()
        return self._workspace_client

    @staticmethod
    def _extract_embedding_vector(response: Any) -> list[float]:
        """Normalize heterogeneous External Model embedding response payloads into a 1D float list."""
        payload = _normalize_response_payload(response)
        if isinstance(payload.get("embedding"), list):
            return [float(v) for v in payload["embedding"]]

        data = payload.get("data")
        if isinstance(data, list) and data and isinstance(data[0], Mapping) and "embedding" in data[0]:
            return [float(v) for v in data[0]["embedding"]]

        from_predictions = _extract_vector_from_predictions(payload.get("predictions"))
        if from_predictions is not None:
            return from_predictions

        raise ValueError(f"Unsupported embedding payload returned by endpoint '{payload}'.")

    def _query_single_image(self, client: Any, path: Path) -> list[float]:
        """Query the External Model endpoint for one image with bounded exponential backoff + jitter."""
        encoded_b64 = base64.b64encode(path.read_bytes()).decode("ascii")
        attempt = 0
        while True:
            try:
                response = client.serving_endpoints.query(
                    name=self._endpoint_name,
                    inputs={"inputImage": encoded_b64},
                )
                return self._extract_embedding_vector(response)
            except Exception as exc:
                if attempt >= self._max_retries or not _is_transient_endpoint_error(exc):
                    raise
                delay = self._base_backoff_seconds * (2**attempt) + random.uniform(  # noqa: S311
                    0.0, self._base_backoff_seconds * 0.25
                )
                logger.warning(
                    "Transient AI Gateway error on '{}' (attempt {}/{}): {}; retrying in {:.2f}s",
                    path.name,
                    attempt + 1,
                    self._max_retries,
                    exc,
                    delay,
                )
                self._sleep_fn(delay)
                attempt += 1

    def encode_images(self, image_paths: Sequence[Path]) -> np.ndarray:
        """Send base64-encoded product images to Databricks AI Gateway and return L2-normalized vectors."""
        if not image_paths:
            return np.empty((0, 0), dtype=np.float32)
        client = self._get_client()
        vectors: list[list[float]] = []
        with ProgressTracker(desc="Encoding images (AI Gateway)", total=len(image_paths), unit="img") as progress:
            if self._max_concurrency == 1 or len(image_paths) == 1:
                for path in image_paths:
                    vectors.append(self._query_single_image(client, path))
                    progress.update(1)
            else:
                workers = min(self._max_concurrency, len(image_paths))
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    for vec in pool.map(lambda p: self._query_single_image(client, p), image_paths):
                        vectors.append(vec)
                        progress.update(1)
        return l2_normalize_embeddings(np.asarray(vectors, dtype=np.float32))


class DeterministicPillowImageEncoder:
    """Zero-PyTorch deterministic visual descriptor (RGB color histogram + 8x8 spatial chroma grid, 128-d).

    Intended for fast local testing, CI/CD pipelines, and offline dry runs without multi-GB deep-learning weights.
    """

    def __init__(self, model_name: str = "pillow-rgb-spatial-v1") -> None:
        """Configure lightweight Pillow descriptor identifier."""
        self._model_name = model_name

    @property
    def model_name(self) -> str:
        """Return deterministic Pillow descriptor identifier."""
        return self._model_name

    def encode_images(self, image_paths: Sequence[Path]) -> np.ndarray:
        """Compute deterministic 128-dim L2-normalized visual color/spatial vectors from raster images."""
        if not image_paths:
            return np.empty((0, 0), dtype=np.float32)

        vectors: list[np.ndarray] = []
        for path in iter_with_progress(image_paths, desc="Encoding images (Pillow)", unit="img"):
            with Image.open(path) as img:
                rgb = img.convert("RGB")
                small_hist = np.asarray(rgb.resize((64, 64), Image.Resampling.BILINEAR), dtype=np.uint8)
                quant = (small_hist // 64).astype(np.int32)
                bins = quant[:, :, 0] * 16 + quant[:, :, 1] * 4 + quant[:, :, 2]
                hist = np.bincount(bins.ravel(), minlength=64).astype(np.float32)
                hist_norm = hist / max(1.0, float(hist.sum()))

                gray_grid = np.asarray(rgb.convert("L").resize((8, 8), Image.Resampling.BILINEAR), dtype=np.float32)
                spatial = (gray_grid.ravel() / 255.0).astype(np.float32)
                vectors.append(np.concatenate([hist_norm, spatial], axis=0))

        return l2_normalize_embeddings(np.vstack(vectors))


def create_image_encoder(
    backend: str = VISUAL_EMBEDDING_DEFAULT_BACKEND,
    model_name: str = VISUAL_EMBEDDING_DEFAULT_MODEL,
    *,
    endpoint_name: str | None = None,
    batch_size: int = 32,
    model_revision: str | None = VISUAL_EMBEDDING_DEFAULT_REVISION,
    local_files_only: bool = False,
) -> ImageEmbeddingEncoder:
    """Instantiate the configured 1D product image embedding encoder backend."""
    normalized = backend.strip().lower()
    if normalized == "siglip":
        return SiglipImageEncoder(
            model_name=model_name,
            batch_size=batch_size,
            revision=model_revision,
            local_files_only=local_files_only,
        )
    if normalized == "open_clip":
        return OpenClipImageEncoder(model_name=model_name, batch_size=batch_size)
    if normalized == "databricks_ai_gateway":
        if not endpoint_name:
            raise ValueError("visual_ai_gateway_endpoint is required when backend='databricks_ai_gateway'.")
        return DatabricksAIGatewayImageEncoder(endpoint_name=endpoint_name)
    if normalized == "pillow_fallback":
        return DeterministicPillowImageEncoder()
    raise ValueError(
        f"Unsupported visual embedding backend '{backend}'. "
        "Expected one of: 'siglip', 'open_clip', 'databricks_ai_gateway', 'pillow_fallback'."
    )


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


def _build_faiss_index(faiss_mod: Any, dim: int, effective_k: int, *, use_ann: bool, hnsw_m: int) -> tuple[Any, str]:
    """Build either an exact `IndexFlatIP` or an `IndexHNSWFlat` FAISS inner-product index."""
    if use_ann:
        index = faiss_mod.IndexHNSWFlat(dim, int(hnsw_m), faiss_mod.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = _HNSW_EF_CONSTRUCTION
        index.hnsw.efSearch = max(_HNSW_MIN_EF_SEARCH, effective_k * 2)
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
    *,
    effective_k: int,
    use_ann: bool,
    hnsw_m: int,
) -> list[VisualSimilarityPair]:
    """Compute top-K visual cosine neighbors using FAISS Exact IP or HNSW ANN."""
    n_items = len(product_ids)
    index, engine_name = _build_faiss_index(
        faiss_mod, dim=int(normed.shape[1]), effective_k=effective_k, use_ann=use_ann, hnsw_m=hnsw_m
    )
    index.add(normed)
    scores_mat, indices_mat = index.search(normed, min(n_items, effective_k + 1))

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
        pairs.extend(_build_ranked_visual_pairs(str(anchor_id), candidates[:effective_k], engine_name))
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
    top_k: int = VISUAL_SIMILARITY_TOP_K,
    ann_threshold: int = VISUAL_EMBEDDING_ANN_THRESHOLD,
    prefer_faiss: bool = True,
    hnsw_m: int = 32,
) -> list[VisualSimilarityPair]:
    """Compute top-K visual cosine neighbors using exact IP (<50k SKUs) or FAISS HNSW ANN (>=50k SKUs).

    When `faiss` is unavailable, falls back to pure-NumPy chunked exact inner product using O(N)
    `np.partition` top-K selection (not approximate ANN); install `faiss-cpu` for HNSW scale-out >=50k SKUs.
    """
    n_items = len(product_ids)
    if n_items < 2 or top_k <= 0:
        return []

    normed = np.ascontiguousarray(l2_normalize_embeddings(embeddings), dtype=np.float32)
    if normed.shape[0] != n_items:
        raise ValueError(f"Mismatch between product_ids ({n_items}) and embeddings rows ({normed.shape[0]}).")

    effective_k = min(top_k, n_items - 1)
    use_ann = n_items >= ann_threshold
    faiss_mod = _try_import_faiss() if prefer_faiss else None

    if faiss_mod is not None:
        return _compute_neighbors_with_faiss(
            faiss_mod, product_ids, normed, effective_k=effective_k, use_ann=use_ann, hnsw_m=hnsw_m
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
