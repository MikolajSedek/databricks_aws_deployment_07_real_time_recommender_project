"""Pluggable 1D product image embedding encoders (SigLIP, OpenCLIP, Databricks AI Gateway, Pillow fallback)."""

from __future__ import annotations

import base64
import dataclasses
import importlib
import random
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from loguru import logger
from PIL import Image
from pydantic.dataclasses import dataclass

from src.python.modules.utils.config import (
    VISUAL_EMBEDDING_DEFAULT_BACKEND,
    VISUAL_EMBEDDING_DEFAULT_MODEL,
    VISUAL_EMBEDDING_DEFAULT_REVISION,
)
from src.python.modules.utils.progress import ProgressTracker, iter_with_progress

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


class ImageEmbeddingEncoder(Protocol):
    """Protocol for pluggable 1D product image embedding backends."""

    @property
    def model_name(self) -> str:
        """Return canonical model identifier logged into Delta metadata."""
        ...

    def encode_images(self, image_paths: Sequence[Path]) -> np.ndarray:
        """Encode ordered raster image paths into an L2-normalized `(N, D)` float32 matrix."""
        ...


@dataclasses.dataclass(frozen=True)
class AIGatewayEncoderConfig:
    """Retry, backoff, and concurrency controls for Databricks AI Gateway image encoding."""

    max_retries: int = 3
    base_backoff_seconds: float = 0.5
    max_concurrency: int = 4
    sleep_fn: Callable[[float], None] = time.sleep


@dataclass(frozen=True)
class ImageEncoderConfig:
    """Validated factory configuration selecting and tuning a 1D product image embedding backend."""

    backend: str = VISUAL_EMBEDDING_DEFAULT_BACKEND
    model_name: str = VISUAL_EMBEDDING_DEFAULT_MODEL
    endpoint_name: str | None = None
    batch_size: int = 32
    model_revision: str | None = VISUAL_EMBEDDING_DEFAULT_REVISION
    local_files_only: bool = False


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
        *,
        config: AIGatewayEncoderConfig | None = None,
    ) -> None:
        """Bind to a governed Databricks External Model endpoint with bounded retry/backoff and concurrency."""
        if not endpoint_name.strip():
            raise ValueError("endpoint_name must be a non-empty Databricks Model Serving endpoint name.")
        cfg = config or AIGatewayEncoderConfig()
        self._endpoint_name = endpoint_name.strip()
        self._workspace_client = workspace_client
        self._max_retries = max(0, int(cfg.max_retries))
        self._base_backoff_seconds = max(0.0, float(cfg.base_backoff_seconds))
        self._max_concurrency = max(1, int(cfg.max_concurrency))
        self._sleep_fn = cfg.sleep_fn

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


def create_image_encoder(config: ImageEncoderConfig | None = None) -> ImageEmbeddingEncoder:
    """Instantiate the configured 1D product image embedding encoder backend."""
    cfg = config or ImageEncoderConfig()
    normalized = cfg.backend.strip().lower()
    if normalized == "siglip":
        return SiglipImageEncoder(
            model_name=cfg.model_name,
            batch_size=cfg.batch_size,
            revision=cfg.model_revision,
            local_files_only=cfg.local_files_only,
        )
    if normalized == "open_clip":
        return OpenClipImageEncoder(model_name=cfg.model_name, batch_size=cfg.batch_size)
    if normalized == "databricks_ai_gateway":
        if not cfg.endpoint_name:
            raise ValueError("visual_ai_gateway_endpoint is required when backend='databricks_ai_gateway'.")
        return DatabricksAIGatewayImageEncoder(endpoint_name=cfg.endpoint_name)
    if normalized == "pillow_fallback":
        return DeterministicPillowImageEncoder()
    raise ValueError(
        f"Unsupported visual embedding backend '{cfg.backend}'. "
        "Expected one of: 'siglip', 'open_clip', 'databricks_ai_gateway', 'pillow_fallback'."
    )
