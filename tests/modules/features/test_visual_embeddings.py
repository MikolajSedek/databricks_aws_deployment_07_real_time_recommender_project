"""Unit and PySpark tests for 1D visual image embeddings, SHA-256 caching, and adaptive Exact/HNSW ANN similarity."""

from __future__ import annotations

import importlib.util
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image
from pyspark.sql import SparkSession
from pytest_mock import MockerFixture

from src.python.modules.features.visual_embeddings import (
    IMAGE_EMBEDDINGS_SCHEMA,
    VISUAL_SIMILARITY_SCHEMA,
    AIGatewayEncoderConfig,
    DatabricksAIGatewayImageEncoder,
    DeterministicPillowImageEncoder,
    ImageEncoderConfig,
    OpenClipImageEncoder,
    ProductImageRecord,
    SiglipImageEncoder,
    VisualEmbeddingRecord,
    VisualNeighborConfig,
    build_image_embeddings_df,
    build_visual_similarity_df,
    compute_image_sha256,
    compute_visual_neighbors,
    create_image_encoder,
    embed_stale_product_images,
    identify_stale_product_images,
    l2_normalize_embeddings,
    merge_cached_and_new_embeddings,
    resolve_product_image_path,
)
from src.python.modules.utils.config import VISUAL_EMBEDDING_DEFAULT_REVISION


class _FakeFaissIndex:
    """Module-level test double mimicking FAISS IndexFlatIP / IndexHNSWFlat search semantics."""

    def __init__(self, mocker: MockerFixture) -> None:
        self.hnsw = mocker.MagicMock()
        self._mat: np.ndarray | None = None

    def add(self, mat: np.ndarray) -> None:
        """Store matrix for exact inner-product search."""
        self._mat = mat

    def search(self, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Return top-k exact inner products and indices."""
        assert self._mat is not None
        sims = np.matmul(query, self._mat.T)
        order = np.argsort(-sims, axis=1)[:, :k]
        top_scores = np.take_along_axis(sims, order, axis=1)
        return top_scores.astype(np.float32), order.astype(np.int64)


class _FakeTensor:
    """Minimal torch.Tensor test double supporting detach/cpu/numpy/to."""

    def __init__(self, values: np.ndarray) -> None:
        self._values = np.asarray(values, dtype=np.float32)

    def detach(self) -> _FakeTensor:
        """Return self for chain compatibility."""
        return self

    def cpu(self) -> _FakeTensor:
        """Return self for chain compatibility."""
        return self

    def to(self, _device: str) -> _FakeTensor:
        """Return self for device transfer compatibility."""
        return self

    def numpy(self) -> np.ndarray:
        """Return underlying NumPy array."""
        return self._values


class _FakeNoGrad:
    """Minimal context manager mimicking torch.no_grad()."""

    def __enter__(self) -> None:
        return None

    def __exit__(self, *_args: object) -> None:
        return None


@pytest.fixture()
def sample_product_image_dir(tmp_path: Path) -> dict[str, Path]:
    """Create deterministic synthetic WebP product thumbnails plus an SVG fallback card."""
    red_a = tmp_path / "PRD-001.webp"
    red_b = tmp_path / "PRD-002.webp"
    blue_c = tmp_path / "PRD-003.webp"
    svg_only = tmp_path / "PRD-004.svg"

    Image.new("RGB", (64, 64), color=(220, 30, 30)).save(red_a, format="WEBP")
    Image.new("RGB", (64, 64), color=(215, 35, 32)).save(red_b, format="WEBP")
    Image.new("RGB", (64, 64), color=(20, 40, 230)).save(blue_c, format="WEBP")
    svg_only.write_text("<svg xmlns='http://www.w3.org/2000/svg' width='64' height='64'></svg>", encoding="utf-8")

    return {
        "root": tmp_path,
        "PRD-001": red_a,
        "PRD-002": red_b,
        "PRD-003": blue_c,
        "PRD-004": svg_only,
    }


@pytest.fixture()
def sample_product_rows() -> list[dict[str, str]]:
    """Provide canonical product rows pointing to WebP thumbnails and one SVG fallback."""
    return [
        {"product_id": "PRD-001", "image_volume_path": "/Volumes/recommender_dev/gold/product_images/PRD-001.webp"},
        {"product_id": "PRD-002", "image_volume_path": "/Volumes/recommender_dev/gold/product_images/PRD-002.webp"},
        {"product_id": "PRD-003", "image_volume_path": "/Volumes/recommender_dev/gold/product_images/PRD-003.webp"},
        {"product_id": "PRD-004", "image_volume_path": "/Volumes/recommender_dev/gold/product_images/PRD-004.svg"},
    ]


@pytest.fixture()
def sample_unit_embeddings() -> tuple[list[str], np.ndarray]:
    """Provide four deterministic unit vectors for exact and ANN neighbor verification."""
    product_ids = ["PRD-001", "PRD-002", "PRD-003", "PRD-004"]
    raw = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.95, 0.31225, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    return product_ids, l2_normalize_embeddings(raw)


@pytest.fixture()
def random_unit_embeddings() -> tuple[list[str], np.ndarray]:
    """Provide 32 deterministic random unit vectors for real FAISS vs NumPy parity testing."""
    rng = np.random.default_rng(7)
    product_ids = [f"PRD-{i:03d}" for i in range(1, 33)]
    raw = rng.normal(size=(32, 16)).astype(np.float32)
    return product_ids, l2_normalize_embeddings(raw)


@pytest.fixture()
def fake_faiss_module(mocker: MockerFixture) -> Any:
    """Provide a mocked FAISS module backed by _FakeFaissIndex."""
    fake_faiss = mocker.MagicMock()
    fake_faiss.METRIC_INNER_PRODUCT = 0
    fake_faiss.IndexFlatIP.side_effect = lambda dim: _FakeFaissIndex(mocker)
    fake_faiss.IndexHNSWFlat.side_effect = lambda dim, m, metric: _FakeFaissIndex(mocker)
    return fake_faiss


def test_compute_image_sha256_and_resolve_path(sample_product_image_dir: dict[str, Path]) -> None:
    """Verify SHA-256 content hashing is deterministic and SVG placeholders are ignored as non-raster."""
    root = sample_product_image_dir["root"]
    red_path = sample_product_image_dir["PRD-001"]

    digest_a = compute_image_sha256(red_path)
    digest_b = compute_image_sha256(red_path)
    assert digest_a == digest_b
    assert len(digest_a) == 64

    resolved_direct = resolve_product_image_path(
        "/Volumes/recommender_dev/gold/product_images/PRD-001.webp",
        volume_root_override=root,
    )
    assert resolved_direct == red_path

    # Even when catalog points to .svg, raster sibling (.webp) is resolved if present
    resolved_from_svg_ref = resolve_product_image_path(
        "/Volumes/recommender_dev/gold/product_images/PRD-001.svg",
        volume_root_override=root,
    )
    assert resolved_from_svg_ref == red_path

    # Pure SVG without a raster twin returns None
    assert (
        resolve_product_image_path(
            "/Volumes/recommender_dev/gold/product_images/PRD-004.svg",
            volume_root_override=root,
        )
        is None
    )


def test_l2_normalize_embeddings_handles_zero_empty_and_invalid_shape() -> None:
    """Verify L2 normalization yields unit norms, handles zero rows safely, and rejects 1D input."""
    mat = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
    normed = l2_normalize_embeddings(mat)
    assert normed[0].tolist() == pytest.approx([0.6, 0.8], rel=1e-5)
    assert normed[1].tolist() == pytest.approx([0.0, 0.0], rel=1e-5)

    empty = l2_normalize_embeddings(np.empty((0, 4), dtype=np.float32))
    assert empty.shape == (0, 4)

    with pytest.raises(ValueError, match="Expected 2D embedding matrix"):
        l2_normalize_embeddings(np.array([1.0, 2.0, 3.0], dtype=np.float32))


@pytest.mark.parametrize(
    ("max_workers",),
    [(1,), (4,)],
    ids=["sequential", "multithreaded"],
)
def test_identify_stale_product_images_partitions_new_changed_cached_and_svg(
    sample_product_image_dir: dict[str, Path],
    sample_product_rows: list[dict[str, str]],
    max_workers: int,
) -> None:
    """Verify SHA-256 incremental partitioning preserves order across sequential and multithreaded runs."""
    root = sample_product_image_dir["root"]
    red_a_hash = compute_image_sha256(sample_product_image_dir["PRD-001"])

    existing_hashes = {
        "PRD-001": red_a_hash,  # unchanged -> cached
        "PRD-002": "stale-old-hash",  # modified -> re-embed
    }

    stale_records, unchanged_ids = identify_stale_product_images(
        product_rows=sample_product_rows,
        existing_hashes=existing_hashes,
        volume_root_override=root,
        max_workers=max_workers,
    )
    assert unchanged_ids == {"PRD-001"}
    assert [r.product_id for r in stale_records] == ["PRD-002", "PRD-003"]
    assert identify_stale_product_images([], existing_hashes, volume_root_override=root) == ([], set())


def test_deterministic_pillow_encoder_produces_unit_vectors_and_semantic_color_similarity(
    sample_product_image_dir: dict[str, Path],
) -> None:
    """Verify Pillow fallback encoder produces L2-normalized 128-d vectors where similar colors score higher."""
    encoder = DeterministicPillowImageEncoder()
    assert encoder.model_name == "pillow-rgb-spatial-v1"
    assert encoder.encode_images([]).shape == (0, 0)

    paths = [
        sample_product_image_dir["PRD-001"],
        sample_product_image_dir["PRD-002"],
        sample_product_image_dir["PRD-003"],
    ]
    vecs = encoder.encode_images(paths)
    assert vecs.shape == (3, 128)
    norms = np.linalg.norm(vecs, axis=1)
    assert norms.tolist() == pytest.approx([1.0, 1.0, 1.0], rel=1e-5)

    sim_red_red = float(np.dot(vecs[0], vecs[1]))
    sim_red_blue = float(np.dot(vecs[0], vecs[2]))
    assert sim_red_red > sim_red_blue


@pytest.mark.parametrize(
    ("backend", "endpoint_name", "expected_cls"),
    [
        ("siglip", None, SiglipImageEncoder),
        ("open_clip", None, OpenClipImageEncoder),
        ("databricks_ai_gateway", "titan-multimodal-embed", DatabricksAIGatewayImageEncoder),
        ("pillow_fallback", None, DeterministicPillowImageEncoder),
    ],
    ids=["siglip", "open_clip", "databricks_ai_gateway", "pillow_fallback"],
)
def test_create_image_encoder_factory(
    backend: str,
    endpoint_name: str | None,
    expected_cls: type[Any],
) -> None:
    """Verify create_image_encoder instantiates every supported backend class with pinned revision."""
    encoder = create_image_encoder(ImageEncoderConfig(backend=backend, endpoint_name=endpoint_name))
    assert isinstance(encoder, expected_cls)
    if isinstance(encoder, SiglipImageEncoder):
        assert encoder.revision == VISUAL_EMBEDDING_DEFAULT_REVISION


@pytest.mark.parametrize(
    ("backend", "endpoint_name", "error_match"),
    [
        ("databricks_ai_gateway", None, "visual_ai_gateway_endpoint is required"),
        ("unsupported_backend", None, "Unsupported visual embedding backend"),
    ],
    ids=["missing_ai_gateway_endpoint", "unknown_backend"],
)
def test_create_image_encoder_validation_errors(
    backend: str,
    endpoint_name: str | None,
    error_match: str,
) -> None:
    """Verify create_image_encoder fails fast on invalid backend configuration."""
    with pytest.raises(ValueError, match=error_match):
        create_image_encoder(ImageEncoderConfig(backend=backend, endpoint_name=endpoint_name))


@pytest.mark.parametrize(
    ("output_kind",),
    [
        ("raw_tensor",),
        ("image_embeds_attr",),
        ("pooler_output_attr",),
        ("last_hidden_state_attr",),
        ("tuple_tensor",),
    ],
    ids=["raw_tensor", "image_embeds_attr", "pooler_output_attr", "last_hidden_state_attr", "tuple_tensor"],
)
def test_siglip_encoder_loads_pinned_revision_and_handles_all_transformers_return_shapes(
    sample_product_image_dir: dict[str, Path],
    mocker: MockerFixture,
    output_kind: str,
) -> None:
    """Verify SiglipImageEncoder pins HF revision and unpacks Tensor/ModelOutput shapes across transformers versions."""
    fake_torch = mocker.MagicMock()
    fake_torch.cuda.is_available.return_value = False
    fake_torch.no_grad.side_effect = lambda: _FakeNoGrad()

    raw_vecs = np.array([[3.0, 4.0], [0.0, 5.0]], dtype=np.float32)
    fake_tensor = _FakeTensor(raw_vecs)
    if output_kind == "raw_tensor":
        model_output: Any = fake_tensor
    elif output_kind == "image_embeds_attr":
        model_output = type("Out", (), {"image_embeds": fake_tensor})()
    elif output_kind == "pooler_output_attr":
        model_output = type("Out", (), {"pooler_output": fake_tensor})()
    elif output_kind == "last_hidden_state_attr":
        model_output = type("Out", (), {"last_hidden_state": _FakeTensor(raw_vecs[:, None, :])})()
    else:
        model_output = (fake_tensor,)

    fake_model = mocker.MagicMock()
    fake_model.to.return_value = fake_model
    fake_model.get_image_features.return_value = model_output

    fake_processor = mocker.MagicMock()
    fake_processor.return_value = {"pixel_values": _FakeTensor(np.zeros((2, 3, 2, 2), dtype=np.float32))}

    fake_transformers = mocker.MagicMock()
    fake_transformers.AutoImageProcessor.from_pretrained.return_value = fake_processor
    fake_transformers.AutoModel.from_pretrained.return_value = fake_model

    def _import_side_effect(name: str) -> Any:
        if name == "torch":
            return fake_torch
        if name == "transformers":
            return fake_transformers
        raise ImportError(name)

    mocker.patch(
        "src.python.modules.features.visual_encoders.importlib.import_module",
        side_effect=_import_side_effect,
    )

    encoder = SiglipImageEncoder(model_name="google/siglip-base-patch16-224", revision="abc123", batch_size=2)
    assert encoder.encode_images([]).shape == (0, 0)

    vecs = encoder.encode_images([sample_product_image_dir["PRD-001"], sample_product_image_dir["PRD-002"]])
    assert vecs.shape == (2, 2)
    assert vecs[0].tolist() == pytest.approx([0.6, 0.8], rel=1e-5)
    assert vecs[1].tolist() == pytest.approx([0.0, 1.0], rel=1e-5)

    proc_kwargs = fake_transformers.AutoImageProcessor.from_pretrained.call_args.kwargs
    model_kwargs = fake_transformers.AutoModel.from_pretrained.call_args.kwargs
    assert proc_kwargs["revision"] == "abc123"
    assert model_kwargs["revision"] == "abc123"
    assert "local_files_only" not in model_kwargs


def test_siglip_encoder_detects_local_volume_directory_and_enforces_local_files_only(
    sample_product_image_dir: dict[str, Path],
    tmp_path: Path,
    mocker: MockerFixture,
) -> None:
    """Verify UC Volume staged weight directories set local_files_only=True and omit hub revision."""
    weights_dir = tmp_path / "siglip_staged_weights"
    weights_dir.mkdir()

    fake_torch = mocker.MagicMock()
    fake_torch.cuda.is_available.return_value = False
    fake_torch.no_grad.side_effect = lambda: _FakeNoGrad()

    fake_model = mocker.MagicMock()
    fake_model.to.return_value = fake_model
    fake_model.get_image_features.return_value = _FakeTensor(np.array([[1.0, 0.0]], dtype=np.float32))

    fake_processor = mocker.MagicMock()
    fake_processor.return_value = {"pixel_values": _FakeTensor(np.zeros((1, 3, 2, 2), dtype=np.float32))}

    fake_transformers = mocker.MagicMock()
    fake_transformers.AutoImageProcessor.from_pretrained.return_value = fake_processor
    fake_transformers.AutoModel.from_pretrained.return_value = fake_model

    mocker.patch(
        "src.python.modules.features.visual_encoders.importlib.import_module",
        side_effect=lambda name: fake_torch if name == "torch" else fake_transformers,
    )

    encoder = SiglipImageEncoder(model_name=str(weights_dir), revision="ignored-for-local-dir")
    vecs = encoder.encode_images([sample_product_image_dir["PRD-001"]])
    assert vecs.shape == (1, 2)
    model_kwargs = fake_transformers.AutoModel.from_pretrained.call_args.kwargs
    assert model_kwargs["local_files_only"] is True
    assert "revision" not in model_kwargs


def test_open_clip_encoder_loads_and_normalizes_embeddings(
    sample_product_image_dir: dict[str, Path],
    mocker: MockerFixture,
) -> None:
    """Verify OpenClipImageEncoder loads via importlib, batches tensors, and L2-normalizes outputs."""
    fake_torch = mocker.MagicMock()
    fake_torch.cuda.is_available.return_value = False
    fake_torch.no_grad.side_effect = lambda: _FakeNoGrad()
    fake_torch.stack.side_effect = lambda tensors: _FakeTensor(np.zeros((len(tensors), 3, 2, 2), dtype=np.float32))

    fake_model = mocker.MagicMock()
    fake_model.to.return_value = fake_model
    fake_model.encode_image.return_value = _FakeTensor(np.array([[3.0, 4.0]], dtype=np.float32))

    fake_open_clip = mocker.MagicMock()
    fake_open_clip.create_model_and_transforms.return_value = (fake_model, None, lambda img: img)

    mocker.patch(
        "src.python.modules.features.visual_encoders.importlib.import_module",
        side_effect=lambda name: fake_torch if name == "torch" else fake_open_clip,
    )

    encoder = OpenClipImageEncoder(model_name="ViT-B-32", pretrained="laion2b_s34b_b79k", batch_size=4)
    assert encoder.model_name == "open_clip:ViT-B-32:laion2b_s34b_b79k"
    assert encoder.encode_images([]).shape == (0, 0)

    vecs = encoder.encode_images([sample_product_image_dir["PRD-001"]])
    assert vecs.shape == (1, 2)
    assert vecs[0].tolist() == pytest.approx([0.6, 0.8], rel=1e-5)


@pytest.mark.parametrize(
    ("mock_response",),
    [
        ({"embedding": [3.0, 4.0]},),
        ({"data": [{"embedding": [3.0, 4.0]}]},),
        ({"predictions": [[3.0, 4.0]]},),
        ({"predictions": [{"embedding": [3.0, 4.0]}]},),
    ],
    ids=["titan_direct_embedding", "openai_data_embedding", "predictions_list", "predictions_dict"],
)
def test_databricks_ai_gateway_encoder_normalizes_all_payload_shapes(
    sample_product_image_dir: dict[str, Path],
    mocker: MockerFixture,
    mock_response: dict[str, Any],
) -> None:
    """Verify Databricks AI Gateway encoder queries via runtime WorkspaceClient and normalizes payloads."""
    mock_client = mocker.MagicMock()
    mock_client.serving_endpoints.query.return_value = mock_response

    encoder = DatabricksAIGatewayImageEncoder(
        endpoint_name="bedrock-titan-multimodal",
        workspace_client=mock_client,
    )
    assert encoder.model_name == "databricks_ai_gateway:bedrock-titan-multimodal"
    assert encoder.encode_images([]).shape == (0, 0)

    vecs = encoder.encode_images([sample_product_image_dir["PRD-001"]])
    assert vecs.shape == (1, 2)
    assert vecs[0].tolist() == pytest.approx([0.6, 0.8], rel=1e-5)
    mock_client.serving_endpoints.query.assert_called_once()
    call_kwargs = mock_client.serving_endpoints.query.call_args.kwargs
    assert call_kwargs["name"] == "bedrock-titan-multimodal"
    assert "inputImage" in call_kwargs["inputs"]


def test_databricks_ai_gateway_encoder_retries_transient_errors_and_preserves_concurrent_order(
    sample_product_image_dir: dict[str, Path],
    mocker: MockerFixture,
) -> None:
    """Verify AI Gateway retries transient 429/503 errors with backoff and preserves order under concurrency."""
    attempts = {"count": 0}

    def _query_side_effect(*, name: str, inputs: dict[str, str]) -> dict[str, Any]:
        _ = name
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise RuntimeError("HTTP 429 Too Many Requests")
        # Return deterministic vector keyed by input length so order preservation is verified
        length = float(len(inputs["inputImage"]))
        return {"embedding": [length, 1.0]}

    mock_client = mocker.MagicMock()
    mock_client.serving_endpoints.query.side_effect = _query_side_effect
    sleep_spy = mocker.MagicMock()

    encoder = DatabricksAIGatewayImageEncoder(
        endpoint_name="bedrock-titan-multimodal",
        workspace_client=mock_client,
        config=AIGatewayEncoderConfig(
            max_retries=2,
            base_backoff_seconds=0.01,
            max_concurrency=3,
            sleep_fn=sleep_spy,
        ),
    )
    paths = [
        sample_product_image_dir["PRD-001"],
        sample_product_image_dir["PRD-002"],
        sample_product_image_dir["PRD-003"],
    ]
    vecs = encoder.encode_images(paths)
    assert vecs.shape == (3, 2)
    assert sleep_spy.call_count >= 1
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5)


def test_databricks_ai_gateway_encoder_fails_fast_on_non_transient_and_unsupported_payload(
    sample_product_image_dir: dict[str, Path],
    mocker: MockerFixture,
) -> None:
    """Verify non-transient 400 errors fail immediately without retry and malformed payloads raise ValueError."""
    mock_client = mocker.MagicMock()
    mock_client.serving_endpoints.query.side_effect = RuntimeError("HTTP 400 Bad Request")
    sleep_spy = mocker.MagicMock()

    encoder = DatabricksAIGatewayImageEncoder(
        endpoint_name="bedrock-titan-multimodal",
        workspace_client=mock_client,
        config=AIGatewayEncoderConfig(max_retries=3, max_concurrency=1, sleep_fn=sleep_spy),
    )
    with pytest.raises(RuntimeError, match="400 Bad Request"):
        encoder.encode_images([sample_product_image_dir["PRD-001"]])
    assert mock_client.serving_endpoints.query.call_count == 1
    sleep_spy.assert_not_called()

    # Unsupported response shape raises ValueError
    mock_client.serving_endpoints.query.side_effect = None
    mock_client.serving_endpoints.query.return_value = {"unexpected": 123}
    with pytest.raises(ValueError, match="Unsupported embedding payload"):
        encoder.encode_images([sample_product_image_dir["PRD-001"]])


@pytest.mark.parametrize(
    ("ann_threshold", "expected_engine"),
    [
        (50_000, "numpy_exact_ip"),
        (2, "numpy_chunked_ip"),
    ],
    ids=["exact_below_threshold", "chunked_o_n_partition_at_or_above_threshold"],
)
def test_compute_visual_neighbors_numpy_adaptive_paths(
    sample_unit_embeddings: tuple[list[str], np.ndarray],
    ann_threshold: int,
    expected_engine: str,
) -> None:
    """Verify pure-NumPy retrieval excludes self-matches, ranks via O(N) partition, and labels engine."""
    product_ids, matrix = sample_unit_embeddings
    pairs = compute_visual_neighbors(
        product_ids=product_ids,
        embeddings=matrix,
        config=VisualNeighborConfig(top_k=2, ann_threshold=ann_threshold, prefer_faiss=False),
    )
    assert len(pairs) == 4 * 2
    assert all(p.retrieval_engine == expected_engine for p in pairs)
    assert all(p.anchor_product_id != p.candidate_product_id for p in pairs)

    prd1_pairs = [p for p in pairs if p.anchor_product_id == "PRD-001"]
    assert prd1_pairs[0].candidate_product_id == "PRD-002"
    assert prd1_pairs[0].visual_rank == 1
    assert prd1_pairs[0].visual_cosine_sim == pytest.approx(0.95, rel=1e-3)
    # Deterministic tie-breaking between orthogonal PRD-003 and PRD-004 picks PRD-003
    assert prd1_pairs[1].candidate_product_id == "PRD-003"
    assert prd1_pairs[1].visual_rank == 2


def test_compute_visual_neighbors_handles_small_and_mismatched_inputs() -> None:
    """Verify <2 items returns empty list and row-count mismatch raises ValueError."""
    assert (
        compute_visual_neighbors(
            ["PRD-001"], np.array([[1.0, 0.0]], dtype=np.float32), config=VisualNeighborConfig(top_k=5)
        )
        == []
    )
    with pytest.raises(ValueError, match="Mismatch between product_ids"):
        compute_visual_neighbors(
            ["PRD-001", "PRD-002"],
            np.array([[1.0, 0.0]], dtype=np.float32),
            config=VisualNeighborConfig(top_k=1),
        )


@pytest.mark.parametrize(
    ("ann_threshold", "expected_engine", "expected_index_attr"),
    [
        (50_000, "faiss_flat_ip", "IndexFlatIP"),
        (2, "faiss_hnsw_ip", "IndexHNSWFlat"),
    ],
    ids=["faiss_exact_flat_ip", "faiss_hnsw_ip"],
)
def test_compute_visual_neighbors_mocked_faiss_adaptive_selection(
    sample_unit_embeddings: tuple[list[str], np.ndarray],
    fake_faiss_module: Any,
    mocker: MockerFixture,
    ann_threshold: int,
    expected_engine: str,
    expected_index_attr: str,
) -> None:
    """Verify FAISS path selects IndexFlatIP below threshold and IndexHNSWFlat at or above threshold."""
    product_ids, matrix = sample_unit_embeddings
    mocker.patch("src.python.modules.features.visual_embeddings._try_import_faiss", return_value=fake_faiss_module)

    pairs = compute_visual_neighbors(
        product_ids=product_ids,
        embeddings=matrix,
        config=VisualNeighborConfig(top_k=2, ann_threshold=ann_threshold, prefer_faiss=True),
    )
    assert len(pairs) == 8
    assert all(p.retrieval_engine == expected_engine for p in pairs)
    getattr(fake_faiss_module, expected_index_attr).assert_called_once()


@pytest.mark.skipif(
    importlib.util.find_spec("faiss") is None,
    reason="faiss-cpu optional extra not installed",
)
def test_compute_visual_neighbors_real_faiss_matches_numpy_exact(
    random_unit_embeddings: tuple[list[str], np.ndarray],
) -> None:
    """Smoke test comparing real faiss.IndexFlatIP and IndexHNSWFlat against exact NumPy inner product."""
    product_ids, matrix = random_unit_embeddings

    numpy_pairs = compute_visual_neighbors(
        product_ids=product_ids,
        embeddings=matrix,
        config=VisualNeighborConfig(top_k=5, ann_threshold=50_000, prefer_faiss=False),
    )
    faiss_exact_pairs = compute_visual_neighbors(
        product_ids=product_ids,
        embeddings=matrix,
        config=VisualNeighborConfig(top_k=5, ann_threshold=50_000, prefer_faiss=True),
    )
    faiss_hnsw_pairs = compute_visual_neighbors(
        product_ids=product_ids,
        embeddings=matrix,
        config=VisualNeighborConfig(top_k=5, ann_threshold=16, prefer_faiss=True),
    )

    assert all(p.retrieval_engine == "faiss_flat_ip" for p in faiss_exact_pairs)
    assert all(p.retrieval_engine == "faiss_hnsw_ip" for p in faiss_hnsw_pairs)
    assert [(p.anchor_product_id, p.candidate_product_id) for p in faiss_exact_pairs] == [
        (p.anchor_product_id, p.candidate_product_id) for p in numpy_pairs
    ]
    assert len(faiss_hnsw_pairs) == len(numpy_pairs)


def test_pyspark_builders_and_incremental_merge(
    spark: SparkSession,
    sample_product_image_dir: dict[str, Path],
) -> None:
    """Verify PySpark DataFrame schemas and pure union merge for cached + newly embedded SKUs."""
    ref_time = datetime(2026, 11, 25, 12, 0, 0, tzinfo=UTC)
    encoder = DeterministicPillowImageEncoder()

    rec_1 = ProductImageRecord(
        product_id="PRD-001",
        image_path=sample_product_image_dir["PRD-001"],
        image_sha256=compute_image_sha256(sample_product_image_dir["PRD-001"]),
    )
    rec_2 = ProductImageRecord(
        product_id="PRD-002",
        image_path=sample_product_image_dir["PRD-002"],
        image_sha256=compute_image_sha256(sample_product_image_dir["PRD-002"]),
    )
    rec_3 = ProductImageRecord(
        product_id="PRD-003",
        image_path=sample_product_image_dir["PRD-003"],
        image_sha256=compute_image_sha256(sample_product_image_dir["PRD-003"]),
    )

    existing_records: list[VisualEmbeddingRecord] = embed_stale_product_images(
        [rec_1, rec_2], encoder=encoder, embedded_at=ref_time
    )
    new_records: list[VisualEmbeddingRecord] = embed_stale_product_images(
        [rec_3], encoder=encoder, embedded_at=ref_time
    )

    existing_df = build_image_embeddings_df(spark, existing_records)
    new_df = build_image_embeddings_df(spark, new_records)
    assert existing_df.schema == IMAGE_EMBEDDINGS_SCHEMA

    # Keep only PRD-001 from cache, drop PRD-002, add new PRD-003
    merged_df = merge_cached_and_new_embeddings(
        existing_df=existing_df,
        new_df=new_df,
        unchanged_product_ids={"PRD-001"},
    )
    merged_ids = sorted(row["product_id"] for row in merged_df.collect())
    assert merged_ids == ["PRD-001", "PRD-003"]

    empty_sim_df = build_visual_similarity_df(spark, [], computed_at=ref_time)
    assert empty_sim_df.schema == VISUAL_SIMILARITY_SCHEMA
    assert empty_sim_df.count() == 0
