"""Unit and PySpark tests for 1D visual image embeddings, SHA-256 caching, and adaptive Exact/HNSW ANN similarity."""

from __future__ import annotations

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
    DatabricksAIGatewayImageEncoder,
    DeterministicPillowImageEncoder,
    OpenClipImageEncoder,
    ProductImageRecord,
    SiglipImageEncoder,
    VisualEmbeddingRecord,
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


def test_identify_stale_product_images_partitions_new_changed_cached_and_svg(
    sample_product_image_dir: dict[str, Path],
) -> None:
    """Verify SHA-256 incremental cache partitioning distinguishes unchanged, modified, new, and SVG SKUs."""
    root = sample_product_image_dir["root"]
    red_a_hash = compute_image_sha256(sample_product_image_dir["PRD-001"])

    product_rows = [
        {"product_id": "PRD-001", "image_volume_path": "/Volumes/recommender_dev/gold/product_images/PRD-001.webp"},
        {"product_id": "PRD-002", "image_volume_path": "/Volumes/recommender_dev/gold/product_images/PRD-002.webp"},
        {"product_id": "PRD-003", "image_volume_path": "/Volumes/recommender_dev/gold/product_images/PRD-003.webp"},
        {"product_id": "PRD-004", "image_volume_path": "/Volumes/recommender_dev/gold/product_images/PRD-004.svg"},
    ]
    existing_hashes = {
        "PRD-001": red_a_hash,  # unchanged -> cached
        "PRD-002": "stale-old-hash",  # modified -> re-embed
    }

    stale_records, unchanged_ids = identify_stale_product_images(
        product_rows=product_rows,
        existing_hashes=existing_hashes,
        volume_root_override=root,
    )
    assert unchanged_ids == {"PRD-001"}
    assert [r.product_id for r in stale_records] == ["PRD-002", "PRD-003"]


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
    """Verify create_image_encoder instantiates every supported backend class."""
    encoder = create_image_encoder(backend=backend, endpoint_name=endpoint_name)
    assert isinstance(encoder, expected_cls)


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
        create_image_encoder(backend=backend, endpoint_name=endpoint_name)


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

    vecs = encoder.encode_images([sample_product_image_dir["PRD-001"]])
    assert vecs.shape == (1, 2)
    assert vecs[0].tolist() == pytest.approx([0.6, 0.8], rel=1e-5)
    mock_client.serving_endpoints.query.assert_called_once()
    call_kwargs = mock_client.serving_endpoints.query.call_args.kwargs
    assert call_kwargs["name"] == "bedrock-titan-multimodal"
    assert "inputImage" in call_kwargs["inputs"]


@pytest.mark.parametrize(
    ("ann_threshold", "expected_engine"),
    [
        (50_000, "numpy_exact_ip"),
        (2, "numpy_chunked_ip"),
    ],
    ids=["exact_below_threshold", "chunked_at_or_above_threshold"],
)
def test_compute_visual_neighbors_numpy_adaptive_paths(
    sample_unit_embeddings: tuple[list[str], np.ndarray],
    ann_threshold: int,
    expected_engine: str,
) -> None:
    """Verify pure-NumPy retrieval excludes self-matches, ranks top-K deterministically, and labels engine."""
    product_ids, matrix = sample_unit_embeddings
    pairs = compute_visual_neighbors(
        product_ids=product_ids,
        embeddings=matrix,
        top_k=2,
        ann_threshold=ann_threshold,
        prefer_faiss=False,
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
    mocker: MockerFixture,
    ann_threshold: int,
    expected_engine: str,
    expected_index_attr: str,
) -> None:
    """Verify FAISS path selects IndexFlatIP below threshold and IndexHNSWFlat at or above threshold."""
    product_ids, matrix = sample_unit_embeddings

    class _FakeFaissIndex:
        def __init__(self) -> None:
            self.hnsw = mocker.MagicMock()
            self._mat: np.ndarray | None = None

        def add(self, mat: np.ndarray) -> None:
            self._mat = mat

        def search(self, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
            assert self._mat is not None
            sims = np.matmul(query, self._mat.T)
            order = np.argsort(-sims, axis=1)[:, :k]
            top_scores = np.take_along_axis(sims, order, axis=1)
            return top_scores.astype(np.float32), order.astype(np.int64)

    fake_faiss = mocker.MagicMock()
    fake_faiss.METRIC_INNER_PRODUCT = 0
    fake_faiss.IndexFlatIP.side_effect = lambda dim: _FakeFaissIndex()
    fake_faiss.IndexHNSWFlat.side_effect = lambda dim, m, metric: _FakeFaissIndex()

    mocker.patch("src.python.modules.features.visual_embeddings._try_import_faiss", return_value=fake_faiss)

    pairs = compute_visual_neighbors(
        product_ids=product_ids,
        embeddings=matrix,
        top_k=2,
        ann_threshold=ann_threshold,
        prefer_faiss=True,
    )
    assert len(pairs) == 8
    assert all(p.retrieval_engine == expected_engine for p in pairs)
    getattr(fake_faiss, expected_index_attr).assert_called_once()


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

    cached_records: list[VisualEmbeddingRecord] = embed_stale_product_images([rec_1], encoder, embedded_at=ref_time)
    new_records = embed_stale_product_images([rec_2, rec_3], encoder, embedded_at=ref_time)

    cached_df = build_image_embeddings_df(spark, cached_records)
    new_df = build_image_embeddings_df(spark, new_records)
    assert cached_df.schema.fieldNames() == IMAGE_EMBEDDINGS_SCHEMA.fieldNames()

    merged_df = merge_cached_and_new_embeddings(
        existing_df=cached_df,
        new_df=new_df,
        unchanged_product_ids={"PRD-001"},
    )
    assert merged_df.count() == 3

    rows = [r.asDict(recursive=True) for r in merged_df.orderBy("product_id").collect()]
    pids = [str(r["product_id"]) for r in rows]
    mat = np.asarray([list(r["embedding"]) for r in rows], dtype=np.float32)

    pairs = compute_visual_neighbors(pids, mat, top_k=2, prefer_faiss=False)
    sim_df = build_visual_similarity_df(spark, pairs, computed_at=ref_time)
    assert sim_df.schema.fieldNames() == VISUAL_SIMILARITY_SCHEMA.fieldNames()
    assert sim_df.count() == 6

    top_for_prd1 = sim_df.filter("anchor_product_id = 'PRD-001' AND visual_rank = 1").collect()[0]
    assert top_for_prd1["candidate_product_id"] == "PRD-002"
