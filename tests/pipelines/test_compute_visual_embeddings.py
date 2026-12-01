"""Mirrored pipeline tests for src/python/pipelines/compute_visual_embeddings.py."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
from click.testing import CliRunner
from PIL import Image
from pyspark.sql import DataFrame, SparkSession
from pytest_mock import MockerFixture

from src.python.modules.features.visual_embeddings import (
    DeterministicPillowImageEncoder,
    VisualEmbeddingRecord,
    compute_image_sha256,
)
from src.python.modules.features.visual_embeddings_csv import save_embeddings_to_csv
from src.python.modules.utils.config import VISUAL_EMBEDDING_DEFAULT_REVISION, RecommenderProjectConfig
from src.python.pipelines import compute_visual_embeddings


@pytest.fixture()
def sample_visual_catalog_fixture(spark: SparkSession, tmp_path: Path) -> tuple[DataFrame, DataFrame, Path, datetime]:
    """Create fixture-backed WebP/SVG thumbnails and Spark product DataFrames."""
    ref_time = datetime(2026, 11, 25, 12, 0, 0, tzinfo=UTC)
    Image.new("RGB", (64, 64), color=(210, 30, 30)).save(tmp_path / "PRD-001.webp", format="WEBP")
    Image.new("RGB", (64, 64), color=(205, 35, 35)).save(tmp_path / "PRD-002.webp", format="WEBP")
    Image.new("RGB", (64, 64), color=(30, 40, 220)).save(tmp_path / "PRD-003.webp", format="WEBP")
    (tmp_path / "PRD-004.svg").write_text("<svg></svg>", encoding="utf-8")

    mixed_products_df = spark.createDataFrame(
        [
            {"product_id": "PRD-001", "image_volume_path": "/Volumes/recommender_dev/gold/product_images/PRD-001.webp"},
            {"product_id": "PRD-002", "image_volume_path": "/Volumes/recommender_dev/gold/product_images/PRD-002.webp"},
            {"product_id": "PRD-003", "image_volume_path": "/Volumes/recommender_dev/gold/product_images/PRD-003.webp"},
            {"product_id": "PRD-004", "image_volume_path": "/Volumes/recommender_dev/gold/product_images/PRD-004.svg"},
        ]
    )
    svg_only_df = spark.createDataFrame(
        [{"product_id": "PRD-004", "image_volume_path": "/Volumes/recommender_dev/gold/product_images/PRD-004.svg"}]
    )
    return mixed_products_df, svg_only_df, tmp_path, ref_time


@pytest.fixture()
def pillow_config_and_encoder() -> tuple[RecommenderProjectConfig, DeterministicPillowImageEncoder]:
    """Provide deterministic Pillow fallback config and encoder."""
    return RecommenderProjectConfig(visual_embedding_backend="pillow_fallback"), DeterministicPillowImageEncoder()


@pytest.mark.parametrize(
    ("scenario", "expected_new", "expected_cached", "expected_skipped", "expected_pairs", "allowed_engines"),
    [
        ("cold_first_run", 3, 0, 1, 6, {"faiss_flat_ip", "numpy_exact_ip"}),
        ("warm_sha256_cache_hit", 0, 3, 1, 6, {"faiss_flat_ip", "numpy_exact_ip"}),
        ("svg_only_catalog", 0, 0, 1, 0, {"none"}),
    ],
    ids=["cold_first_run", "warm_sha256_cache_hit", "svg_only_catalog"],
)
def test_run_compute_visual_embeddings_scenarios(
    spark: SparkSession,
    sample_visual_catalog_fixture: tuple[DataFrame, DataFrame, Path, datetime],
    pillow_config_and_encoder: tuple[RecommenderProjectConfig, DeterministicPillowImageEncoder],
    scenario: str,
    expected_new: int,
    expected_cached: int,
    expected_skipped: int,
    expected_pairs: int,
    allowed_engines: set[str],
) -> None:
    """Verify cold first run, SHA-256 cache hit rerun, and SVG-only empty schema handling."""
    mixed_df, svg_only_df, img_dir, ref_time = sample_visual_catalog_fixture
    config, encoder = pillow_config_and_encoder

    products_df = svg_only_df if scenario == "svg_only_catalog" else mixed_df
    existing_df: DataFrame | None = None
    if scenario == "warm_sha256_cache_hit":
        _, existing_df, _ = compute_visual_embeddings.run_compute_visual_embeddings(
            spark=spark,
            config=config,
            options=compute_visual_embeddings.VisualEmbeddingsRunOptions(
                encoder=encoder,
                products_df=mixed_df,
                existing_embeddings_df=None,
                volume_root_override=img_dir,
                top_k=2,
                persist_tables=False,
                reference_time=ref_time,
            ),
        )

    summary, emb_df, sim_df = compute_visual_embeddings.run_compute_visual_embeddings(
        spark=spark,
        config=config,
        options=compute_visual_embeddings.VisualEmbeddingsRunOptions(
            encoder=encoder,
            products_df=products_df,
            existing_embeddings_df=existing_df,
            volume_root_override=img_dir,
            top_k=2,
            persist_tables=False,
            reference_time=ref_time,
        ),
    )

    assert summary.embedded_new_or_changed == expected_new
    assert summary.reused_from_cache == expected_cached
    assert summary.skipped_missing_or_svg == expected_skipped
    assert summary.similarity_pairs_written == expected_pairs
    assert summary.retrieval_engine in allowed_engines
    assert emb_df.count() == expected_new + expected_cached
    assert sim_df.count() == expected_pairs


def test_run_compute_visual_embeddings_loads_precomputed_csv_without_invoking_encoder(
    spark: SparkSession,
    sample_visual_catalog_fixture: tuple[DataFrame, DataFrame, Path, datetime],
    pillow_config_and_encoder: tuple[RecommenderProjectConfig, DeterministicPillowImageEncoder],
    mocker: MockerFixture,
) -> None:
    """Verify precomputed CSV bypasses PyTorch/encoder inference when all WebP SHA-256 hashes match."""
    mixed_df, _, img_dir, ref_time = sample_visual_catalog_fixture
    config, encoder = pillow_config_and_encoder
    encode_spy = mocker.spy(encoder, "encode_images")

    csv_records = [
        VisualEmbeddingRecord(
            product_id="PRD-001",
            image_sha256=compute_image_sha256(img_dir / "PRD-001.webp"),
            model_name="google/siglip-base-patch16-224",
            embedding_dim=4,
            embedding=(1.0, 0.0, 0.0, 0.0),
            embedded_at=ref_time,
        ),
        VisualEmbeddingRecord(
            product_id="PRD-002",
            image_sha256=compute_image_sha256(img_dir / "PRD-002.webp"),
            model_name="google/siglip-base-patch16-224",
            embedding_dim=4,
            embedding=(0.98, 0.2, 0.0, 0.0),
            embedded_at=ref_time,
        ),
        VisualEmbeddingRecord(
            product_id="PRD-003",
            image_sha256=compute_image_sha256(img_dir / "PRD-003.webp"),
            model_name="google/siglip-base-patch16-224",
            embedding_dim=4,
            embedding=(0.0, 0.0, 1.0, 0.0),
            embedded_at=ref_time,
        ),
    ]
    csv_path = save_embeddings_to_csv(csv_records, img_dir / "product_image_embeddings.csv")

    summary, emb_df, sim_df = compute_visual_embeddings.run_compute_visual_embeddings(
        spark=spark,
        config=config,
        options=compute_visual_embeddings.VisualEmbeddingsRunOptions(
            encoder=encoder,
            products_df=mixed_df,
            existing_embeddings_df=None,
            volume_root_override=img_dir,
            precomputed_csv_path=csv_path,
            top_k=2,
            persist_tables=False,
            reference_time=ref_time,
        ),
    )

    encode_spy.assert_not_called()
    assert summary.loaded_from_csv == 3
    assert summary.embedded_new_or_changed == 3
    assert summary.model_name == "google/siglip-base-patch16-224"
    assert summary.skipped_missing_or_svg == 1
    assert summary.similarity_pairs_written == 6
    assert emb_df.count() == 3
    assert sim_df.count() == 6


def test_run_compute_visual_embeddings_persists_similarity_before_embeddings_without_overwrite_schema(
    spark: SparkSession,
    sample_visual_catalog_fixture: tuple[DataFrame, DataFrame, Path, datetime],
    pillow_config_and_encoder: tuple[RecommenderProjectConfig, DeterministicPillowImageEncoder],
    mocker: MockerFixture,
) -> None:
    """Verify L4/L5/L6: similarity table is written before embeddings cache and overwriteSchema is omitted."""
    mixed_df, _, img_dir, ref_time = sample_visual_catalog_fixture
    config, encoder = pillow_config_and_encoder

    write_order: list[str] = []
    original_write = compute_visual_embeddings._write_feature_table

    def _recording_write(df: DataFrame, table_fqn: str, output_format: str = "delta") -> None:
        write_order.append(table_fqn)
        _ = (df, output_format)

    mocker.patch.object(compute_visual_embeddings, "_write_feature_table", side_effect=_recording_write)

    compute_visual_embeddings.run_compute_visual_embeddings(
        spark=spark,
        config=config,
        options=compute_visual_embeddings.VisualEmbeddingsRunOptions(
            encoder=encoder,
            products_df=mixed_df,
            existing_embeddings_df=None,
            volume_root_override=img_dir,
            top_k=2,
            persist_tables=True,
            reference_time=ref_time,
        ),
    )

    assert write_order == [config.visual_similarity_fqn, config.image_embeddings_fqn]

    # Directly verify _write_feature_table never invokes .option("overwriteSchema", ...)
    fake_df = mocker.MagicMock()
    writer = fake_df.write.format.return_value.mode.return_value
    original_write(fake_df, "recommender_dev.ml_features.product_visual_similarity")
    fake_df.write.format.assert_called_once_with("delta")
    fake_df.write.format.return_value.mode.assert_called_once_with("overwrite")
    writer.option.assert_not_called()
    writer.saveAsTable.assert_called_once_with("recommender_dev.ml_features.product_visual_similarity")


def test_compute_visual_embeddings_cli_forwards_model_revision_and_precomputed_csv(
    mocker: MockerFixture,
    tmp_path: Path,
) -> None:
    """Verify CLI main() forwards --model-revision and --precomputed-csv into the orchestrator."""
    fake_spark = mocker.MagicMock()
    mocker.patch(
        "src.python.pipelines.compute_visual_embeddings.SparkSession.getActiveSession",
        return_value=fake_spark,
    )
    run_spy = mocker.patch(
        "src.python.pipelines.compute_visual_embeddings.run_compute_visual_embeddings",
        return_value=(
            compute_visual_embeddings.VisualEmbeddingRunSummary(
                model_name="google/siglip-base-patch16-224",
                retrieval_engine="faiss_flat_ip",
                total_catalog_products=360,
                embedded_new_or_changed=360,
                reused_from_cache=0,
                skipped_missing_or_svg=0,
                similarity_pairs_written=10800,
                loaded_from_csv=360,
            ),
            mocker.MagicMock(),
            mocker.MagicMock(),
        ),
    )

    csv_file = tmp_path / "product_image_embeddings.csv"
    runner = CliRunner()
    result = runner.invoke(
        compute_visual_embeddings.main,
        [
            "--catalog",
            "recommender_dev",
            "--backend",
            "siglip",
            "--model-revision",
            VISUAL_EMBEDDING_DEFAULT_REVISION,
            "--precomputed-csv",
            str(csv_file),
        ],
    )
    assert result.exit_code == 0, result.output
    run_spy.assert_called_once()
    passed_config = run_spy.call_args.kwargs["config"]
    assert passed_config.visual_embedding_model_revision == VISUAL_EMBEDDING_DEFAULT_REVISION
    assert run_spy.call_args.kwargs["options"].precomputed_csv_path == csv_file
    assert "csv_loaded=360" in result.output
