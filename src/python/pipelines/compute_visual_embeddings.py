"""Task 2B (Click CLI): Incremental SHA-256 visual image embeddings & adaptive Exact/HNSW product similarity."""

from __future__ import annotations

import dataclasses
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import click
import mlflow
import numpy as np
from loguru import logger
from pydantic.dataclasses import dataclass
from pyspark.sql import DataFrame, SparkSession

from src.python.modules.features.visual_embeddings import (
    IMAGE_EMBEDDINGS_SCHEMA,
    VISUAL_SIMILARITY_SCHEMA,
    ImageEmbeddingEncoder,
    ImageEncoderConfig,
    ProductImageRecord,
    VisualEmbeddingRecord,
    VisualNeighborConfig,
    build_image_embeddings_df,
    build_visual_similarity_df,
    compute_visual_neighbors,
    create_image_encoder,
    embed_stale_product_images,
    identify_stale_product_images,
    merge_cached_and_new_embeddings,
)
from src.python.modules.features.visual_embeddings_csv import (
    load_embeddings_from_csv,
    partition_precomputed_csv_records,
)
from src.python.modules.utils.config import (
    VISUAL_EMBEDDING_ANN_THRESHOLD,
    VISUAL_EMBEDDING_DEFAULT_BACKEND,
    VISUAL_EMBEDDING_DEFAULT_MODEL,
    VISUAL_EMBEDDING_DEFAULT_REVISION,
    VISUAL_SIMILARITY_TOP_K,
    RecommenderProjectConfig,
    resolve_default_catalog,
)
from src.python.modules.utils.spark_utils import read_optional_table

DEFAULT_PRECOMPUTED_CSV_FILENAME: str = "product_image_embeddings.csv"


@dataclass(frozen=True)
class VisualEmbeddingRunSummary:
    """Immutable execution summary returned by `run_compute_visual_embeddings`."""

    total_catalog_products: int
    embedded_new_or_changed: int
    reused_from_cache: int
    skipped_missing_or_svg: int
    similarity_pairs_written: int
    retrieval_engine: str
    model_name: str
    loaded_from_csv: int = 0


@dataclasses.dataclass(frozen=True)
class VisualEmbeddingsRunOptions:
    """Optional runtime overrides, neighbor retrieval thresholds, and persistence controls for Task 2B."""

    products_df: DataFrame | None = None
    existing_embeddings_df: DataFrame | None = None
    encoder: ImageEmbeddingEncoder | None = None
    volume_root_override: Path | None = None
    precomputed_csv_path: Path | None = None
    top_k: int = VISUAL_SIMILARITY_TOP_K
    ann_threshold: int = VISUAL_EMBEDDING_ANN_THRESHOLD
    batch_size: int = 32
    reference_time: datetime | None = None
    persist_tables: bool = True
    table_format: str = "delta"


@dataclass(frozen=True)
class _StaleImagePartition:
    """Intermediate partition of catalog products into CSV-loaded, stale, cached, and skipped sets."""

    total_products: int
    effective_model_name: str
    csv_new_records: tuple[VisualEmbeddingRecord, ...]
    stale_records: tuple[ProductImageRecord, ...]
    unchanged_ids: frozenset[str]
    skipped_count: int


def _write_feature_table(df: DataFrame, table_fqn: str, output_format: str = "delta") -> None:
    """Persist DataFrame to Unity Catalog table without `overwriteSchema` so Liquid Clustering stays intact."""
    df.write.format(output_format).mode("overwrite").saveAsTable(table_fqn)


def _materialize_embeddings_df(
    spark: SparkSession,
    rows: list[dict[str, Any]],
    *,
    fallback_timestamp: datetime | None = None,
) -> DataFrame:
    """Rebuild an in-memory explicit-schema DataFrame so Delta overwrites never read lazily from the target table."""
    if not rows:
        return spark.createDataFrame([], schema=IMAGE_EMBEDDINGS_SCHEMA)

    default_ts = (fallback_timestamp or datetime.now(UTC)).astimezone(UTC)
    records = [
        VisualEmbeddingRecord(
            product_id=str(row["product_id"]),
            image_sha256=str(row["image_sha256"]),
            model_name=str(row["model_name"]),
            embedding_dim=int(row["embedding_dim"]),
            embedding=tuple(float(v) for v in row["embedding"]),
            embedded_at=(
                row["embedded_at"].astimezone(UTC) if isinstance(row.get("embedded_at"), datetime) else default_ts
            ),
        )
        for row in rows
    ]
    return build_image_embeddings_df(spark, records)


def _resolve_precomputed_csv_path(
    precomputed_csv_path: Path | None,
    config: RecommenderProjectConfig,
    *,
    allow_volume_autodiscovery: bool,
) -> Path | None:
    """Resolve an explicit or UC Volume-staged precomputed image embeddings CSV path if present on disk."""
    if precomputed_csv_path is not None and precomputed_csv_path.is_file():
        return precomputed_csv_path
    if allow_volume_autodiscovery:
        volume_csv = Path(config.product_images_volume_path) / DEFAULT_PRECOMPUTED_CSV_FILENAME
        if volume_csv.is_file():
            return volume_csv
    return None


def _collect_existing_hashes(
    existing_df: DataFrame | None,
    expected_model_name: str,
) -> dict[str, str]:
    """Build product_id -> image_sha256 lookup from existing UC embeddings matching the active model."""
    if existing_df is None:
        return {}
    return {
        str(row["product_id"]): str(row["image_sha256"])
        for row in existing_df.select("product_id", "image_sha256", "model_name").collect()
        if str(row["model_name"]) == expected_model_name
    }


def _match_precomputed_csv_records(
    resolved_csv: Path | None,
    product_rows: list[dict[str, Any]],
    default_model_name: str,
    volume_root_override: Path | None,
) -> tuple[list[VisualEmbeddingRecord], list[dict[str, Any]], str]:
    """Load precomputed CSV embeddings if available and separate matched products from encoder-bound rows."""
    if resolved_csv is None:
        return [], product_rows, default_model_name

    csv_records = load_embeddings_from_csv(resolved_csv)
    effective_model_name = csv_records[0].model_name if csv_records else default_model_name
    csv_matched, remaining_mappings = partition_precomputed_csv_records(
        product_rows=product_rows,
        csv_records=csv_records,
        volume_root_override=volume_root_override,
    )
    remaining_rows = [dict(r) for r in remaining_mappings]
    logger.info(
        "Precomputed CSV '{}' matched {}/{} products ({} remaining for encoder).",
        resolved_csv,
        len(csv_matched),
        len(product_rows),
        len(remaining_rows),
    )
    return csv_matched, remaining_rows, effective_model_name


def _detect_stale_and_cached_images(
    resolved_products_df: DataFrame,
    resolved_existing_df: DataFrame | None,
    resolved_csv: Path | None,
    default_model_name: str,
    volume_root_override: Path | None,
) -> _StaleImagePartition:
    """Partition catalog products into precomputed CSV, stale/new, cached, and skipped images under an MLflow span."""
    with mlflow.start_span(name="detect_stale_product_images") as span:
        product_rows = [
            r.asDict(recursive=True) for r in resolved_products_df.select("product_id", "image_volume_path").collect()
        ]
        csv_matched, remaining_rows, effective_model_name = _match_precomputed_csv_records(
            resolved_csv, product_rows, default_model_name, volume_root_override
        )
        existing_hashes = _collect_existing_hashes(resolved_existing_df, expected_model_name=effective_model_name)

        unchanged_ids = {
            rec.product_id for rec in csv_matched if existing_hashes.get(rec.product_id) == rec.image_sha256
        }
        csv_new = [rec for rec in csv_matched if rec.product_id not in unchanged_ids]

        stale_records, disk_unchanged = identify_stale_product_images(
            product_rows=remaining_rows,
            existing_hashes=existing_hashes,
            volume_root_override=volume_root_override,
        )
        unchanged_ids.update(disk_unchanged)
        skipped_count = len(product_rows) - len(csv_new) - len(stale_records) - len(unchanged_ids)

        span.set_outputs(
            {
                "total_products": len(product_rows),
                "csv_matched": len(csv_matched),
                "stale_count": len(stale_records),
                "cached_count": len(unchanged_ids),
                "skipped_missing_or_svg": skipped_count,
            }
        )
        logger.info(
            "Visual embedding stale check: total={}, csv_loaded={}, stale_or_new={}, cached={}, skipped={}",
            len(product_rows),
            len(csv_new),
            len(stale_records),
            len(unchanged_ids),
            skipped_count,
        )
        return _StaleImagePartition(
            total_products=len(product_rows),
            effective_model_name=effective_model_name,
            csv_new_records=tuple(csv_new),
            stale_records=tuple(stale_records),
            unchanged_ids=frozenset(unchanged_ids),
            skipped_count=skipped_count,
        )


def _embed_and_merge_images(
    spark: SparkSession,
    partition: _StaleImagePartition,
    resolved_existing_df: DataFrame | None,
    resolved_encoder: ImageEmbeddingEncoder,
    ref_utc: datetime,
) -> tuple[DataFrame, int]:
    """Encode stale product images and union with cached UC embeddings under an MLflow span."""
    with mlflow.start_span(name="embed_stale_images") as span:
        encoded_new = embed_stale_product_images(
            stale_records=list(partition.stale_records),
            encoder=resolved_encoder,
            embedded_at=ref_utc,
        )
        all_new = list(partition.csv_new_records) + encoded_new
        new_embeddings_df = build_image_embeddings_df(spark, all_new)
        merged_embeddings_df = merge_cached_and_new_embeddings(
            existing_df=resolved_existing_df,
            new_df=new_embeddings_df,
            unchanged_product_ids=set(partition.unchanged_ids),
        )
        span.set_outputs({"newly_embedded": len(encoded_new), "csv_loaded": len(partition.csv_new_records)})
        logger.info(
            "Prepared {} new/updated embeddings ({} from CSV, {} encoded with '{}')",
            len(all_new),
            len(partition.csv_new_records),
            len(encoded_new),
            partition.effective_model_name,
        )
        return merged_embeddings_df, len(all_new)


def _compute_and_build_visual_similarity(
    spark: SparkSession,
    merged_embeddings_df: DataFrame,
    *,
    skipped_count: int,
    options: VisualEmbeddingsRunOptions,
    ref_utc: datetime,
) -> tuple[DataFrame, DataFrame, int, str]:
    """Materialize merged embeddings and compute adaptive Exact/HNSW top-K visual neighbors."""
    with mlflow.start_span(name="compute_adaptive_visual_similarity") as span:
        embedded_rows = [
            r.asDict(recursive=True)
            for r in merged_embeddings_df.select(*IMAGE_EMBEDDINGS_SCHEMA.fieldNames()).orderBy("product_id").collect()
        ]
        materialized_embeddings_df = _materialize_embeddings_df(spark, embedded_rows, fallback_timestamp=ref_utc)

        if len(embedded_rows) < 2:
            logger.warning(
                "Fewer than 2 raster product images found ({} embedded, {} skipped/SVG); "
                "materializing empty visual similarity table until WebP images are available.",
                len(embedded_rows),
                skipped_count,
            )
            span.set_outputs({"pairs_computed": 0, "retrieval_engine": "none"})
            empty_sim_df = spark.createDataFrame([], schema=VISUAL_SIMILARITY_SCHEMA)
            return materialized_embeddings_df, empty_sim_df, 0, "none"

        product_ids = [str(r["product_id"]) for r in embedded_rows]
        matrix = np.asarray([list(r["embedding"]) for r in embedded_rows], dtype=np.float32)
        pairs = compute_visual_neighbors(
            product_ids=product_ids,
            embeddings=matrix,
            config=VisualNeighborConfig(top_k=options.top_k, ann_threshold=options.ann_threshold),
        )
        engine_name = pairs[0].retrieval_engine if pairs else "none"
        visual_sim_df = build_visual_similarity_df(spark, pairs, computed_at=ref_utc)
        logger.info(
            "Computed {} visual similarity pairs for {} items (engine='{}', top_k={})",
            len(pairs),
            len(embedded_rows),
            engine_name,
            options.top_k,
        )
        span.set_outputs({"pairs_computed": len(pairs), "retrieval_engine": engine_name})
        return materialized_embeddings_df, visual_sim_df, len(pairs), engine_name


def _resolve_embedding_inputs(
    spark: SparkSession,
    config: RecommenderProjectConfig,
    options: VisualEmbeddingsRunOptions,
) -> tuple[ImageEmbeddingEncoder, DataFrame, DataFrame | None, Path | None]:
    """Resolve active image encoder, input catalog/cache DataFrames, and optional precomputed CSV path."""
    resolved_encoder = options.encoder or create_image_encoder(
        ImageEncoderConfig(
            backend=config.visual_embedding_backend,
            model_name=config.visual_embedding_model_name,
            endpoint_name=config.visual_ai_gateway_endpoint,
            batch_size=options.batch_size,
            model_revision=config.visual_embedding_model_revision,
        )
    )
    resolved_products_df = (
        options.products_df if options.products_df is not None else spark.table(config.dim_products_fqn)
    )
    resolved_existing_df = (
        options.existing_embeddings_df
        if options.existing_embeddings_df is not None
        else read_optional_table(spark, config.image_embeddings_fqn)
    )
    resolved_csv = _resolve_precomputed_csv_path(
        options.precomputed_csv_path,
        config,
        allow_volume_autodiscovery=(options.encoder is None and options.volume_root_override is None),
    )
    return resolved_encoder, resolved_products_df, resolved_existing_df, resolved_csv


def _persist_visual_feature_tables(
    visual_sim_df: DataFrame,
    materialized_embeddings_df: DataFrame,
    config: RecommenderProjectConfig,
    table_format: str,
) -> None:
    """Persist visual similarity first, then image embeddings cache, so mid-run failures self-heal on retry."""
    _write_feature_table(visual_sim_df, config.visual_similarity_fqn, output_format=table_format)
    _write_feature_table(materialized_embeddings_df, config.image_embeddings_fqn, output_format=table_format)
    logger.info(
        "Persisted visual similarity table '{}' and image embeddings table '{}'",
        config.visual_similarity_fqn,
        config.image_embeddings_fqn,
    )


def run_compute_visual_embeddings(
    spark: SparkSession,
    config: RecommenderProjectConfig,
    *,
    options: VisualEmbeddingsRunOptions | None = None,
) -> tuple[VisualEmbeddingRunSummary, DataFrame, DataFrame]:
    """Load precomputed CSV embeddings (if available), incrementally embed stale images, and refresh similarities."""
    opts = options or VisualEmbeddingsRunOptions()
    ref_utc = (opts.reference_time or datetime.now(UTC)).astimezone(UTC)
    resolved_encoder, resolved_products_df, resolved_existing_df, resolved_csv = _resolve_embedding_inputs(
        spark, config, opts
    )

    partition = _detect_stale_and_cached_images(
        resolved_products_df,
        resolved_existing_df,
        resolved_csv,
        resolved_encoder.model_name,
        opts.volume_root_override,
    )
    merged_embeddings_df, total_new_count = _embed_and_merge_images(
        spark, partition, resolved_existing_df, resolved_encoder, ref_utc
    )
    materialized_embeddings_df, visual_sim_df, pairs_count, engine_name = _compute_and_build_visual_similarity(
        spark,
        merged_embeddings_df,
        skipped_count=partition.skipped_count,
        options=opts,
        ref_utc=ref_utc,
    )

    if opts.persist_tables:
        _persist_visual_feature_tables(visual_sim_df, materialized_embeddings_df, config, opts.table_format)

    summary = VisualEmbeddingRunSummary(
        total_catalog_products=partition.total_products,
        embedded_new_or_changed=total_new_count,
        reused_from_cache=len(partition.unchanged_ids),
        skipped_missing_or_svg=partition.skipped_count,
        similarity_pairs_written=pairs_count,
        retrieval_engine=engine_name,
        model_name=partition.effective_model_name,
        loaded_from_csv=len(partition.csv_new_records),
    )
    return summary, materialized_embeddings_df, visual_sim_df


@click.command()
@click.option("--catalog", default=resolve_default_catalog, show_default="RECOMMENDER_CATALOG or recommender_dev")
@click.option(
    "--backend",
    default=VISUAL_EMBEDDING_DEFAULT_BACKEND,
    show_default=True,
    type=click.Choice(["siglip", "open_clip", "databricks_ai_gateway", "pillow_fallback"], case_sensitive=False),
)
@click.option("--model-name", default=VISUAL_EMBEDDING_DEFAULT_MODEL, show_default=True)
@click.option("--model-revision", default=VISUAL_EMBEDDING_DEFAULT_REVISION, show_default=True)
@click.option("--ai-gateway-endpoint", default=None, type=str)
@click.option("--volume-root-override", default=None, type=click.Path(path_type=Path))
@click.option(
    "--precomputed-csv",
    default=None,
    type=click.Path(path_type=Path),
    help="Optional path to precomputed local/Colab 1D image embeddings CSV.",
)
@click.option("--top-k", default=VISUAL_SIMILARITY_TOP_K, type=int, show_default=True)
@click.option("--ann-threshold", default=VISUAL_EMBEDDING_ANN_THRESHOLD, type=int, show_default=True)
@click.option("--batch-size", default=32, type=int, show_default=True)
def main(  # noqa: PLR0913
    catalog: str,
    backend: str,
    model_name: str,
    model_revision: str | None,
    ai_gateway_endpoint: str | None,
    volume_root_override: Path | None,
    precomputed_csv: Path | None,
    top_k: int,
    ann_threshold: int,
    batch_size: int,
) -> None:
    """Load precomputed CSV or compute SHA-256 cached 1D product image embeddings & top-K visual similarities."""
    config = RecommenderProjectConfig(
        catalog=catalog,
        visual_embedding_backend=backend,
        visual_embedding_model_name=model_name,
        visual_embedding_model_revision=model_revision or None,
        visual_ai_gateway_endpoint=ai_gateway_endpoint or None,
    )
    spark = SparkSession.getActiveSession() or SparkSession.builder.appName("compute_visual_embeddings").getOrCreate()
    logger.info(
        "Executing compute_visual_embeddings CLI for catalog '{}' (backend='{}', precomputed_csv='{}')",
        catalog,
        backend,
        precomputed_csv,
    )
    summary, _, _ = run_compute_visual_embeddings(
        spark=spark,
        config=config,
        options=VisualEmbeddingsRunOptions(
            volume_root_override=volume_root_override,
            precomputed_csv_path=precomputed_csv,
            top_k=top_k,
            ann_threshold=ann_threshold,
            batch_size=batch_size,
        ),
    )
    logger.info("Visual embeddings finished: {}", summary)
    click.echo(
        f"Visual embeddings complete: model={summary.model_name}, embedded={summary.embedded_new_or_changed}, "
        f"csv_loaded={summary.loaded_from_csv}, cached={summary.reused_from_cache}, "
        f"skipped={summary.skipped_missing_or_svg}, pairs={summary.similarity_pairs_written}, "
        f"engine={summary.retrieval_engine}"
    )


def entrypoint() -> None:
    """Safe entrypoint for Databricks python_wheel_task absorbing Click SystemExit(0)."""
    try:
        main(standalone_mode=False)
    except SystemExit as exc:
        if exc.code not in (0, None):
            raise


if __name__ == "__main__":
    main()
