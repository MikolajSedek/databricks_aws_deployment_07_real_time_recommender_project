"""Task 2B (Click CLI): Incremental SHA-256 visual image embeddings & adaptive Exact/HNSW product similarity."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import click
import mlflow
import numpy as np
from loguru import logger
from pyspark.errors import AnalysisException
from pyspark.sql import DataFrame, SparkSession

from src.python.modules.features.visual_embeddings import (
    IMAGE_EMBEDDINGS_SCHEMA,
    VISUAL_SIMILARITY_SCHEMA,
    ImageEmbeddingEncoder,
    build_image_embeddings_df,
    build_visual_similarity_df,
    compute_visual_neighbors,
    create_image_encoder,
    embed_stale_product_images,
    identify_stale_product_images,
    merge_cached_and_new_embeddings,
)
from src.python.modules.utils.config import (
    VISUAL_EMBEDDING_ANN_THRESHOLD,
    VISUAL_EMBEDDING_DEFAULT_BACKEND,
    VISUAL_EMBEDDING_DEFAULT_MODEL,
    VISUAL_SIMILARITY_TOP_K,
    RecommenderProjectConfig,
)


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


def _read_optional_table(spark: SparkSession, table_fqn: str) -> DataFrame | None:
    """Return Spark DataFrame for `table_fqn` if registered in catalog, otherwise None."""
    try:
        if not spark.catalog.tableExists(table_fqn):
            return None
        return spark.table(table_fqn)
    except AnalysisException:
        return None


def _write_feature_table(df: DataFrame, table_fqn: str, output_format: str = "delta") -> None:
    """Persist DataFrame to Unity Catalog table using the configured table format."""
    writer = df.write.format(output_format).mode("overwrite")
    if output_format == "delta":
        writer = writer.option("overwriteSchema", "true")
    writer.saveAsTable(table_fqn)


@mlflow.trace(name="run_compute_visual_embeddings")
def run_compute_visual_embeddings(
    spark: SparkSession,
    config: RecommenderProjectConfig,
    *,
    encoder: ImageEmbeddingEncoder | None = None,
    products_df: DataFrame | None = None,
    existing_embeddings_df: DataFrame | None = None,
    volume_root_override: Path | None = None,
    top_k: int = VISUAL_SIMILARITY_TOP_K,
    ann_threshold: int = VISUAL_EMBEDDING_ANN_THRESHOLD,
    batch_size: int = 32,
    persist_tables: bool = True,
    table_format: str = "delta",
    reference_time: datetime | None = None,
) -> tuple[VisualEmbeddingRunSummary, DataFrame, DataFrame]:
    """Compute SHA-256 cached 1D product image embeddings and adaptive Exact/HNSW visual similarity tables."""
    ref_utc = (reference_time or datetime.now(UTC)).astimezone(UTC)
    resolved_encoder = encoder or create_image_encoder(
        backend=config.visual_embedding_backend,
        model_name=config.visual_embedding_model_name,
        endpoint_name=config.visual_ai_gateway_endpoint,
        batch_size=batch_size,
    )

    resolved_products_df = products_df if products_df is not None else spark.table(config.dim_products_fqn)
    resolved_existing_df = (
        existing_embeddings_df
        if existing_embeddings_df is not None
        else _read_optional_table(spark, config.image_embeddings_fqn)
    )

    with mlflow.start_span(name="detect_stale_product_images") as span:
        product_rows: list[dict[str, Any]] = [
            r.asDict(recursive=True) for r in resolved_products_df.select("product_id", "image_volume_path").collect()
        ]
        existing_hashes: dict[str, str] = {}
        if resolved_existing_df is not None:
            for row in resolved_existing_df.select("product_id", "image_sha256", "model_name").collect():
                # Invalidate cache automatically if the vision model changes
                if str(row["model_name"]) == resolved_encoder.model_name:
                    existing_hashes[str(row["product_id"])] = str(row["image_sha256"])

        stale_records, unchanged_ids = identify_stale_product_images(
            product_rows=product_rows,
            existing_hashes=existing_hashes,
            volume_root_override=volume_root_override,
        )
        skipped_count = len(product_rows) - len(stale_records) - len(unchanged_ids)
        span.set_outputs(
            {
                "total_products": len(product_rows),
                "stale_count": len(stale_records),
                "cached_count": len(unchanged_ids),
                "skipped_missing_or_svg": skipped_count,
            }
        )

    with mlflow.start_span(name="embed_stale_images") as span:
        new_records = embed_stale_product_images(
            stale_records=stale_records,
            encoder=resolved_encoder,
            embedded_at=ref_utc,
        )
        new_embeddings_df = build_image_embeddings_df(spark, new_records)
        merged_embeddings_df = merge_cached_and_new_embeddings(
            existing_df=resolved_existing_df,
            new_df=new_embeddings_df,
            unchanged_product_ids=unchanged_ids,
        )
        span.set_outputs({"newly_embedded": len(new_records)})

    with mlflow.start_span(name="compute_adaptive_visual_similarity") as span:
        embedded_rows = [
            r.asDict(recursive=True)
            for r in merged_embeddings_df.select("product_id", "embedding").orderBy("product_id").collect()
        ]
        if len(embedded_rows) >= 2:
            product_ids = [str(r["product_id"]) for r in embedded_rows]
            matrix = np.asarray([list(r["embedding"]) for r in embedded_rows], dtype=np.float32)
            pairs = compute_visual_neighbors(
                product_ids=product_ids,
                embeddings=matrix,
                top_k=top_k,
                ann_threshold=ann_threshold,
            )
            engine_name = pairs[0].retrieval_engine if pairs else "none"
            visual_sim_df = build_visual_similarity_df(spark, pairs, computed_at=ref_utc)
        else:
            logger.warning(
                "Fewer than 2 raster product images found ({} embedded, {} skipped/SVG); "
                "materializing empty visual similarity table until Gemini 3x3 WebP grids are uploaded.",
                len(embedded_rows),
                skipped_count,
            )
            pairs = []
            engine_name = "none"
            visual_sim_df = spark.createDataFrame([], schema=VISUAL_SIMILARITY_SCHEMA)
            if not embedded_rows:
                merged_embeddings_df = spark.createDataFrame([], schema=IMAGE_EMBEDDINGS_SCHEMA)

        span.set_outputs({"pairs_computed": len(pairs), "retrieval_engine": engine_name})

    if persist_tables:
        _write_feature_table(merged_embeddings_df, config.image_embeddings_fqn, output_format=table_format)
        _write_feature_table(visual_sim_df, config.visual_similarity_fqn, output_format=table_format)

    summary = VisualEmbeddingRunSummary(
        total_catalog_products=len(product_rows),
        embedded_new_or_changed=len(new_records),
        reused_from_cache=len(unchanged_ids),
        skipped_missing_or_svg=skipped_count,
        similarity_pairs_written=len(pairs),
        retrieval_engine=engine_name,
        model_name=resolved_encoder.model_name,
    )
    return summary, merged_embeddings_df, visual_sim_df


@click.command()
@click.option("--catalog", default="recommender_dev", show_default=True)
@click.option(
    "--backend",
    default=VISUAL_EMBEDDING_DEFAULT_BACKEND,
    show_default=True,
    type=click.Choice(["siglip", "open_clip", "databricks_ai_gateway", "pillow_fallback"], case_sensitive=False),
)
@click.option("--model-name", default=VISUAL_EMBEDDING_DEFAULT_MODEL, show_default=True)
@click.option("--ai-gateway-endpoint", default=None, type=str)
@click.option("--volume-root-override", default=None, type=click.Path(path_type=Path))
@click.option("--top-k", default=VISUAL_SIMILARITY_TOP_K, type=int, show_default=True)
@click.option("--ann-threshold", default=VISUAL_EMBEDDING_ANN_THRESHOLD, type=int, show_default=True)
@click.option("--batch-size", default=32, type=int, show_default=True)
def main(
    catalog: str,
    backend: str,
    model_name: str,
    ai_gateway_endpoint: str | None,
    volume_root_override: Path | None,
    top_k: int,
    ann_threshold: int,
    batch_size: int,
) -> None:
    """Compute SHA-256 cached 1D product image embeddings and top-K visual similarities into Unity Catalog."""
    config = RecommenderProjectConfig(
        catalog=catalog,
        visual_embedding_backend=backend,
        visual_embedding_model_name=model_name,
        visual_ai_gateway_endpoint=ai_gateway_endpoint or None,
    )
    spark = SparkSession.getActiveSession() or SparkSession.builder.appName("compute_visual_embeddings").getOrCreate()
    summary, _, _ = run_compute_visual_embeddings(
        spark=spark,
        config=config,
        volume_root_override=volume_root_override,
        top_k=top_k,
        ann_threshold=ann_threshold,
        batch_size=batch_size,
    )
    click.echo(
        f"Visual embeddings complete: model={summary.model_name}, embedded={summary.embedded_new_or_changed}, "
        f"cached={summary.reused_from_cache}, skipped={summary.skipped_missing_or_svg}, "
        f"pairs={summary.similarity_pairs_written}, engine={summary.retrieval_engine}"
    )


if __name__ == "__main__":
    main()
