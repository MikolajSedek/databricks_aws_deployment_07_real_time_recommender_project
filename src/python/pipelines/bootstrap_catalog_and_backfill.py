"""Task 1 (Click CLI): Provision UC catalog/tables, sync fallback Volume images, and backfill 30d + 90d events."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import click
from pyspark.sql import SparkSession

from src.python.modules.ingestion.catalog_generator import (
    generate_product_catalog,
    generate_user_personas,
    render_fallback_product_svg,
)
from src.python.modules.ingestion.event_simulator import simulate_historical_events
from src.python.modules.ingestion.image_grid_slicer import render_fallback_product_webp
from src.python.modules.utils.config import RecommenderProjectConfig
from src.python.modules.utils.metadata import build_unity_catalog_bootstrap_ddls


def run_bootstrap_catalog_and_backfill(
    spark: SparkSession,
    config: RecommenderProjectConfig,
    *,
    catalog_s3_location: str | None = None,
    ingest_service_principal_id: str | None = None,
    lookback_days: int = 30,
    purchase_seed_days: int = 90,
    num_users: int = 2000,
    sessions_per_user: int = 12,
    write_fallback_images: bool = True,
    seed: int = 42,
) -> dict[str, int]:
    """Execute Unity Catalog DDL bootstrap, 360-SKU/2000-user load, fallback images, and 30d+90d event backfill."""
    for ddl in build_unity_catalog_bootstrap_ddls(
        config=config,
        catalog_s3_location=catalog_s3_location,
        ingest_service_principal_id=ingest_service_principal_id,
    ):
        spark.sql(ddl)

    now_utc = datetime.now(UTC)
    products = generate_product_catalog(
        volume_base_path=config.product_images_volume_path,
        reference_time=now_utc,
    )
    users = generate_user_personas(num_users=num_users, seed=seed, reference_time=now_utc)

    # Strip helper-only grid coordinate keys before writing governed dim_products schema
    dim_product_rows: list[dict[str, Any]] = [
        {k: v for k, v in p.items() if k not in {"grid_sheet_name", "grid_row", "grid_col"}} for p in products
    ]
    dim_user_rows: list[dict[str, Any]] = [
        {k: v for k, v in u.items() if k != "exploratory_subcategories"} for u in users
    ]

    spark.createDataFrame(dim_product_rows).write.format("delta").mode("overwrite").saveAsTable(config.dim_products_fqn)
    spark.createDataFrame(dim_user_rows).write.format("delta").mode("overwrite").saveAsTable(config.dim_users_fqn)

    fallback_written = 0
    if write_fallback_images:
        volume_dir = Path(config.product_images_volume_path)
        if volume_dir.exists() or str(volume_dir).startswith("/Volumes/"):
            try:
                volume_dir.mkdir(parents=True, exist_ok=True)
                for product in products:
                    pid = str(product["product_id"])
                    webp_target = volume_dir / f"{pid}.webp"
                    svg_target = volume_dir / f"{pid}.svg"
                    if not webp_target.exists():
                        render_fallback_product_webp(product, webp_target)
                        fallback_written += 1
                    if not svg_target.exists():
                        svg_target.write_text(render_fallback_product_svg(product), encoding="utf-8")
            except OSError:
                fallback_written = 0

    events = simulate_historical_events(
        users=users,
        products=products,
        reference_time=now_utc,
        lookback_days=lookback_days,
        purchase_seed_days=purchase_seed_days,
        sessions_per_user=sessions_per_user,
        seed=seed,
    )
    if events:
        spark.createDataFrame(events).write.format("delta").mode("overwrite").saveAsTable(config.raw_events_fqn)
        spark.sql(f"OPTIMIZE {config.raw_events_fqn}")

    return {
        "products_count": len(dim_product_rows),
        "users_count": len(dim_user_rows),
        "events_count": len(events),
        "fallback_images_written": fallback_written,
    }


@click.command()
@click.option("--catalog", default="recommender_dev", show_default=True)
@click.option("--catalog-s3-location", default=None, type=str)
@click.option("--ingest-service-principal-id", default=None, type=str)
@click.option("--lookback-days", default=30, type=int, show_default=True)
@click.option("--purchase-seed-days", default=90, type=int, show_default=True)
@click.option("--sessions-per-user", default=12, type=int, show_default=True)
def main(
    catalog: str,
    catalog_s3_location: str | None,
    ingest_service_principal_id: str | None,
    lookback_days: int,
    purchase_seed_days: int,
    sessions_per_user: int,
) -> None:
    """Bootstrap 360-SKU dim_products, 2,000-user dim_users, fallback Volume images, and historical events."""
    config = RecommenderProjectConfig(catalog=catalog)
    spark = SparkSession.getActiveSession() or SparkSession.builder.appName("bootstrap_recommender").getOrCreate()
    summary = run_bootstrap_catalog_and_backfill(
        spark=spark,
        config=config,
        catalog_s3_location=catalog_s3_location,
        ingest_service_principal_id=ingest_service_principal_id,
        lookback_days=lookback_days,
        purchase_seed_days=purchase_seed_days,
        sessions_per_user=sessions_per_user,
    )
    click.echo(f"Bootstrap complete for {config.catalog}: {summary}")


if __name__ == "__main__":
    main()
