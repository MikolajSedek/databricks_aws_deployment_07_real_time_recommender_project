"""Task 5 (Click CLI): Stream live realistic Markov-chain user events via Zerobus Ingest."""

from __future__ import annotations

import click
from pyspark.sql import SparkSession

from src.python.modules.ingestion.catalog_generator import generate_product_catalog, generate_user_personas
from src.python.modules.ingestion.zerobus_producer import stream_live_ecommerce_traffic
from src.python.modules.utils.config import RecommenderProjectConfig, resolve_default_catalog


@click.command()
@click.option("--catalog", default=resolve_default_catalog, show_default="RECOMMENDER_CATALOG or recommender_dev")
@click.option("--events-per-second", default=25, type=int, show_default=True)
@click.option("--duration-seconds", default=300, type=int, show_default=True)
@click.option("--mode", type=click.Choice(["zerobus", "delta-direct"]), default="zerobus", show_default=True)
@click.option("--seed", default=42, type=int, show_default=True)
def main(catalog: str, events_per_second: int, duration_seconds: int, mode: str, seed: int) -> None:
    """Publish live user traffic to bronze raw_user_events via Zerobus gRPC SDK or Delta fallback."""
    config = RecommenderProjectConfig(catalog=catalog)
    spark = SparkSession.getActiveSession()
    if mode == "delta-direct" and spark is None:
        spark = SparkSession.builder.appName("zerobus_delta_producer").getOrCreate()

    products = generate_product_catalog(volume_base_path=config.product_images_volume_path)
    users = generate_user_personas(seed=seed)

    stats = stream_live_ecommerce_traffic(
        users=users,
        products=products,
        target_table_fqn=config.raw_events_fqn,
        events_per_second=events_per_second,
        duration_seconds=duration_seconds,
        mode=mode,
        spark=spark,
        seed=seed,
    )
    click.echo(
        f"Published live traffic to {config.raw_events_fqn} (mode={stats.mode}): "
        f"enqueued={stats.enqueued_count}, acked={stats.acked_count}, errors={stats.error_count}"
    )


if __name__ == "__main__":
    main()
