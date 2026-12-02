"""Task 5 (Click CLI): Stream live realistic Markov-chain user events via Zerobus Ingest."""

from __future__ import annotations

import click
from loguru import logger
from pyspark.sql import SparkSession

from src.python.modules.ingestion.catalog_generator import generate_product_catalog, generate_user_personas
from src.python.modules.ingestion.zerobus_producer import (
    DEFAULT_ZEROBUS_BATCH_DELAY_MS,
    DEFAULT_ZEROBUS_BATCH_SIZE,
    DEFAULT_ZEROBUS_BATCHES_PER_ROUND,
    DEFAULT_ZEROBUS_CLIENT_ID_KEY,
    DEFAULT_ZEROBUS_CLIENT_SECRET_KEY,
    DEFAULT_ZEROBUS_FLUSH_EVERY_BATCHES,
    DEFAULT_ZEROBUS_INGEST_CHUNK_SIZE,
    ZerobusBatchRunConfig,
    ZerobusClientOptions,
    ZerobusPublishStats,
    ZerobusTrafficOptions,
    stream_live_ecommerce_traffic,
)
from src.python.modules.utils.config import RecommenderProjectConfig, resolve_default_catalog


def _resolve_optional_spark(mode: str) -> SparkSession | None:
    """Return active SparkSession, creating one only when `delta-direct` fallback requires it."""
    spark = SparkSession.getActiveSession()
    if mode == "delta-direct" and spark is None:
        return SparkSession.builder.appName("zerobus_delta_producer").getOrCreate()
    return spark


def _emit_publish_summary(target_table_fqn: str, stats: ZerobusPublishStats) -> None:
    """Log and echo the final Zerobus/Delta publish telemetry summary."""
    summary = (
        f"Published live traffic to {target_table_fqn} (mode={stats.mode}): "
        f"rounds={stats.rounds_completed}, batches={stats.batches_published}, "
        f"enqueued={stats.enqueued_count}, acked={stats.acked_count}, errors={stats.error_count}"
    )
    logger.info("{}", summary)
    click.echo(summary)


@click.command()
@click.option("--catalog", default=resolve_default_catalog, show_default="RECOMMENDER_CATALOG or recommender_dev")
@click.option("--events-per-second", default=25, type=int, show_default=True)
@click.option("--duration-seconds", default=300, type=int, show_default=True)
@click.option("--num-batches", default=None, type=int, help="Total live batches to publish across all Markov rounds.")
@click.option(
    "--batches-per-round",
    default=DEFAULT_ZEROBUS_BATCHES_PER_ROUND,
    type=int,
    show_default=True,
    help="Batches per Markov-chain round before flushing and starting the next round.",
)
@click.option("--batch-size", default=DEFAULT_ZEROBUS_BATCH_SIZE, type=int, show_default=True)
@click.option("--batch-delay-ms", default=DEFAULT_ZEROBUS_BATCH_DELAY_MS, type=int, show_default=True)
@click.option("--flush-every-batches", default=DEFAULT_ZEROBUS_FLUSH_EVERY_BATCHES, type=int, show_default=True)
@click.option(
    "--ingest-chunk-size",
    default=DEFAULT_ZEROBUS_INGEST_CHUNK_SIZE,
    type=int,
    show_default=True,
    help="Events coalesced per Zerobus `ingest_records_offset` wire call when batch-delay-ms=0.",
)
@click.option("--mode", type=click.Choice(["zerobus", "delta-direct"]), default="zerobus", show_default=True)
@click.option("--zerobus-endpoint", default=None, type=str, help="Zerobus gRPC server endpoint URL.")
@click.option("--workspace-url", default=None, type=str, help="Databricks workspace URL (auto-discovered via SDK).")
@click.option("--zerobus-region", default=None, type=str, help="Cloud region for Zerobus endpoint auto-discovery.")
@click.option("--secret-scope", default=None, type=str, help="Databricks Secret Scope holding Zerobus OAuth keys.")
@click.option("--client-id-secret-key", default=DEFAULT_ZEROBUS_CLIENT_ID_KEY, show_default=True)
@click.option("--client-secret-key", default=DEFAULT_ZEROBUS_CLIENT_SECRET_KEY, show_default=True)
@click.option("--seed", default=42, type=int, show_default=True)
def main(  # noqa: PLR0913  # Click CLI option parameters
    catalog: str,
    events_per_second: int,
    duration_seconds: int,
    num_batches: int | None,
    batches_per_round: int,
    batch_size: int,
    batch_delay_ms: int,
    flush_every_batches: int,
    ingest_chunk_size: int,
    mode: str,
    zerobus_endpoint: str | None,
    workspace_url: str | None,
    zerobus_region: str | None,
    secret_scope: str | None,
    client_id_secret_key: str,
    client_secret_key: str,
    seed: int,
) -> None:
    """Publish live user traffic to bronze raw_user_events via chunked Markov rounds over Zerobus gRPC."""
    config = RecommenderProjectConfig(catalog=catalog)
    logger.info(
        "Starting Zerobus traffic producer (target={}, num_batches={}, batches_per_round={}, batch_size={}, "
        "delay_ms={}, flush_every={}, ingest_chunk={}, mode={}, secret_scope={})",
        config.raw_events_fqn,
        num_batches,
        batches_per_round,
        batch_size,
        batch_delay_ms,
        flush_every_batches,
        ingest_chunk_size,
        mode,
        secret_scope or "<env>",
    )
    products = generate_product_catalog(volume_base_path=config.product_images_volume_path)
    users = generate_user_personas(seed=seed)
    client_opts = ZerobusClientOptions(
        server_endpoint=zerobus_endpoint,
        workspace_url=workspace_url,
        zerobus_region=zerobus_region,
        secret_scope=secret_scope,
        client_id_key=client_id_secret_key,
        client_secret_key=client_secret_key,
        spark=_resolve_optional_spark(mode),
    )
    batch_run = (
        ZerobusBatchRunConfig(
            num_batches=num_batches,
            batches_per_round=batches_per_round,
            batch_size=batch_size,
            batch_delay_ms=batch_delay_ms,
            flush_every_batches=flush_every_batches,
            ingest_chunk_size=ingest_chunk_size,
            seed=seed,
        )
        if num_batches is not None and num_batches > 0
        else None
    )
    traffic_opts = ZerobusTrafficOptions(
        events_per_second=events_per_second,
        duration_seconds=duration_seconds,
        mode=mode,
        seed=seed,
        batch_run=batch_run,
        client=client_opts,
    )
    stats = stream_live_ecommerce_traffic(users, products, config.raw_events_fqn, options=traffic_opts)
    _emit_publish_summary(config.raw_events_fqn, stats)


def entrypoint() -> None:
    """Safe entrypoint for Databricks python_wheel_task absorbing Click SystemExit(0)."""
    try:
        main(standalone_mode=False)
    except SystemExit as exc:
        if exc.code not in (0, None):
            raise


if __name__ == "__main__":
    main()
