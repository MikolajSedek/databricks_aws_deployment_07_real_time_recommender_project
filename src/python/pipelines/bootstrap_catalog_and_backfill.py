"""Task 1 (Click CLI): Provision UC catalog/tables, sync Volume images, and backfill 30d + 90d events."""

from __future__ import annotations

import dataclasses
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import click
from loguru import logger
from pyspark.sql import SparkSession

from src.python.modules.ingestion.catalog_generator import (
    generate_product_catalog,
    generate_user_personas,
    render_fallback_product_svg,
)
from src.python.modules.ingestion.event_simulator import HistoricalSimulationConfig, simulate_historical_events
from src.python.modules.ingestion.image_grid_slicer import render_fallback_product_webp
from src.python.modules.utils.config import RecommenderProjectConfig, resolve_default_catalog
from src.python.modules.utils.lakebase_auth import (
    DEFAULT_LAKEBASE_BRANCH_ID,
    LakebaseRoleSpec,
    ensure_lakebase_service_principal_role,
)
from src.python.modules.utils.metadata import (
    build_dim_products_schema,
    build_dim_users_schema,
    build_raw_events_schema,
    build_unity_catalog_bootstrap_ddls,
)
from src.python.modules.utils.progress import ProgressTracker, iter_with_progress
from src.python.modules.utils.spark_utils import read_optional_table

_PRODUCT_GRID_INTERNAL_KEYS: frozenset[str] = frozenset({"grid_sheet_name", "grid_row", "grid_col"})
_USER_INTERNAL_KEYS: frozenset[str] = frozenset({"exploratory_subcategories"})
DEFAULT_THUMBNAIL_SYNC_MAX_WORKERS: int = 8  # Concurrent threads for UC Volume FUSE I/O and libwebp fallback rendering


@dataclasses.dataclass(frozen=True)
class BackfillRunOptions:
    """Unity Catalog provisioning, thumbnail sync, and historical event backfill parameters."""

    catalog_s3_location: str | None = None
    ingest_service_principal_id: str | None = None
    app_service_principal_id: str | None = None
    sliced_thumbnails_dir: str | None = None
    lakebase_project_id: str | None = None
    lakebase_branch_id: str = DEFAULT_LAKEBASE_BRANCH_ID
    lookback_days: int = 30
    purchase_seed_days: int = 90
    num_users: int = 2000
    sessions_per_user: int = 12
    write_fallback_images: bool = True
    force_overwrite_raw: bool = False
    reference_time: datetime | None = None
    seed: int = 42
    thumbnail_sync_max_workers: int = DEFAULT_THUMBNAIL_SYNC_MAX_WORKERS


def _sync_single_product_thumbnail(
    product: dict[str, Any],
    volume_dir: Path,
    studio_source_dir: Path | None,
) -> tuple[int, int]:
    """Copy or synthesize WebP and SVG thumbnails for a single product SKU."""
    pid = str(product["product_id"])
    webp_target = volume_dir / f"{pid}.webp"
    svg_target = volume_dir / f"{pid}.svg"
    copied_studio = 0
    fallback_written = 0

    studio_webp = studio_source_dir / f"{pid}.webp" if studio_source_dir is not None else None
    if studio_webp is not None and studio_webp.is_file():
        if not webp_target.exists() or webp_target.stat().st_size != studio_webp.stat().st_size:
            shutil.copyfile(studio_webp, webp_target)
            copied_studio = 1
    elif not webp_target.exists():
        render_fallback_product_webp(product, webp_target)
        fallback_written = 1

    if not svg_target.exists():
        svg_target.write_text(render_fallback_product_svg(product), encoding="utf-8")

    return copied_studio, fallback_written


def _run_thumbnail_sync_tasks(
    products: list[dict[str, Any]],
    volume_dir: Path,
    studio_source_dir: Path | None,
    max_workers: int,
) -> tuple[int, int]:
    """Sync product thumbnails sequentially or via bounded ThreadPoolExecutor with main-thread progress updates."""
    if not products:
        return 0, 0

    workers = max(1, min(int(max_workers), len(products)))
    copied_studio = 0
    fallback_written = 0
    with ProgressTracker(desc="Syncing Volume product thumbnails", total=len(products), unit="img") as progress:
        if workers <= 1:
            for product in products:
                copied_delta, fallback_delta = _sync_single_product_thumbnail(product, volume_dir, studio_source_dir)
                copied_studio += copied_delta
                fallback_written += fallback_delta
                progress.update(1)
            return copied_studio, fallback_written

        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(_sync_single_product_thumbnail, product, volume_dir, studio_source_dir)
                for product in products
            ]
            try:
                for future in as_completed(futures):
                    copied_delta, fallback_delta = future.result()
                    copied_studio += copied_delta
                    fallback_written += fallback_delta
                    progress.update(1)
            except BaseException:
                for pending in futures:
                    pending.cancel()
                raise
    return copied_studio, fallback_written


def _sync_product_thumbnails_to_volume(
    *,
    products: list[dict[str, Any]],
    volume_dir: Path,
    sliced_thumbnails_dir: Path | None,
    max_workers: int = DEFAULT_THUMBNAIL_SYNC_MAX_WORKERS,
) -> tuple[int, int]:
    """Copy DAB-synced studio `.webp` thumbnails into the UC Volume and synthesize fallbacks for missing SKUs."""
    studio_source_dir: Path | None = None
    if sliced_thumbnails_dir is not None:
        if sliced_thumbnails_dir.is_dir():
            studio_source_dir = sliced_thumbnails_dir
        else:
            logger.warning(
                "Configured sliced thumbnails directory '{}' does not exist; falling back to synthesized cards.",
                sliced_thumbnails_dir,
            )

    volume_dir.mkdir(parents=True, exist_ok=True)
    return _run_thumbnail_sync_tasks(products, volume_dir, studio_source_dir, max_workers)


def _execute_unity_catalog_ddls(
    spark: SparkSession,
    config: RecommenderProjectConfig,
    options: BackfillRunOptions,
) -> None:
    """Execute Unity Catalog bootstrap DDLs and grants, tolerating pre-existing catalog/grant privilege limits."""
    ddls = build_unity_catalog_bootstrap_ddls(
        config=config,
        catalog_s3_location=options.catalog_s3_location,
        ingest_service_principal_id=options.ingest_service_principal_id,
        app_service_principal_id=options.app_service_principal_id,
    )
    for ddl in iter_with_progress(ddls, desc="Executing Unity Catalog DDLs", unit="ddl"):
        try:
            spark.sql(ddl)
        except Exception as exc:
            err_msg = str(exc)
            upper_ddl = ddl.upper()
            is_catalog_create = "CREATE CATALOG" in upper_ddl
            is_grant_stmt = upper_ddl.startswith("GRANT ")
            is_ignorable_error = "PERMISSION_DENIED" in err_msg or "already exists" in err_msg.lower()
            if is_catalog_create and is_ignorable_error:
                logger.info(
                    "Catalog {} already exists or caller lacks CREATE CATALOG metastore privilege: {}",
                    config.catalog,
                    err_msg,
                )
                continue
            if is_grant_stmt and "PERMISSION_DENIED" in err_msg:
                logger.warning(
                    "Caller lacks MANAGE privilege for Unity Catalog grant (ensure pre-granted by admin): {} | {}",
                    ddl,
                    err_msg,
                )
                continue
            raise


def _ensure_lakebase_deploy_role(options: BackfillRunOptions) -> bool:
    """Ensure the deployment Service Principal has a Lakebase Postgres OAuth role when Lakebase is configured."""
    project_id = (options.lakebase_project_id or "").strip()
    sp_id = (options.ingest_service_principal_id or "").strip()
    if not project_id or not sp_id:
        return False
    return ensure_lakebase_service_principal_role(
        LakebaseRoleSpec(
            project_id=project_id,
            branch_id=options.lakebase_branch_id,
            service_principal_id=sp_id,
        )
    )


def _materialize_dimension_tables(
    spark: SparkSession,
    config: RecommenderProjectConfig,
    now_utc: datetime,
    options: BackfillRunOptions,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate and overwrite explicit-schema `dim_products` and `dim_users` Delta tables."""
    products = generate_product_catalog(
        volume_base_path=config.product_images_volume_path,
        reference_time=now_utc,
    )
    users = generate_user_personas(num_users=options.num_users, seed=options.seed, reference_time=now_utc)

    dim_product_rows = [{k: v for k, v in p.items() if k not in _PRODUCT_GRID_INTERNAL_KEYS} for p in products]
    dim_user_rows = [{k: v for k, v in u.items() if k not in _USER_INTERNAL_KEYS} for u in users]

    products_df = spark.createDataFrame(dim_product_rows, schema=build_dim_products_schema())
    users_df = spark.createDataFrame(dim_user_rows, schema=build_dim_users_schema())
    products_df.write.format("delta").mode("overwrite").saveAsTable(config.dim_products_fqn)
    users_df.write.format("delta").mode("overwrite").saveAsTable(config.dim_users_fqn)
    logger.info(
        "Persisted {} dim_products to '{}' and {} dim_users to '{}'",
        len(dim_product_rows),
        config.dim_products_fqn,
        len(dim_user_rows),
        config.dim_users_fqn,
    )
    return products, users


def _materialize_volume_thumbnails(
    products: list[dict[str, Any]],
    config: RecommenderProjectConfig,
    options: BackfillRunOptions,
) -> tuple[int, int]:
    """Sync studio and fallback WebP/SVG thumbnails into the UC Volume when enabled and accessible."""
    if not options.write_fallback_images:
        return 0, 0

    volume_dir = Path(config.product_images_volume_path)
    if not (volume_dir.exists() or str(volume_dir).startswith("/Volumes/")):
        return 0, 0

    raw_dir = options.sliced_thumbnails_dir
    source_dir = Path(raw_dir) if raw_dir and raw_dir.strip() else None
    try:
        studio_copied, fallback_written = _sync_product_thumbnails_to_volume(
            products=products,
            volume_dir=volume_dir,
            sliced_thumbnails_dir=source_dir,
            max_workers=options.thumbnail_sync_max_workers,
        )
        logger.info(
            "Volume thumbnails synced into '{}': {} studio WebP copied, {} fallback WebP synthesized.",
            volume_dir,
            studio_copied,
            fallback_written,
        )
        return studio_copied, fallback_written
    except OSError as exc:
        logger.warning("Unable to materialize thumbnails into volume directory '{}': {}", volume_dir, exc)
        return 0, 0


def _backfill_historical_events(
    spark: SparkSession,
    config: RecommenderProjectConfig,
    users: list[dict[str, Any]],
    products: list[dict[str, Any]],
    options: BackfillRunOptions,
) -> int:
    """Guard live Zerobus bronze table against accidental truncation, simulate historical events, and persist."""
    existing_raw_df = read_optional_table(spark, config.raw_events_fqn)
    has_existing_rows = existing_raw_df is not None and existing_raw_df.limit(1).count() > 0

    if has_existing_rows and not options.force_overwrite_raw:
        raise RuntimeError(
            f"Refusing destructive overwrite on non-empty Zerobus bronze table '{config.raw_events_fqn}'. "
            "Re-run with --force-overwrite-raw only for intentional dev resets."
        )

    logger.info(
        "Simulating historical events (lookback_days={}, purchase_seed_days={}, sessions_per_user={})...",
        options.lookback_days,
        options.purchase_seed_days,
        options.sessions_per_user,
    )
    events = simulate_historical_events(
        users=users,
        products=products,
        reference_time=options.reference_time or datetime.now(UTC),
        config=HistoricalSimulationConfig(
            lookback_days=options.lookback_days,
            purchase_seed_days=options.purchase_seed_days,
            sessions_per_user=options.sessions_per_user,
            seed=options.seed,
        ),
    )
    if not events:
        return 0

    events_df = spark.createDataFrame(events, schema=build_raw_events_schema())
    write_mode = "overwrite" if options.force_overwrite_raw else "append"
    if options.force_overwrite_raw and has_existing_rows:
        logger.warning("Explicit --force-overwrite-raw set; replacing rows in '{}'.", config.raw_events_fqn)
    events_df.write.format("delta").mode(write_mode).saveAsTable(config.raw_events_fqn)
    logger.info("Saved {} simulated events to '{}' (mode={})", len(events), config.raw_events_fqn, write_mode)
    spark.sql(f"OPTIMIZE {config.raw_events_fqn}")
    logger.info("Optimized and compacted '{}'", config.raw_events_fqn)
    return len(events)


def run_bootstrap_catalog_and_backfill(
    spark: SparkSession,
    config: RecommenderProjectConfig,
    options: BackfillRunOptions | None = None,
) -> dict[str, int]:
    """Execute Unity Catalog DDL bootstrap, explicit-schema dimension loads, and non-destructive event backfill.

    Guards `bronze.raw_user_events` (a live Zerobus ingest target) against accidental truncation:
    backfill appends into an empty table and refuses to overwrite a non-empty table unless
    `force_overwrite_raw=True` is explicitly provided.
    """
    opts = options or BackfillRunOptions()
    now_utc = (opts.reference_time or datetime.now(UTC)).astimezone(UTC)
    resolved_opts = dataclasses.replace(opts, reference_time=now_utc)

    logger.info("Beginning catalog bootstrap and dimension/event population for catalog '{}'", config.catalog)
    _execute_unity_catalog_ddls(spark, config, resolved_opts)
    _ensure_lakebase_deploy_role(resolved_opts)
    products, users = _materialize_dimension_tables(spark, config, now_utc, resolved_opts)
    studio_copied, fallback_written = _materialize_volume_thumbnails(products, config, resolved_opts)
    events_count = _backfill_historical_events(spark, config, users, products, resolved_opts)
    return {
        "products_count": len(products),
        "users_count": len(users),
        "events_count": events_count,
        "studio_images_copied": studio_copied,
        "fallback_images_written": fallback_written,
    }


@click.command()
@click.option("--catalog", default=resolve_default_catalog, show_default="RECOMMENDER_CATALOG or recommender_dev")
@click.option("--catalog-s3-location", default=None, type=str)
@click.option("--ingest-service-principal-id", default=None, type=str)
@click.option("--app-service-principal-id", default=None, type=str)
@click.option(
    "--sliced-thumbnails-dir",
    default=None,
    type=str,
    help=(
        "Optional workspace/local directory containing pre-sliced 256x256 studio "
        "WebP thumbnails to sync to UC Volume."
    ),
)
@click.option("--lakebase-project-id", default=None, type=str)
@click.option("--lakebase-branch-id", default=DEFAULT_LAKEBASE_BRANCH_ID, show_default=True)
@click.option("--lookback-days", default=30, type=int, show_default=True)
@click.option("--purchase-seed-days", default=90, type=int, show_default=True)
@click.option("--sessions-per-user", default=12, type=int, show_default=True)
@click.option(
    "--force-overwrite-raw",
    is_flag=True,
    default=False,
    help="Explicitly allow overwriting a non-empty Zerobus bronze raw_user_events table (dev reset only).",
)
def main(  # noqa: PLR0913
    catalog: str,
    catalog_s3_location: str | None,
    ingest_service_principal_id: str | None,
    app_service_principal_id: str | None,
    sliced_thumbnails_dir: str | None,
    lakebase_project_id: str | None,
    lakebase_branch_id: str,
    lookback_days: int,
    purchase_seed_days: int,
    sessions_per_user: int,
    force_overwrite_raw: bool,
) -> None:
    """Bootstrap 360-SKU dim_products, 2,000-user dim_users, Volume studio thumbnails, and historical events."""
    config = RecommenderProjectConfig(catalog=catalog)
    spark = SparkSession.getActiveSession() or SparkSession.builder.appName("bootstrap_recommender").getOrCreate()
    logger.info("Executing bootstrap CLI for catalog '{}'", config.catalog)
    summary = run_bootstrap_catalog_and_backfill(
        spark=spark,
        config=config,
        options=BackfillRunOptions(
            catalog_s3_location=catalog_s3_location,
            ingest_service_principal_id=ingest_service_principal_id,
            app_service_principal_id=app_service_principal_id,
            sliced_thumbnails_dir=sliced_thumbnails_dir,
            lakebase_project_id=lakebase_project_id,
            lakebase_branch_id=lakebase_branch_id,
            lookback_days=lookback_days,
            purchase_seed_days=purchase_seed_days,
            sessions_per_user=sessions_per_user,
            force_overwrite_raw=force_overwrite_raw,
        ),
    )
    logger.info("Bootstrap complete: {}", summary)
    click.echo(f"Bootstrap complete for {config.catalog}: {summary}")


def entrypoint() -> None:
    """Safe entrypoint for Databricks python_wheel_task absorbing Click SystemExit(0)."""
    try:
        main(standalone_mode=False)
    except SystemExit as exc:
        if exc.code not in (0, None):
            raise


if __name__ == "__main__":
    main()
