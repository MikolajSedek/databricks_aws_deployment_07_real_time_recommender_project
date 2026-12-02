"""Task 3 (Click CLI): Compute similarities/bestsellers, train LGBMRanker @Champion, and warm-seed Lakebase."""

from __future__ import annotations

import dataclasses
import json
import os
from datetime import UTC, datetime
from typing import Any, cast

import click
from loguru import logger
from pyspark.sql import DataFrame, SparkSession

from src.python.modules.features.similarity_engineering import (
    CandidateAuxiliaryTables,
    ProductCandidateConfig,
    build_category_subcategory_bestsellers,
    build_product_to_product_candidates,
    build_subcategory_and_category_similarities,
    pack_product_to_product_top30,
    score_events_with_points_and_decay,
)
from src.python.modules.streaming.carousel_cascade import (
    CarouselExclusionSets,
    CarouselLookupTables,
    CarouselSnapshotContext,
    build_fallback_lookups_from_rows,
    build_top_10_carousel,
)
from src.python.modules.streaming.lakebase_sink import (
    DEFAULT_LAKEBASE_DATABASE,
    LakebaseConnectionSpec,
    LakebaseSyncOptions,
    seed_lakebase_initial_state,
    sync_dimensions_to_lakebase,
)
from src.python.modules.training.lgbm_similarity_experiment import (
    RankerExperimentFolds,
    RankerExperimentOptions,
    RankerTrainingOutcome,
    run_lgbm_similarity_ranker_experiment,
    score_candidates_with_champion_ranker,
)
from src.python.modules.training.ranker_datasets import build_disjoint_ranking_folds
from src.python.modules.utils.config import CAROUSEL_SIZE, RecommenderProjectConfig, resolve_default_catalog
from src.python.modules.utils.lakebase_auth import (
    DEFAULT_LAKEBASE_BRANCH_ID,
    DEFAULT_LAKEBASE_ENDPOINT_ID,
    LakebaseTokenProvider,
    ensure_active_sp_lakebase_role,
    resolve_lakebase_host,
)
from src.python.modules.utils.progress import iter_with_progress
from src.python.modules.utils.spark_utils import read_optional_table

__all__ = [
    "TrainRankerPipelineOptions",
    "build_fallback_lookups_from_rows",
    "build_p2p_candidates_lookup",
    "build_warm_seed_snapshots",
    "main",
    "run_train_similarity_and_ranker",
]

_STAGE1_CANDIDATE_TOP_K: int = 50
_PACKED_P2P_TOP_K: int = 30


@dataclasses.dataclass(frozen=True)
class TrainRankerPipelineOptions:
    """Optuna HPO budget, reference timestamp, and optional Lakebase warm-seeding target."""

    n_trials: int = 20
    spark_parallelism: int = 4
    reference_time: datetime | None = None
    lakebase_host: str | None = None
    lakebase_database: str = DEFAULT_LAKEBASE_DATABASE
    lakebase_project_id: str | None = None
    lakebase_branch_id: str = DEFAULT_LAKEBASE_BRANCH_ID
    lakebase_endpoint_id: str = DEFAULT_LAKEBASE_ENDPOINT_ID


@dataclasses.dataclass(frozen=True)
class _TrainingInputBundle:
    """Loaded Silver events, product catalog, and optional visual similarity DataFrames."""

    silver_events_df: DataFrame
    products_df: DataFrame
    visual_sim_df: DataFrame | None
    visual_pairs_available: int


@dataclasses.dataclass(frozen=True)
class _MaterializedFeatureTables:
    """Persisted batch similarity and bestseller Spark DataFrames used for Lakebase warm-seeding."""

    bestsellers_df: DataFrame
    subcat_sim_df: DataFrame
    cat_sim_df: DataFrame
    p2p_packed_df: DataFrame


def build_p2p_candidates_lookup(p2p_packed_rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Convert packed top-30 P2P candidate rows into an anchor-keyed lookup dictionary."""
    return {
        str(row["anchor_product_id"]): [dict(c) for c in list(row.get("top_30_candidates") or [])]
        for row in p2p_packed_rows
    }


def _build_single_user_seed_snapshot(
    seed_row: dict[str, Any],
    lookups: CarouselLookupTables,
    fallback_ts_ms: int,
) -> dict[str, Any]:
    """Compute an initial carousel_version=1 Lakebase snapshot dictionary for one user seed row."""
    recent_raw = seed_row.get("recent_events_20_json") or "[]"
    recent_events: list[dict[str, Any]] = json.loads(recent_raw) if isinstance(recent_raw, str) else list(recent_raw)
    recent_events.sort(key=lambda e: int(e.get("event_timestamp_ms", 0)), reverse=True)

    exclusions = CarouselExclusionSets(
        excluded_30m=set(),
        excluded_cart_wishlist={str(p) for p in list(seed_row.get("active_cart_wishlist_product_ids") or [])},
        excluded_90d_purchased={str(p) for p in list(seed_row.get("purchased_90d_product_ids") or [])},
    )
    carousel = build_top_10_carousel(
        recent_events=recent_events,
        lookups=lookups,
        exclusions=exclusions,
        snapshot=CarouselSnapshotContext(carousel_size=CAROUSEL_SIZE),
    )
    return {
        "user_id": str(seed_row["user_id"]),
        "carousel_version": carousel.carousel_version,
        "last_trigger_event_id": recent_events[0]["event_id"] if recent_events else None,
        "updated_at_ms": int(seed_row.get("seed_ts_ms") or fallback_ts_ms),
        "excluded_counts_json": json.dumps(carousel.excluded_counts),
        "top_10_carousel_json": json.dumps(list(carousel.items)),
        "recent_events_20_json": json.dumps(recent_events),
    }


def build_warm_seed_snapshots(
    user_seed_rows: list[dict[str, Any]],
    lookups: CarouselLookupTables,
    *,
    reference_time: datetime | None = None,
) -> list[dict[str, Any]]:
    """Compute initial carousel_version=1 snapshots for all 2,000 users from 30d/90d history."""
    fallback_ts_ms = int((reference_time or datetime.now(UTC)).timestamp() * 1000)
    return [
        _build_single_user_seed_snapshot(seed_row, lookups, fallback_ts_ms)
        for seed_row in iter_with_progress(user_seed_rows, desc="Building user warm-seed carousels", unit="user")
    ]


def _materialize_similarity_feature_tables(
    config: RecommenderProjectConfig,
    inputs: _TrainingInputBundle,
    model_uri: str,
    ref_utc: datetime,
) -> _MaterializedFeatureTables:
    """Compute full-window similarities/bestsellers, score P2P candidates with Champion ranker, and persist tables."""
    logger.info("Scoring full historical interaction window and deriving similarity matrices...")
    scored_full = score_events_with_points_and_decay(inputs.silver_events_df, reference_time=ref_utc)
    bestsellers_df = build_category_subcategory_bestsellers(scored_full, inputs.products_df)
    subcat_sim_df, cat_sim_df = build_subcategory_and_category_similarities(scored_full, inputs.products_df)
    stage1_candidates_df = build_product_to_product_candidates(
        scored_events_df=scored_full,
        products_df=inputs.products_df,
        aux_tables=CandidateAuxiliaryTables(
            bestsellers_df=bestsellers_df,
            subcat_sim_df=subcat_sim_df,
            visual_sim_df=inputs.visual_sim_df,
        ),
        config=ProductCandidateConfig(top_k_candidates=_STAGE1_CANDIDATE_TOP_K),
    )

    logger.info("Ranking stage-1 candidate pairs with Champion ranker '{}'...", model_uri)
    p2p_ranked_df = score_candidates_with_champion_ranker(
        stage1_candidates_df, model_uri=model_uri, top_k=_PACKED_P2P_TOP_K
    )
    if not hasattr(p2p_ranked_df, "write"):
        raise TypeError("Expected Spark DataFrame from score_candidates_with_champion_ranker.")
    spark_p2p_ranked_df = cast(DataFrame, p2p_ranked_df)
    p2p_packed_df = pack_product_to_product_top30(spark_p2p_ranked_df, top_k=_PACKED_P2P_TOP_K)

    logger.info("Persisting governed similarity and bestseller feature tables...")
    tables_to_persist = (
        (bestsellers_df, config.bestsellers_table),
        (subcat_sim_df, config.subcat_similarity_table),
        (cat_sim_df, config.cat_similarity_table),
        (spark_p2p_ranked_df, config.p2p_similarity_table),
        (p2p_packed_df, config.p2p_packed_table),
    )
    for df, table_name in tables_to_persist:
        df.write.format("delta").mode("overwrite").saveAsTable(config.table_fqn(config.feature_schema, table_name))
    logger.info("Feature tables persisted to '{}.*'", config.feature_schema)
    return _MaterializedFeatureTables(
        bestsellers_df=bestsellers_df,
        subcat_sim_df=subcat_sim_df,
        cat_sim_df=cat_sim_df,
        p2p_packed_df=p2p_packed_df,
    )


def _collect_dict_rows(df: DataFrame) -> list[dict[str, Any]]:
    """Collect a bounded Spark DataFrame into driver-side recursive dictionaries."""
    return [row.asDict(recursive=True) for row in df.collect()]


def _ensure_active_sp_lakebase_role(options: TrainRankerPipelineOptions) -> None:
    """Idempotently ensure the active Service Principal has a Lakebase Postgres role prior to warm-seeding."""
    ensure_active_sp_lakebase_role(
        project_id=options.lakebase_project_id,
        branch_id=options.lakebase_branch_id,
    )


def _warm_seed_lakebase_if_configured(
    spark: SparkSession,
    config: RecommenderProjectConfig,
    products_df: DataFrame,
    tables: _MaterializedFeatureTables,
    options: TrainRankerPipelineOptions,
) -> None:
    """Warm-seed Lakebase Postgres serving snapshots and sync online dimensions when a host is configured."""
    resolved_pg_host = (options.lakebase_host or os.environ.get("PGHOST", "")).strip()
    if not resolved_pg_host:
        logger.info("No Lakebase host provided; skipping Postgres initial state warm-seed.")
        return

    logger.info("Beginning Lakebase warm-seeding and dimension sync on host '{}'...", resolved_pg_host)
    _ensure_active_sp_lakebase_role(options)
    conn_spec = LakebaseConnectionSpec(
        lakebase_host=resolved_pg_host,
        database_name=options.lakebase_database,
        token_provider=LakebaseTokenProvider(
            project_id=options.lakebase_project_id,
            branch_id=options.lakebase_branch_id,
            endpoint_id=options.lakebase_endpoint_id,
        ),
    )
    seed_rows = _collect_dict_rows(spark.table(config.table_fqn(config.silver_schema, config.initial_state_seed_view)))
    subcat_lookup, cat_lookup, bs_lookup = build_fallback_lookups_from_rows(
        _collect_dict_rows(tables.subcat_sim_df),
        _collect_dict_rows(tables.cat_sim_df),
        _collect_dict_rows(tables.bestsellers_df),
    )
    lookups = CarouselLookupTables(
        p2p_candidates=build_p2p_candidates_lookup(_collect_dict_rows(tables.p2p_packed_df)),
        subcat_sim_lookup=subcat_lookup,
        cat_sim_lookup=cat_lookup,
        bestsellers_lookup=bs_lookup,
    )
    snapshots = build_warm_seed_snapshots(seed_rows, lookups, reference_time=options.reference_time)
    logger.info("Warm-seeding {} user snapshots into Lakebase Postgres...", len(snapshots))
    seed_lakebase_initial_state(initial_snapshots=snapshots, conn_spec=conn_spec)
    sync_dimensions_to_lakebase(
        dim_users_rows=_collect_dict_rows(spark.table(config.dim_users_fqn)),
        dim_products_rows=_collect_dict_rows(products_df),
        conn_spec=conn_spec,
        options=LakebaseSyncOptions(ensure_schema=False),
    )
    logger.info("Lakebase Postgres warm-seeding and online dimension sync completed.")


def _load_ranker_training_inputs(
    spark: SparkSession,
    config: RecommenderProjectConfig,
) -> _TrainingInputBundle:
    """Load cleaned silver events, product dimensions, and optional visual similarity table."""
    silver_events_fqn = config.table_fqn(config.silver_schema, config.silver_events_table)
    silver_events_df = spark.table(silver_events_fqn)
    products_df = spark.table(config.dim_products_fqn)
    visual_sim_df = read_optional_table(spark, config.visual_similarity_fqn)
    visual_pairs_available = int(visual_sim_df.count()) if visual_sim_df is not None else 0
    logger.info(
        "Loaded inputs: silver_events='{}', products='{}', visual_sim_pairs={}",
        silver_events_fqn,
        config.dim_products_fqn,
        visual_pairs_available,
    )
    return _TrainingInputBundle(
        silver_events_df=silver_events_df,
        products_df=products_df,
        visual_sim_df=visual_sim_df,
        visual_pairs_available=visual_pairs_available,
    )


def _build_folds_and_run_ranker_experiment(
    spark: SparkSession,
    config: RecommenderProjectConfig,
    inputs: _TrainingInputBundle,
    options: TrainRankerPipelineOptions,
) -> RankerTrainingOutcome:
    """Construct disjoint temporal ranking folds and run MLflow 3 Optuna LGBMRanker training."""
    ref_utc = options.reference_time or datetime.now(UTC)
    logger.info("Building disjoint temporal ranking folds (train/val/test)...")
    train_fold, val_fold, test_fold = build_disjoint_ranking_folds(
        silver_events_df=inputs.silver_events_df,
        products_df=inputs.products_df,
        reference_time=ref_utc,
        visual_sim_df=inputs.visual_sim_df,
    )
    logger.info(
        "Folds created: train_pairs={}, val_pairs={}, test_pairs={}",
        len(train_fold.features_df),
        len(val_fold.features_df),
        len(test_fold.features_df),
    )
    logger.info(
        "Running MLflow 3 LGBMRanker experiment with Optuna (n_trials={}, parallelism={})...",
        options.n_trials,
        options.spark_parallelism,
    )
    outcome = run_lgbm_similarity_ranker_experiment(
        spark=spark,
        config=config,
        folds=RankerExperimentFolds(train_fold=train_fold, val_fold=val_fold, test_fold=test_fold),
        options=RankerExperimentOptions(
            n_trials=options.n_trials,
            spark_parallelism=options.spark_parallelism,
            visual_pairs_available=inputs.visual_pairs_available,
        ),
    )
    logger.info(
        "MLflow experiment complete: model_version={}, alias=@{}, test_ndcg@10={:.4f}, test_map@10={:.4f}",
        outcome.model_version,
        outcome.promoted_alias,
        outcome.test_ndcg_at_10,
        outcome.test_map_at_10,
    )
    return outcome


def run_train_similarity_and_ranker(
    spark: SparkSession,
    config: RecommenderProjectConfig,
    options: TrainRankerPipelineOptions | None = None,
) -> RankerTrainingOutcome:
    """Execute batch similarity engineering, MLflow 3 LGBMRanker HPO/governance, and optional Lakebase warm-seed."""
    opts = options or TrainRankerPipelineOptions()
    ref_utc = opts.reference_time or datetime.now(UTC)
    resolved_opts = dataclasses.replace(opts, reference_time=ref_utc)
    logger.info("Starting similarity engineering and LGBMRanker workflow for catalog '{}'...", config.catalog)

    inputs = _load_ranker_training_inputs(spark, config)
    outcome = _build_folds_and_run_ranker_experiment(spark, config, inputs, resolved_opts)

    model_uri = f"models:/{config.ranker_model_fqn}@{outcome.promoted_alias}"
    tables = _materialize_similarity_feature_tables(config, inputs, model_uri, ref_utc)
    _warm_seed_lakebase_if_configured(spark, config, inputs.products_df, tables, resolved_opts)
    return outcome


@click.command()
@click.option("--catalog", default=resolve_default_catalog, show_default="RECOMMENDER_CATALOG or recommender_dev")
@click.option("--experiment-path", default="/Shared/realtime_recommender/lgbm_product_similarity_ranker")
@click.option("--trace-warehouse-id", default=None, type=str)
@click.option("--n-trials", default=20, type=int, show_default=True)
@click.option("--spark-parallelism", default=4, type=int, show_default=True)
@click.option("--lakebase-host", default=None, type=str)
@click.option("--lakebase-project-id", default=None, type=str)
@click.option("--lakebase-branch-id", default=DEFAULT_LAKEBASE_BRANCH_ID, show_default=True)
@click.option("--lakebase-endpoint-id", default=DEFAULT_LAKEBASE_ENDPOINT_ID, show_default=True)
@click.option("--lakebase-database", default=DEFAULT_LAKEBASE_DATABASE, show_default=True)
def main(  # noqa: PLR0913
    catalog: str,
    experiment_path: str,
    trace_warehouse_id: str | None,
    n_trials: int,
    spark_parallelism: int,
    lakebase_host: str | None = None,
    lakebase_project_id: str | None = None,
    lakebase_branch_id: str = DEFAULT_LAKEBASE_BRANCH_ID,
    lakebase_endpoint_id: str = DEFAULT_LAKEBASE_ENDPOINT_ID,
    lakebase_database: str = DEFAULT_LAKEBASE_DATABASE,
) -> None:
    """Run batch similarity engineering, MLflow 3 LGBMRanker HPO/governance, and 2,000-user Lakebase warm-seed."""
    config = RecommenderProjectConfig(
        catalog=catalog,
        ranker_experiment_path=experiment_path,
        trace_sql_warehouse_id=trace_warehouse_id,
    )
    spark = SparkSession.getActiveSession() or SparkSession.builder.appName("train_similarity_ranker").getOrCreate()
    resolved_host = (
        resolve_lakebase_host(
            lakebase_host=lakebase_host,
            project_id=lakebase_project_id,
            branch_id=lakebase_branch_id,
        )
        or None
    )
    logger.info("Executing train_similarity_and_ranker CLI for catalog '{}'...", catalog)
    outcome = run_train_similarity_and_ranker(
        spark=spark,
        config=config,
        options=TrainRankerPipelineOptions(
            n_trials=n_trials,
            spark_parallelism=spark_parallelism,
            lakebase_host=resolved_host,
            lakebase_database=lakebase_database,
            lakebase_project_id=lakebase_project_id,
            lakebase_branch_id=lakebase_branch_id,
            lakebase_endpoint_id=lakebase_endpoint_id,
        ),
    )
    logger.info("Training complete: version={}, alias=@{}", outcome.model_version, outcome.promoted_alias)
    click.echo(
        f"Training complete: version={outcome.model_version}, alias=@{outcome.promoted_alias}, "
        f"test_ndcg@10={outcome.test_ndcg_at_10:.4f}, test_map@10={outcome.test_map_at_10:.4f}"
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
