"""Task 3 (Click CLI): Compute similarities/bestsellers, train LGBMRanker @Champion, and warm-seed Lakebase."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from typing import Any

import click
from pyspark.errors import AnalysisException
from pyspark.sql import DataFrame, SparkSession

from src.python.modules.features.similarity_engineering import (
    build_category_subcategory_bestsellers,
    build_product_to_product_candidates,
    build_subcategory_and_category_similarities,
    pack_product_to_product_top30,
    score_events_with_points_and_decay,
)
from src.python.modules.streaming.carousel_cascade import build_top_10_carousel
from src.python.modules.streaming.lakebase_sink import seed_lakebase_initial_state
from src.python.modules.training.lgbm_similarity_experiment import (
    RankerTrainingOutcome,
    run_lgbm_similarity_ranker_experiment,
    score_candidates_with_champion_ranker,
)
from src.python.modules.training.ranker_datasets import build_disjoint_ranking_folds
from src.python.modules.utils.config import CAROUSEL_SIZE, RecommenderProjectConfig
from src.python.modules.utils.lakebase_auth import LakebaseTokenProvider


def build_fallback_lookups_from_rows(
    subcat_rows: list[dict[str, Any]],
    cat_rows: list[dict[str, Any]],
    bestseller_rows: list[dict[str, Any]],
) -> tuple[
    dict[str, list[tuple[str, float]]],
    dict[str, list[tuple[str, float]]],
    dict[str, list[dict[str, Any]]],
]:
    """Convert similarity and bestseller rows into compact in-memory lookup dictionaries for cascade serving."""
    subcat_lookup: dict[str, list[tuple[str, float]]] = {}
    for row in sorted(subcat_rows, key=lambda r: int(r.get("rank_order", 999))):
        subcat_lookup.setdefault(str(row["anchor_subcategory"]), []).append(
            (str(row["candidate_subcategory"]), float(row["similarity_score"]))
        )

    cat_lookup: dict[str, list[tuple[str, float]]] = {}
    for row in sorted(cat_rows, key=lambda r: int(r.get("rank_order", 999))):
        cat_lookup.setdefault(str(row["anchor_category"]), []).append(
            (str(row["candidate_category"]), float(row["similarity_score"]))
        )

    bestsellers_lookup: dict[str, list[dict[str, Any]]] = {"__GLOBAL__": []}
    for row in sorted(bestseller_rows, key=lambda r: (-float(r.get("bestseller_score", 0.0)), str(r["product_id"]))):
        bestsellers_lookup.setdefault(f"subcat:{row['subcategory']}", []).append(row)
        bestsellers_lookup.setdefault(f"cat:{row['category']}", []).append(row)
        demo_key = f"demo:{row.get('target_gender', 'UNISEX')}|{row.get('target_age_group', 'ALL_ADULT')}"
        bestsellers_lookup.setdefault(demo_key, []).append(row)
        bestsellers_lookup["__GLOBAL__"].append(row)

    return subcat_lookup, cat_lookup, bestsellers_lookup


def build_warm_seed_snapshots(
    user_seed_rows: list[dict[str, Any]],
    p2p_packed_rows: list[dict[str, Any]],
    subcat_sim_lookup: dict[str, list[tuple[str, float]]],
    cat_sim_lookup: dict[str, list[tuple[str, float]]],
    bestsellers_lookup: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Compute initial carousel_version=1 snapshots for all 2,000 users from 30d/90d history."""
    p2p_map: dict[str, list[dict[str, Any]]] = {
        str(row["anchor_product_id"]): [dict(c) for c in list(row.get("top_30_candidates") or [])]
        for row in p2p_packed_rows
    }

    snapshots: list[dict[str, Any]] = []
    for seed_row in user_seed_rows:
        user_id = str(seed_row["user_id"])
        recent_raw = seed_row.get("recent_events_20_json") or "[]"
        recent_events: list[dict[str, Any]] = (
            json.loads(recent_raw) if isinstance(recent_raw, str) else list(recent_raw)
        )
        recent_events.sort(key=lambda e: int(e.get("event_timestamp_ms", 0)), reverse=True)

        excluded_cart_wl = {str(p) for p in list(seed_row.get("active_cart_wishlist_product_ids") or [])}
        excluded_90d = {str(p) for p in list(seed_row.get("purchased_90d_product_ids") or [])}

        carousel = build_top_10_carousel(
            recent_events=recent_events,
            p2p_candidates=p2p_map,
            subcat_sim_lookup=subcat_sim_lookup,
            cat_sim_lookup=cat_sim_lookup,
            bestsellers_lookup=bestsellers_lookup,
            excluded_30m=set(),
            excluded_cart_wishlist=excluded_cart_wl,
            excluded_90d_purchased=excluded_90d,
            previous_rank_map={},
            previous_version=0,
            carousel_size=CAROUSEL_SIZE,
        )
        snapshots.append(
            {
                "user_id": user_id,
                "carousel_version": carousel.carousel_version,
                "last_trigger_event_id": recent_events[0]["event_id"] if recent_events else None,
                "updated_at_ms": int(seed_row.get("seed_ts_ms") or int(datetime.now(UTC).timestamp() * 1000)),
                "excluded_counts_json": json.dumps(carousel.excluded_counts),
                "top_10_carousel_json": json.dumps(list(carousel.items)),
                "recent_events_20_json": json.dumps(recent_events),
            }
        )
    return snapshots


def _read_optional_table(spark: SparkSession, table_fqn: str) -> DataFrame | None:
    """Return Spark DataFrame for `table_fqn` if registered in catalog, otherwise None."""
    try:
        if not spark.catalog.tableExists(table_fqn):
            return None
        return spark.table(table_fqn)
    except AnalysisException:
        return None


def run_train_similarity_and_ranker(
    spark: SparkSession,
    config: RecommenderProjectConfig,
    *,
    n_trials: int = 20,
    spark_parallelism: int = 4,
    reference_time: datetime | None = None,
    lakebase_host: str | None = None,
    lakebase_database: str = "databricks_postgres",
) -> RankerTrainingOutcome:
    """Execute batch similarity engineering, MLflow 3 LGBMRanker HPO/governance, and optional Lakebase warm-seed."""
    ref_utc = reference_time or datetime.now(UTC)
    silver_events_df = spark.table(config.table_fqn(config.silver_schema, config.silver_events_table))
    products_df = spark.table(config.dim_products_fqn)
    visual_sim_df: DataFrame | None = _read_optional_table(spark, config.visual_similarity_fqn)

    # 1. Disjoint sliding temporal folds (including leakage-free visual_cosine_sim) & LGBMRanker training
    train_fold, val_fold, test_fold = build_disjoint_ranking_folds(
        silver_events_df=silver_events_df,
        products_df=products_df,
        reference_time=ref_utc,
        visual_sim_df=visual_sim_df,
    )
    outcome = run_lgbm_similarity_ranker_experiment(
        spark=spark,
        config=config,
        train_fold=train_fold,
        val_fold=val_fold,
        test_fold=test_fold,
        n_trials=n_trials,
        spark_parallelism=spark_parallelism,
    )

    # 2. Materialize full-window similarity & bestseller tables using @Champion (or newly trained version)
    scored_full = score_events_with_points_and_decay(silver_events_df, reference_time=ref_utc)
    bestsellers_df = build_category_subcategory_bestsellers(scored_full, products_df)
    subcat_sim_df, cat_sim_df = build_subcategory_and_category_similarities(scored_full, products_df)
    stage1_candidates_df = build_product_to_product_candidates(
        scored_events_df=scored_full,
        products_df=products_df,
        bestsellers_df=bestsellers_df,
        subcat_sim_df=subcat_sim_df,
        visual_sim_df=visual_sim_df,
        top_k_candidates=50,
    )

    model_uri = f"models:/{config.ranker_model_fqn}@{outcome.promoted_alias}"
    p2p_ranked_df = score_candidates_with_champion_ranker(stage1_candidates_df, model_uri=model_uri, top_k=30)
    if not isinstance(p2p_ranked_df, DataFrame):
        raise TypeError("Expected Spark DataFrame from score_candidates_with_champion_ranker.")
    p2p_packed_df = pack_product_to_product_top30(p2p_ranked_df, top_k=30)

    bestsellers_df.write.format("delta").mode("overwrite").saveAsTable(
        config.table_fqn(config.feature_schema, config.bestsellers_table)
    )
    subcat_sim_df.write.format("delta").mode("overwrite").saveAsTable(
        config.table_fqn(config.feature_schema, config.subcat_similarity_table)
    )
    cat_sim_df.write.format("delta").mode("overwrite").saveAsTable(
        config.table_fqn(config.feature_schema, config.cat_similarity_table)
    )
    p2p_ranked_df.write.format("delta").mode("overwrite").saveAsTable(
        config.table_fqn(config.feature_schema, config.p2p_similarity_table)
    )
    p2p_packed_df.write.format("delta").mode("overwrite").saveAsTable(
        config.table_fqn(config.feature_schema, config.p2p_packed_table)
    )

    # 3. Day-zero warm-seeding of Lakebase Postgres for all 2,000 users when PGHOST is provided
    resolved_pg_host = lakebase_host or os.environ.get("PGHOST")
    if resolved_pg_host:
        seed_rows = [
            r.asDict(recursive=True)
            for r in spark.table(config.table_fqn(config.silver_schema, config.initial_state_seed_view)).collect()
        ]
        packed_rows = [r.asDict(recursive=True) for r in p2p_packed_df.collect()]
        subcat_rows = [r.asDict(recursive=True) for r in subcat_sim_df.collect()]
        cat_rows = [r.asDict(recursive=True) for r in cat_sim_df.collect()]
        bs_rows = [r.asDict(recursive=True) for r in bestsellers_df.collect()]

        subcat_lookup, cat_lookup, bs_lookup = build_fallback_lookups_from_rows(subcat_rows, cat_rows, bs_rows)
        snapshots = build_warm_seed_snapshots(seed_rows, packed_rows, subcat_lookup, cat_lookup, bs_lookup)
        seed_lakebase_initial_state(
            initial_snapshots=snapshots,
            lakebase_host=resolved_pg_host,
            database_name=lakebase_database,
            token_provider=LakebaseTokenProvider(),
        )

    return outcome


@click.command()
@click.option("--catalog", default="recommender_dev", show_default=True)
@click.option("--experiment-path", default="/Shared/realtime_recommender/lgbm_product_similarity_ranker")
@click.option("--trace-warehouse-id", default=None, type=str)
@click.option("--n-trials", default=20, type=int, show_default=True)
@click.option("--spark-parallelism", default=4, type=int, show_default=True)
def main(
    catalog: str,
    experiment_path: str,
    trace_warehouse_id: str | None,
    n_trials: int,
    spark_parallelism: int,
) -> None:
    """Run batch similarity engineering, MLflow 3 LGBMRanker HPO/governance, and 2,000-user Lakebase warm-seed."""
    config = RecommenderProjectConfig(
        catalog=catalog,
        ranker_experiment_path=experiment_path,
        trace_sql_warehouse_id=trace_warehouse_id,
    )
    spark = SparkSession.getActiveSession() or SparkSession.builder.appName("train_similarity_ranker").getOrCreate()
    outcome = run_train_similarity_and_ranker(
        spark=spark,
        config=config,
        n_trials=n_trials,
        spark_parallelism=spark_parallelism,
    )
    click.echo(
        f"Training complete: version={outcome.model_version}, alias=@{outcome.promoted_alias}, "
        f"test_ndcg@10={outcome.test_ndcg_at_10:.4f}, test_map@10={outcome.test_map_at_10:.4f}"
    )


if __name__ == "__main__":
    main()
