"""Unit tests for disjoint sliding point-in-time ranking folds and single-feature leakage guard."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest
from pyspark.sql import DataFrame, SparkSession

from src.python.modules.features.visual_embeddings import VisualSimilarityPair, build_visual_similarity_df
from src.python.modules.ingestion.catalog_generator import generate_product_catalog, generate_user_personas
from src.python.modules.ingestion.event_simulator import HistoricalSimulationConfig, simulate_historical_events
from src.python.modules.training.ranker_datasets import (
    DisjointFoldWindowSpec,
    RankingFoldDataset,
    build_disjoint_ranking_folds,
    concat_ranking_folds,
    detect_single_feature_ranking_leakage,
)
from src.python.modules.utils.config import RANKER_FEATURE_COLUMNS


@pytest.fixture()
def synthetic_ranking_folds() -> tuple[RankingFoldDataset, RankingFoldDataset]:
    """Build clean synthetic Train & Validation RankingFoldDataset fixtures with 15 features."""
    rng = np.random.default_rng(42)

    def _make_fold(name: str, n_groups: int = 8, items_per_group: int = 12) -> RankingFoldDataset:
        rows = n_groups * items_per_group
        data = {col: rng.uniform(0.0, 1.0, size=rows) for col in RANKER_FEATURE_COLUMNS}
        df = pd.DataFrame(data)
        signal = (
            0.5 * df["cooccurrence_cosine_sim"] + 0.3 * df["sequential_transition_prob"] + rng.normal(0, 0.25, rows)
        )
        labels = pd.Series(np.clip(np.floor(signal * 4.0), 0, 4).astype(int))
        return RankingFoldDataset(
            features_df=df,
            labels=labels,
            group_sizes=[items_per_group] * n_groups,
            anchor_ids=[f"PRD-{i:03d}" for i in range(1, n_groups + 1)],
            fold_name=name,
        )

    return _make_fold("train"), _make_fold("val")


@pytest.fixture()
def spark_fold_inputs(spark: SparkSession) -> tuple[DataFrame, DataFrame, DataFrame, datetime]:
    """Provide fixture-backed Spark products, historical events, and visual similarity DataFrames."""
    ref_time = datetime(2026, 11, 25, 12, 0, 0, tzinfo=UTC)
    products = generate_product_catalog(reference_time=ref_time)
    users = generate_user_personas(num_users=25, seed=19, reference_time=ref_time)
    events = simulate_historical_events(
        users=users,
        products=products,
        reference_time=ref_time,
        config=HistoricalSimulationConfig(
            lookback_days=30,
            purchase_seed_days=45,
            sessions_per_user=6,
            seed=19,
        ),
    )
    dim_prods = [{k: v for k, v in p.items() if k not in {"grid_sheet_name", "grid_row", "grid_col"}} for p in products]
    products_df = spark.createDataFrame(dim_prods)
    events_df = spark.createDataFrame(events)
    visual_sim_df = build_visual_similarity_df(
        spark,
        [
            VisualSimilarityPair(
                anchor_product_id="PRD-001",
                candidate_product_id="PRD-002",
                visual_cosine_sim=0.88,
                visual_rank=1,
                retrieval_engine="faiss_flat_ip",
            )
        ],
        computed_at=ref_time,
    )
    return products_df, events_df, visual_sim_df, ref_time


def test_build_disjoint_ranking_folds_produces_three_temporal_splits(
    spark_fold_inputs: tuple[DataFrame, DataFrame, DataFrame, datetime],
) -> None:
    """Verify Train, Validation, and Holdout Test disjoint sliding folds execute cleanly with visual features."""
    products_df, events_df, visual_sim_df, ref_time = spark_fold_inputs

    train_f, val_f, test_f = build_disjoint_ranking_folds(
        silver_events_df=events_df,
        products_df=products_df,
        reference_time=ref_time,
        visual_sim_df=visual_sim_df,
        window_spec=DisjointFoldWindowSpec(top_k_candidates=10),
    )
    for fold in (train_f, val_f, test_f):
        assert list(fold.features_df.columns) == list(RANKER_FEATURE_COLUMNS)
        assert "visual_cosine_sim" in fold.features_df.columns
        assert sum(fold.group_sizes) == len(fold.features_df) == len(fold.labels)
        assert len(fold.features_df) > 0


def test_detect_single_feature_ranking_leakage_passes_clean_and_flags_leaked(
    synthetic_ranking_folds: tuple[RankingFoldDataset, RankingFoldDataset],
) -> None:
    """Verify leakage guard passes noisy features and fails fast when a feature leaks exact labels."""
    train_fold, val_fold = synthetic_ranking_folds
    scores = detect_single_feature_ranking_leakage(train_fold, val_fold, max_allowed_single_feature_ndcg=0.98)
    assert set(scores.keys()) == set(RANKER_FEATURE_COLUMNS)

    # Inject a perfectly leaked feature into both train and val folds
    leaked_train = RankingFoldDataset(
        features_df=train_fold.features_df.assign(cooccurrence_cosine_sim=train_fold.labels.astype(float)),
        labels=train_fold.labels,
        group_sizes=train_fold.group_sizes,
        anchor_ids=train_fold.anchor_ids,
        fold_name="leaked_train",
    )
    leaked_val = RankingFoldDataset(
        features_df=val_fold.features_df.assign(cooccurrence_cosine_sim=val_fold.labels.astype(float)),
        labels=val_fold.labels,
        group_sizes=val_fold.group_sizes,
        anchor_ids=val_fold.anchor_ids,
        fold_name="leaked_val",
    )
    with pytest.raises(ValueError, match="Potential target leakage detected"):
        detect_single_feature_ranking_leakage(leaked_train, leaked_val, max_allowed_single_feature_ndcg=0.90)


def test_concat_ranking_folds_preserves_group_boundaries(
    synthetic_ranking_folds: tuple[RankingFoldDataset, RankingFoldDataset],
) -> None:
    """Verify concatenating Train + Val preserves total rows and query group sizes."""
    train_fold, val_fold = synthetic_ranking_folds
    combined = concat_ranking_folds(train_fold, val_fold, fold_name="train_val")
    assert len(combined.features_df) == len(train_fold.features_df) + len(val_fold.features_df)
    assert combined.group_sizes == train_fold.group_sizes + val_fold.group_sizes
