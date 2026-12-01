"""Unit tests for Ask-and-Tell Optuna HPO for LightGBM LGBMRanker."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.python.modules.training.ranker_datasets import RankingFoldDataset
from src.python.modules.training.spark_optuna_ranker import SparkOptunaHpoConfig, run_spark_optuna_lgbm_ranker_hpo
from src.python.modules.utils.config import RANKER_FEATURE_COLUMNS


@pytest.fixture()
def hpo_folds() -> tuple[RankingFoldDataset, RankingFoldDataset]:
    """Build deterministic Train & Val ranking folds with clear signal for fast Optuna HPO tests."""
    rng = np.random.default_rng(7)

    def _build(name: str, n_groups: int = 8, group_size: int = 12) -> RankingFoldDataset:
        n_rows = n_groups * group_size
        df = pd.DataFrame({c: rng.uniform(0.0, 1.0, size=n_rows) for c in RANKER_FEATURE_COLUMNS})
        score = (
            1.4 * df["cooccurrence_cosine_sim"]
            + 0.9 * df["sequential_transition_prob"]
            + 0.6 * df["complementary_subcategory_flag"]
            + rng.normal(0.0, 0.2, size=n_rows)
        )
        labels = pd.Series(np.clip(np.digitize(score, [0.8, 1.3, 1.8, 2.3]), 0, 4).astype(int))
        return RankingFoldDataset(
            features_df=df,
            labels=labels,
            group_sizes=[group_size] * n_groups,
            anchor_ids=[f"PRD-{i:03d}" for i in range(1, n_groups + 1)],
            fold_name=name,
        )

    return _build("train"), _build("val")


def test_run_spark_optuna_lgbm_ranker_hpo_optimizes_ndcg(
    hpo_folds: tuple[RankingFoldDataset, RankingFoldDataset],
) -> None:
    """Verify Optuna TPE HPO evaluates requested trials and returns winning hyperparameters and NDCG@10."""
    train_fold, val_fold = hpo_folds
    result = run_spark_optuna_lgbm_ranker_hpo(
        spark=None,
        train_fold=train_fold,
        val_fold=val_fold,
        hpo_config=SparkOptunaHpoConfig(n_trials=3, spark_parallelism=1, seed=42),
    )
    assert result.total_trials == 3
    assert 0.0 <= result.best_val_ndcg_at_10 <= 1.0
    assert result.best_iteration >= 1
    assert {"learning_rate", "num_leaves", "max_depth"}.issubset(result.best_params.keys())
