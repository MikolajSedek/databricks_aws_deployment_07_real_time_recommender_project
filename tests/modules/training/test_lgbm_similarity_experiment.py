"""Integration tests for MLflow 3 LightGBM LGBMRanker experiment, UC governance, visual telemetry, and scoring."""

from __future__ import annotations

import mlflow
import numpy as np
import pandas as pd
import pytest

from src.python.modules.training.lgbm_similarity_experiment import (
    RankerExperimentFolds,
    RankerExperimentOptions,
    run_lgbm_similarity_ranker_experiment,
    score_candidates_with_champion_ranker,
)
from src.python.modules.training.ranker_datasets import RankingFoldDataset
from src.python.modules.utils.config import RANKER_FEATURE_COLUMNS, RecommenderProjectConfig


@pytest.fixture()
def three_ranking_folds() -> tuple[RankingFoldDataset, RankingFoldDataset, RankingFoldDataset]:
    """Generate deterministic Train, Val, and Holdout Test folds with learnable ranking signal."""
    rng = np.random.default_rng(101)

    def _make(name: str, n_groups: int = 8, group_size: int = 12) -> RankingFoldDataset:
        n_rows = n_groups * group_size
        df = pd.DataFrame({c: rng.uniform(0.0, 1.0, size=n_rows) for c in RANKER_FEATURE_COLUMNS})
        latent = (
            1.6 * df["cooccurrence_cosine_sim"]
            + 1.1 * df["sequential_transition_prob"]
            + 0.7 * df["complementary_subcategory_flag"]
            + rng.normal(0.0, 0.22, size=n_rows)
        )
        labels = pd.Series(np.clip(np.digitize(latent, [0.9, 1.5, 2.1, 2.7]), 0, 4).astype(int))
        return RankingFoldDataset(
            features_df=df,
            labels=labels,
            group_sizes=[group_size] * n_groups,
            anchor_ids=[f"PRD-{i:03d}" for i in range(1, n_groups + 1)],
            fold_name=name,
        )

    return _make("train"), _make("validation"), _make("holdout_test")


@pytest.mark.mlflow
@pytest.mark.parametrize(
    ("visual_pairs_available", "expected_tag"),
    [
        (1080, "true"),
        (0, "false"),
    ],
    ids=["visual_similarity_enabled", "visual_similarity_disabled_svg_only"],
)
def test_run_lgbm_similarity_ranker_experiment_end_to_end(
    mlflow_tracking_uri: str,
    three_ranking_folds: tuple[RankingFoldDataset, RankingFoldDataset, RankingFoldDataset],
    visual_pairs_available: int,
    expected_tag: str,
) -> None:
    """Verify MLflow 3 training, visual telemetry, TreeSHAP logging, PyFunc registration, @Champion, and scoring."""
    _ = mlflow_tracking_uri
    train_f, val_f, test_f = three_ranking_folds
    config = RecommenderProjectConfig(
        catalog="test_cat",
        ranker_model_name=f"test_lgbm_ranker_{visual_pairs_available}",
        ranker_experiment_path=f"pytest_lgbm_ranker_exp_{visual_pairs_available}",
        min_holdout_ndcg_at_10=0.30,
    )

    outcome = run_lgbm_similarity_ranker_experiment(
        spark=None,
        config=config,
        folds=RankerExperimentFolds(train_fold=train_f, val_fold=val_f, test_fold=test_f),
        options=RankerExperimentOptions(
            n_trials=2,
            spark_parallelism=1,
            visual_pairs_available=visual_pairs_available,
        ),
    )
    assert outcome.run_id
    assert outcome.model_version == "1"
    assert outcome.promoted_alias == "Champion"
    assert outcome.test_ndcg_at_10 >= 0.30

    # Verify L8 visual availability metric and tag on the MLflow parent run
    parent_run = mlflow.MlflowClient().get_run(outcome.run_id)
    assert parent_run.data.metrics["visual_pairs_available"] == pytest.approx(float(visual_pairs_available))
    assert parent_run.data.tags["visual_similarity_enabled"] == expected_tag

    # Score pandas candidate table with the promoted @Champion PyFunc model
    candidates_pdf = test_f.features_df.head(20).copy()
    candidates_pdf["anchor_product_id"] = ["PRD-001"] * 10 + ["PRD-002"] * 10
    candidates_pdf["candidate_product_id"] = [f"PRD-{100 + i}" for i in range(20)]

    scored_pdf = score_candidates_with_champion_ranker(
        candidates_pdf,
        model_uri=f"models:/{config.ranker_model_fqn}@Champion",
        top_k=5,
    )
    assert isinstance(scored_pdf, pd.DataFrame)
    assert len(scored_pdf) == 10  # top 5 per anchor x 2 anchors
    assert "lgbm_rank_score" in scored_pdf.columns
    assert set(scored_pdf["rank_order"].tolist()) == {1, 2, 3, 4, 5}
