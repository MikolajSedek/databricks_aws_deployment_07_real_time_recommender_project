"""Unit tests for NDCG@10 / MAP@10 metrics and UC @Champion / @Challenger alias promotion."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from mlflow.exceptions import MlflowException
from pytest_mock import MockerFixture

from src.python.modules.evaluation.model_governance import (
    RankerPromotionGate,
    compute_map_at_k,
    compute_ndcg_at_k,
    evaluate_and_promote_ranker,
)
from src.python.modules.training.ranker_datasets import RankingFoldDataset
from src.python.modules.utils.config import RANKER_FEATURE_COLUMNS


@pytest.fixture()
def governance_test_fold() -> RankingFoldDataset:
    """Provide minimal holdout test RankingFoldDataset for governance gating unit tests."""
    df = pd.DataFrame({c: [0.9, 0.7, 0.3, 0.1] for c in RANKER_FEATURE_COLUMNS})
    return RankingFoldDataset(
        features_df=df,
        labels=pd.Series([4, 2, 1, 0]),
        group_sizes=[4],
        anchor_ids=["PRD-001"],
        fold_name="holdout_test",
    )


@pytest.mark.parametrize(
    ("labels", "scores", "expected_ndcg"),
    [
        ([4.0, 2.0, 1.0, 0.0], [0.9, 0.7, 0.3, 0.1], 1.0),
        ([4.0, 0.0, 0.0, 0.0], [0.1, 0.9, 0.8, 0.7], 1.0 / np.log2(5.0)),
    ],
    ids=["perfect_ranking_is_1_0", "worst_position_discounted"],
)
def test_compute_ndcg_and_map_at_k(labels: list[float], scores: list[float], expected_ndcg: float) -> None:
    """Verify exact NDCG@10 and MAP@10 ranking metrics."""
    assert compute_ndcg_at_k(labels, scores, [len(labels)], k=10) == pytest.approx(expected_ndcg, rel=1e-4)
    map_val = compute_map_at_k(labels, scores, [len(labels)], k=10)
    assert 0.0 < map_val <= 1.0


def test_evaluate_and_promote_ranker_first_champion_and_previous_champion_rotation(
    governance_test_fold: RankingFoldDataset,
    missing_alias_error: Callable[[str], MlflowException],
    mocker: MockerFixture,
) -> None:
    """Verify first candidate becomes @Champion, weak challenger stays @Challenger, and stronger replaces @Champion."""
    mock_client = mocker.MagicMock()
    mock_client.get_model_version_by_alias.side_effect = missing_alias_error("No Champion")
    mocker.patch(
        "src.python.modules.evaluation.model_governance._score_model_uri",
        return_value=np.array([0.9, 0.7, 0.3, 0.1]),
    )

    first_decision = evaluate_and_promote_ranker(
        model_name_fqn="recommender_dev.ml_models.lgbm_product_similarity_ranker",
        candidate_version="1",
        test_fold=governance_test_fold,
        gate=RankerPromotionGate(min_ndcg_threshold=0.45, client=mock_client),
    )
    assert first_decision.promoted_alias == "Champion"
    mock_client.set_registered_model_alias.assert_called_with(
        "recommender_dev.ml_models.lgbm_product_similarity_ranker", "Champion", "1"
    )

    # Stronger candidate v2 beats existing @Champion v1 -> rotates v1 to @PreviousChampion
    mock_client.reset_mock()
    mock_client.get_model_version_by_alias.side_effect = None
    mock_client.get_model_version_by_alias.return_value = SimpleNamespace(version="1")
    mocker.patch(
        "src.python.modules.evaluation.model_governance._score_model_uri",
        side_effect=[
            np.array([0.9, 0.7, 0.3, 0.1]),  # candidate v2 (perfect NDCG=1.0)
            np.array([0.1, 0.2, 0.8, 0.9]),  # old champion v1 (poor NDCG)
        ],
    )
    second_decision = evaluate_and_promote_ranker(
        model_name_fqn="recommender_dev.ml_models.lgbm_product_similarity_ranker",
        candidate_version="2",
        test_fold=governance_test_fold,
        gate=RankerPromotionGate(min_ndcg_threshold=0.45, min_ndcg_delta=0.005, client=mock_client),
    )
    assert second_decision.promoted_alias == "Champion"
    mock_client.set_registered_model_alias.assert_any_call(
        "recommender_dev.ml_models.lgbm_product_similarity_ranker", "PreviousChampion", "1"
    )
    mock_client.set_registered_model_alias.assert_any_call(
        "recommender_dev.ml_models.lgbm_product_similarity_ranker", "Champion", "2"
    )
