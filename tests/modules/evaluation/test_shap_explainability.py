"""Unit tests for TreeSHAP explainability and MLflow 3 artifact logging."""

from __future__ import annotations

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
import pytest

from src.python.modules.evaluation.shap_explainability import log_ranker_shap_explainability
from src.python.modules.utils.config import RANKER_FEATURE_COLUMNS


@pytest.fixture()
def trained_ranker_and_features() -> tuple[lgb.LGBMRanker, pd.DataFrame]:
    """Train a tiny LightGBM LGBMRanker for fast TreeSHAP verification."""
    rng = np.random.default_rng(13)
    df = pd.DataFrame({c: rng.uniform(0.0, 1.0, size=40) for c in RANKER_FEATURE_COLUMNS})
    labels = pd.Series(rng.integers(0, 5, size=40))
    model = lgb.LGBMRanker(
        objective="lambdarank",
        n_estimators=10,
        max_depth=3,
        num_leaves=7,
        min_child_samples=4,
        random_state=42,
        verbosity=-1,
        n_jobs=1,
    )
    model.fit(df, labels, group=[10, 10, 10, 10])
    return model, df


@pytest.mark.mlflow
def test_log_ranker_shap_explainability_emits_plots_and_summary(
    mlflow_tracking_uri: str,
    trained_ranker_and_features: tuple[lgb.LGBMRanker, pd.DataFrame],
) -> None:
    """Verify TreeSHAP computes attributions for all 15 features and logs bar, beeswarm, and waterfall PNGs."""
    _ = mlflow_tracking_uri
    model, features_df = trained_ranker_and_features

    with mlflow.start_run(run_name="shap_test"):
        result = log_ranker_shap_explainability(
            model=model,
            eval_features_df=features_df,
            feature_cols=RANKER_FEATURE_COLUMNS,
            max_samples=25,
        )

    assert result.sample_size == 25
    assert len(result.summary_df) == len(RANKER_FEATURE_COLUMNS)
    assert set(result.artifact_files) == {
        "shap_feature_importance.csv",
        "shap_bar_importance.png",
        "shap_beeswarm.png",
        "shap_waterfall_top_pair.png",
    }
