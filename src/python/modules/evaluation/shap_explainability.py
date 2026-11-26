"""TreeSHAP explainability and MLflow 3 artifact logging for LightGBM LGBMRanker models."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import matplotlib
import mlflow
import numpy as np
import pandas as pd
import shap
from pydantic import ConfigDict
from pydantic.dataclasses import dataclass

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


@dataclass(frozen=True, config=ConfigDict(arbitrary_types_allowed=True))
class ShapExplainabilityResult:
    """Immutable summary of SHAP feature attributions and logged MLflow explainability artifacts."""

    summary_df: pd.DataFrame
    expected_value: float
    sample_size: int
    artifact_files: tuple[str, ...]


@mlflow.trace(name="log_ranker_shap_explainability")
def log_ranker_shap_explainability(
    model: Any,
    eval_features_df: pd.DataFrame,
    feature_cols: tuple[str, ...],
    max_samples: int = 500,
    artifact_subdir: str = "explainability",
) -> ShapExplainabilityResult:
    """Compute TreeSHAP attributions and log beeswarm, bar, waterfall plots, and CSV summary to MLflow."""
    if eval_features_df.empty:
        empty_summary = pd.DataFrame(columns=["feature", "mean_abs_shap", "mean_shap"])
        return ShapExplainabilityResult(
            summary_df=empty_summary,
            expected_value=0.0,
            sample_size=0,
            artifact_files=(),
        )

    sample_df = eval_features_df.loc[:, list(feature_cols)].head(max(1, max_samples)).astype(float)
    explainer = shap.TreeExplainer(model)
    shap_values_raw = explainer.shap_values(sample_df)
    shap_matrix = np.asarray(shap_values_raw[0] if isinstance(shap_values_raw, list) else shap_values_raw, dtype=float)

    raw_expected = explainer.expected_value
    expected_val = (
        float(np.asarray(raw_expected).reshape(-1)[0])
        if isinstance(raw_expected, (list, tuple, np.ndarray))
        else float(raw_expected)
    )

    summary_df = (
        pd.DataFrame(
            {
                "feature": list(feature_cols),
                "mean_abs_shap": np.mean(np.abs(shap_matrix), axis=0),
                "mean_shap": np.mean(shap_matrix, axis=0),
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    logged_files: list[str] = []
    with tempfile.TemporaryDirectory(prefix="shap_ranker_") as tmp_dir:
        out_dir = Path(tmp_dir)

        csv_path = out_dir / "shap_feature_importance.csv"
        summary_df.to_csv(csv_path, index=False)
        logged_files.append(csv_path.name)

        # 1. Global Mean |SHAP| Bar Plot
        bar_path = out_dir / "shap_bar_importance.png"
        fig, ax = plt.subplots(figsize=(8, 5))
        top_df = summary_df.head(14).iloc[::-1]
        ax.barh(top_df["feature"], top_df["mean_abs_shap"], color="#0F766E")
        ax.set_xlabel("Mean |SHAP value| (impact on LGBMRanker score)")
        ax.set_title("LightGBM Similarity Ranker — Global Feature Importance")
        fig.tight_layout()
        fig.savefig(bar_path, dpi=120)
        plt.close(fig)
        logged_files.append(bar_path.name)

        # 2. Beeswarm Summary Plot
        beeswarm_path = out_dir / "shap_beeswarm.png"
        plt.figure(figsize=(8, 5))
        shap.summary_plot(shap_matrix, sample_df, show=False, max_display=14)
        plt.tight_layout()
        plt.savefig(beeswarm_path, dpi=120)
        plt.close("all")
        logged_files.append(beeswarm_path.name)

        # 3. Top-Scoring Pair Waterfall Plot
        waterfall_path = out_dir / "shap_waterfall_top_pair.png"
        top_idx = int(np.argmax(np.sum(shap_matrix, axis=1)))
        explanation = shap.Explanation(
            values=shap_matrix[top_idx],
            base_values=expected_val,
            data=sample_df.iloc[top_idx].to_numpy(dtype=float),
            feature_names=list(feature_cols),
        )
        plt.figure(figsize=(8, 5))
        shap.plots.waterfall(explanation, max_display=12, show=False)
        plt.tight_layout()
        plt.savefig(waterfall_path, dpi=120)
        plt.close("all")
        logged_files.append(waterfall_path.name)

        if mlflow.active_run() is not None:
            for filename in logged_files:
                mlflow.log_artifact(str(out_dir / filename), artifact_path=artifact_subdir)

    return ShapExplainabilityResult(
        summary_df=summary_df,
        expected_value=expected_val,
        sample_size=len(sample_df),
        artifact_files=tuple(logged_files),
    )
