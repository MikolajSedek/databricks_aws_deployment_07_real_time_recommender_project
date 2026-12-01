"""TreeSHAP explainability and MLflow 3 artifact logging for LightGBM LGBMRanker models."""

from __future__ import annotations

import dataclasses
import tempfile
from pathlib import Path
from typing import Any

import matplotlib
import mlflow
import numpy as np
import pandas as pd
import shap
from loguru import logger
from pydantic import ConfigDict
from pydantic.dataclasses import dataclass

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_BAR_PLOT_MAX_FEATURES: int = 14
_BEESWARM_MAX_FEATURES: int = 14
_WATERFALL_MAX_FEATURES: int = 12
_PLOT_DPI: int = 120


@dataclass(frozen=True, config=ConfigDict(arbitrary_types_allowed=True))
class ShapExplainabilityResult:
    """Immutable summary of SHAP feature attributions and logged MLflow explainability artifacts."""

    summary_df: pd.DataFrame
    expected_value: float
    sample_size: int
    artifact_files: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class _ShapArtifactBundle:
    """Computed TreeSHAP attributions and sample metadata required to render explainability plots."""

    summary_df: pd.DataFrame
    shap_matrix: np.ndarray
    sample_df: pd.DataFrame
    expected_val: float
    feature_cols: tuple[str, ...]


def _compute_shap_matrix_and_expected(model: Any, sample_df: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Run TreeExplainer on `sample_df` and normalize SHAP matrix and scalar expected value."""
    explainer = shap.TreeExplainer(model)
    shap_values_raw = explainer.shap_values(sample_df)
    shap_matrix = np.asarray(shap_values_raw[0] if isinstance(shap_values_raw, list) else shap_values_raw, dtype=float)
    raw_expected = explainer.expected_value
    expected_val = (
        float(np.asarray(raw_expected).reshape(-1)[0])
        if isinstance(raw_expected, (list, tuple, np.ndarray))
        else float(raw_expected)
    )
    return shap_matrix, expected_val


def _save_shap_bar_plot(summary_df: pd.DataFrame, bar_path: Path) -> None:
    """Render and persist the global mean |SHAP| horizontal bar importance plot."""
    fig, ax = plt.subplots(figsize=(8, 5))
    top_df = summary_df.head(_BAR_PLOT_MAX_FEATURES).iloc[::-1]
    ax.barh(top_df["feature"], top_df["mean_abs_shap"], color="#0F766E")
    ax.set_xlabel("Mean |SHAP value| (impact on LGBMRanker score)")
    ax.set_title("LightGBM Similarity Ranker — Global Feature Importance")
    fig.tight_layout()
    fig.savefig(bar_path, dpi=_PLOT_DPI)
    plt.close(fig)


def _save_shap_beeswarm_plot(shap_matrix: np.ndarray, sample_df: pd.DataFrame, beeswarm_path: Path) -> None:
    """Render and persist the SHAP beeswarm distribution plot."""
    plt.figure(figsize=(8, 5))
    shap.summary_plot(shap_matrix, sample_df, show=False, max_display=_BEESWARM_MAX_FEATURES)
    plt.tight_layout()
    plt.savefig(beeswarm_path, dpi=_PLOT_DPI)
    plt.close("all")


def _save_shap_waterfall_plot(bundle: _ShapArtifactBundle, waterfall_path: Path) -> None:
    """Render and persist the SHAP waterfall breakdown for the highest-scoring candidate pair."""
    top_idx = int(np.argmax(np.sum(bundle.shap_matrix, axis=1)))
    explanation = shap.Explanation(
        values=bundle.shap_matrix[top_idx],
        base_values=bundle.expected_val,
        data=bundle.sample_df.iloc[top_idx].to_numpy(dtype=float),
        feature_names=list(bundle.feature_cols),
    )
    plt.figure(figsize=(8, 5))
    shap.plots.waterfall(explanation, max_display=_WATERFALL_MAX_FEATURES, show=False)
    plt.tight_layout()
    plt.savefig(waterfall_path, dpi=_PLOT_DPI)
    plt.close("all")


def _render_and_log_shap_artifacts(bundle: _ShapArtifactBundle, artifact_subdir: str) -> tuple[str, ...]:
    """Generate CSV summary plus bar, beeswarm, and waterfall plots and upload to active MLflow run."""
    with tempfile.TemporaryDirectory(prefix="shap_ranker_") as tmp_dir:
        out_dir = Path(tmp_dir)
        csv_path = out_dir / "shap_feature_importance.csv"
        bar_path = out_dir / "shap_bar_importance.png"
        beeswarm_path = out_dir / "shap_beeswarm.png"
        waterfall_path = out_dir / "shap_waterfall_top_pair.png"

        bundle.summary_df.to_csv(csv_path, index=False)
        _save_shap_bar_plot(bundle.summary_df, bar_path)
        _save_shap_beeswarm_plot(bundle.shap_matrix, bundle.sample_df, beeswarm_path)
        _save_shap_waterfall_plot(bundle, waterfall_path)

        logged_files = (csv_path.name, bar_path.name, beeswarm_path.name, waterfall_path.name)
        if mlflow.active_run() is not None:
            for filename in logged_files:
                mlflow.log_artifact(str(out_dir / filename), artifact_path=artifact_subdir)
        return logged_files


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
        logger.warning("Skipping TreeSHAP explainability: evaluation feature DataFrame is empty.")
        empty_summary = pd.DataFrame(columns=["feature", "mean_abs_shap", "mean_shap"])
        return ShapExplainabilityResult(summary_df=empty_summary, expected_value=0.0, sample_size=0, artifact_files=())

    sample_df = eval_features_df.loc[:, list(feature_cols)].head(max(1, max_samples)).astype(float)
    logger.info(
        "Computing TreeSHAP attributions for {} samples across {} ranker features...",
        len(sample_df),
        len(feature_cols),
    )
    shap_matrix, expected_val = _compute_shap_matrix_and_expected(model, sample_df)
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
    bundle = _ShapArtifactBundle(
        summary_df=summary_df,
        shap_matrix=shap_matrix,
        sample_df=sample_df,
        expected_val=expected_val,
        feature_cols=feature_cols,
    )
    logged_files = _render_and_log_shap_artifacts(bundle, artifact_subdir)

    top_feature = str(summary_df.iloc[0]["feature"]) if not summary_df.empty else "none"
    logger.info(
        "TreeSHAP explainability complete (samples={}, expected_value={:.4f}, top_feature='{}', artifacts={}).",
        len(sample_df),
        expected_val,
        top_feature,
        len(logged_files),
    )
    return ShapExplainabilityResult(
        summary_df=summary_df,
        expected_value=expected_val,
        sample_size=len(sample_df),
        artifact_files=logged_files,
    )
