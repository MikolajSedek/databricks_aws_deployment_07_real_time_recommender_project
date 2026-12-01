"""MLflow 3 LightGBM LGBMRanker experiment lifecycle, PyFunc wrapper, TreeSHAP, and UC registration."""

from __future__ import annotations

import dataclasses
import tempfile
from pathlib import Path
from typing import Any

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from loguru import logger
from mlflow.models import infer_signature
from mlflow.pyfunc import PythonModel, PythonModelContext
from pydantic.dataclasses import dataclass
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from src.python.modules.evaluation.model_governance import (
    RankerPromotionGate,
    compute_map_at_k,
    compute_ndcg_at_k,
    evaluate_and_promote_ranker,
)
from src.python.modules.evaluation.shap_explainability import log_ranker_shap_explainability
from src.python.modules.evaluation.uc_tracing import configure_uc_experiment_tracing, is_databricks_tracking_uri
from src.python.modules.training.ranker_datasets import (
    RankingFoldDataset,
    concat_ranking_folds,
    detect_single_feature_ranking_leakage,
)
from src.python.modules.training.spark_optuna_ranker import SparkOptunaHpoConfig, run_spark_optuna_lgbm_ranker_hpo
from src.python.modules.utils.config import RANKER_FEATURE_COLUMNS, RecommenderProjectConfig


class ProductSimilarityRankerPyFunc(PythonModel):
    """Self-contained MLflow 3 PyFunc wrapper around a LightGBM Booster for product pair re-ranking."""

    def __init__(self, feature_columns: tuple[str, ...] = RANKER_FEATURE_COLUMNS) -> None:
        """Store ordered feature column names enforced during inference."""
        self.feature_columns = tuple(feature_columns)
        self._booster: lgb.Booster | None = None

    def load_context(self, context: PythonModelContext) -> None:
        """Load the persisted LightGBM Booster text model from MLflow artifacts."""
        model_path = context.artifacts["lgbm_booster_txt"]
        logger.debug(
            "Loading LightGBM Booster artifact from '{}' with {} feature columns.",
            model_path,
            len(self.feature_columns),
        )
        self._booster = lgb.Booster(model_file=model_path)

    def predict(
        self,
        context: PythonModelContext,
        model_input: pd.DataFrame,
        params: dict[str, Any] | None = None,
    ) -> np.ndarray:
        """Score pairwise candidate features and return 1D float64 ranking scores."""
        _ = (context, params)
        if self._booster is None:
            raise RuntimeError("LightGBM Booster is not loaded.")
        aligned = model_input.loc[:, list(self.feature_columns)].astype(float)
        return np.asarray(self._booster.predict(aligned), dtype=np.float64)


@dataclass(frozen=True)
class RankerTrainingOutcome:
    """Immutable outcome of an end-to-end LGBMRanker training and UC governance run."""

    run_id: str
    model_version: str
    val_ndcg_at_10: float
    test_ndcg_at_10: float
    test_map_at_10: float
    promoted_alias: str
    governance_reason: str


@dataclasses.dataclass(frozen=True)
class RankerExperimentFolds:
    """Disjoint Train, Validation, and Holdout Test ranking folds for one experiment."""

    train_fold: RankingFoldDataset
    val_fold: RankingFoldDataset
    test_fold: RankingFoldDataset


@dataclass(frozen=True)
class RankerExperimentOptions:
    """HPO budget, leakage guard toggle, and optional visual pair count for an LGBMRanker experiment."""

    n_trials: int = 20
    spark_parallelism: int = 4
    run_leakage_guard: bool = True
    visual_pairs_available: int | None = None


def _run_leakage_guard_step(train_fold: RankingFoldDataset, val_fold: RankingFoldDataset) -> None:
    """Run single-feature ranking leakage validation and record the max NDCG@10 under an MLflow span."""
    with mlflow.start_span(name="leakage_guard") as span:
        leakage_scores = detect_single_feature_ranking_leakage(train_fold, val_fold)
        max_leakage_ndcg = max(leakage_scores.values(), default=0.0)
        span.set_outputs({"max_single_feature_ndcg": max_leakage_ndcg})
        mlflow.log_metric("max_single_feature_val_ndcg10", max_leakage_ndcg)
        logger.info(
            "Leakage guard passed across {} features (max_single_feature_val_ndcg10={:.4f}).",
            len(leakage_scores),
            max_leakage_ndcg,
        )


def _fit_final_ranker(
    train_fold: RankingFoldDataset,
    val_fold: RankingFoldDataset,
    best_params: dict[str, Any],
    best_iteration: int,
) -> lgb.LGBMRanker:
    """Refit the winning LightGBM LambdaRank configuration on combined Train + Validation folds."""
    train_val_fold = concat_ranking_folds(train_fold, val_fold, fold_name="train_plus_val")
    final_params = dict(best_params)
    final_params["n_estimators"] = max(10, best_iteration)
    logger.info(
        "Refitting final LGBMRanker on Train+Val ({} rows, {} groups, n_estimators={}).",
        len(train_val_fold.features_df),
        len(train_val_fold.group_sizes),
        final_params["n_estimators"],
    )
    final_ranker = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        ndcg_eval_at=[10],
        random_state=42,
        n_jobs=1,
        verbosity=-1,
        **final_params,
    )
    final_ranker.fit(train_val_fold.features_df, train_val_fold.labels, group=train_val_fold.group_sizes)
    return final_ranker


def _evaluate_and_log_holdout_metrics(final_ranker: lgb.LGBMRanker, test_fold: RankingFoldDataset) -> None:
    """Score the untouched holdout test fold and log NDCG@10 and MAP@10 metrics to MLflow."""
    test_preds = np.asarray(final_ranker.predict(test_fold.features_df), dtype=float)
    y_test = test_fold.labels.to_numpy(dtype=float)
    test_ndcg = compute_ndcg_at_k(y_test, test_preds, test_fold.group_sizes, k=10)
    test_map = compute_map_at_k(y_test, test_preds, test_fold.group_sizes, k=10)
    mlflow.log_metrics({"test_ndcg_at_10": test_ndcg, "test_map_at_10": test_map})
    logger.info("Holdout evaluation complete: test_ndcg@10={:.4f}, test_map@10={:.4f}.", test_ndcg, test_map)


def _log_and_register_ranker_model(
    final_ranker: lgb.LGBMRanker,
    test_fold: RankingFoldDataset,
    model_fqn: str,
) -> str:
    """Log the PyFunc LGBMRanker with inferred signature/input_example and return its registered version."""
    input_example = test_fold.features_df.head(min(5, len(test_fold.features_df))).copy()
    example_preds = np.asarray(final_ranker.predict(input_example), dtype=np.float64)
    signature = infer_signature(input_example, example_preds)

    with tempfile.TemporaryDirectory(prefix="lgbm_ranker_artifact_") as tmp_dir:
        booster_txt = Path(tmp_dir) / "lgbm_ranker.txt"
        final_ranker.booster_.save_model(str(booster_txt))
        model_info = mlflow.pyfunc.log_model(
            name="model",
            python_model=ProductSimilarityRankerPyFunc(RANKER_FEATURE_COLUMNS),
            artifacts={"lgbm_booster_txt": str(booster_txt)},
            signature=signature,
            input_example=input_example,
            registered_model_name=model_fqn,
        )
    registered_version = str(getattr(model_info, "registered_model_version", None) or "1")
    logger.info("Logged and registered '{}' version {}.", model_fqn, registered_version)
    return registered_version


def _log_experiment_run_metadata(config: RecommenderProjectConfig, visual_pairs_available: int | None) -> None:
    """Attach project tags and optional visual similarity telemetry to the active parent MLflow run."""
    run_tags = {
        "project": "07_real_time_recommender_project",
        "model_family": "lightgbm_lambdarank",
        "target_model_fqn": config.ranker_model_fqn,
    }
    if visual_pairs_available is not None:
        run_tags["visual_similarity_enabled"] = "true" if visual_pairs_available > 0 else "false"
        mlflow.log_metric("visual_pairs_available", float(visual_pairs_available))
    mlflow.set_tags(run_tags)


def _run_and_log_hpo_step(
    spark: SparkSession | None,
    folds: RankerExperimentFolds,
    options: RankerExperimentOptions,
) -> Any:
    """Execute Spark/local Optuna HPO and log best hyperparameters and validation metrics."""
    hpo_result = run_spark_optuna_lgbm_ranker_hpo(
        spark=spark,
        train_fold=folds.train_fold,
        val_fold=folds.val_fold,
        hpo_config=SparkOptunaHpoConfig(
            n_trials=options.n_trials,
            spark_parallelism=options.spark_parallelism,
        ),
    )
    mlflow.log_params({f"best_{k}": v for k, v in hpo_result.best_params.items()})
    mlflow.log_metric("hpo_best_val_ndcg_at_10", hpo_result.best_val_ndcg_at_10)
    mlflow.log_metric("hpo_best_iteration", float(hpo_result.best_iteration))
    logger.info(
        "Optuna HPO complete: best_val_ndcg@10={:.4f}, best_iteration={}, total_trials={}.",
        hpo_result.best_val_ndcg_at_10,
        hpo_result.best_iteration,
        hpo_result.total_trials,
    )
    return hpo_result


def _govern_and_tag_ranker(
    config: RecommenderProjectConfig,
    registered_version: str,
    test_fold: RankingFoldDataset,
) -> Any:
    """Run holdout Champion/Challenger promotion and record governance tags on the active MLflow run."""
    decision = evaluate_and_promote_ranker(
        model_name_fqn=config.ranker_model_fqn,
        candidate_version=registered_version,
        test_fold=test_fold,
        gate=RankerPromotionGate(
            min_ndcg_threshold=config.min_holdout_ndcg_at_10,
            min_ndcg_delta=config.min_ndcg_delta,
        ),
    )
    mlflow.set_tag("promoted_alias", decision.promoted_alias)
    mlflow.set_tag("governance_reason", decision.reason)
    logger.info(
        "Governance completed for '{}' v{}: alias='@{}', reason='{}'.",
        config.ranker_model_fqn,
        registered_version,
        decision.promoted_alias,
        decision.reason,
    )
    return decision


@mlflow.trace(name="run_lgbm_similarity_ranker_experiment")
def run_lgbm_similarity_ranker_experiment(
    spark: SparkSession | None,
    config: RecommenderProjectConfig,
    folds: RankerExperimentFolds,
    options: RankerExperimentOptions | None = None,
) -> RankerTrainingOutcome:
    """Train, explain with TreeSHAP, log PyFunc model, register to UC, and govern @Champion LGBMRanker."""
    opts = options or RankerExperimentOptions()
    logger.info(
        "Starting LGBMRanker experiment '{}' for model '{}' (train={} rows, val={} rows, test={} rows, trials={}).",
        config.ranker_experiment_path,
        config.ranker_model_fqn,
        len(folds.train_fold.features_df),
        len(folds.val_fold.features_df),
        len(folds.test_fold.features_df),
        opts.n_trials,
    )
    if is_databricks_tracking_uri():
        mlflow.set_registry_uri("databricks-uc")

    configure_uc_experiment_tracing(
        experiment_name=config.ranker_experiment_path,
        catalog_name=config.catalog,
        schema_name=config.trace_schema,
        table_prefix=config.ranker_trace_prefix,
        sql_warehouse_id=config.trace_sql_warehouse_id,
    )

    with mlflow.start_run(run_name="lgbm_product_similarity_ranker_parent") as parent_run:
        _log_experiment_run_metadata(config, opts.visual_pairs_available)
        if opts.run_leakage_guard:
            _run_leakage_guard_step(folds.train_fold, folds.val_fold)

        hpo_result = _run_and_log_hpo_step(spark, folds, opts)
        final_ranker = _fit_final_ranker(
            folds.train_fold, folds.val_fold, hpo_result.best_params, hpo_result.best_iteration
        )
        _evaluate_and_log_holdout_metrics(final_ranker, folds.test_fold)
        log_ranker_shap_explainability(
            model=final_ranker,
            eval_features_df=folds.test_fold.features_df,
            feature_cols=RANKER_FEATURE_COLUMNS,
            max_samples=min(500, len(folds.test_fold.features_df)),
        )
        registered_version = _log_and_register_ranker_model(final_ranker, folds.test_fold, config.ranker_model_fqn)
        decision = _govern_and_tag_ranker(config, registered_version, folds.test_fold)
        return RankerTrainingOutcome(
            run_id=str(parent_run.info.run_id),
            model_version=registered_version,
            val_ndcg_at_10=hpo_result.best_val_ndcg_at_10,
            test_ndcg_at_10=decision.candidate_ndcg_at_10,
            test_map_at_10=decision.candidate_map_at_10,
            promoted_alias=decision.promoted_alias,
            governance_reason=decision.reason,
        )


def score_candidates_with_champion_ranker(
    candidates_df: DataFrame | pd.DataFrame,
    model_uri: str,
    top_k: int = 30,
) -> DataFrame | pd.DataFrame:
    """Score Stage-1 P2P candidates with the @Champion LGBMRanker and emit top-K ranked neighbors."""
    if isinstance(candidates_df, pd.DataFrame):
        logger.info(
            "Scoring {} pandas candidate rows with model '{}' (top_k={}).",
            len(candidates_df),
            model_uri,
            top_k,
        )
        if candidates_df.empty:
            out = candidates_df.copy()
            out["lgbm_rank_score"] = pd.Series(dtype="float64")
            return out
        loaded = mlflow.pyfunc.load_model(model_uri)
        preds = np.asarray(loaded.predict(candidates_df.loc[:, list(RANKER_FEATURE_COLUMNS)]), dtype=float).reshape(-1)
        scored = candidates_df.copy()
        scored["lgbm_rank_score"] = preds
        scored = scored.sort_values(
            ["anchor_product_id", "lgbm_rank_score", "candidate_product_id"],
            ascending=[True, False, True],
        )
        scored["rank_order"] = scored.groupby("anchor_product_id").cumcount() + 1
        return scored.loc[scored["rank_order"] <= top_k].reset_index(drop=True)

    logger.info("Building Spark batch scoring plan with model '{}' (top_k={}).", model_uri, top_k)
    spark_session = candidates_df.sparkSession
    score_udf = mlflow.pyfunc.spark_udf(
        spark=spark_session,
        model_uri=model_uri,
        result_type="double",
        env_manager="local",
    )
    rank_win = Window.partitionBy("anchor_product_id").orderBy(
        F.col("lgbm_rank_score").desc(), F.col("candidate_product_id").asc()
    )
    feature_struct = F.struct(*[F.col(c) for c in RANKER_FEATURE_COLUMNS])
    scored_candidates = candidates_df.withColumns({"lgbm_rank_score": score_udf(feature_struct)})
    ranked_candidates = scored_candidates.withColumns({"rank_order": F.row_number().over(rank_win)})
    return ranked_candidates.filter(F.col("rank_order") <= F.lit(top_k))
