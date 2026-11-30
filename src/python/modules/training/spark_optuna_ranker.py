"""Spark mapInPandas Ask-and-Tell Optuna hyperparameter optimization for LightGBM LGBMRanker."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any, cast

import lightgbm as lgb
import mlflow
import numpy as np
import optuna
import pandas as pd
from loguru import logger
from pydantic import ConfigDict
from pydantic.dataclasses import dataclass
from pyspark.sql import SparkSession
from pyspark.sql.types import DoubleType, IntegerType, StringType, StructField, StructType

from src.python.modules.evaluation.model_governance import compute_ndcg_at_k
from src.python.modules.training.ranker_datasets import RankingFoldDataset
from src.python.modules.utils.progress import ProgressTracker

optuna.logging.set_verbosity(optuna.logging.WARNING)

_TRIAL_OUTPUT_SCHEMA = StructType(
    [
        StructField("trial_number", IntegerType(), nullable=False),
        StructField("params_json", StringType(), nullable=False),
        StructField("val_ndcg_at_10", DoubleType(), nullable=False),
        StructField("best_iteration", IntegerType(), nullable=False),
    ]
)


@dataclass(frozen=True)
class RankerHpoResult:
    """Immutable summary of a Spark-distributed Optuna LGBMRanker HPO study."""

    best_params: dict[str, Any]
    best_val_ndcg_at_10: float
    best_iteration: int
    total_trials: int


@dataclass(frozen=True, config=ConfigDict(arbitrary_types_allowed=True))
class _TrialDatasetBundle:
    """Serializable train/validation arrays bundled for local or Spark worker trial evaluation."""

    x_train: pd.DataFrame
    y_train: np.ndarray
    group_train: list[int]
    x_val: pd.DataFrame
    y_val: np.ndarray
    group_val: list[int]
    seed: int


# Hyperparameter search space boundaries and evaluation defaults with rationale
DEFAULT_RANKER_EVAL_AT_K: int = 10  # Position cutoff K for NDCG@K ranking evaluation
DEFAULT_EARLY_STOPPING_ROUNDS: int = 20  # Number of non-improving boosting rounds before stopping
DEFAULT_FALLBACK_ESTIMATORS: int = 50  # Fallback tree count when best_iteration_ is zero/unset

DEFAULT_LR_MIN: float = 0.02  # Lower bound for logarithmic learning rate search
DEFAULT_LR_MAX: float = 0.15  # Upper bound for logarithmic learning rate search
DEFAULT_NUM_LEAVES_MIN: int = 15  # Minimum tree leaf count
DEFAULT_NUM_LEAVES_MAX: int = 63  # Maximum tree leaf count (balanced for 360-SKU scale)
DEFAULT_MAX_DEPTH_MIN: int = 3  # Minimum maximum tree depth
DEFAULT_MAX_DEPTH_MAX: int = 8  # Maximum tree depth to control overfitting
DEFAULT_MIN_CHILD_SAMPLES_MIN: int = 5  # Minimum samples required in a leaf node
DEFAULT_MIN_CHILD_SAMPLES_MAX: int = 40  # Maximum child sample threshold
DEFAULT_SUBSAMPLE_MIN: float = 0.65  # Minimum row subsampling ratio
DEFAULT_COLSAMPLE_MIN: float = 0.65  # Minimum feature column subsampling ratio
DEFAULT_REG_ALPHA_MAX: float = 5.0  # L1 regularization upper bound
DEFAULT_REG_LAMBDA_MAX: float = 10.0  # L2 regularization upper bound
DEFAULT_N_ESTIMATORS_MIN: int = 40  # Minimum boosting rounds
DEFAULT_N_ESTIMATORS_MAX: int = 200  # Maximum boosting rounds


def _suggest_ranker_params(trial: optuna.Trial) -> dict[str, Any]:
    """Sample a LightGBM LambdaRank hyperparameter configuration from Optuna TPE."""
    return {
        "learning_rate": trial.suggest_float("learning_rate", DEFAULT_LR_MIN, DEFAULT_LR_MAX, log=True),
        "num_leaves": trial.suggest_int("num_leaves", DEFAULT_NUM_LEAVES_MIN, DEFAULT_NUM_LEAVES_MAX),
        "max_depth": trial.suggest_int("max_depth", DEFAULT_MAX_DEPTH_MIN, DEFAULT_MAX_DEPTH_MAX),
        "min_child_samples": trial.suggest_int(
            "min_child_samples", DEFAULT_MIN_CHILD_SAMPLES_MIN, DEFAULT_MIN_CHILD_SAMPLES_MAX
        ),
        "subsample": trial.suggest_float("subsample", DEFAULT_SUBSAMPLE_MIN, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", DEFAULT_COLSAMPLE_MIN, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, DEFAULT_REG_ALPHA_MAX, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, DEFAULT_REG_LAMBDA_MAX, log=True),
        "n_estimators": trial.suggest_int("n_estimators", DEFAULT_N_ESTIMATORS_MIN, DEFAULT_N_ESTIMATORS_MAX),
    }


def _evaluate_single_ranker_trial(
    params: dict[str, Any],
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    group_train: list[int],
    x_val: pd.DataFrame,
    y_val: np.ndarray,
    group_val: list[int],
    seed: int = 42,
    eval_at_k: int = DEFAULT_RANKER_EVAL_AT_K,
    stopping_rounds: int = DEFAULT_EARLY_STOPPING_ROUNDS,
    fallback_estimators: int = DEFAULT_FALLBACK_ESTIMATORS,
) -> tuple[float, int]:
    """Train one LGBMRanker candidate with early stopping and return (val_ndcg_at_k, best_iteration)."""
    model = lgb.LGBMRanker(
        objective="lambdarank",
        eval_at=[eval_at_k],
        random_state=seed,
        n_jobs=1,
        verbosity=-1,
        **params,
    )
    model.fit(
        x_train,
        y_train,
        group=group_train,
        eval_set=[(x_val, y_val)],
        eval_group=[group_val],
        callbacks=[lgb.early_stopping(stopping_rounds=stopping_rounds, verbose=False)],
    )
    val_preds = np.asarray(model.predict(x_val), dtype=float)
    val_ndcg = compute_ndcg_at_k(y_val, val_preds, group_val, k=eval_at_k)
    best_iter = int(getattr(model, "best_iteration_", 0) or params.get("n_estimators", fallback_estimators))
    return val_ndcg, max(1, best_iter)


def _evaluate_trial_wave_spark(
    spark: SparkSession,
    trial_specs: list[dict[str, Any]],
    bundle: _TrialDatasetBundle,
) -> dict[int, tuple[float, int]]:
    """Evaluate a parallel wave of Optuna trial specs across Spark workers using `mapInPandas`."""
    specs_df = spark.createDataFrame(trial_specs).repartition(len(trial_specs))
    x_train_pd, y_train_np, group_train = bundle.x_train, bundle.y_train, bundle.group_train
    x_val_pd, y_val_np, group_val = bundle.x_val, bundle.y_val, bundle.group_val
    base_seed = bundle.seed

    def _worker_eval(iterator: Iterator[pd.DataFrame]) -> Iterator[pd.DataFrame]:
        """Evaluate assigned Optuna trial parameter batches on a Spark executor worker."""
        for batch in iterator:
            rows: list[dict[str, Any]] = []
            for row in batch.itertuples(index=False):
                trial_num = int(str(row.trial_number))
                ndcg, best_it = _evaluate_single_ranker_trial(
                    params=json.loads(str(row.params_json)),
                    x_train=x_train_pd,
                    y_train=y_train_np,
                    group_train=group_train,
                    x_val=x_val_pd,
                    y_val=y_val_np,
                    group_val=group_val,
                    seed=base_seed + trial_num,
                )
                rows.append(
                    {
                        "trial_number": trial_num,
                        "params_json": str(row.params_json),
                        "val_ndcg_at_10": float(ndcg),
                        "best_iteration": int(best_it),
                    }
                )
            yield pd.DataFrame(rows)

    results_pdf = cast(pd.DataFrame, specs_df.mapInPandas(_worker_eval, schema=_TRIAL_OUTPUT_SCHEMA).toPandas())
    return {
        int(r["trial_number"]): (float(r["val_ndcg_at_10"]), int(r["best_iteration"]))
        for r in results_pdf.to_dict(orient="records")
    }


def _evaluate_trial_wave_local(
    trial_specs: list[dict[str, Any]],
    bundle: _TrialDatasetBundle,
) -> dict[int, tuple[float, int]]:
    """Evaluate a wave of Optuna trial specs sequentially in the local driver process."""
    return {
        int(spec["trial_number"]): _evaluate_single_ranker_trial(
            params=json.loads(str(spec["params_json"])),
            x_train=bundle.x_train,
            y_train=bundle.y_train,
            group_train=bundle.group_train,
            x_val=bundle.x_val,
            y_val=bundle.y_val,
            group_val=bundle.group_val,
            seed=bundle.seed + int(spec["trial_number"]),
        )
        for spec in trial_specs
    }


def _record_wave_trials(
    study: optuna.Study,
    asked_trials: list[optuna.Trial],
    trial_specs: list[dict[str, Any]],
    wave_results: dict[int, tuple[float, int]],
    best_iteration_by_trial: dict[int, int],
) -> None:
    """Report wave metrics back to Optuna and log nested child runs when an MLflow run is active."""
    has_active_run = mlflow.active_run() is not None
    for trial_obj, spec in zip(asked_trials, trial_specs, strict=True):
        trial_num = int(spec["trial_number"])
        val_ndcg, best_it = wave_results[trial_num]
        best_iteration_by_trial[trial_num] = best_it
        study.tell(trial_obj, val_ndcg)
        if has_active_run:
            with mlflow.start_run(run_name=f"optuna_trial_{trial_num:03d}", nested=True):
                mlflow.log_params(json.loads(str(spec["params_json"])))
                mlflow.log_metric("val_ndcg_at_10", val_ndcg)
                mlflow.log_metric("best_iteration", float(best_it))


def _build_trial_dataset_bundle(
    train_fold: RankingFoldDataset,
    val_fold: RankingFoldDataset,
    seed: int,
) -> _TrialDatasetBundle:
    """Build an immutable dataset bundle shared across Spark or local Optuna HPO trial waves."""
    return _TrialDatasetBundle(
        x_train=train_fold.features_df.copy(),
        y_train=train_fold.labels.to_numpy(dtype=float),
        group_train=list(train_fold.group_sizes),
        x_val=val_fold.features_df.copy(),
        y_val=val_fold.labels.to_numpy(dtype=float),
        group_val=list(val_fold.group_sizes),
        seed=seed,
    )


def _execute_hpo_waves(
    study: optuna.Study,
    spark: SparkSession | None,
    bundle: _TrialDatasetBundle,
    *,
    total_trials: int,
    wave_size: int,
    use_spark: bool,
) -> dict[int, int]:
    """Run Ask-and-Tell HPO waves via Spark mapInPandas or local sequential evaluation."""
    remaining = total_trials
    best_iteration_by_trial: dict[int, int] = {}
    with ProgressTracker(desc="Running Optuna LGBMRanker HPO", total=total_trials, unit="trial") as progress:
        while remaining > 0:
            current_wave = min(wave_size, remaining)
            asked_trials = [study.ask() for _ in range(current_wave)]
            trial_specs = [
                {"trial_number": int(t.number), "params_json": json.dumps(_suggest_ranker_params(t))}
                for t in asked_trials
            ]
            wave_results = (
                _evaluate_trial_wave_spark(spark, trial_specs, bundle)
                if use_spark and spark is not None
                else _evaluate_trial_wave_local(trial_specs, bundle)
            )
            _record_wave_trials(study, asked_trials, trial_specs, wave_results, best_iteration_by_trial)
            remaining -= current_wave
            progress.update(current_wave)
    return best_iteration_by_trial


@mlflow.trace(name="run_spark_optuna_lgbm_ranker_hpo")
def run_spark_optuna_lgbm_ranker_hpo(
    spark: SparkSession | None,
    train_fold: RankingFoldDataset,
    val_fold: RankingFoldDataset,
    n_trials: int = 20,
    spark_parallelism: int = 4,
    seed: int = 42,
) -> RankerHpoResult:
    """Execute Ask-and-Tell Optuna trials (via Spark mapInPandas when parallelism > 1) optimizing val NDCG@10."""
    if train_fold.features_df.empty or val_fold.features_df.empty:
        raise ValueError("Train and Validation RankingFoldDataset instances must be non-empty for HPO.")

    mlflow.lightgbm.autolog(log_models=False, silent=True)
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        study_name="lgbm_product_similarity_ranker_hpo",
    )
    bundle = _build_trial_dataset_bundle(train_fold, val_fold, seed)
    use_spark = spark is not None and spark_parallelism > 1
    wave_size = max(1, spark_parallelism) if use_spark else 1
    total_trials = max(1, n_trials)

    logger.info(
        "Starting Optuna LGBMRanker HPO: total_trials={}, mode='{}', wave_size={}, train_rows={}, val_rows={}.",
        total_trials,
        "spark_mapInPandas" if use_spark else "local_sequential",
        wave_size,
        len(bundle.x_train),
        len(bundle.x_val),
    )
    best_iteration_by_trial = _execute_hpo_waves(
        study, spark, bundle, total_trials=total_trials, wave_size=wave_size, use_spark=use_spark
    )

    best_trial = study.best_trial
    best_params = dict(best_trial.params)
    best_val_ndcg = float(best_trial.value) if best_trial.value is not None else 0.0
    best_iter = best_iteration_by_trial.get(
        int(best_trial.number), int(best_params.get("n_estimators", DEFAULT_FALLBACK_ESTIMATORS))
    )
    logger.info(
        "Optuna HPO finished {} trials: best_trial=#{} val_ndcg@10={:.4f}, best_iteration={}.",
        len(study.trials),
        best_trial.number,
        best_val_ndcg,
        best_iter,
    )
    return RankerHpoResult(
        best_params=best_params,
        best_val_ndcg_at_10=best_val_ndcg,
        best_iteration=best_iter,
        total_trials=len(study.trials),
    )
