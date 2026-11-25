"""Spark mapInPandas Ask-and-Tell Optuna hyperparameter optimization for LightGBM LGBMRanker."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, cast

import lightgbm as lgb
import mlflow
import numpy as np
import optuna
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql.types import DoubleType, IntegerType, StringType, StructField, StructType

from src.python.modules.evaluation.model_governance import compute_ndcg_at_k
from src.python.modules.training.ranker_datasets import RankingFoldDataset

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


def _suggest_ranker_params(trial: optuna.Trial) -> dict[str, Any]:
    """Sample a LightGBM LambdaRank hyperparameter configuration from Optuna TPE."""
    return {
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 15, 63),
        "max_depth": trial.suggest_int("max_depth", 3, 8),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 40),
        "subsample": trial.suggest_float("subsample", 0.65, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 5.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        "n_estimators": trial.suggest_int("n_estimators", 40, 200),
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
) -> tuple[float, int]:
    """Train one LGBMRanker candidate with early stopping and return (val_ndcg_at_10, best_iteration)."""
    model = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        ndcg_eval_at=[10],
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
        eval_at=[10],
        callbacks=[lgb.early_stopping(stopping_rounds=20, verbose=False)],
    )
    val_preds = np.asarray(model.predict(x_val), dtype=float)
    val_ndcg = compute_ndcg_at_k(y_val, val_preds, group_val, k=10)
    best_iter = int(getattr(model, "best_iteration_", 0) or params.get("n_estimators", 50))
    return val_ndcg, max(1, best_iter)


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

    x_train_pd = train_fold.features_df.copy()
    y_train_np = train_fold.labels.to_numpy(dtype=float)
    group_train = list(train_fold.group_sizes)

    x_val_pd = val_fold.features_df.copy()
    y_val_np = val_fold.labels.to_numpy(dtype=float)
    group_val = list(val_fold.group_sizes)

    use_spark = spark is not None and spark_parallelism > 1
    wave_size = max(1, spark_parallelism) if use_spark else 1

    best_iteration_by_trial: dict[int, int] = {}
    remaining = max(1, n_trials)

    while remaining > 0:
        current_wave = min(wave_size, remaining)
        asked_trials = [study.ask() for _ in range(current_wave)]
        trial_specs: list[dict[str, Any]] = [
            {"trial_number": int(t.number), "params_json": json.dumps(_suggest_ranker_params(t))} for t in asked_trials
        ]

        if use_spark and spark is not None:
            specs_df = spark.createDataFrame(trial_specs).repartition(current_wave)

            def _worker_eval(iterator: Iterator[pd.DataFrame]) -> Iterator[pd.DataFrame]:
                for batch in iterator:
                    rows: list[dict[str, Any]] = []
                    for row in batch.itertuples(index=False):
                        trial_num = int(str(row.trial_number))
                        trial_params = json.loads(str(row.params_json))
                        ndcg, best_it = _evaluate_single_ranker_trial(
                            params=trial_params,
                            x_train=x_train_pd,
                            y_train=y_train_np,
                            group_train=group_train,
                            x_val=x_val_pd,
                            y_val=y_val_np,
                            group_val=group_val,
                            seed=seed + trial_num,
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
            wave_results = {
                int(r["trial_number"]): (float(r["val_ndcg_at_10"]), int(r["best_iteration"]))
                for r in results_pdf.to_dict(orient="records")
            }
        else:
            wave_results = {}
            for spec in trial_specs:
                trial_num = int(spec["trial_number"])
                trial_params = json.loads(str(spec["params_json"]))
                wave_results[trial_num] = _evaluate_single_ranker_trial(
                    params=trial_params,
                    x_train=x_train_pd,
                    y_train=y_train_np,
                    group_train=group_train,
                    x_val=x_val_pd,
                    y_val=y_val_np,
                    group_val=group_val,
                    seed=seed + trial_num,
                )

        for trial_obj, spec in zip(asked_trials, trial_specs, strict=True):
            trial_num = int(spec["trial_number"])
            val_ndcg, best_it = wave_results[trial_num]
            best_iteration_by_trial[trial_num] = best_it
            study.tell(trial_obj, val_ndcg)

            if mlflow.active_run() is not None:
                with mlflow.start_run(run_name=f"optuna_trial_{trial_num:03d}", nested=True):
                    mlflow.log_params(json.loads(str(spec["params_json"])))
                    mlflow.log_metric("val_ndcg_at_10", val_ndcg)
                    mlflow.log_metric("best_iteration", float(best_it))

        remaining -= current_wave

    best_trial = study.best_trial
    best_params = dict(best_trial.params)
    best_iter = best_iteration_by_trial.get(int(best_trial.number), int(best_params.get("n_estimators", 50)))

    return RankerHpoResult(
        best_params=best_params,
        best_val_ndcg_at_10=float(best_trial.value or 0.0),
        best_iteration=best_iter,
        total_trials=len(study.trials),
    )
