"""NDCG@10 / MAP@10 holdout gating and Unity Catalog @Champion / @Challenger alias promotion."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import mlflow
import numpy as np
from loguru import logger
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from pydantic.dataclasses import dataclass

if TYPE_CHECKING:
    from src.python.modules.training.ranker_datasets import RankingFoldDataset


@dataclass(frozen=True)
class GovernanceDecision:
    """Immutable promotion decision for a candidate LightGBM ranker version."""

    promoted_alias: str
    candidate_ndcg_at_10: float
    candidate_map_at_10: float
    champion_ndcg_at_10: float | None
    reason: str


def compute_ndcg_at_k(
    labels: list[float] | np.ndarray,
    scores: list[float] | np.ndarray,
    group_sizes: list[int],
    k: int = 10,
) -> float:
    """Compute mean Normalized Discounted Cumulative Gain at K across ranking query groups."""
    y_all = np.asarray(labels, dtype=float)
    s_all = np.asarray(scores, dtype=float)
    if sum(group_sizes) != len(y_all) or len(y_all) != len(s_all):
        raise ValueError("labels, scores, and sum(group_sizes) must have identical lengths.")

    ndcgs: list[float] = []
    offset = 0
    for size in group_sizes:
        y_true = y_all[offset : offset + size]
        y_score = s_all[offset : offset + size]
        offset += size
        if size == 0 or float(np.max(y_true)) <= 0.0:
            continue
        order = np.argsort(-y_score, kind="mergesort")[:k]
        ideal_order = np.argsort(-y_true, kind="mergesort")[:k]
        discounts = np.log2(np.arange(2, len(order) + 2, dtype=float))
        dcg = float(np.sum((np.power(2.0, y_true[order]) - 1.0) / discounts))
        idcg = float(np.sum((np.power(2.0, y_true[ideal_order]) - 1.0) / discounts))
        ndcgs.append(dcg / idcg if idcg > 0.0 else 0.0)

    return float(np.mean(ndcgs)) if ndcgs else 0.0


def compute_map_at_k(
    labels: list[float] | np.ndarray,
    scores: list[float] | np.ndarray,
    group_sizes: list[int],
    k: int = 10,
    positive_threshold: float = 1.0,
) -> float:
    """Compute Mean Average Precision at K across query groups treating labels >= threshold as relevant."""
    y_all = np.asarray(labels, dtype=float)
    s_all = np.asarray(scores, dtype=float)
    if sum(group_sizes) != len(y_all) or len(y_all) != len(s_all):
        raise ValueError("labels, scores, and sum(group_sizes) must have identical lengths.")

    aps: list[float] = []
    offset = 0
    for size in group_sizes:
        y_true = y_all[offset : offset + size]
        y_score = s_all[offset : offset + size]
        offset += size
        total_pos = int(np.sum(y_true >= positive_threshold))
        if size == 0 or total_pos == 0:
            continue
        order = np.argsort(-y_score, kind="mergesort")[:k]
        hits = 0
        precision_sum = 0.0
        for rank_idx, item_idx in enumerate(order, start=1):
            if y_true[item_idx] >= positive_threshold:
                hits += 1
                precision_sum += hits / float(rank_idx)
        aps.append(precision_sum / float(min(k, total_pos)))

    return float(np.mean(aps)) if aps else 0.0


def _score_model_uri(model_uri: str, features_df: Any) -> np.ndarray:
    """Load an MLflow PyFunc model by URI and return 1D float prediction scores."""
    logger.debug("Loading MLflow PyFunc model '{}' to score {} rows.", model_uri, len(features_df))
    loaded = mlflow.pyfunc.load_model(model_uri)
    raw_preds = loaded.predict(features_df)
    arr = raw_preds.to_numpy(dtype=float) if hasattr(raw_preds, "to_numpy") else np.asarray(raw_preds, dtype=float)
    return np.asarray(arr, dtype=float).reshape(-1)


def _evaluate_incumbent_champion(
    mlflow_client: MlflowClient,
    model_name_fqn: str,
    candidate_version: str,
    test_fold: RankingFoldDataset,
    y_test: np.ndarray,
) -> tuple[str | None, float | None]:
    """Fetch and evaluate the current `@Champion` version on the same holdout fold, if one exists."""
    try:
        champion_mv = mlflow_client.get_model_version_by_alias(model_name_fqn, "Champion")
    except MlflowException:
        logger.info(
            "No existing @Champion alias found for '{}'; candidate competes against min gate only.", model_name_fqn
        )
        return None, None

    champion_version = str(champion_mv.version)
    if champion_version == str(candidate_version):
        return champion_version, None

    champion_scores = _score_model_uri(f"models:/{model_name_fqn}@Champion", test_fold.features_df)
    champion_ndcg = compute_ndcg_at_k(y_test, champion_scores, test_fold.group_sizes, k=10)
    logger.info(
        "Evaluated existing @Champion '{}' v{}: holdout NDCG@10={:.4f}.",
        model_name_fqn,
        champion_version,
        champion_ndcg,
    )
    return champion_version, champion_ndcg


def _assign_challenger_decision(
    mlflow_client: MlflowClient,
    model_name_fqn: str,
    candidate_version: str,
    *,
    candidate_ndcg: float,
    candidate_map: float,
    champion_ndcg: float | None,
    reason: str,
    is_gate_rejection: bool,
) -> GovernanceDecision:
    """Assign `@Challenger` alias to a non-promoted candidate and construct its `GovernanceDecision`."""
    mlflow_client.set_registered_model_alias(model_name_fqn, "Challenger", str(candidate_version))
    if is_gate_rejection:
        logger.warning("Governance gate rejected promotion for '{}': {}", model_name_fqn, reason)
    else:
        logger.info("Governance gate retained incumbent @Champion for '{}': {}", model_name_fqn, reason)
    return GovernanceDecision(
        promoted_alias="Challenger",
        candidate_ndcg_at_10=candidate_ndcg,
        candidate_map_at_10=candidate_map,
        champion_ndcg_at_10=champion_ndcg,
        reason=reason,
    )


def _promote_candidate_to_champion(
    mlflow_client: MlflowClient,
    model_name_fqn: str,
    candidate_version: str,
    *,
    champion_version: str | None,
    candidate_ndcg: float,
    candidate_map: float,
    champion_ndcg: float | None,
) -> GovernanceDecision:
    """Promote candidate version to `@Champion` and archive any prior champion as `@PreviousChampion`."""
    if champion_version is not None and champion_version != str(candidate_version):
        mlflow_client.set_registered_model_alias(model_name_fqn, "PreviousChampion", champion_version)
        logger.info("Moved prior @Champion '{}' v{} -> @PreviousChampion.", model_name_fqn, champion_version)

    mlflow_client.set_registered_model_alias(model_name_fqn, "Champion", str(candidate_version))
    reason = (
        f"Promoted v{candidate_version} to @Champion (NDCG@10={candidate_ndcg:.4f}, "
        f"MAP@10={candidate_map:.4f}, prev_champion_ndcg={champion_ndcg})."
    )
    logger.info("Governance promotion succeeded for '{}': {}", model_name_fqn, reason)
    return GovernanceDecision(
        promoted_alias="Champion",
        candidate_ndcg_at_10=candidate_ndcg,
        candidate_map_at_10=candidate_map,
        champion_ndcg_at_10=champion_ndcg,
        reason=reason,
    )


@mlflow.trace(name="evaluate_and_promote_ranker")
def evaluate_and_promote_ranker(
    model_name_fqn: str,
    candidate_version: str,
    test_fold: RankingFoldDataset,
    min_ndcg_threshold: float = 0.45,
    min_ndcg_delta: float = 0.005,
    client: MlflowClient | None = None,
) -> GovernanceDecision:
    """Compare candidate against current @Champion on the same holdout fold and assign UC aliases."""
    mlflow_client = client or MlflowClient()
    y_test = test_fold.labels.to_numpy(dtype=float)

    candidate_scores = _score_model_uri(f"models:/{model_name_fqn}/{candidate_version}", test_fold.features_df)
    candidate_ndcg = compute_ndcg_at_k(y_test, candidate_scores, test_fold.group_sizes, k=10)
    candidate_map = compute_map_at_k(y_test, candidate_scores, test_fold.group_sizes, k=10)
    logger.info(
        "Evaluated candidate '{}' v{}: holdout NDCG@10={:.4f}, MAP@10={:.4f} (groups={}).",
        model_name_fqn,
        candidate_version,
        candidate_ndcg,
        candidate_map,
        len(test_fold.group_sizes),
    )
    champion_version, champion_ndcg = _evaluate_incumbent_champion(
        mlflow_client, model_name_fqn, candidate_version, test_fold, y_test
    )

    if candidate_ndcg < min_ndcg_threshold:
        reason = (
            f"Candidate v{candidate_version} NDCG@10={candidate_ndcg:.4f} below minimum gate "
            f"{min_ndcg_threshold:.4f}; assigned @Challenger."
        )
        return _assign_challenger_decision(
            mlflow_client,
            model_name_fqn,
            candidate_version,
            candidate_ndcg=candidate_ndcg,
            candidate_map=candidate_map,
            champion_ndcg=champion_ndcg,
            reason=reason,
            is_gate_rejection=True,
        )

    if champion_ndcg is not None and candidate_ndcg < (champion_ndcg + min_ndcg_delta):
        reason = (
            f"Candidate v{candidate_version} NDCG@10={candidate_ndcg:.4f} did not beat "
            f"@Champion v{champion_version} ({champion_ndcg:.4f}) by +{min_ndcg_delta:.4f}; assigned @Challenger."
        )
        return _assign_challenger_decision(
            mlflow_client,
            model_name_fqn,
            candidate_version,
            candidate_ndcg=candidate_ndcg,
            candidate_map=candidate_map,
            champion_ndcg=champion_ndcg,
            reason=reason,
            is_gate_rejection=False,
        )

    return _promote_candidate_to_champion(
        mlflow_client,
        model_name_fqn,
        candidate_version,
        champion_version=champion_version,
        candidate_ndcg=candidate_ndcg,
        candidate_map=candidate_map,
        champion_ndcg=champion_ndcg,
    )
