"""Disjoint sliding point-in-time [Feature -> Label] folds, graded relevance & single-feature leakage guard."""

from __future__ import annotations

import dataclasses
from datetime import UTC, datetime, timedelta
from typing import cast

import lightgbm as lgb
import numpy as np
import pandas as pd
from loguru import logger
from pydantic import ConfigDict
from pydantic.dataclasses import dataclass
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from src.python.modules.features.similarity_engineering import (
    CandidateAuxiliaryTables,
    ProductCandidateConfig,
    build_category_subcategory_bestsellers,
    build_product_to_product_candidates,
    build_subcategory_and_category_similarities,
    score_events_with_points_and_decay,
)
from src.python.modules.utils.config import RANKER_FEATURE_COLUMNS
from src.python.modules.utils.progress import iter_with_progress

# Temporal window constants
DEFAULT_SECONDS_IN_DAY: int = 86400  # 24-hour interaction attribution window

# Graded relevance labels (0..4)
RELEVANCE_PURCHASE: int = 4  # Converted sale
RELEVANCE_CART: int = 3  # High-intent cart or checkout action
RELEVANCE_WISHLIST: int = 2  # Strong intent wishlist save
RELEVANCE_REPEAT_CLICK: int = 2  # Repeated product click
RELEVANCE_SINGLE_CLICK: int = 1  # Single exploratory click
RELEVANCE_NEGATIVE: int = 0  # Uninteracted candidate

# Sliding window day offsets relative to cutoff reference time T
DEFAULT_TRAIN_FEATURE_DAYS_START: int = 30
DEFAULT_TRAIN_FEATURE_DAYS_END: int = 14
DEFAULT_TRAIN_LABEL_DAYS_END: int = 9
DEFAULT_VAL_FEATURE_DAYS_START: int = 25
DEFAULT_VAL_FEATURE_DAYS_END: int = 9
DEFAULT_VAL_LABEL_DAYS_END: int = 4
DEFAULT_TEST_FEATURE_DAYS_START: int = 20
DEFAULT_TEST_FEATURE_DAYS_END: int = 4

# Leakage probe defaults
DEFAULT_LEAKAGE_MAX_ALLOWED_NDCG: float = 0.98
DEFAULT_LEAKAGE_PROBE_ESTIMATORS: int = 15
DEFAULT_LEAKAGE_PROBE_MAX_DEPTH: int = 1
DEFAULT_LEAKAGE_PROBE_NUM_LEAVES: int = 2
DEFAULT_LEAKAGE_PROBE_LR: float = 0.1
DEFAULT_LEAKAGE_EVAL_AT_K: int = 10


@dataclass(frozen=True, config=ConfigDict(arbitrary_types_allowed=True))
class RankingFoldDataset:
    """Immutable LightGBM ranking dataset containing features, graded labels (0..4), and query groups."""

    features_df: pd.DataFrame
    labels: pd.Series
    group_sizes: list[int]
    anchor_ids: list[str]
    fold_name: str


@dataclass(frozen=True)
class DisjointFoldWindowSpec:
    """Sliding point-in-time day offsets and candidate cap governing Train/Val/Test ranking folds."""

    top_k_candidates: int = 50
    train_feature_days_start: int = DEFAULT_TRAIN_FEATURE_DAYS_START
    train_feature_days_end: int = DEFAULT_TRAIN_FEATURE_DAYS_END
    train_label_days_end: int = DEFAULT_TRAIN_LABEL_DAYS_END
    val_feature_days_start: int = DEFAULT_VAL_FEATURE_DAYS_START
    val_feature_days_end: int = DEFAULT_VAL_FEATURE_DAYS_END
    val_label_days_end: int = DEFAULT_VAL_LABEL_DAYS_END
    test_feature_days_start: int = DEFAULT_TEST_FEATURE_DAYS_START
    test_feature_days_end: int = DEFAULT_TEST_FEATURE_DAYS_END


@dataclasses.dataclass(frozen=True)
class _SingleFoldSpec:
    """Concrete feature/label timestamp boundaries and candidate cap for one disjoint fold."""

    feature_start: datetime
    feature_end: datetime
    label_end: datetime
    fold_name: str
    top_k_candidates: int = 50


def _compute_ndcg_at_k_numpy(labels: np.ndarray, scores: np.ndarray, group_sizes: list[int], k: int = 10) -> float:
    """Compute mean NDCG@K across ranking query groups without circular module imports."""
    ndcgs: list[float] = []
    offset = 0
    for size in group_sizes:
        y_true = labels[offset : offset + size]
        y_score = scores[offset : offset + size]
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


def _extract_future_relevance_labels(
    label_events: DataFrame,
    window_seconds: int = DEFAULT_SECONDS_IN_DAY,
) -> DataFrame:
    """Extract graded relevance (0..4) from future label window within time window after anchor interaction."""
    same_user = F.col("a.user_id") == F.col("b.user_id")
    diff_product = F.col("a.product_id") != F.col("b.product_id")
    is_forward = F.col("b.event_timestamp") >= F.col("a.event_timestamp")
    time_diff_sec = F.unix_timestamp(F.col("b.event_timestamp")) - F.unix_timestamp(F.col("a.event_timestamp"))
    within_window = time_diff_sec <= F.lit(window_seconds)
    temporal_label_join = same_user & diff_product & is_forward & within_window

    joined_label_pairs = label_events.alias("a").join(
        label_events.alias("b"),
        temporal_label_join,
        how="inner",
    )

    aggregated_pair_relevance = joined_label_pairs.groupBy(
        F.col("a.product_id").alias("anchor_product_id"),
        F.col("b.product_id").alias("candidate_product_id"),
    ).agg(
        F.max(
            F.when(F.col("b.event_type") == F.lit("PRODUCT_PURCHASED"), F.lit(RELEVANCE_PURCHASE)).otherwise(
                F.lit(RELEVANCE_NEGATIVE)
            )
        ).alias("rel_purchase"),
        F.max(
            F.when(
                F.col("b.event_type").isin("PRODUCT_ADDED_TO_CART", "PRODUCT_PURCHASE_STARTED"),
                F.lit(RELEVANCE_CART),
            ).otherwise(F.lit(RELEVANCE_NEGATIVE))
        ).alias("rel_cart"),
        F.max(
            F.when(F.col("b.event_type") == F.lit("PRODUCT_ADD_TO_WISHLIST"), F.lit(RELEVANCE_WISHLIST)).otherwise(
                F.lit(RELEVANCE_NEGATIVE)
            )
        ).alias("rel_wishlist"),
        F.sum(F.when(F.col("b.event_type") == F.lit("PRODUCT_CLICK"), F.lit(1)).otherwise(F.lit(0))).alias("click_cnt"),
    )

    click_relevance_expr = (
        F.when(F.col("click_cnt") >= F.lit(2), F.lit(RELEVANCE_REPEAT_CLICK))
        .when(F.col("click_cnt") == F.lit(1), F.lit(RELEVANCE_SINGLE_CLICK))
        .otherwise(F.lit(RELEVANCE_NEGATIVE))
    )

    scored_labels_df = aggregated_pair_relevance.withColumns(
        {
            "relevance_label": F.greatest(
                F.col("rel_purchase"),
                F.col("rel_cart"),
                F.col("rel_wishlist"),
                click_relevance_expr,
            )
        }
    )

    return scored_labels_df.select("anchor_product_id", "candidate_product_id", "relevance_label")


def _convert_candidates_to_fold_dataset(joined_df: DataFrame, fold_name: str) -> RankingFoldDataset:
    """Convert Spark candidate and label DataFrame into an immutable pandas RankingFoldDataset."""
    pdf = cast(pd.DataFrame, joined_df.toPandas())
    if pdf.empty:
        logger.warning("Ranking fold '{}' produced 0 candidate rows.", fold_name)
        empty_features = pd.DataFrame(columns=list(RANKER_FEATURE_COLUMNS))
        return RankingFoldDataset(
            features_df=empty_features,
            labels=pd.Series(dtype="int64"),
            group_sizes=[],
            anchor_ids=[],
            fold_name=fold_name,
        )

    grouped_counts = pdf.groupby("anchor_product_id", sort=False).size()
    group_sizes = [int(x) for x in grouped_counts.tolist()]
    anchor_ids = [str(x) for x in grouped_counts.index.tolist()]
    features_df = pdf.loc[:, list(RANKER_FEATURE_COLUMNS)].astype(float).reset_index(drop=True)
    labels = pdf["relevance_label"].astype(int).reset_index(drop=True)
    positive_rows = int((labels > 0).sum())
    logger.info(
        "Built ranking fold '{}': {} rows across {} anchor groups ({} positive labels).",
        fold_name,
        len(features_df),
        len(group_sizes),
        positive_rows,
    )

    return RankingFoldDataset(
        features_df=features_df,
        labels=labels,
        group_sizes=group_sizes,
        anchor_ids=anchor_ids,
        fold_name=fold_name,
    )


def _build_single_disjoint_fold(
    silver_events_df: DataFrame,
    products_df: DataFrame,
    fold_spec: _SingleFoldSpec,
    visual_sim_df: DataFrame | None = None,
) -> RankingFoldDataset:
    """Compute Stage-1 features inside [feature_start, feature_end) and graded labels in [feature_end, label_end)."""
    logger.debug(
        "Constructing disjoint fold '{}': features=[{}, {}), labels=[{}, {}), top_k={}.",
        fold_spec.fold_name,
        fold_spec.feature_start.isoformat(),
        fold_spec.feature_end.isoformat(),
        fold_spec.feature_end.isoformat(),
        fold_spec.label_end.isoformat(),
        fold_spec.top_k_candidates,
    )
    base_events = (
        silver_events_df
        if "event_timestamp" in silver_events_df.columns
        else silver_events_df.withColumns(
            {"event_timestamp": F.timestamp_millis(F.col("event_timestamp_ms").cast("bigint"))}
        )
    )

    feature_events = base_events.filter(
        (F.col("event_timestamp") >= F.lit(fold_spec.feature_start).cast("timestamp"))
        & (F.col("event_timestamp") < F.lit(fold_spec.feature_end).cast("timestamp"))
    )
    label_events = base_events.filter(
        (F.col("event_timestamp") >= F.lit(fold_spec.feature_end).cast("timestamp"))
        & (F.col("event_timestamp") < F.lit(fold_spec.label_end).cast("timestamp"))
    )

    scored_feat = score_events_with_points_and_decay(feature_events, reference_time=fold_spec.feature_end)
    bestsellers_df = build_category_subcategory_bestsellers(scored_feat, products_df)
    subcat_sim_df, _ = build_subcategory_and_category_similarities(scored_feat, products_df)
    candidates_df = build_product_to_product_candidates(
        scored_events_df=scored_feat,
        products_df=products_df,
        aux_tables=CandidateAuxiliaryTables(
            bestsellers_df=bestsellers_df,
            subcat_sim_df=subcat_sim_df,
            visual_sim_df=visual_sim_df,
        ),
        config=ProductCandidateConfig(top_k_candidates=fold_spec.top_k_candidates),
    )

    label_pairs = _extract_future_relevance_labels(label_events)

    joined_df = candidates_df.join(label_pairs, on=["anchor_product_id", "candidate_product_id"], how="left")
    scored_candidates = joined_df.withColumns(
        {"relevance_label": F.coalesce(F.col("relevance_label"), F.lit(RELEVANCE_NEGATIVE)).cast("int")}
    )
    final_fold_df = scored_candidates.select(
        "anchor_product_id", "candidate_product_id", *RANKER_FEATURE_COLUMNS, "relevance_label"
    ).orderBy("anchor_product_id", "candidate_product_id")

    return _convert_candidates_to_fold_dataset(final_fold_df, fold_name=fold_spec.fold_name)


def build_disjoint_ranking_folds(
    silver_events_df: DataFrame,
    products_df: DataFrame,
    reference_time: datetime,
    *,
    visual_sim_df: DataFrame | None = None,
    window_spec: DisjointFoldWindowSpec | None = None,
) -> tuple[RankingFoldDataset, RankingFoldDataset, RankingFoldDataset]:
    """Construct strictly disjoint Train, Validation, and Holdout Test [Feature -> Label] folds.

    Windows relative to reference cutoff T:
    - Train Fold: Features [T - train_feature_days_start, T - train_feature_days_end)
      -> Labels [T - train_feature_days_end, T - train_label_days_end)
    - Validation Fold: Features [T - val_feature_days_start, T - val_feature_days_end)
      -> Labels [T - val_feature_days_end, T - val_label_days_end)
    - Holdout Test Fold: Features [T - test_feature_days_start, T - test_feature_days_end)
      -> Labels [T - test_feature_days_end, T)

    Static product visual similarity (`visual_sim_df`) is time-invariant because it is derived from
    catalog product photography rather than future user interactions, so it introduces no temporal
    target leakage across folds.
    """
    spec = window_spec or DisjointFoldWindowSpec()
    t_ref = reference_time.astimezone(UTC) if reference_time.tzinfo else reference_time.replace(tzinfo=UTC)
    logger.info(
        "Building disjoint temporal ranking folds at reference_time={} (top_k_candidates={}, visual_sim={}).",
        t_ref.isoformat(),
        spec.top_k_candidates,
        visual_sim_df is not None,
    )

    fold_specs = (
        _SingleFoldSpec(
            feature_start=t_ref - timedelta(days=spec.train_feature_days_start),
            feature_end=t_ref - timedelta(days=spec.train_feature_days_end),
            label_end=t_ref - timedelta(days=spec.train_label_days_end),
            fold_name="train",
            top_k_candidates=spec.top_k_candidates,
        ),
        _SingleFoldSpec(
            feature_start=t_ref - timedelta(days=spec.val_feature_days_start),
            feature_end=t_ref - timedelta(days=spec.val_feature_days_end),
            label_end=t_ref - timedelta(days=spec.val_label_days_end),
            fold_name="validation",
            top_k_candidates=spec.top_k_candidates,
        ),
        _SingleFoldSpec(
            feature_start=t_ref - timedelta(days=spec.test_feature_days_start),
            feature_end=t_ref - timedelta(days=spec.test_feature_days_end),
            label_end=t_ref,
            fold_name="holdout_test",
            top_k_candidates=spec.top_k_candidates,
        ),
    )
    train_fold, val_fold, test_fold = (
        _build_single_disjoint_fold(silver_events_df, products_df, fs, visual_sim_df=visual_sim_df) for fs in fold_specs
    )
    return train_fold, val_fold, test_fold


def concat_ranking_folds(first: RankingFoldDataset, second: RankingFoldDataset, fold_name: str) -> RankingFoldDataset:
    """Concatenate two disjoint RankingFoldDataset instances while preserving query group boundaries."""
    combined_features = pd.concat([first.features_df, second.features_df], ignore_index=True)
    combined_labels = pd.concat([first.labels, second.labels], ignore_index=True)
    return RankingFoldDataset(
        features_df=combined_features,
        labels=combined_labels,
        group_sizes=list(first.group_sizes) + list(second.group_sizes),
        anchor_ids=list(first.anchor_ids) + list(second.anchor_ids),
        fold_name=fold_name,
    )


def detect_single_feature_ranking_leakage(
    train_fold: RankingFoldDataset,
    val_fold: RankingFoldDataset,
    max_allowed_single_feature_ndcg: float = DEFAULT_LEAKAGE_MAX_ALLOWED_NDCG,
    probe_estimators: int = DEFAULT_LEAKAGE_PROBE_ESTIMATORS,
    eval_at_k: int = DEFAULT_LEAKAGE_EVAL_AT_K,
) -> dict[str, float]:
    """Fail-fast leakage guard verifying no single feature trivially reproduces future relevance labels."""
    if train_fold.features_df.empty or val_fold.features_df.empty:
        logger.warning("Skipping single-feature leakage guard because train or validation fold is empty.")
        return {}

    per_feature_ndcg: dict[str, float] = {}
    y_train = train_fold.labels.to_numpy(dtype=float)
    y_val = val_fold.labels.to_numpy(dtype=float)
    feature_columns = list(train_fold.features_df.columns)
    logger.info(
        "Running single-feature leakage guard across {} features (threshold NDCG@{}<={:.2f}).",
        len(feature_columns),
        eval_at_k,
        max_allowed_single_feature_ndcg,
    )

    for col_name in iter_with_progress(
        feature_columns,
        "Running single-feature leakage probes",
        total=len(feature_columns),
        unit="feature",
    ):
        stump = lgb.LGBMRanker(
            objective="lambdarank",
            n_estimators=probe_estimators,
            max_depth=DEFAULT_LEAKAGE_PROBE_MAX_DEPTH,
            num_leaves=DEFAULT_LEAKAGE_PROBE_NUM_LEAVES,
            min_child_samples=max(2, min(10, len(y_train) // 4)),
            learning_rate=DEFAULT_LEAKAGE_PROBE_LR,
            random_state=42,
            verbosity=-1,
            n_jobs=1,
        )
        stump.fit(
            train_fold.features_df[[col_name]],
            train_fold.labels,
            group=train_fold.group_sizes,
        )
        preds = np.asarray(stump.predict(val_fold.features_df[[col_name]]), dtype=float)
        score = _compute_ndcg_at_k_numpy(y_val, preds, val_fold.group_sizes, k=eval_at_k)
        per_feature_ndcg[str(col_name)] = score
        if score > max_allowed_single_feature_ndcg:
            logger.error(
                "Target leakage detected on feature '{}': val NDCG@{}={:.4f} > threshold {:.4f}.",
                col_name,
                eval_at_k,
                score,
                max_allowed_single_feature_ndcg,
            )
            raise ValueError(
                f"Potential target leakage detected: single feature '{col_name}' achieved "
                f"validation NDCG@{eval_at_k}={score:.4f} > threshold {max_allowed_single_feature_ndcg:.4f}."
            )
    logger.debug(
        "Single-feature leakage guard completed (max_ndcg={:.4f}).",
        max(per_feature_ndcg.values(), default=0.0),
    )
    return per_feature_ndcg
