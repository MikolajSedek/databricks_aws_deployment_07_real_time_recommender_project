"""Disjoint sliding point-in-time [Feature -> Label] folds, graded relevance & single-feature leakage guard."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import cast

import lightgbm as lgb
import numpy as np
import pandas as pd
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from src.python.modules.features.similarity_engineering import (
    build_category_subcategory_bestsellers,
    build_product_to_product_candidates,
    build_subcategory_and_category_similarities,
    score_events_with_points_and_decay,
)
from src.python.modules.utils.config import RANKER_FEATURE_COLUMNS


@dataclass(frozen=True)
class RankingFoldDataset:
    """Immutable LightGBM ranking dataset containing features, graded labels (0..4), and query groups."""

    features_df: pd.DataFrame
    labels: pd.Series
    group_sizes: list[int]
    anchor_ids: list[str]
    fold_name: str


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


def _build_single_disjoint_fold(
    silver_events_df: DataFrame,
    products_df: DataFrame,
    feature_start: datetime,
    feature_end: datetime,
    label_end: datetime,
    fold_name: str,
    visual_sim_df: DataFrame | None = None,
    top_k_candidates: int = 50,
) -> RankingFoldDataset:
    """Compute Stage-1 features inside [feature_start, feature_end) and graded labels in [feature_end, label_end)."""
    base_events = (
        silver_events_df
        if "event_timestamp" in silver_events_df.columns
        else silver_events_df.withColumns(
            {"event_timestamp": F.timestamp_millis(F.col("event_timestamp_ms").cast("bigint"))}
        )
    )

    feature_events = base_events.filter(
        (F.col("event_timestamp") >= F.lit(feature_start).cast("timestamp"))
        & (F.col("event_timestamp") < F.lit(feature_end).cast("timestamp"))
    )
    label_events = base_events.filter(
        (F.col("event_timestamp") >= F.lit(feature_end).cast("timestamp"))
        & (F.col("event_timestamp") < F.lit(label_end).cast("timestamp"))
    )

    scored_feat = score_events_with_points_and_decay(feature_events, reference_time=feature_end)
    bestsellers_df = build_category_subcategory_bestsellers(scored_feat, products_df)
    subcat_sim_df, _ = build_subcategory_and_category_similarities(scored_feat, products_df)
    candidates_df = build_product_to_product_candidates(
        scored_events_df=scored_feat,
        products_df=products_df,
        bestsellers_df=bestsellers_df,
        subcat_sim_df=subcat_sim_df,
        visual_sim_df=visual_sim_df,
        top_k_candidates=top_k_candidates,
    )

    # Graded relevance (0..4) from future label window within 24h after anchor interaction
    label_pairs = (
        label_events.alias("a")
        .join(
            label_events.alias("b"),
            (F.col("a.user_id") == F.col("b.user_id"))
            & (F.col("a.product_id") != F.col("b.product_id"))
            & (F.col("b.event_timestamp") >= F.col("a.event_timestamp"))
            & (
                F.unix_timestamp(F.col("b.event_timestamp")) - F.unix_timestamp(F.col("a.event_timestamp"))
                <= F.lit(86400)
            ),
            how="inner",
        )
        .groupBy(
            F.col("a.product_id").alias("anchor_product_id"),
            F.col("b.product_id").alias("candidate_product_id"),
        )
        .agg(
            F.max(F.when(F.col("b.event_type") == F.lit("PRODUCT_PURCHASED"), F.lit(4)).otherwise(F.lit(0))).alias(
                "rel_purchase"
            ),
            F.max(
                F.when(
                    F.col("b.event_type").isin("PRODUCT_ADDED_TO_CART", "PRODUCT_PURCHASE_STARTED"), F.lit(3)
                ).otherwise(F.lit(0))
            ).alias("rel_cart"),
            F.max(
                F.when(F.col("b.event_type") == F.lit("PRODUCT_ADD_TO_WISHLIST"), F.lit(2)).otherwise(F.lit(0))
            ).alias("rel_wishlist"),
            F.sum(F.when(F.col("b.event_type") == F.lit("PRODUCT_CLICK"), F.lit(1)).otherwise(F.lit(0))).alias(
                "click_cnt"
            ),
        )
        .withColumns(
            {
                "relevance_label": F.greatest(
                    F.col("rel_purchase"),
                    F.col("rel_cart"),
                    F.col("rel_wishlist"),
                    F.when(F.col("click_cnt") >= F.lit(2), F.lit(2))
                    .when(F.col("click_cnt") == F.lit(1), F.lit(1))
                    .otherwise(F.lit(0)),
                )
            }
        )
        .select("anchor_product_id", "candidate_product_id", "relevance_label")
    )

    joined_df = (
        candidates_df.join(label_pairs, on=["anchor_product_id", "candidate_product_id"], how="left")
        .withColumns({"relevance_label": F.coalesce(F.col("relevance_label"), F.lit(0)).cast("int")})
        .select("anchor_product_id", "candidate_product_id", *RANKER_FEATURE_COLUMNS, "relevance_label")
        .orderBy("anchor_product_id", "candidate_product_id")
    )

    pdf = cast(pd.DataFrame, joined_df.toPandas())
    if pdf.empty:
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

    return RankingFoldDataset(
        features_df=features_df,
        labels=labels,
        group_sizes=group_sizes,
        anchor_ids=anchor_ids,
        fold_name=fold_name,
    )


def build_disjoint_ranking_folds(
    silver_events_df: DataFrame,
    products_df: DataFrame,
    reference_time: datetime,
    visual_sim_df: DataFrame | None = None,
    top_k_candidates: int = 50,
) -> tuple[RankingFoldDataset, RankingFoldDataset, RankingFoldDataset]:
    """Construct strictly disjoint Train, Validation, and Holdout Test [Feature -> Label] folds.

    Windows relative to reference cutoff T:
    - Train Fold: Features [T-30d, T-14d) -> Future Labels [T-14d, T-9d)
    - Validation Fold: Features [T-25d, T-9d) -> Future Labels [T-9d, T-4d)
    - Holdout Test Fold: Features [T-20d, T-4d) -> Future Labels [T-4d, T)

    Static product visual similarity (`visual_sim_df`) is derived exclusively from product photos
    and is therefore 100% leakage-free across all three temporal folds.
    """
    t_ref = reference_time.astimezone(UTC) if reference_time.tzinfo else reference_time.replace(tzinfo=UTC)

    train_fold = _build_single_disjoint_fold(
        silver_events_df=silver_events_df,
        products_df=products_df,
        feature_start=t_ref - timedelta(days=30),
        feature_end=t_ref - timedelta(days=14),
        label_end=t_ref - timedelta(days=9),
        fold_name="train",
        visual_sim_df=visual_sim_df,
        top_k_candidates=top_k_candidates,
    )
    val_fold = _build_single_disjoint_fold(
        silver_events_df=silver_events_df,
        products_df=products_df,
        feature_start=t_ref - timedelta(days=25),
        feature_end=t_ref - timedelta(days=9),
        label_end=t_ref - timedelta(days=4),
        fold_name="validation",
        visual_sim_df=visual_sim_df,
        top_k_candidates=top_k_candidates,
    )
    test_fold = _build_single_disjoint_fold(
        silver_events_df=silver_events_df,
        products_df=products_df,
        feature_start=t_ref - timedelta(days=20),
        feature_end=t_ref - timedelta(days=4),
        label_end=t_ref,
        fold_name="holdout_test",
        visual_sim_df=visual_sim_df,
        top_k_candidates=top_k_candidates,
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
    max_allowed_single_feature_ndcg: float = 0.98,
) -> dict[str, float]:
    """Fail-fast leakage guard verifying no single feature trivially reproduces future relevance labels."""
    if train_fold.features_df.empty or val_fold.features_df.empty:
        return {}

    per_feature_ndcg: dict[str, float] = {}
    y_train = train_fold.labels.to_numpy(dtype=float)
    y_val = val_fold.labels.to_numpy(dtype=float)

    for col_name in train_fold.features_df.columns:
        stump = lgb.LGBMRanker(
            objective="lambdarank",
            n_estimators=15,
            max_depth=1,
            num_leaves=2,
            min_child_samples=max(2, min(10, len(y_train) // 4)),
            learning_rate=0.1,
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
        score = _compute_ndcg_at_k_numpy(y_val, preds, val_fold.group_sizes, k=10)
        per_feature_ndcg[str(col_name)] = score
        if score > max_allowed_single_feature_ndcg:
            raise ValueError(
                f"Potential target leakage detected: single feature '{col_name}' achieved "
                f"validation NDCG@10={score:.4f} > threshold {max_allowed_single_feature_ndcg:.4f}."
            )

    return per_feature_ndcg
