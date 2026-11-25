"""Pure functional PySpark behavioral point weighting, time decay, similarities, and bestsellers."""

from __future__ import annotations

from datetime import UTC, datetime

from pyspark.sql import Column, DataFrame, Window
from pyspark.sql import functions as F

from src.python.modules.utils.config import (
    DECAY_LAMBDA_PER_DAY,
    EVENT_POINTS,
    MIN_DECAY_WEIGHT,
)


def compute_event_points_expr(event_type_col: Column) -> Column:
    """Tier-1 Column builder: map validated event_type strings to base behavioral intent points P(e)."""
    mapping_expr = F.lit(0.0)
    for event_name, points in EVENT_POINTS.items():
        mapping_expr = F.when(event_type_col == F.lit(event_name), F.lit(float(points))).otherwise(mapping_expr)
    return mapping_expr.cast("double")


def compute_decay_weight_expr(
    event_ts_col: Column,
    reference_ts_col: Column,
    decay_lambda: float = DECAY_LAMBDA_PER_DAY,
    min_weight: float = MIN_DECAY_WEIGHT,
) -> Column:
    """Tier-1 Column builder: compute bounded exponential half-life decay weight w(dt) = max(w_min, exp(-lambda*dt))."""
    age_seconds = F.unix_timestamp(reference_ts_col) - F.unix_timestamp(event_ts_col)
    age_days = F.greatest(F.lit(0.0), age_seconds.cast("double") / F.lit(86400.0))
    return F.greatest(F.lit(float(min_weight)), F.exp(-F.lit(float(decay_lambda)) * age_days))


def _ensure_event_timestamp(events_df: DataFrame) -> DataFrame:
    """Normalize `event_timestamp` column from `event_timestamp_ms` when not already projected."""
    if "event_timestamp" in events_df.columns:
        return events_df
    return events_df.withColumns({"event_timestamp": F.timestamp_millis(F.col("event_timestamp_ms").cast("bigint"))})


def score_events_with_points_and_decay(
    events_df: DataFrame,
    reference_time: datetime,
    decay_lambda: float = DECAY_LAMBDA_PER_DAY,
    min_weight: float = MIN_DECAY_WEIGHT,
) -> DataFrame:
    """Tier-2 DataFrame transform: attach base event_points, age_days, decay_weight, and decayed_points."""
    ref_utc = reference_time.astimezone(UTC) if reference_time.tzinfo else reference_time.replace(tzinfo=UTC)
    ref_ts_col = F.lit(ref_utc).cast("timestamp")

    return (
        events_df.transform(_ensure_event_timestamp)
        .withColumns(
            {
                "event_points": compute_event_points_expr(F.col("event_type")),
                "age_days": F.greatest(
                    F.lit(0.0),
                    (F.unix_timestamp(ref_ts_col) - F.unix_timestamp(F.col("event_timestamp"))).cast("double")
                    / F.lit(86400.0),
                ),
                "decay_weight": compute_decay_weight_expr(
                    event_ts_col=F.col("event_timestamp"),
                    reference_ts_col=ref_ts_col,
                    decay_lambda=decay_lambda,
                    min_weight=min_weight,
                ),
            }
        )
        .withColumns(
            {
                "decayed_points": F.col("event_points") * F.col("decay_weight"),
            }
        )
    )


def build_category_subcategory_bestsellers(
    scored_events_df: DataFrame,
    products_df: DataFrame,
    bayesian_smoothing_m: float = 5.0,
) -> DataFrame:
    """Build Bayesian-smoothed time-decayed bestsellers ranked at subcategory, category, and global cohort levels."""
    # Per user-product decayed affinity A(u, i)
    user_prod_agg = scored_events_df.groupBy("user_id", "product_id").agg(
        F.sum("decayed_points").alias("user_product_decayed_points"),
        F.sum(F.when(F.col("age_days") <= F.lit(7.0), F.col("decayed_points")).otherwise(F.lit(0.0))).alias(
            "points_7d"
        ),
        F.sum(F.when(F.col("event_type") == F.lit("PRODUCT_PURCHASED"), F.lit(1)).otherwise(F.lit(0))).alias(
            "purchases_cnt"
        ),
    )

    product_stats = user_prod_agg.groupBy("product_id").agg(
        F.sum("user_product_decayed_points").alias("total_decayed_points"),
        F.countDistinct("user_id").cast("double").alias("distinct_users"),
        F.sum("points_7d").alias("total_decayed_points_7d"),
        F.sum("purchases_cnt").alias("total_purchases"),
    )

    joined = products_df.select(
        "product_id",
        "product_name",
        "product_description",
        "category",
        "subcategory",
        "target_gender",
        "target_age_group",
        "style_cluster",
        "unit_price_usd",
        "image_volume_path",
    ).join(product_stats, on="product_id", how="left")

    filled = joined.withColumns(
        {
            "total_decayed_points": F.coalesce(F.col("total_decayed_points"), F.lit(0.0)),
            "distinct_users": F.coalesce(F.col("distinct_users"), F.lit(0.0)),
            "total_decayed_points_7d": F.coalesce(F.col("total_decayed_points_7d"), F.lit(0.0)),
            "total_purchases": F.coalesce(F.col("total_purchases"), F.lit(0)),
        }
    )

    subcat_avg_win = Window.partitionBy("subcategory")
    subcat_rank_win = Window.partitionBy("subcategory").orderBy(
        F.col("bestseller_score").desc(), F.col("product_id").asc()
    )
    cat_rank_win = Window.partitionBy("category").orderBy(F.col("bestseller_score").desc(), F.col("product_id").asc())
    global_cohort_win = Window.partitionBy("target_gender", "target_age_group").orderBy(
        F.col("bestseller_score").desc(), F.col("product_id").asc()
    )

    smoothed = filled.withColumns(
        {
            "subcat_mean_user_points": F.coalesce(
                F.avg(
                    F.when(
                        F.col("distinct_users") > F.lit(0.0),
                        F.col("total_decayed_points") / F.col("distinct_users"),
                    )
                ).over(subcat_avg_win),
                F.lit(1.0),
            ),
            "conversion_velocity_7d_30d": F.col("total_decayed_points_7d")
            / (F.col("total_decayed_points") + F.lit(1.0)),
        }
    ).withColumns(
        {
            "bestseller_score": (
                (F.col("total_decayed_points") + F.lit(bayesian_smoothing_m) * F.col("subcat_mean_user_points"))
                / (F.col("distinct_users") + F.lit(bayesian_smoothing_m))
            )
            * F.log1p(F.col("total_decayed_points")),
        }
    )

    return smoothed.withColumns(
        {
            "subcategory_rank": F.row_number().over(subcat_rank_win),
            "category_rank": F.row_number().over(cat_rank_win),
            "global_gender_age_rank": F.row_number().over(global_cohort_win),
        }
    ).select(
        "product_id",
        "product_name",
        "product_description",
        "category",
        "subcategory",
        "target_gender",
        "target_age_group",
        "style_cluster",
        "unit_price_usd",
        "image_volume_path",
        "total_decayed_points",
        "distinct_users",
        "total_purchases",
        "conversion_velocity_7d_30d",
        "bestseller_score",
        "subcategory_rank",
        "category_rank",
        "global_gender_age_rank",
    )


def build_subcategory_and_category_similarities(
    scored_events_df: DataFrame,
    products_df: DataFrame,
) -> tuple[DataFrame, DataFrame]:
    """Build `subcategory_to_subcategory_similarity` and demographic-guarded `category_to_category_similarity`."""
    prod_meta = products_df.select(
        "product_id",
        "category",
        "subcategory",
        "target_gender",
        "target_age_group",
    )
    enriched = scored_events_df.select("user_id", "product_id", "event_timestamp", "decayed_points").join(
        prod_meta, on="product_id", how="inner"
    )

    # Subcategory-to-Subcategory decayed cosine & transition probability
    user_subcat = enriched.groupBy("user_id", "subcategory").agg(
        F.log1p(F.sum("decayed_points")).alias("subcat_affinity"),
        F.min("event_timestamp").alias("first_ts"),
    )
    subcat_norms = user_subcat.groupBy("subcategory").agg(
        F.sqrt(F.sum(F.col("subcat_affinity") * F.col("subcat_affinity"))).alias("l2_norm"),
        F.countDistinct("user_id").cast("double").alias("user_count"),
    )

    sub_pairs = (
        user_subcat.alias("a")
        .join(
            user_subcat.alias("b"),
            (F.col("a.user_id") == F.col("b.user_id")) & (F.col("a.subcategory") != F.col("b.subcategory")),
            how="inner",
        )
        .groupBy(
            F.col("a.subcategory").alias("anchor_subcategory"),
            F.col("b.subcategory").alias("candidate_subcategory"),
        )
        .agg(
            F.sum(F.col("a.subcat_affinity") * F.col("b.subcat_affinity")).alias("dot_product"),
            F.countDistinct(F.col("a.user_id")).cast("double").alias("co_users"),
            F.sum(F.when(F.col("b.first_ts") >= F.col("a.first_ts"), F.lit(1.0)).otherwise(F.lit(0.0))).alias(
                "forward_users"
            ),
        )
    )

    sub_win = Window.partitionBy("anchor_subcategory").orderBy(
        F.col("similarity_score").desc(), F.col("candidate_subcategory").asc()
    )
    subcat_sim_df = (
        sub_pairs.join(
            subcat_norms.select(
                F.col("subcategory").alias("anchor_subcategory"),
                F.col("l2_norm").alias("anchor_norm"),
                F.col("user_count").alias("anchor_users"),
            ),
            on="anchor_subcategory",
            how="inner",
        )
        .join(
            subcat_norms.select(
                F.col("subcategory").alias("candidate_subcategory"),
                F.col("l2_norm").alias("candidate_norm"),
            ),
            on="candidate_subcategory",
            how="inner",
        )
        .withColumns(
            {
                "cosine_similarity": F.col("dot_product")
                / F.greatest(F.lit(1e-9), F.col("anchor_norm") * F.col("candidate_norm")),
                "transition_prob": F.col("forward_users") / F.greatest(F.lit(1.0), F.col("anchor_users")),
            }
        )
        .withColumns(
            {
                "similarity_score": F.lit(0.65) * F.col("cosine_similarity") + F.lit(0.35) * F.col("transition_prob"),
            }
        )
        .withColumns({"rank_order": F.row_number().over(sub_win)})
        .select(
            "anchor_subcategory",
            "candidate_subcategory",
            "cosine_similarity",
            "transition_prob",
            "similarity_score",
            "co_users",
            "rank_order",
        )
    )

    # Category-to-Category similarity with demographic compatibility guard (prevents Kids <-> Teen mixing)
    cat_demographics = prod_meta.groupBy("category").agg(
        F.collect_set("target_gender").alias("genders"),
        F.collect_set("target_age_group").alias("age_groups"),
    )
    user_cat = enriched.groupBy("user_id", "category").agg(
        F.log1p(F.sum("decayed_points")).alias("cat_affinity"),
        F.min("event_timestamp").alias("first_ts"),
    )
    cat_norms = user_cat.groupBy("category").agg(
        F.sqrt(F.sum(F.col("cat_affinity") * F.col("cat_affinity"))).alias("l2_norm"),
        F.countDistinct("user_id").cast("double").alias("user_count"),
    )

    cat_pairs = (
        user_cat.alias("a")
        .join(
            user_cat.alias("b"),
            (F.col("a.user_id") == F.col("b.user_id")) & (F.col("a.category") != F.col("b.category")),
            how="inner",
        )
        .groupBy(
            F.col("a.category").alias("anchor_category"),
            F.col("b.category").alias("candidate_category"),
        )
        .agg(
            F.sum(F.col("a.cat_affinity") * F.col("b.cat_affinity")).alias("dot_product"),
            F.countDistinct(F.col("a.user_id")).cast("double").alias("co_users"),
            F.sum(F.when(F.col("b.first_ts") >= F.col("a.first_ts"), F.lit(1.0)).otherwise(F.lit(0.0))).alias(
                "forward_users"
            ),
        )
    )

    cat_win = Window.partitionBy("anchor_category").orderBy(
        F.col("similarity_score").desc(), F.col("candidate_category").asc()
    )
    cat_sim_df = (
        cat_pairs.join(
            cat_norms.select(
                F.col("category").alias("anchor_category"),
                F.col("l2_norm").alias("anchor_norm"),
                F.col("user_count").alias("anchor_users"),
            ),
            on="anchor_category",
            how="inner",
        )
        .join(
            cat_norms.select(
                F.col("category").alias("candidate_category"),
                F.col("l2_norm").alias("candidate_norm"),
            ),
            on="candidate_category",
            how="inner",
        )
        .join(
            cat_demographics.select(
                F.col("category").alias("anchor_category"),
                F.col("genders").alias("anchor_genders"),
                F.col("age_groups").alias("anchor_ages"),
            ),
            on="anchor_category",
            how="inner",
        )
        .join(
            cat_demographics.select(
                F.col("category").alias("candidate_category"),
                F.col("genders").alias("candidate_genders"),
                F.col("age_groups").alias("candidate_ages"),
            ),
            on="candidate_category",
            how="inner",
        )
        .withColumns(
            {
                "demographic_compatible": (
                    (F.size(F.array_intersect(F.col("anchor_genders"), F.col("candidate_genders"))) > F.lit(0))
                    | F.array_contains(F.col("anchor_genders"), F.lit("UNISEX"))
                    | F.array_contains(F.col("candidate_genders"), F.lit("UNISEX"))
                )
                & (
                    (F.size(F.array_intersect(F.col("anchor_ages"), F.col("candidate_ages"))) > F.lit(0))
                    | F.array_contains(F.col("anchor_ages"), F.lit("ALL_ADULT"))
                    | F.array_contains(F.col("candidate_ages"), F.lit("ALL_ADULT"))
                ),
            }
        )
        .withColumns(
            {
                "cosine_similarity": F.col("dot_product")
                / F.greatest(F.lit(1e-9), F.col("anchor_norm") * F.col("candidate_norm")),
                "transition_prob": F.col("forward_users") / F.greatest(F.lit(1.0), F.col("anchor_users")),
                "compat_multiplier": F.when(F.col("demographic_compatible"), F.lit(1.0)).otherwise(F.lit(0.25)),
            }
        )
        .withColumns(
            {
                "similarity_score": (F.lit(0.65) * F.col("cosine_similarity") + F.lit(0.35) * F.col("transition_prob"))
                * F.col("compat_multiplier"),
            }
        )
        .withColumns({"rank_order": F.row_number().over(cat_win)})
        .select(
            "anchor_category",
            "candidate_category",
            "cosine_similarity",
            "transition_prob",
            "demographic_compatible",
            "similarity_score",
            "co_users",
            "rank_order",
        )
    )

    return subcat_sim_df, cat_sim_df


def build_product_to_product_candidates(
    scored_events_df: DataFrame,
    products_df: DataFrame,
    bestsellers_df: DataFrame | None = None,
    subcat_sim_df: DataFrame | None = None,
    visual_sim_df: DataFrame | None = None,
    top_k_candidates: int = 50,
    cooccurrence_window_days: int = 14,
    cold_start_min_behavioral_candidates: int = 5,
) -> DataFrame:
    """Compute Stage-1 cosine similarity, lift, visual similarity, cold-start augmentation & 15 ranker features."""
    resolved_bestsellers = (
        bestsellers_df
        if bestsellers_df is not None
        else build_category_subcategory_bestsellers(scored_events_df, products_df)
    )
    if subcat_sim_df is None:
        resolved_subcat_sim, _ = build_subcategory_and_category_similarities(scored_events_df, products_df)
    else:
        resolved_subcat_sim = subcat_sim_df

    # Per user-product log-saturated affinity A_tilde(u, i) = ln(1 + sum(decayed_points))
    user_item = scored_events_df.groupBy("user_id", "product_id").agg(
        F.sum("decayed_points").alias("raw_affinity"),
        F.log1p(F.sum("decayed_points")).alias("log_affinity"),
        F.min("event_timestamp").alias("first_ts"),
        F.max("event_timestamp").alias("last_ts"),
        F.collect_set("session_id").alias("sessions"),
    )

    total_users_df = user_item.agg(F.greatest(F.lit(1.0), F.countDistinct("user_id").cast("double")).alias("n_users"))
    item_norms = user_item.groupBy("product_id").agg(
        F.sqrt(F.sum(F.col("log_affinity") * F.col("log_affinity"))).alias("l2_norm"),
        F.countDistinct("user_id").cast("double").alias("item_users"),
    )

    window_seconds = float(cooccurrence_window_days * 86400)

    behavioral_pairs = (
        user_item.alias("a")
        .join(
            user_item.alias("b"),
            (F.col("a.user_id") == F.col("b.user_id"))
            & (F.col("a.product_id") != F.col("b.product_id"))
            & (
                F.abs(F.unix_timestamp(F.col("b.last_ts")) - F.unix_timestamp(F.col("a.first_ts")))
                <= F.lit(window_seconds)
            ),
            how="inner",
        )
        .withColumns(
            {
                "is_same_session": (F.size(F.array_intersect(F.col("a.sessions"), F.col("b.sessions"))) > F.lit(0)),
                "is_forward": F.col("b.last_ts") >= F.col("a.first_ts"),
            }
        )
        .withColumns(
            {
                "session_weight": F.when(F.col("is_same_session"), F.lit(1.5)).otherwise(F.lit(1.0)),
            }
        )
        .groupBy(
            F.col("a.product_id").alias("anchor_product_id"),
            F.col("b.product_id").alias("candidate_product_id"),
        )
        .agg(
            F.sum(F.col("session_weight") * F.col("a.log_affinity") * F.col("b.log_affinity")).alias("weighted_dot"),
            F.countDistinct(F.col("a.user_id")).cast("double").alias("co_users"),
            F.sum(F.when(F.col("is_forward"), F.lit(1.0)).otherwise(F.lit(0.0))).alias("forward_users"),
            F.sum(F.when(F.col("is_same_session"), F.lit(1.0)).otherwise(F.lit(0.0))).alias("same_session_users"),
        )
    )

    # Cold-start candidate augmentation: inject visual neighbors for sparse/zero-click anchors
    if visual_sim_df is not None:
        vis_lookup = visual_sim_df.select(
            "anchor_product_id",
            "candidate_product_id",
            F.col("visual_cosine_sim").cast("double").alias("joined_visual_cosine_sim"),
        )
        behavioral_counts = behavioral_pairs.groupBy("anchor_product_id").agg(
            F.count("*").alias("behavioral_candidate_cnt")
        )
        cold_start_anchors = (
            products_df.select(F.col("product_id").alias("anchor_product_id"))
            .join(behavioral_counts, on="anchor_product_id", how="left")
            .filter(
                F.coalesce(F.col("behavioral_candidate_cnt"), F.lit(0)) < F.lit(cold_start_min_behavioral_candidates)
            )
            .select("anchor_product_id")
        )
        visual_cold_pairs = (
            vis_lookup.join(cold_start_anchors, on="anchor_product_id", how="inner")
            .join(
                behavioral_pairs.select("anchor_product_id", "candidate_product_id"),
                on=["anchor_product_id", "candidate_product_id"],
                how="left_anti",
            )
            .select(
                "anchor_product_id",
                "candidate_product_id",
                F.lit(0.0).cast("double").alias("weighted_dot"),
                F.lit(0.0).cast("double").alias("co_users"),
                F.lit(0.0).cast("double").alias("forward_users"),
                F.lit(0.0).cast("double").alias("same_session_users"),
            )
        )
        all_pairs = behavioral_pairs.unionByName(visual_cold_pairs)
    else:
        vis_lookup = None
        all_pairs = behavioral_pairs

    anchor_meta = products_df.select(
        F.col("product_id").alias("anchor_product_id"),
        F.col("category").alias("anchor_category"),
        F.col("subcategory").alias("anchor_subcategory"),
        F.col("target_gender").alias("anchor_gender"),
        F.col("target_age_group").alias("anchor_age_group"),
        F.col("style_cluster").alias("anchor_style"),
        F.col("unit_price_usd").alias("anchor_price"),
        F.col("complementary_subcategories").alias("anchor_comp_subcats"),
    )
    cand_meta = products_df.select(
        F.col("product_id").alias("candidate_product_id"),
        F.col("product_name").alias("candidate_product_name"),
        F.col("product_description").alias("candidate_product_description"),
        F.col("category").alias("candidate_category"),
        F.col("subcategory").alias("candidate_subcategory"),
        F.col("target_gender").alias("candidate_gender"),
        F.col("target_age_group").alias("candidate_age_group"),
        F.col("style_cluster").alias("candidate_style"),
        F.col("unit_price_usd").alias("candidate_price"),
        F.col("image_volume_path").alias("candidate_image_volume_path"),
    )
    cand_bestseller = resolved_bestsellers.select(
        F.col("product_id").alias("candidate_product_id"),
        F.col("bestseller_score").alias("candidate_decayed_bestseller_score"),
        F.col("conversion_velocity_7d_30d").alias("candidate_conversion_velocity_7d_30d"),
    )

    enriched_pairs = (
        all_pairs.crossJoin(total_users_df)
        .join(
            item_norms.select(
                F.col("product_id").alias("anchor_product_id"),
                F.col("l2_norm").alias("anchor_norm"),
                F.col("item_users").alias("anchor_users"),
            ),
            on="anchor_product_id",
            how="left",
        )
        .join(
            item_norms.select(
                F.col("product_id").alias("candidate_product_id"),
                F.col("l2_norm").alias("candidate_norm"),
                F.col("item_users").alias("candidate_users"),
            ),
            on="candidate_product_id",
            how="left",
        )
        .join(anchor_meta, on="anchor_product_id", how="inner")
        .join(cand_meta, on="candidate_product_id", how="inner")
        .join(cand_bestseller, on="candidate_product_id", how="left")
        .join(
            resolved_subcat_sim.select(
                "anchor_subcategory",
                "candidate_subcategory",
                F.col("similarity_score").alias("joined_subcat_sim"),
            ),
            on=["anchor_subcategory", "candidate_subcategory"],
            how="left",
        )
    )

    if vis_lookup is not None:
        enriched_pairs = enriched_pairs.join(
            vis_lookup,
            on=["anchor_product_id", "candidate_product_id"],
            how="left",
        )
    else:
        enriched_pairs = enriched_pairs.withColumns({"joined_visual_cosine_sim": F.lit(0.0).cast("double")})

    rank_win = Window.partitionBy("anchor_product_id").orderBy(
        F.col("stage1_similarity_score").desc(), F.col("candidate_product_id").asc()
    )

    featured = (
        enriched_pairs.withColumns(
            {
                "cooccurrence_cosine_sim": F.when(
                    (F.coalesce(F.col("anchor_norm"), F.lit(0.0)) > F.lit(0.0))
                    & (F.coalesce(F.col("candidate_norm"), F.lit(0.0)) > F.lit(0.0)),
                    F.least(
                        F.lit(1.0),
                        F.col("weighted_dot") / F.greatest(F.lit(1e-9), F.col("anchor_norm") * F.col("candidate_norm")),
                    ),
                ).otherwise(F.lit(0.0)),
                "cooccurrence_lift_ratio": F.when(
                    F.col("co_users") > F.lit(0.0),
                    (F.col("co_users") * F.col("n_users"))
                    / F.greatest(
                        F.lit(1.0),
                        F.coalesce(F.col("anchor_users"), F.lit(1.0))
                        * F.coalesce(F.col("candidate_users"), F.lit(1.0)),
                    ),
                ).otherwise(F.lit(0.0)),
                "sequential_transition_prob": F.when(
                    F.col("forward_users") > F.lit(0.0),
                    F.col("forward_users") / F.greatest(F.lit(1.0), F.coalesce(F.col("anchor_users"), F.lit(1.0))),
                ).otherwise(F.lit(0.0)),
                "same_session_co_rate": F.when(
                    F.col("co_users") > F.lit(0.0),
                    F.col("same_session_users") / F.greatest(F.lit(1.0), F.col("co_users")),
                ).otherwise(F.lit(0.0)),
                "candidate_decayed_bestseller_score": F.coalesce(
                    F.col("candidate_decayed_bestseller_score"), F.lit(0.0)
                ),
                "candidate_conversion_velocity_7d_30d": F.coalesce(
                    F.col("candidate_conversion_velocity_7d_30d"), F.lit(0.0)
                ),
                "price_ratio_candidate_to_anchor": F.col("candidate_price")
                / F.greatest(F.lit(1.0), F.col("anchor_price")),
                "abs_log_price_diff": F.abs(F.log1p(F.col("candidate_price")) - F.log1p(F.col("anchor_price"))),
                "same_subcategory_flag": F.when(
                    F.col("anchor_subcategory") == F.col("candidate_subcategory"), F.lit(1.0)
                ).otherwise(F.lit(0.0)),
                "same_category_flag": F.when(
                    F.col("anchor_category") == F.col("candidate_category"), F.lit(1.0)
                ).otherwise(F.lit(0.0)),
                "complementary_subcategory_flag": F.when(
                    F.array_contains(F.col("anchor_comp_subcats"), F.col("candidate_subcategory")), F.lit(1.0)
                ).otherwise(F.lit(0.0)),
                "subcategory_similarity_score": F.when(
                    F.col("anchor_subcategory") == F.col("candidate_subcategory"),
                    F.lit(1.0),
                ).otherwise(F.coalesce(F.col("joined_subcat_sim"), F.lit(0.0))),
                "same_gender_target_flag": F.when(
                    (F.col("anchor_gender") == F.col("candidate_gender"))
                    | (F.col("anchor_gender") == F.lit("UNISEX"))
                    | (F.col("candidate_gender") == F.lit("UNISEX")),
                    F.lit(1.0),
                ).otherwise(F.lit(0.0)),
                "same_age_style_cluster_score": (
                    F.when(F.col("anchor_age_group") == F.col("candidate_age_group"), F.lit(0.5)).otherwise(F.lit(0.0))
                    + F.when(F.col("anchor_style") == F.col("candidate_style"), F.lit(0.5)).otherwise(F.lit(0.0))
                ),
                "visual_cosine_sim": F.coalesce(F.col("joined_visual_cosine_sim"), F.lit(0.0)).cast("double"),
            }
        )
        .withColumns(
            {
                "stage1_similarity_score": (
                    F.lit(0.40) * F.col("cooccurrence_cosine_sim")
                    + F.lit(0.18) * F.col("sequential_transition_prob")
                    + F.lit(0.12) * F.least(F.lit(1.0), F.log1p(F.col("cooccurrence_lift_ratio")) / F.lit(3.0))
                    + F.lit(0.10) * F.col("same_session_co_rate")
                    + F.lit(0.10) * F.col("complementary_subcategory_flag")
                    + F.lit(0.10) * F.greatest(F.lit(0.0), F.col("visual_cosine_sim"))
                )
            }
        )
        .withColumns({"rank_order": F.row_number().over(rank_win)})
        .filter(F.col("rank_order") <= F.lit(top_k_candidates))
    )

    return featured.select(
        "anchor_product_id",
        "candidate_product_id",
        "candidate_product_name",
        "candidate_product_description",
        "anchor_category",
        "anchor_subcategory",
        "candidate_category",
        "candidate_subcategory",
        "candidate_price",
        "candidate_image_volume_path",
        "cooccurrence_cosine_sim",
        "cooccurrence_lift_ratio",
        "sequential_transition_prob",
        "same_session_co_rate",
        "candidate_decayed_bestseller_score",
        "candidate_conversion_velocity_7d_30d",
        "price_ratio_candidate_to_anchor",
        "abs_log_price_diff",
        "same_subcategory_flag",
        "same_category_flag",
        "complementary_subcategory_flag",
        "subcategory_similarity_score",
        "same_gender_target_flag",
        "same_age_style_cluster_score",
        "visual_cosine_sim",
        "stage1_similarity_score",
        "co_users",
        "rank_order",
    )


def pack_product_to_product_top30(p2p_ranked_df: DataFrame, top_k: int = 30) -> DataFrame:
    """Pack top-K neighbors into 1 row per anchor_product_id (`top_30_candidates ARRAY<STRUCT>`)."""
    score_col = "lgbm_rank_score" if "lgbm_rank_score" in p2p_ranked_df.columns else "stage1_similarity_score"
    visual_col = (
        F.coalesce(F.col("visual_cosine_sim").cast("double"), F.lit(0.0))
        if "visual_cosine_sim" in p2p_ranked_df.columns
        else F.lit(0.0)
    )
    rank_win = Window.partitionBy("anchor_product_id").orderBy(
        F.col(score_col).desc(), F.col("candidate_product_id").asc()
    )

    trimmed = p2p_ranked_df.withColumns({"packed_rank": F.row_number().over(rank_win)}).filter(
        F.col("packed_rank") <= F.lit(top_k)
    )

    candidate_struct = F.struct(
        F.col("packed_rank").alias("rank_order"),
        F.col("candidate_product_id").alias("product_id"),
        F.col("candidate_product_name").alias("product_name"),
        F.col("candidate_product_description").alias("product_description"),
        F.col("candidate_category").alias("category"),
        F.col("candidate_subcategory").alias("subcategory"),
        F.col("candidate_price").alias("unit_price_usd"),
        F.col("candidate_image_volume_path").alias("image_volume_path"),
        F.col(score_col).cast("double").alias("score"),
        F.col("complementary_subcategory_flag").cast("double").alias("complementary_flag"),
        visual_col.alias("visual_cosine_sim"),
    )

    return trimmed.groupBy("anchor_product_id").agg(
        F.array_sort(F.collect_list(candidate_struct)).alias("top_30_candidates")
    )
