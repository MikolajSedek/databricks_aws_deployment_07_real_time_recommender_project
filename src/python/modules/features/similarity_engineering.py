"""Pure functional PySpark behavioral point weighting, time decay, similarities, and bestsellers."""

from __future__ import annotations

from datetime import UTC, datetime

from pyspark.sql import Column, DataFrame, Window
from pyspark.sql import functions as F

from src.python.modules.utils.config import (
    DECAY_LAMBDA_PER_DAY,
    EVENT_POINTS,
    MIN_DECAY_WEIGHT,
    PRICE_CATEGORY_BUDGET_MAX_USD,
    PRICE_CATEGORY_MID_MAX_USD,
    PRICE_CATEGORY_PREMIUM_MAX_USD,
)
from src.python.modules.utils.logging_compat import get_compat_logger

logger = get_compat_logger(__name__)

# Time constants
DEFAULT_SECONDS_PER_DAY: float = 86400.0

# Bestseller calculation defaults
DEFAULT_BESTSELLER_7D_WINDOW_DAYS: float = 7.0
DEFAULT_BAYESIAN_SMOOTHING_M: float = 5.0

# Category / Subcategory similarity weighting defaults
DEFAULT_SUBCAT_COOCCURRENCE_WEIGHT: float = 0.65
DEFAULT_SUBCAT_TRANSITION_WEIGHT: float = 0.35
DEFAULT_INCOMPATIBLE_DEMO_MULTIPLIER: float = 0.25

# Stage-1 candidate retrieval and ranking defaults
DEFAULT_TOP_K_CANDIDATES: int = 50
DEFAULT_COOCCURRENCE_WINDOW_DAYS: int = 14
DEFAULT_COLD_START_MIN_CANDIDATES: int = 5
DEFAULT_SAME_SESSION_WEIGHT: float = 1.5
DEFAULT_DIFF_SESSION_WEIGHT: float = 1.0
DEFAULT_LIFT_LOG_NORMALIZER: float = 3.0

# Stage-1 composite scoring weights
DEFAULT_STAGE1_COSINE_WEIGHT: float = 0.40
DEFAULT_STAGE1_TRANSITION_WEIGHT: float = 0.18
DEFAULT_STAGE1_LIFT_WEIGHT: float = 0.12
DEFAULT_STAGE1_SESSION_WEIGHT: float = 0.10
DEFAULT_STAGE1_COMPLEMENTARY_WEIGHT: float = 0.10
DEFAULT_STAGE1_VISUAL_WEIGHT: float = 0.10

# Demographic and style cluster weights
DEFAULT_SAME_AGE_STYLE_WEIGHT: float = 0.5

_BESTSELLER_PRODUCT_COLUMNS: tuple[str, ...] = (
    "product_id",
    "product_name",
    "brand",
    "product_description",
    "category",
    "subcategory",
    "target_gender",
    "target_age_group",
    "style_cluster",
    "unit_price_usd",
    "price_category",
    "image_volume_path",
)
_BESTSELLER_OUTPUT_COLUMNS: tuple[str, ...] = (
    *_BESTSELLER_PRODUCT_COLUMNS,
    "total_decayed_points",
    "distinct_users",
    "total_purchases",
    "conversion_velocity_7d_30d",
    "bestseller_score",
    "subcategory_rank",
    "category_rank",
    "global_gender_age_rank",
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
    age_days = F.greatest(F.lit(0.0), age_seconds.cast("double") / F.lit(DEFAULT_SECONDS_PER_DAY))
    return F.greatest(F.lit(float(min_weight)), F.exp(-F.lit(float(decay_lambda)) * age_days))


def compute_price_category_expr(unit_price_col: Column) -> Column:
    """Tier-1 Column builder: derive deterministic price_category tier from unit_price_usd."""
    return (
        F.when(unit_price_col < F.lit(PRICE_CATEGORY_BUDGET_MAX_USD), F.lit("BUDGET"))
        .when(unit_price_col < F.lit(PRICE_CATEGORY_MID_MAX_USD), F.lit("MID_RANGE"))
        .when(unit_price_col < F.lit(PRICE_CATEGORY_PREMIUM_MAX_USD), F.lit("PREMIUM"))
        .otherwise(F.lit("LUXURY"))
    )


def _ensure_event_timestamp(events_df: DataFrame) -> DataFrame:
    """Normalize `event_timestamp` column from `event_timestamp_ms` when not already projected."""
    if "event_timestamp" in events_df.columns:
        return events_df
    return events_df.withColumns({"event_timestamp": F.timestamp_millis(F.col("event_timestamp_ms").cast("bigint"))})


def _ensure_product_merchandising_cols(products_df: DataFrame) -> DataFrame:
    """Project `brand` and `price_category` with safe defaults when callers pass legacy minimal product tables."""
    extras: dict[str, Column] = {}
    if "brand" not in products_df.columns:
        extras["brand"] = F.lit("")
    if "price_category" not in products_df.columns:
        extras["price_category"] = compute_price_category_expr(F.col("unit_price_usd").cast("double"))
    return products_df.withColumns(extras) if extras else products_df


def score_events_with_points_and_decay(
    events_df: DataFrame,
    reference_time: datetime,
    decay_lambda: float = DECAY_LAMBDA_PER_DAY,
    min_weight: float = MIN_DECAY_WEIGHT,
) -> DataFrame:
    """Tier-2 DataFrame transform: attach base event_points, age_days, decay_weight, and decayed_points."""
    ref_utc = reference_time.astimezone(UTC) if reference_time.tzinfo else reference_time.replace(tzinfo=UTC)
    logger.debug(
        "Building decayed event scoring plan (reference_time={}, decay_lambda={:.4f}, min_weight={:.3f}).",
        ref_utc.isoformat(),
        decay_lambda,
        min_weight,
    )
    ref_ts_col = F.lit(ref_utc).cast("timestamp")

    return (
        events_df.transform(_ensure_event_timestamp)
        .withColumns(
            {
                "event_points": compute_event_points_expr(F.col("event_type")),
                "age_days": F.greatest(
                    F.lit(0.0),
                    (F.unix_timestamp(ref_ts_col) - F.unix_timestamp(F.col("event_timestamp"))).cast("double")
                    / F.lit(DEFAULT_SECONDS_PER_DAY),
                ),
                "decay_weight": compute_decay_weight_expr(
                    event_ts_col=F.col("event_timestamp"),
                    reference_ts_col=ref_ts_col,
                    decay_lambda=decay_lambda,
                    min_weight=min_weight,
                ),
            }
        )
        .withColumns({"decayed_points": F.col("event_points") * F.col("decay_weight")})
    )


def _aggregate_product_bestseller_stats(scored_events_df: DataFrame, recent_window_days: float) -> DataFrame:
    """Aggregate per-product decayed interaction points, 7-day velocity, distinct users, and purchases."""
    points_7d_expr = F.when(F.col("age_days") <= F.lit(recent_window_days), F.col("decayed_points")).otherwise(
        F.lit(0.0)
    )
    is_purchase_expr = F.when(F.col("event_type") == F.lit("PRODUCT_PURCHASED"), F.lit(1)).otherwise(F.lit(0))
    user_prod_agg = scored_events_df.groupBy("user_id", "product_id").agg(
        F.sum("decayed_points").alias("user_product_decayed_points"),
        F.sum(points_7d_expr).alias("points_7d"),
        F.sum(is_purchase_expr).alias("purchases_cnt"),
    )
    return user_prod_agg.groupBy("product_id").agg(
        F.sum("user_product_decayed_points").alias("total_decayed_points"),
        F.countDistinct("user_id").cast("double").alias("distinct_users"),
        F.sum("points_7d").alias("total_decayed_points_7d"),
        F.sum("purchases_cnt").alias("total_purchases"),
    )


def _score_and_rank_bestsellers(filled_df: DataFrame, bayesian_smoothing_m: float) -> DataFrame:
    """Apply Bayesian subcategory smoothing and rank bestsellers across subcategory, category, and cohort."""
    subcat_avg_win = Window.partitionBy("subcategory")
    subcat_rank_win = Window.partitionBy("subcategory").orderBy(
        F.col("bestseller_score").desc(), F.col("product_id").asc()
    )
    cat_rank_win = Window.partitionBy("category").orderBy(F.col("bestseller_score").desc(), F.col("product_id").asc())
    global_cohort_win = Window.partitionBy("target_gender", "target_age_group").orderBy(
        F.col("bestseller_score").desc(), F.col("product_id").asc()
    )
    avg_points_per_user = F.when(
        F.col("distinct_users") > F.lit(0.0),
        F.col("total_decayed_points") / F.col("distinct_users"),
    )
    smoothed = filled_df.withColumns(
        {
            "subcat_mean_user_points": F.coalesce(F.avg(avg_points_per_user).over(subcat_avg_win), F.lit(1.0)),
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
    )


def build_category_subcategory_bestsellers(
    scored_events_df: DataFrame,
    products_df: DataFrame,
    bayesian_smoothing_m: float = DEFAULT_BAYESIAN_SMOOTHING_M,
    recent_window_days: float = DEFAULT_BESTSELLER_7D_WINDOW_DAYS,
) -> DataFrame:
    """Build Bayesian-smoothed time-decayed bestsellers ranked at subcategory, category, and global cohort levels."""
    logger.debug(
        "Building bestseller ranking plan (bayesian_smoothing_m={}, recent_window_days={}).",
        bayesian_smoothing_m,
        recent_window_days,
    )
    product_stats = _aggregate_product_bestseller_stats(scored_events_df, recent_window_days=recent_window_days)
    normalized_products = products_df.transform(_ensure_product_merchandising_cols)
    joined = normalized_products.select(*_BESTSELLER_PRODUCT_COLUMNS).join(product_stats, on="product_id", how="left")
    filled = joined.withColumns(
        {
            "total_decayed_points": F.coalesce(F.col("total_decayed_points"), F.lit(0.0)),
            "distinct_users": F.coalesce(F.col("distinct_users"), F.lit(0.0)),
            "total_decayed_points_7d": F.coalesce(F.col("total_decayed_points_7d"), F.lit(0.0)),
            "total_purchases": F.coalesce(F.col("total_purchases"), F.lit(0)),
        }
    )
    ranked = _score_and_rank_bestsellers(filled, bayesian_smoothing_m=bayesian_smoothing_m)
    return ranked.select(*_BESTSELLER_OUTPUT_COLUMNS)


def _compute_taxonomy_cooccurrence_pairs(
    enriched_df: DataFrame,
    group_col: str,
) -> tuple[DataFrame, DataFrame]:
    """Compute pairwise user co-occurrence dot products, forward transitions, and L2 norms for a taxonomy level."""
    anchor_col = f"anchor_{group_col}"
    candidate_col = f"candidate_{group_col}"

    user_group = enriched_df.groupBy("user_id", group_col).agg(
        F.log1p(F.sum("decayed_points")).alias("affinity"),
        F.min("event_timestamp").alias("first_ts"),
    )
    group_norms = user_group.groupBy(group_col).agg(
        F.sqrt(F.sum(F.col("affinity") * F.col("affinity"))).alias("l2_norm"),
        F.countDistinct("user_id").cast("double").alias("user_count"),
    )
    join_cond = (F.col("a.user_id") == F.col("b.user_id")) & (F.col(f"a.{group_col}") != F.col(f"b.{group_col}"))
    pairs_df = (
        user_group.alias("a")
        .join(user_group.alias("b"), join_cond, how="inner")
        .groupBy(F.col(f"a.{group_col}").alias(anchor_col), F.col(f"b.{group_col}").alias(candidate_col))
        .agg(
            F.sum(F.col("a.affinity") * F.col("b.affinity")).alias("dot_product"),
            F.countDistinct(F.col("a.user_id")).cast("double").alias("co_users"),
            F.sum(F.when(F.col("b.first_ts") >= F.col("a.first_ts"), F.lit(1.0)).otherwise(F.lit(0.0))).alias(
                "forward_users"
            ),
        )
    )
    joined_pairs = pairs_df.join(
        group_norms.select(
            F.col(group_col).alias(anchor_col),
            F.col("l2_norm").alias("anchor_norm"),
            F.col("user_count").alias("anchor_users"),
        ),
        on=anchor_col,
        how="inner",
    ).join(
        group_norms.select(
            F.col(group_col).alias(candidate_col),
            F.col("l2_norm").alias("candidate_norm"),
        ),
        on=candidate_col,
        how="inner",
    )
    return joined_pairs, group_norms


def _build_subcategory_similarity(
    enriched_df: DataFrame,
    *,
    cooccurrence_weight: float,
    transition_weight: float,
) -> DataFrame:
    """Compute ranked subcategory-to-subcategory cosine and sequential transition similarity."""
    joined_pairs, _ = _compute_taxonomy_cooccurrence_pairs(enriched_df, group_col="subcategory")
    sub_win = Window.partitionBy("anchor_subcategory").orderBy(
        F.col("similarity_score").desc(), F.col("candidate_subcategory").asc()
    )
    scored_df = joined_pairs.withColumns(
        {
            "cosine_similarity": F.col("dot_product")
            / F.greatest(F.lit(1e-9), F.col("anchor_norm") * F.col("candidate_norm")),
            "transition_prob": F.col("forward_users") / F.greatest(F.lit(1.0), F.col("anchor_users")),
        }
    ).withColumns(
        {
            "similarity_score": F.lit(cooccurrence_weight) * F.col("cosine_similarity")
            + F.lit(transition_weight) * F.col("transition_prob"),
        }
    )
    return scored_df.withColumns({"rank_order": F.row_number().over(sub_win)}).select(
        "anchor_subcategory",
        "candidate_subcategory",
        "cosine_similarity",
        "transition_prob",
        "similarity_score",
        "co_users",
        "rank_order",
    )


def _demographic_compatibility_expr() -> Column:
    """Return boolean Column checking whether anchor and candidate categories share compatible gender and age."""
    has_shared_gender = F.size(F.array_intersect(F.col("anchor_genders"), F.col("candidate_genders"))) > F.lit(0)
    has_unisex_gender = F.array_contains(F.col("anchor_genders"), F.lit("UNISEX")) | F.array_contains(
        F.col("candidate_genders"), F.lit("UNISEX")
    )
    is_gender_compatible = has_shared_gender | has_unisex_gender

    has_shared_age = F.size(F.array_intersect(F.col("anchor_ages"), F.col("candidate_ages"))) > F.lit(0)
    has_all_adult_age = F.array_contains(F.col("anchor_ages"), F.lit("ALL_ADULT")) | F.array_contains(
        F.col("candidate_ages"), F.lit("ALL_ADULT")
    )
    return is_gender_compatible & (has_shared_age | has_all_adult_age)


def _join_category_demographics(joined_cat_pairs: DataFrame, prod_meta: DataFrame) -> DataFrame:
    """Attach anchor and candidate demographic gender/age sets onto category co-occurrence pairs."""
    cat_demographics = prod_meta.groupBy("category").agg(
        F.collect_set("target_gender").alias("genders"),
        F.collect_set("target_age_group").alias("age_groups"),
    )
    anchor_demo = cat_demographics.select(
        F.col("category").alias("anchor_category"),
        F.col("genders").alias("anchor_genders"),
        F.col("age_groups").alias("anchor_ages"),
    )
    candidate_demo = cat_demographics.select(
        F.col("category").alias("candidate_category"),
        F.col("genders").alias("candidate_genders"),
        F.col("age_groups").alias("candidate_ages"),
    )
    return joined_cat_pairs.join(anchor_demo, on="anchor_category", how="inner").join(
        candidate_demo, on="candidate_category", how="inner"
    )


def _build_category_similarity(
    enriched_df: DataFrame,
    prod_meta: DataFrame,
    *,
    cooccurrence_weight: float,
    transition_weight: float,
    incompatible_demographic_multiplier: float,
) -> DataFrame:
    """Compute demographic-guarded ranked category-to-category similarity."""
    joined_cat_pairs, _ = _compute_taxonomy_cooccurrence_pairs(enriched_df, group_col="category")
    pairs_with_demo = _join_category_demographics(joined_cat_pairs, prod_meta)

    cat_win = Window.partitionBy("anchor_category").orderBy(
        F.col("similarity_score").desc(), F.col("candidate_category").asc()
    )
    scored_cat_df = (
        pairs_with_demo.withColumns(
            {
                "demographic_compatible": _demographic_compatibility_expr(),
                "cosine_similarity": F.col("dot_product")
                / F.greatest(F.lit(1e-9), F.col("anchor_norm") * F.col("candidate_norm")),
                "transition_prob": F.col("forward_users") / F.greatest(F.lit(1.0), F.col("anchor_users")),
            }
        )
        .withColumns(
            {
                "compat_multiplier": F.when(F.col("demographic_compatible"), F.lit(1.0)).otherwise(
                    F.lit(incompatible_demographic_multiplier)
                ),
            }
        )
        .withColumns(
            {
                "similarity_score": (
                    F.lit(cooccurrence_weight) * F.col("cosine_similarity")
                    + F.lit(transition_weight) * F.col("transition_prob")
                )
                * F.col("compat_multiplier"),
            }
        )
    )
    return scored_cat_df.withColumns({"rank_order": F.row_number().over(cat_win)}).select(
        "anchor_category",
        "candidate_category",
        "cosine_similarity",
        "transition_prob",
        "demographic_compatible",
        "similarity_score",
        "co_users",
        "rank_order",
    )


def build_subcategory_and_category_similarities(
    scored_events_df: DataFrame,
    products_df: DataFrame,
    cooccurrence_weight: float = DEFAULT_SUBCAT_COOCCURRENCE_WEIGHT,
    transition_weight: float = DEFAULT_SUBCAT_TRANSITION_WEIGHT,
    incompatible_demographic_multiplier: float = DEFAULT_INCOMPATIBLE_DEMO_MULTIPLIER,
) -> tuple[DataFrame, DataFrame]:
    """Build `subcategory_to_subcategory_similarity` and demographic-guarded `category_to_category_similarity`."""
    logger.debug(
        "Building subcategory & category similarity plans (cooc_w={:.2f}, trans_w={:.2f}, demo_mult={:.2f}).",
        cooccurrence_weight,
        transition_weight,
        incompatible_demographic_multiplier,
    )
    prod_meta = products_df.select("product_id", "category", "subcategory", "target_gender", "target_age_group")
    enriched = scored_events_df.select("user_id", "product_id", "event_timestamp", "decayed_points").join(
        prod_meta, on="product_id", how="inner"
    )
    subcat_sim_df = _build_subcategory_similarity(
        enriched, cooccurrence_weight=cooccurrence_weight, transition_weight=transition_weight
    )
    cat_sim_df = _build_category_similarity(
        enriched,
        prod_meta,
        cooccurrence_weight=cooccurrence_weight,
        transition_weight=transition_weight,
        incompatible_demographic_multiplier=incompatible_demographic_multiplier,
    )
    return subcat_sim_df, cat_sim_df


def _compute_user_item_affinities(
    scored_events_df: DataFrame,
) -> tuple[DataFrame, DataFrame, DataFrame]:
    """Compute per user-product log affinity, total user count, and L2 norms."""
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
    return user_item, total_users_df, item_norms


def _compute_behavioral_pairs(
    user_item: DataFrame,
    window_seconds: float,
    same_session_weight: float = DEFAULT_SAME_SESSION_WEIGHT,
    diff_session_weight: float = DEFAULT_DIFF_SESSION_WEIGHT,
) -> DataFrame:
    """Join user-item interactions within temporal window and aggregate pairwise behavioral signals."""
    same_user = F.col("a.user_id") == F.col("b.user_id")
    diff_product = F.col("a.product_id") != F.col("b.product_id")
    time_delta_sec = F.abs(F.unix_timestamp(F.col("b.last_ts")) - F.unix_timestamp(F.col("a.first_ts")))
    temporal_join_condition = same_user & diff_product & (time_delta_sec <= F.lit(window_seconds))

    joined_pairs = user_item.alias("a").join(user_item.alias("b"), temporal_join_condition, how="inner")
    annotated_pairs = joined_pairs.withColumns(
        {
            "is_same_session": (F.size(F.array_intersect(F.col("a.sessions"), F.col("b.sessions"))) > F.lit(0)),
            "is_forward": F.col("b.last_ts") >= F.col("a.first_ts"),
        }
    ).withColumns(
        {
            "session_weight": F.when(F.col("is_same_session"), F.lit(same_session_weight)).otherwise(
                F.lit(diff_session_weight)
            ),
        }
    )
    return annotated_pairs.groupBy(
        F.col("a.product_id").alias("anchor_product_id"),
        F.col("b.product_id").alias("candidate_product_id"),
    ).agg(
        F.sum(F.col("session_weight") * F.col("a.log_affinity") * F.col("b.log_affinity")).alias("weighted_dot"),
        F.countDistinct(F.col("a.user_id")).cast("double").alias("co_users"),
        F.sum(F.when(F.col("is_forward"), F.lit(1.0)).otherwise(F.lit(0.0))).alias("forward_users"),
        F.sum(F.when(F.col("is_same_session"), F.lit(1.0)).otherwise(F.lit(0.0))).alias("same_session_users"),
    )


def _augment_behavioral_pairs_with_visual(
    behavioral_pairs: DataFrame,
    visual_sim_df: DataFrame | None,
    cold_start_min_candidates: int = DEFAULT_COLD_START_MIN_CANDIDATES,
) -> DataFrame:
    """Combine behavioral pairs with visual similarity candidates for cold-start coverage."""
    if visual_sim_df is None:
        return behavioral_pairs.withColumns({"joined_visual_cosine_sim": F.lit(0.0).cast("double")})

    vis_lookup = visual_sim_df.select(
        "anchor_product_id",
        "candidate_product_id",
        F.col("visual_cosine_sim").cast("double").alias("joined_visual_cosine_sim"),
    )
    anchor_win = Window.partitionBy("anchor_product_id")
    behavioral_flagged = behavioral_pairs.withColumns({"_is_behavioral": F.lit(1)})
    joined_vis_df = behavioral_flagged.join(
        vis_lookup, on=["anchor_product_id", "candidate_product_id"], how="full_outer"
    )
    annotated_vis_df = joined_vis_df.withColumns(
        {
            "_is_behavioral": F.coalesce(F.col("_is_behavioral"), F.lit(0)),
            "_behavioral_candidate_cnt": F.sum(F.coalesce(F.col("_is_behavioral"), F.lit(0))).over(anchor_win),
        }
    )
    is_behavioral_candidate = F.col("_is_behavioral") == F.lit(1)
    is_cold_start_needed = F.col("_behavioral_candidate_cnt") < F.lit(cold_start_min_candidates)
    retained_vis_df = annotated_vis_df.filter(is_behavioral_candidate | is_cold_start_needed)
    return retained_vis_df.select(
        "anchor_product_id",
        "candidate_product_id",
        F.coalesce(F.col("weighted_dot"), F.lit(0.0)).cast("double").alias("weighted_dot"),
        F.coalesce(F.col("co_users"), F.lit(0.0)).cast("double").alias("co_users"),
        F.coalesce(F.col("forward_users"), F.lit(0.0)).cast("double").alias("forward_users"),
        F.coalesce(F.col("same_session_users"), F.lit(0.0)).cast("double").alias("same_session_users"),
        F.coalesce(F.col("joined_visual_cosine_sim"), F.lit(0.0)).cast("double").alias("joined_visual_cosine_sim"),
    )


def _build_candidate_enrichment_frames(
    normalized_products: DataFrame,
    resolved_bestsellers: DataFrame,
) -> tuple[DataFrame, DataFrame, DataFrame]:
    """Project anchor metadata, candidate metadata, and bestseller projections for candidate join."""
    anchor_meta = normalized_products.select(
        F.col("product_id").alias("anchor_product_id"),
        F.col("category").alias("anchor_category"),
        F.col("subcategory").alias("anchor_subcategory"),
        F.col("target_gender").alias("anchor_gender"),
        F.col("target_age_group").alias("anchor_age_group"),
        F.col("style_cluster").alias("anchor_style"),
        F.col("unit_price_usd").alias("anchor_price"),
        F.col("complementary_subcategories").alias("anchor_comp_subcats"),
    )
    cand_meta = normalized_products.select(
        F.col("product_id").alias("candidate_product_id"),
        F.col("product_name").alias("candidate_product_name"),
        F.col("brand").alias("candidate_brand"),
        F.col("product_description").alias("candidate_product_description"),
        F.col("category").alias("candidate_category"),
        F.col("subcategory").alias("candidate_subcategory"),
        F.col("target_gender").alias("candidate_gender"),
        F.col("target_age_group").alias("candidate_age_group"),
        F.col("style_cluster").alias("candidate_style"),
        F.col("unit_price_usd").alias("candidate_price"),
        F.col("price_category").alias("candidate_price_category"),
        F.col("image_volume_path").alias("candidate_image_volume_path"),
    )
    cand_bestseller = resolved_bestsellers.select(
        F.col("product_id").alias("candidate_product_id"),
        F.col("bestseller_score").alias("candidate_decayed_bestseller_score"),
        F.col("conversion_velocity_7d_30d").alias("candidate_conversion_velocity_7d_30d"),
    )
    return anchor_meta, cand_meta, cand_bestseller


def _behavioral_candidate_feature_exprs() -> dict[str, Column]:
    """Return Tier-1 behavioral co-occurrence, lift, transition, and popularity feature expressions."""
    has_positive_norms = (F.coalesce(F.col("anchor_norm"), F.lit(0.0)) > F.lit(0.0)) & (
        F.coalesce(F.col("candidate_norm"), F.lit(0.0)) > F.lit(0.0)
    )
    norm_product = F.greatest(F.lit(1e-9), F.col("anchor_norm") * F.col("candidate_norm"))
    user_product = F.greatest(
        F.lit(1.0),
        F.coalesce(F.col("anchor_users"), F.lit(1.0)) * F.coalesce(F.col("candidate_users"), F.lit(1.0)),
    )
    return {
        "cooccurrence_cosine_sim": F.when(
            has_positive_norms, F.least(F.lit(1.0), F.col("weighted_dot") / norm_product)
        ).otherwise(F.lit(0.0)),
        "cooccurrence_lift_ratio": F.when(
            F.col("co_users") > F.lit(0.0), (F.col("co_users") * F.col("n_users")) / user_product
        ).otherwise(F.lit(0.0)),
        "sequential_transition_prob": F.when(
            F.col("forward_users") > F.lit(0.0),
            F.col("forward_users") / F.greatest(F.lit(1.0), F.coalesce(F.col("anchor_users"), F.lit(1.0))),
        ).otherwise(F.lit(0.0)),
        "same_session_co_rate": F.when(
            F.col("co_users") > F.lit(0.0),
            F.col("same_session_users") / F.greatest(F.lit(1.0), F.col("co_users")),
        ).otherwise(F.lit(0.0)),
        "candidate_decayed_bestseller_score": F.coalesce(F.col("candidate_decayed_bestseller_score"), F.lit(0.0)),
        "candidate_conversion_velocity_7d_30d": F.coalesce(F.col("candidate_conversion_velocity_7d_30d"), F.lit(0.0)),
    }


def _merchandising_candidate_feature_exprs() -> dict[str, Column]:
    """Return Tier-1 pricing, taxonomy, demographic, style, and visual similarity feature expressions."""
    is_same_gender = F.col("anchor_gender") == F.col("candidate_gender")
    has_unisex_gender = (F.col("anchor_gender") == F.lit("UNISEX")) | (F.col("candidate_gender") == F.lit("UNISEX"))
    is_same_subcat = F.col("anchor_subcategory") == F.col("candidate_subcategory")
    is_same_cat = F.col("anchor_category") == F.col("candidate_category")
    is_comp_subcat = F.array_contains(F.col("anchor_comp_subcats"), F.col("candidate_subcategory"))
    same_age_score = F.when(
        F.col("anchor_age_group") == F.col("candidate_age_group"), F.lit(DEFAULT_SAME_AGE_STYLE_WEIGHT)
    ).otherwise(F.lit(0.0))
    same_style_score = F.when(
        F.col("anchor_style") == F.col("candidate_style"), F.lit(DEFAULT_SAME_AGE_STYLE_WEIGHT)
    ).otherwise(F.lit(0.0))

    return {
        "price_ratio_candidate_to_anchor": F.col("candidate_price") / F.greatest(F.lit(1.0), F.col("anchor_price")),
        "abs_log_price_diff": F.abs(F.log1p(F.col("candidate_price")) - F.log1p(F.col("anchor_price"))),
        "same_subcategory_flag": F.when(is_same_subcat, F.lit(1.0)).otherwise(F.lit(0.0)),
        "same_category_flag": F.when(is_same_cat, F.lit(1.0)).otherwise(F.lit(0.0)),
        "complementary_subcategory_flag": F.when(is_comp_subcat, F.lit(1.0)).otherwise(F.lit(0.0)),
        "subcategory_similarity_score": F.when(is_same_subcat, F.lit(1.0)).otherwise(
            F.coalesce(F.col("joined_subcat_sim"), F.lit(0.0))
        ),
        "same_gender_target_flag": F.when(is_same_gender | has_unisex_gender, F.lit(1.0)).otherwise(F.lit(0.0)),
        "same_age_style_cluster_score": same_age_score + same_style_score,
        "visual_cosine_sim": F.coalesce(F.col("joined_visual_cosine_sim"), F.lit(0.0)).cast("double"),
    }


def _derive_candidate_features(
    enriched_pairs: DataFrame,
    lift_log_normalizer: float = DEFAULT_LIFT_LOG_NORMALIZER,
    stage1_cosine_weight: float = DEFAULT_STAGE1_COSINE_WEIGHT,
    stage1_transition_weight: float = DEFAULT_STAGE1_TRANSITION_WEIGHT,
    stage1_lift_weight: float = DEFAULT_STAGE1_LIFT_WEIGHT,
    stage1_session_weight: float = DEFAULT_STAGE1_SESSION_WEIGHT,
    stage1_comp_weight: float = DEFAULT_STAGE1_COMPLEMENTARY_WEIGHT,
    stage1_visual_weight: float = DEFAULT_STAGE1_VISUAL_WEIGHT,
) -> DataFrame:
    """Derive 15 Stage-1 ranker features and compute composite Stage-1 similarity score."""
    feature_exprs = {**_behavioral_candidate_feature_exprs(), **_merchandising_candidate_feature_exprs()}
    lift_norm_expr = F.least(F.lit(1.0), F.log1p(F.col("cooccurrence_lift_ratio")) / F.lit(lift_log_normalizer))
    stage1_score_expr = (
        F.lit(stage1_cosine_weight) * F.col("cooccurrence_cosine_sim")
        + F.lit(stage1_transition_weight) * F.col("sequential_transition_prob")
        + F.lit(stage1_lift_weight) * lift_norm_expr
        + F.lit(stage1_session_weight) * F.col("same_session_co_rate")
        + F.lit(stage1_comp_weight) * F.col("complementary_subcategory_flag")
        + F.lit(stage1_visual_weight) * F.greatest(F.lit(0.0), F.col("visual_cosine_sim"))
    )
    return enriched_pairs.withColumns(feature_exprs).withColumns({"stage1_similarity_score": stage1_score_expr})


def _rank_and_filter_candidates(
    featured: DataFrame,
    top_k_candidates: int = DEFAULT_TOP_K_CANDIDATES,
) -> DataFrame:
    """Rank candidate items per anchor using Stage-1 score and prune to top K."""
    rank_win = Window.partitionBy("anchor_product_id").orderBy(
        F.col("stage1_similarity_score").desc(), F.col("candidate_product_id").asc()
    )
    return (
        featured.withColumns({"rank_order": F.row_number().over(rank_win)})
        .filter(F.col("rank_order") <= F.lit(top_k_candidates))
        .select(
            "anchor_product_id",
            "candidate_product_id",
            "candidate_product_name",
            "candidate_brand",
            "candidate_product_description",
            "anchor_category",
            "anchor_subcategory",
            "candidate_category",
            "candidate_subcategory",
            "candidate_gender",
            "candidate_age_group",
            "candidate_price",
            "candidate_price_category",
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
    )


def _join_candidate_enrichment_tables(
    all_pairs: DataFrame,
    total_users_df: DataFrame,
    item_norms: DataFrame,
    normalized_products: DataFrame,
    resolved_bestsellers: DataFrame,
    resolved_subcat_sim: DataFrame,
) -> DataFrame:
    """Attach user totals, item norms, product metadata, bestsellers, and subcategory similarities to pairs."""
    anchor_meta, cand_meta, cand_bestseller = _build_candidate_enrichment_frames(
        normalized_products, resolved_bestsellers
    )
    pairs_with_norms = (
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
    )
    pairs_with_meta = pairs_with_norms.join(anchor_meta, on="anchor_product_id", how="inner").join(
        cand_meta, on="candidate_product_id", how="inner"
    )
    subcat_sim_lookup = resolved_subcat_sim.select(
        "anchor_subcategory",
        "candidate_subcategory",
        F.col("similarity_score").alias("joined_subcat_sim"),
    )
    return pairs_with_meta.join(cand_bestseller, on="candidate_product_id", how="left").join(
        subcat_sim_lookup, on=["anchor_subcategory", "candidate_subcategory"], how="left"
    )


def build_product_to_product_candidates(
    scored_events_df: DataFrame,
    products_df: DataFrame,
    bestsellers_df: DataFrame | None = None,
    subcat_sim_df: DataFrame | None = None,
    visual_sim_df: DataFrame | None = None,
    top_k_candidates: int = DEFAULT_TOP_K_CANDIDATES,
    cooccurrence_window_days: int = DEFAULT_COOCCURRENCE_WINDOW_DAYS,
    cold_start_min_behavioral_candidates: int = DEFAULT_COLD_START_MIN_CANDIDATES,
    same_session_weight: float = DEFAULT_SAME_SESSION_WEIGHT,
    diff_session_weight: float = DEFAULT_DIFF_SESSION_WEIGHT,
) -> DataFrame:
    """Compute Stage-1 cosine similarity, lift, visual similarity, cold-start augmentation & 15 ranker features."""
    logger.debug(
        "Building Stage-1 product-to-product candidate plan "
        "(top_k={}, window_days={}, visual_sim={}, cold_start_min={}).",
        top_k_candidates,
        cooccurrence_window_days,
        visual_sim_df is not None,
        cold_start_min_behavioral_candidates,
    )
    normalized_products = products_df.transform(_ensure_product_merchandising_cols)
    resolved_bestsellers = (
        bestsellers_df
        if bestsellers_df is not None
        else build_category_subcategory_bestsellers(scored_events_df, normalized_products)
    )
    resolved_subcat_sim = (
        subcat_sim_df
        if subcat_sim_df is not None
        else build_subcategory_and_category_similarities(scored_events_df, normalized_products)[0]
    )

    user_item, total_users_df, item_norms = _compute_user_item_affinities(scored_events_df)
    behavioral_pairs = _compute_behavioral_pairs(
        user_item,
        window_seconds=float(cooccurrence_window_days * DEFAULT_SECONDS_PER_DAY),
        same_session_weight=same_session_weight,
        diff_session_weight=diff_session_weight,
    )
    all_pairs = _augment_behavioral_pairs_with_visual(
        behavioral_pairs,
        visual_sim_df=visual_sim_df,
        cold_start_min_candidates=cold_start_min_behavioral_candidates,
    )
    enriched_pairs = _join_candidate_enrichment_tables(
        all_pairs, total_users_df, item_norms, normalized_products, resolved_bestsellers, resolved_subcat_sim
    )
    featured = _derive_candidate_features(enriched_pairs)
    return _rank_and_filter_candidates(featured, top_k_candidates=top_k_candidates)


def pack_product_to_product_top30(p2p_ranked_df: DataFrame, top_k: int = 30) -> DataFrame:
    """Pack top-K neighbors into 1 row per anchor_product_id (`top_30_candidates ARRAY<STRUCT>`)."""
    score_col = "lgbm_rank_score" if "lgbm_rank_score" in p2p_ranked_df.columns else "stage1_similarity_score"
    logger.debug("Packing top-{} product-to-product candidates using score column '{}'.", top_k, score_col)
    visual_col = (
        F.coalesce(F.col("visual_cosine_sim").cast("double"), F.lit(0.0))
        if "visual_cosine_sim" in p2p_ranked_df.columns
        else F.lit(0.0)
    )
    brand_col = F.col("candidate_brand") if "candidate_brand" in p2p_ranked_df.columns else F.lit("")
    price_cat_col = (
        F.col("candidate_price_category")
        if "candidate_price_category" in p2p_ranked_df.columns
        else compute_price_category_expr(F.col("candidate_price").cast("double"))
    )
    gender_col = F.col("candidate_gender") if "candidate_gender" in p2p_ranked_df.columns else F.lit("UNISEX")
    age_col = F.col("candidate_age_group") if "candidate_age_group" in p2p_ranked_df.columns else F.lit("ALL_ADULT")

    rank_win = Window.partitionBy("anchor_product_id").orderBy(
        F.col(score_col).desc(), F.col("candidate_product_id").asc()
    )

    ranked_pairs = p2p_ranked_df.withColumns({"packed_rank": F.row_number().over(rank_win)})
    trimmed = ranked_pairs.filter(F.col("packed_rank") <= F.lit(top_k))

    candidate_struct = F.struct(
        F.col("packed_rank").alias("rank_order"),
        F.col("candidate_product_id").alias("product_id"),
        F.col("candidate_product_name").alias("product_name"),
        brand_col.alias("brand"),
        F.col("candidate_product_description").alias("product_description"),
        F.col("candidate_category").alias("category"),
        F.col("candidate_subcategory").alias("subcategory"),
        gender_col.alias("target_gender"),
        age_col.alias("target_age_group"),
        F.col("candidate_price").alias("unit_price_usd"),
        price_cat_col.alias("price_category"),
        F.col("candidate_image_volume_path").alias("image_volume_path"),
        F.col(score_col).cast("double").alias("score"),
        F.col("complementary_subcategory_flag").cast("double").alias("complementary_flag"),
        visual_col.alias("visual_cosine_sim"),
    )

    return trimmed.groupBy("anchor_product_id").agg(
        F.array_sort(F.collect_list(candidate_struct)).alias("top_30_candidates")
    )
