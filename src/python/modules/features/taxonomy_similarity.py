"""Pure functional PySpark event decay scoring, Bayesian bestsellers, and taxonomy similarities."""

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
