"""Pure functional PySpark Stage-1 product-to-product candidate engineering and top-K struct packing."""

from __future__ import annotations

import dataclasses

from pydantic.dataclasses import dataclass
from pyspark.sql import Column, DataFrame, Window
from pyspark.sql import functions as F

from src.python.modules.features.taxonomy_similarity import (
    DEFAULT_BAYESIAN_SMOOTHING_M,
    DEFAULT_BESTSELLER_7D_WINDOW_DAYS,
    DEFAULT_INCOMPATIBLE_DEMO_MULTIPLIER,
    DEFAULT_SECONDS_PER_DAY,
    DEFAULT_SUBCAT_COOCCURRENCE_WEIGHT,
    DEFAULT_SUBCAT_TRANSITION_WEIGHT,
    _ensure_product_merchandising_cols,
    build_category_subcategory_bestsellers,
    build_subcategory_and_category_similarities,
    compute_decay_weight_expr,
    compute_event_points_expr,
    compute_price_category_expr,
    score_events_with_points_and_decay,
)
from src.python.modules.utils.logging_compat import get_compat_logger

logger = get_compat_logger(__name__)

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


@dataclass(frozen=True)
class Stage1ScoringWeights:
    """Validated linear blend weights for the Stage-1 product-to-product similarity score."""

    lift_log_normalizer: float = DEFAULT_LIFT_LOG_NORMALIZER
    cosine_weight: float = DEFAULT_STAGE1_COSINE_WEIGHT
    transition_weight: float = DEFAULT_STAGE1_TRANSITION_WEIGHT
    lift_weight: float = DEFAULT_STAGE1_LIFT_WEIGHT
    session_weight: float = DEFAULT_STAGE1_SESSION_WEIGHT
    complementary_weight: float = DEFAULT_STAGE1_COMPLEMENTARY_WEIGHT
    visual_weight: float = DEFAULT_STAGE1_VISUAL_WEIGHT


@dataclass(frozen=True)
class ProductCandidateConfig:
    """Validated retrieval window, session weighting, and Stage-1 scoring parameters for P2P candidates."""

    top_k_candidates: int = DEFAULT_TOP_K_CANDIDATES
    cooccurrence_window_days: int = DEFAULT_COOCCURRENCE_WINDOW_DAYS
    cold_start_min_behavioral_candidates: int = DEFAULT_COLD_START_MIN_CANDIDATES
    same_session_weight: float = DEFAULT_SAME_SESSION_WEIGHT
    diff_session_weight: float = DEFAULT_DIFF_SESSION_WEIGHT
    scoring_weights: Stage1ScoringWeights = Stage1ScoringWeights()


@dataclasses.dataclass(frozen=True)
class CandidateAuxiliaryTables:
    """Optional precomputed auxiliary DataFrames supplied to `build_product_to_product_candidates`."""

    bestsellers_df: DataFrame | None = None
    subcat_sim_df: DataFrame | None = None
    visual_sim_df: DataFrame | None = None


@dataclasses.dataclass(frozen=True)
class _CandidateEnrichmentTables:
    """Resolved Spark lookup frames joined onto candidate pairs before feature derivation."""

    total_users_df: DataFrame
    item_norms: DataFrame
    normalized_products: DataFrame
    resolved_bestsellers: DataFrame
    resolved_subcat_sim: DataFrame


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
    weights: Stage1ScoringWeights | None = None,
) -> DataFrame:
    """Derive 15 Stage-1 ranker features and compute composite Stage-1 similarity score."""
    resolved_weights = weights or Stage1ScoringWeights()
    feature_exprs = {**_behavioral_candidate_feature_exprs(), **_merchandising_candidate_feature_exprs()}
    lift_norm_expr = F.least(
        F.lit(1.0), F.log1p(F.col("cooccurrence_lift_ratio")) / F.lit(resolved_weights.lift_log_normalizer)
    )
    stage1_score_expr = (
        F.lit(resolved_weights.cosine_weight) * F.col("cooccurrence_cosine_sim")
        + F.lit(resolved_weights.transition_weight) * F.col("sequential_transition_prob")
        + F.lit(resolved_weights.lift_weight) * lift_norm_expr
        + F.lit(resolved_weights.session_weight) * F.col("same_session_co_rate")
        + F.lit(resolved_weights.complementary_weight) * F.col("complementary_subcategory_flag")
        + F.lit(resolved_weights.visual_weight) * F.greatest(F.lit(0.0), F.col("visual_cosine_sim"))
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
    tables: _CandidateEnrichmentTables,
) -> DataFrame:
    """Attach user totals, item norms, product metadata, bestsellers, and subcategory similarities to pairs."""
    anchor_meta, cand_meta, cand_bestseller = _build_candidate_enrichment_frames(
        tables.normalized_products, tables.resolved_bestsellers
    )
    pairs_with_norms = (
        all_pairs.crossJoin(tables.total_users_df)
        .join(
            tables.item_norms.select(
                F.col("product_id").alias("anchor_product_id"),
                F.col("l2_norm").alias("anchor_norm"),
                F.col("item_users").alias("anchor_users"),
            ),
            on="anchor_product_id",
            how="left",
        )
        .join(
            tables.item_norms.select(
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
    subcat_sim_lookup = tables.resolved_subcat_sim.select(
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
    *,
    aux_tables: CandidateAuxiliaryTables | None = None,
    config: ProductCandidateConfig | None = None,
) -> DataFrame:
    """Compute Stage-1 cosine similarity, lift, visual similarity, cold-start augmentation & 15 ranker features."""
    aux = aux_tables or CandidateAuxiliaryTables()
    cfg = config or ProductCandidateConfig()
    logger.debug(
        "Building Stage-1 product-to-product candidate plan "
        "(top_k={}, window_days={}, visual_sim={}, cold_start_min={}).",
        cfg.top_k_candidates,
        cfg.cooccurrence_window_days,
        aux.visual_sim_df is not None,
        cfg.cold_start_min_behavioral_candidates,
    )
    normalized_products = products_df.transform(_ensure_product_merchandising_cols)
    resolved_bestsellers = (
        aux.bestsellers_df
        if aux.bestsellers_df is not None
        else build_category_subcategory_bestsellers(scored_events_df, normalized_products)
    )
    resolved_subcat_sim = (
        aux.subcat_sim_df
        if aux.subcat_sim_df is not None
        else build_subcategory_and_category_similarities(scored_events_df, normalized_products)[0]
    )

    user_item, total_users_df, item_norms = _compute_user_item_affinities(scored_events_df)
    behavioral_pairs = _compute_behavioral_pairs(
        user_item,
        window_seconds=float(cfg.cooccurrence_window_days * DEFAULT_SECONDS_PER_DAY),
        same_session_weight=cfg.same_session_weight,
        diff_session_weight=cfg.diff_session_weight,
    )
    all_pairs = _augment_behavioral_pairs_with_visual(
        behavioral_pairs,
        visual_sim_df=aux.visual_sim_df,
        cold_start_min_candidates=cfg.cold_start_min_behavioral_candidates,
    )
    enrichment_tables = _CandidateEnrichmentTables(
        total_users_df=total_users_df,
        item_norms=item_norms,
        normalized_products=normalized_products,
        resolved_bestsellers=resolved_bestsellers,
        resolved_subcat_sim=resolved_subcat_sim,
    )
    enriched_pairs = _join_candidate_enrichment_tables(all_pairs, enrichment_tables)
    featured = _derive_candidate_features(enriched_pairs, weights=cfg.scoring_weights)
    return _rank_and_filter_candidates(featured, top_k_candidates=cfg.top_k_candidates)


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


__all__ = [
    "DEFAULT_BAYESIAN_SMOOTHING_M",
    "DEFAULT_BESTSELLER_7D_WINDOW_DAYS",
    "DEFAULT_COLD_START_MIN_CANDIDATES",
    "DEFAULT_COOCCURRENCE_WINDOW_DAYS",
    "DEFAULT_DIFF_SESSION_WEIGHT",
    "DEFAULT_INCOMPATIBLE_DEMO_MULTIPLIER",
    "DEFAULT_LIFT_LOG_NORMALIZER",
    "DEFAULT_SAME_AGE_STYLE_WEIGHT",
    "DEFAULT_SAME_SESSION_WEIGHT",
    "DEFAULT_SECONDS_PER_DAY",
    "DEFAULT_STAGE1_COMPLEMENTARY_WEIGHT",
    "DEFAULT_STAGE1_COSINE_WEIGHT",
    "DEFAULT_STAGE1_LIFT_WEIGHT",
    "DEFAULT_STAGE1_SESSION_WEIGHT",
    "DEFAULT_STAGE1_TRANSITION_WEIGHT",
    "DEFAULT_STAGE1_VISUAL_WEIGHT",
    "DEFAULT_SUBCAT_COOCCURRENCE_WEIGHT",
    "DEFAULT_SUBCAT_TRANSITION_WEIGHT",
    "DEFAULT_TOP_K_CANDIDATES",
    "CandidateAuxiliaryTables",
    "ProductCandidateConfig",
    "Stage1ScoringWeights",
    "build_category_subcategory_bestsellers",
    "build_product_to_product_candidates",
    "build_subcategory_and_category_similarities",
    "compute_decay_weight_expr",
    "compute_event_points_expr",
    "compute_price_category_expr",
    "pack_product_to_product_top30",
    "score_events_with_points_and_decay",
]
