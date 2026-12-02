"""Unit tests for pure functional PySpark time-decay, similarity matrices, packing, and bestsellers."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import pytest
from pyspark.sql import DataFrame, SparkSession

from src.python.modules.features.similarity_engineering import (
    CandidateAuxiliaryTables,
    ProductCandidateConfig,
    build_category_subcategory_bestsellers,
    build_product_to_product_candidates,
    build_subcategory_and_category_similarities,
    pack_product_to_product_top30,
    score_events_with_points_and_decay,
)
from src.python.modules.features.visual_embeddings import VisualSimilarityPair, build_visual_similarity_df
from src.python.modules.ingestion.catalog_generator import generate_product_catalog, generate_user_personas
from src.python.modules.ingestion.event_simulator import HistoricalSimulationConfig, simulate_historical_events
from src.python.modules.utils.config import (
    DECAY_LAMBDA_PER_DAY,
    MIN_DECAY_WEIGHT,
    PRICE_CATEGORIES,
    RANKER_FEATURE_COLUMNS,
)


@pytest.fixture()
def spark_products_and_events(spark: SparkSession) -> tuple[DataFrame, DataFrame, datetime]:
    """Create compact PySpark products and realistic simulated events DataFrames."""
    ref_time = datetime(2026, 11, 25, 12, 0, 0, tzinfo=UTC)
    products = generate_product_catalog(reference_time=ref_time)
    users = generate_user_personas(num_users=40, seed=11, reference_time=ref_time)
    events = simulate_historical_events(
        users=users,
        products=products,
        reference_time=ref_time,
        config=HistoricalSimulationConfig(
            lookback_days=20,
            purchase_seed_days=40,
            sessions_per_user=6,
            seed=11,
        ),
    )
    dim_prods = [{k: v for k, v in p.items() if k not in {"grid_sheet_name", "grid_row", "grid_col"}} for p in products]
    return spark.createDataFrame(dim_prods), spark.createDataFrame(events), ref_time


@pytest.fixture()
def sample_visual_similarity_pairs() -> list[VisualSimilarityPair]:
    """Provide fixture-backed visual similarity pairs for cold-start and warm-anchor tests."""
    return [
        VisualSimilarityPair(
            anchor_product_id="PRD-001",
            candidate_product_id="PRD-002",
            visual_cosine_sim=0.92,
            visual_rank=1,
            retrieval_engine="faiss_flat_ip",
        ),
        VisualSimilarityPair(
            anchor_product_id="PRD-001",
            candidate_product_id="PRD-003",
            visual_cosine_sim=0.81,
            visual_rank=2,
            retrieval_engine="faiss_flat_ip",
        ),
    ]


@pytest.mark.parametrize(
    ("age_days", "expected_weight"),
    [
        (0.0, 1.0),
        (5.0, math.exp(-DECAY_LAMBDA_PER_DAY * 5.0)),
        (60.0, MIN_DECAY_WEIGHT),
    ],
    ids=["today_full_weight", "five_days_exponential", "old_event_floored_at_0_10"],
)
def test_score_events_with_points_and_decay_exact_formula(
    spark: SparkSession,
    age_days: float,
    expected_weight: float,
) -> None:
    """Verify bounded exponential half-life decay weight w(dt) and base points P(e)."""
    ref_time = datetime(2026, 11, 25, 12, 0, 0, tzinfo=UTC)
    evt_time = ref_time - timedelta(days=age_days)
    df = spark.createDataFrame(
        [
            {
                "event_id": "e1",
                "user_id": "USR-1",
                "session_id": "S1",
                "product_id": "PRD-001",
                "event_type": "PRODUCT_PURCHASED",
                "event_timestamp_ms": int(evt_time.timestamp() * 1000),
            }
        ]
    )
    row = score_events_with_points_and_decay(df, reference_time=ref_time).collect()[0]
    assert row["event_points"] == pytest.approx(100.0)
    assert row["decay_weight"] == pytest.approx(expected_weight, rel=1e-3)
    assert row["decayed_points"] == pytest.approx(100.0 * expected_weight, rel=1e-3)


def test_similarity_and_bestseller_tables_end_to_end(
    spark_products_and_events: tuple[DataFrame, DataFrame, datetime],
) -> None:
    """Verify bestsellers, similarities, 15-feature P2P candidates, and 1:1 top-30 packing preserve product metadata."""
    products_df, events_df, ref_time = spark_products_and_events
    scored_df = score_events_with_points_and_decay(events_df, reference_time=ref_time)

    bestsellers_df = build_category_subcategory_bestsellers(scored_df, products_df)
    assert bestsellers_df.count() == 360
    assert {
        "brand",
        "price_category",
        "target_gender",
        "target_age_group",
        "unit_price_usd",
        "product_description",
        "subcategory_rank",
        "category_rank",
        "global_gender_age_rank",
        "bestseller_score",
    }.issubset(set(bestsellers_df.columns))

    subcat_sim_df, cat_sim_df = build_subcategory_and_category_similarities(scored_df, products_df)
    assert subcat_sim_df.count() > 0
    assert cat_sim_df.count() > 0

    candidates_df = build_product_to_product_candidates(
        scored_events_df=scored_df,
        products_df=products_df,
        aux_tables=CandidateAuxiliaryTables(bestsellers_df=bestsellers_df, subcat_sim_df=subcat_sim_df),
        config=ProductCandidateConfig(top_k_candidates=15),
    )
    assert candidates_df.count() > 0
    assert set(RANKER_FEATURE_COLUMNS).issubset(set(candidates_df.columns))
    assert {
        "candidate_brand",
        "candidate_price",
        "candidate_price_category",
        "candidate_gender",
        "candidate_age_group",
        "candidate_product_description",
    }.issubset(set(candidates_df.columns))

    packed_df = pack_product_to_product_top30(candidates_df, top_k=10)
    assert packed_df.count() == packed_df.select("anchor_product_id").distinct().count()
    sample_row = packed_df.first()
    assert sample_row is not None
    assert 1 <= len(sample_row["top_30_candidates"]) <= 10
    first_packed = sample_row["top_30_candidates"][0]
    assert first_packed["brand"]
    assert first_packed["price_category"] in PRICE_CATEGORIES
    assert first_packed["target_gender"]
    assert first_packed["target_age_group"]


def test_visual_similarity_joins_feature_and_augments_cold_start_anchor(
    spark: SparkSession,
    spark_products_and_events: tuple[DataFrame, DataFrame, datetime],
    sample_visual_similarity_pairs: list[VisualSimilarityPair],
) -> None:
    """Verify single-pass full_outer visual join populates Feature #15, augments cold-start, and packs structs."""
    products_df, events_df, ref_time = spark_products_and_events
    # Exclude PRD-001 from events so it acts as a zero-event cold-start product
    filtered_events = events_df.filter("product_id != 'PRD-001'")
    scored_df = score_events_with_points_and_decay(filtered_events, reference_time=ref_time)
    bestsellers_df = build_category_subcategory_bestsellers(scored_df, products_df)
    subcat_sim_df, _ = build_subcategory_and_category_similarities(scored_df, products_df)

    visual_sim_df = build_visual_similarity_df(spark, sample_visual_similarity_pairs, computed_at=ref_time)

    candidates_df = build_product_to_product_candidates(
        scored_events_df=scored_df,
        products_df=products_df,
        aux_tables=CandidateAuxiliaryTables(
            bestsellers_df=bestsellers_df,
            subcat_sim_df=subcat_sim_df,
            visual_sim_df=visual_sim_df,
        ),
        config=ProductCandidateConfig(top_k_candidates=10, cold_start_min_behavioral_candidates=5),
    )
    cold_rows = candidates_df.filter("anchor_product_id = 'PRD-001'").orderBy("rank_order").collect()
    assert len(cold_rows) == 2
    assert cold_rows[0]["candidate_product_id"] == "PRD-002"
    assert cold_rows[0]["visual_cosine_sim"] == pytest.approx(0.92, rel=1e-5)
    assert cold_rows[0]["cooccurrence_cosine_sim"] == pytest.approx(0.0)
    assert cold_rows[0]["stage1_similarity_score"] > 0.0
    assert cold_rows[0]["candidate_brand"]
    assert cold_rows[0]["candidate_price_category"] in PRICE_CATEGORIES

    packed_df = pack_product_to_product_top30(candidates_df, top_k=10)
    cold_packed = packed_df.filter("anchor_product_id = 'PRD-001'").collect()[0]
    assert cold_packed["top_30_candidates"][0]["product_id"] == "PRD-002"
    assert cold_packed["top_30_candidates"][0]["visual_cosine_sim"] == pytest.approx(0.92, rel=1e-5)
    assert cold_packed["top_30_candidates"][0]["brand"]
    assert cold_packed["top_30_candidates"][0]["price_category"] in PRICE_CATEGORIES
