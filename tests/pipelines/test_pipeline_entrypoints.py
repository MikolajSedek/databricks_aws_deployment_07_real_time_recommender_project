"""Unit and PySpark tests for Lakeflow SDP queries, streaming joins, warm-seeding, visual embeddings, and CLIs."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from pyspark.sql import SparkSession

from src.python.modules.features.visual_embeddings import DeterministicPillowImageEncoder
from src.python.modules.ingestion.catalog_generator import generate_product_catalog
from src.python.modules.utils.config import RecommenderProjectConfig
from src.python.pipelines import (
    bootstrap_catalog_and_backfill,
    compute_visual_embeddings,
    lakeflow_silver_events_sdp,
    run_realtime_carousel_stream,
    run_zerobus_traffic_producer,
    train_similarity_and_ranker,
)


@pytest.mark.parametrize(
    ("entrypoint",),
    [
        (bootstrap_catalog_and_backfill.main,),
        (compute_visual_embeddings.main,),
        (train_similarity_and_ranker.main,),
        (run_realtime_carousel_stream.main,),
        (run_zerobus_traffic_producer.main,),
        (lakeflow_silver_events_sdp.build_cleaned_silver_events_query,),
        (lakeflow_silver_events_sdp.build_user_initial_state_seed_query,),
    ],
    ids=[
        "bootstrap_catalog_and_backfill",
        "compute_visual_embeddings",
        "train_similarity_and_ranker",
        "run_realtime_carousel_stream",
        "run_zerobus_traffic_producer",
        "lakeflow_silver_events_query",
        "lakeflow_initial_state_seed_query",
    ],
)
def test_pipeline_entrypoints_are_callable(entrypoint: Callable[..., Any]) -> None:
    """Verify all orchestrated pipeline CLI commands and SDP query builders are importable and callable."""
    assert callable(entrypoint)


def test_lakeflow_silver_dedup_and_initial_state_seed_queries(spark: SparkSession) -> None:
    """Verify Lakeflow Silver deduplicates event_id retries and builds 90d/cart/last-20 initial state seeds."""
    ref_time = datetime(2026, 11, 25, 12, 0, 0, tzinfo=UTC)
    products = generate_product_catalog(reference_time=ref_time)[:10]
    dim_prods = [{k: v for k, v in p.items() if k not in {"grid_sheet_name", "grid_row", "grid_col"}} for p in products]
    dim_products_df = spark.createDataFrame(dim_prods)

    base_ms = int(ref_time.timestamp() * 1000)
    raw_events = [
        {
            "event_id": "dup-1",
            "user_id": "USR-00001",
            "session_id": "SES-1",
            "product_id": "PRD-001",
            "category": "Women_Footwear",
            "subcategory": "Women_Boots",
            "event_type": "PRODUCT_ADDED_TO_CART",
            "search_query": "",
            "unit_price_usd": 120.0,
            "device": {"channel": "WEB_DESKTOP", "geo_country": "US", "triggered_by": ""},
            "event_timestamp_ms": base_ms - 5000,
            "event_date": "2026-11-25",
        },
        {
            "event_id": "dup-1",  # duplicate Zerobus retry
            "user_id": "USR-00001",
            "session_id": "SES-1",
            "product_id": "PRD-001",
            "category": "Women_Footwear",
            "subcategory": "Women_Boots",
            "event_type": "PRODUCT_ADDED_TO_CART",
            "search_query": "",
            "unit_price_usd": 120.0,
            "device": {"channel": "WEB_DESKTOP", "geo_country": "US", "triggered_by": ""},
            "event_timestamp_ms": base_ms - 5000,
            "event_date": "2026-11-25",
        },
        {
            "event_id": "evt-buy",
            "user_id": "USR-00001",
            "session_id": "SES-1",
            "product_id": "PRD-002",
            "category": "Women_Footwear",
            "subcategory": "Women_Boots",
            "event_type": "PRODUCT_PURCHASED",
            "search_query": "",
            "unit_price_usd": 140.0,
            "device": {"channel": "WEB_DESKTOP", "geo_country": "US", "triggered_by": ""},
            "event_timestamp_ms": base_ms - 1000,
            "event_date": "2026-11-25",
        },
    ]
    raw_df = spark.createDataFrame(raw_events)

    silver_df = lakeflow_silver_events_sdp.build_cleaned_silver_events_query(raw_df, dim_products_df)
    assert silver_df.count() == 2

    seed_df = lakeflow_silver_events_sdp.build_user_initial_state_seed_query(silver_df)
    seed_row = seed_df.collect()[0]
    assert seed_row["user_id"] == "USR-00001"
    assert set(seed_row["purchased_90d_product_ids"]) == {"PRD-002"}
    assert set(seed_row["active_cart_wishlist_product_ids"]) == {"PRD-001"}
    recent_events = json.loads(seed_row["recent_events_20_json"])
    assert len(recent_events) == 2


def test_build_warm_seed_snapshots_populates_initial_version_1_carousels() -> None:
    """Verify warm-seeding helper generates valid 10-item initial carousels for day-zero UI launch."""
    products = generate_product_catalog()[:15]
    bs_rows = [{**p, "bestseller_score": float(100 - idx)} for idx, p in enumerate(products)]
    subcat_l, cat_l, bs_l = train_similarity_and_ranker.build_fallback_lookups_from_rows([], [], bs_rows)

    snapshots = train_similarity_and_ranker.build_warm_seed_snapshots(
        user_seed_rows=[
            {
                "user_id": "USR-00001",
                "seed_ts_ms": 1764000000000,
                "purchased_90d_product_ids": ["PRD-001"],
                "active_cart_wishlist_product_ids": ["PRD-002"],
                "recent_events_20_json": "[]",
            }
        ],
        p2p_packed_rows=[],
        subcat_sim_lookup=subcat_l,
        cat_sim_lookup=cat_l,
        bestsellers_lookup=bs_l,
    )
    assert len(snapshots) == 1
    assert snapshots[0]["carousel_version"] == 1
    carousel = json.loads(snapshots[0]["top_10_carousel_json"])
    assert len(carousel) == 10
    assert "PRD-001" not in {c["product_id"] for c in carousel}
    assert "PRD-002" not in {c["product_id"] for c in carousel}


def test_run_compute_visual_embeddings_caches_unchanged_and_handles_svg_only(
    spark: SparkSession,
    tmp_path: Path,
) -> None:
    """Verify visual embeddings pipeline embeds raster images, reuses SHA-256 cache on rerun, and handles SVG-only."""
    ref_time = datetime(2026, 11, 25, 12, 0, 0, tzinfo=UTC)
    Image.new("RGB", (64, 64), color=(210, 30, 30)).save(tmp_path / "PRD-001.webp", format="WEBP")
    Image.new("RGB", (64, 64), color=(205, 35, 35)).save(tmp_path / "PRD-002.webp", format="WEBP")
    Image.new("RGB", (64, 64), color=(30, 40, 220)).save(tmp_path / "PRD-003.webp", format="WEBP")
    (tmp_path / "PRD-004.svg").write_text("<svg></svg>", encoding="utf-8")

    products_df = spark.createDataFrame(
        [
            {"product_id": "PRD-001", "image_volume_path": "/Volumes/recommender_dev/gold/product_images/PRD-001.webp"},
            {"product_id": "PRD-002", "image_volume_path": "/Volumes/recommender_dev/gold/product_images/PRD-002.webp"},
            {"product_id": "PRD-003", "image_volume_path": "/Volumes/recommender_dev/gold/product_images/PRD-003.webp"},
            {"product_id": "PRD-004", "image_volume_path": "/Volumes/recommender_dev/gold/product_images/PRD-004.svg"},
        ]
    )
    config = RecommenderProjectConfig(visual_embedding_backend="pillow_fallback")
    encoder = DeterministicPillowImageEncoder()

    # First run: embeds 3 raster WebP thumbnails and skips 1 SVG placeholder
    summary_1, emb_df_1, sim_df_1 = compute_visual_embeddings.run_compute_visual_embeddings(
        spark=spark,
        config=config,
        encoder=encoder,
        products_df=products_df,
        existing_embeddings_df=None,
        volume_root_override=tmp_path,
        top_k=2,
        persist_tables=False,
        reference_time=ref_time,
    )
    assert summary_1.total_catalog_products == 4
    assert summary_1.embedded_new_or_changed == 3
    assert summary_1.reused_from_cache == 0
    assert summary_1.skipped_missing_or_svg == 1
    assert summary_1.similarity_pairs_written == 6
    assert emb_df_1.count() == 3
    assert sim_df_1.count() == 6

    # Second run with cached embeddings: zero new inferences required (100% SHA-256 cache hit)
    summary_2, emb_df_2, sim_df_2 = compute_visual_embeddings.run_compute_visual_embeddings(
        spark=spark,
        config=config,
        encoder=encoder,
        products_df=products_df,
        existing_embeddings_df=emb_df_1,
        volume_root_override=tmp_path,
        top_k=2,
        persist_tables=False,
        reference_time=ref_time,
    )
    assert summary_2.embedded_new_or_changed == 0
    assert summary_2.reused_from_cache == 3
    assert summary_2.skipped_missing_or_svg == 1
    assert emb_df_2.count() == 3
    assert sim_df_2.count() == 6

    # SVG-only catalog produces schema-valid empty DataFrames cleanly
    svg_only_df = spark.createDataFrame(
        [{"product_id": "PRD-004", "image_volume_path": "/Volumes/recommender_dev/gold/product_images/PRD-004.svg"}]
    )
    summary_empty, empty_emb_df, empty_sim_df = compute_visual_embeddings.run_compute_visual_embeddings(
        spark=spark,
        config=config,
        encoder=encoder,
        products_df=svg_only_df,
        existing_embeddings_df=None,
        volume_root_override=tmp_path,
        top_k=2,
        persist_tables=False,
        reference_time=ref_time,
    )
    assert summary_empty.embedded_new_or_changed == 0
    assert summary_empty.skipped_missing_or_svg == 1
    assert summary_empty.retrieval_engine == "none"
    assert empty_emb_df.count() == 0
    assert empty_sim_df.count() == 0
