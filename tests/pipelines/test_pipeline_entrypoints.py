"""Unit and PySpark tests for Lakeflow SDP queries, quarantine, bootstrap safety, streaming listener, and CLIs."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest
from pyspark.sql import DataFrame, SparkSession
from pytest_mock import MockerFixture

from src.python.modules.ingestion.catalog_generator import generate_product_catalog
from src.python.modules.streaming.carousel_cascade import build_fallback_lookups_from_rows
from src.python.modules.utils.config import PRICE_CATEGORIES, RecommenderProjectConfig
from src.python.pipelines import (
    bootstrap_catalog_and_backfill,
    compute_visual_embeddings,
    lakeflow_silver_events_sdp,
    run_realtime_carousel_stream,
    run_zerobus_traffic_producer,
    train_similarity_and_ranker,
)


@pytest.fixture()
def sample_silver_inputs(spark: SparkSession) -> tuple[DataFrame, DataFrame]:
    """Provide fixture-backed raw events (with duplicate retry + invalid/unknown rows) and dim_products."""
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
        {
            "event_id": "evt-bad-sku",
            "user_id": "USR-00001",
            "session_id": "SES-1",
            "product_id": "PRD-999",
            "category": "Women_Footwear",
            "subcategory": "Women_Boots",
            "event_type": "PRODUCT_CLICK",
            "search_query": "",
            "unit_price_usd": 50.0,
            "device": {"channel": "WEB_DESKTOP", "geo_country": "US", "triggered_by": ""},
            "event_timestamp_ms": base_ms - 500,
            "event_date": "2026-11-25",
        },
        {
            "event_id": "evt-bad-enum",
            "user_id": "USR-00001",
            "session_id": "SES-1",
            "product_id": "PRD-001",
            "category": "Women_Footwear",
            "subcategory": "Women_Boots",
            "event_type": "INVALID_ACTION",
            "search_query": "",
            "unit_price_usd": 50.0,
            "device": {"channel": "WEB_DESKTOP", "geo_country": "US", "triggered_by": ""},
            "event_timestamp_ms": base_ms - 400,
            "event_date": "2026-11-25",
        },
    ]
    return spark.createDataFrame(raw_events), dim_products_df


@pytest.mark.parametrize(
    ("entrypoint",),
    [
        (bootstrap_catalog_and_backfill.main,),
        (compute_visual_embeddings.main,),
        (train_similarity_and_ranker.main,),
        (run_realtime_carousel_stream.main,),
        (run_zerobus_traffic_producer.main,),
        (lakeflow_silver_events_sdp.build_cleaned_silver_events_query,),
        (lakeflow_silver_events_sdp.build_quarantined_events_query,),
        (lakeflow_silver_events_sdp.build_user_initial_state_seed_query,),
    ],
    ids=[
        "bootstrap_catalog_and_backfill",
        "compute_visual_embeddings",
        "train_similarity_and_ranker",
        "run_realtime_carousel_stream",
        "run_zerobus_traffic_producer",
        "lakeflow_silver_events_query",
        "lakeflow_quarantined_events_query",
        "lakeflow_initial_state_seed_query",
    ],
)
def test_pipeline_entrypoints_are_callable(entrypoint: Callable[..., Any]) -> None:
    """Verify all orchestrated pipeline CLI commands and SDP query builders are importable and callable."""
    assert callable(entrypoint)


def test_lakeflow_silver_dedup_quarantine_and_initial_state_seed_queries(
    sample_silver_inputs: tuple[DataFrame, DataFrame],
) -> None:
    """Verify Silver deduplicates retries, routes invalid/unknown-SKU events to quarantine, and seeds state."""
    raw_df, dim_products_df = sample_silver_inputs

    silver_df = lakeflow_silver_events_sdp.build_cleaned_silver_events_query(raw_df, dim_products_df)
    assert silver_df.count() == 2
    assert {"brand", "price_category", "target_gender", "target_age_group", "unit_price_usd"}.issubset(
        set(silver_df.columns)
    )

    quarantine_rows = {
        r["event_id"]: r["quarantine_reason"]
        for r in lakeflow_silver_events_sdp.build_quarantined_events_query(raw_df, dim_products_df).collect()
    }
    assert quarantine_rows == {
        "evt-bad-sku": "UNKNOWN_PRODUCT_ID",
        "evt-bad-enum": "INVALID_EVENT_TYPE",
    }

    seed_df = lakeflow_silver_events_sdp.build_user_initial_state_seed_query(silver_df)
    seed_row = seed_df.collect()[0]
    assert seed_row["user_id"] == "USR-00001"
    assert set(seed_row["purchased_90d_product_ids"]) == {"PRD-002"}
    assert set(seed_row["active_cart_wishlist_product_ids"]) == {"PRD-001"}
    recent_events = json.loads(seed_row["recent_events_20_json"])
    assert len(recent_events) == 2
    assert recent_events[0]["brand"]
    assert recent_events[0]["price_category"] in PRICE_CATEGORIES
    assert recent_events[0]["target_gender"]
    assert recent_events[0]["target_age_group"]


def test_bootstrap_refuses_destructive_overwrite_on_non_empty_raw_events(
    mocker: MockerFixture,
) -> None:
    """Verify bootstrap refuses to overwrite a non-empty Zerobus raw_user_events table without force flag (SP-6)."""
    fake_spark = mocker.MagicMock()
    non_empty_df = mocker.MagicMock()
    non_empty_df.limit.return_value.count.return_value = 1
    mocker.patch(
        "src.python.pipelines.bootstrap_catalog_and_backfill.read_optional_table",
        return_value=non_empty_df,
    )

    config = RecommenderProjectConfig(catalog="recommender_prod")
    with pytest.raises(RuntimeError, match="Refusing destructive overwrite on non-empty Zerobus bronze table"):
        bootstrap_catalog_and_backfill.run_bootstrap_catalog_and_backfill(
            spark=fake_spark,
            config=config,
            num_users=5,
            sessions_per_user=1,
            write_fallback_images=False,
            force_overwrite_raw=False,
        )


def test_streaming_metrics_listener_handles_lifecycle_events() -> None:
    """Verify RecommenderStreamingMetricsListener logs start, progress, clean stop, and error stop (ST-1)."""
    listener = run_realtime_carousel_stream.RecommenderStreamingMetricsListener()
    listener.onQueryStarted(SimpleNamespace(name="realtime_carousel_stream_dev", id="q1", runId="r1"))
    listener.onQueryProgress(
        SimpleNamespace(
            progress=SimpleNamespace(
                name="realtime_carousel_stream_dev",
                batchId=3,
                numInputRows=42,
                inputRowsPerSecond=21.0,
                processedRowsPerSecond=35.5,
                batchDuration=120,
            )
        )
    )
    listener.onQueryTerminated(SimpleNamespace(id="q1", exception=None))
    listener.onQueryTerminated(SimpleNamespace(id="q1", exception="SimulatedFailure"))


def test_build_warm_seed_snapshots_populates_initial_version_1_carousels() -> None:
    """Verify warm-seeding helper generates valid 10-item initial carousels carrying full product metadata."""
    products = generate_product_catalog()[:15]
    bs_rows = [{**p, "bestseller_score": float(100 - idx)} for idx, p in enumerate(products)]
    subcat_l, cat_l, bs_l = build_fallback_lookups_from_rows([], [], bs_rows)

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
    assert carousel[0]["brand"]
    assert carousel[0]["price_category"] in PRICE_CATEGORIES
    assert carousel[0]["target_gender"]
    assert carousel[0]["target_age_group"]
