"""Unit and PySpark tests for Lakeflow SDP queries, quarantine, bootstrap safety, native sink stream, and CLIs."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import types as T
from pytest_mock import MockerFixture

from src.python.modules.ingestion.catalog_generator import generate_product_catalog
from src.python.modules.streaming.carousel_cascade import CarouselLookupTables, build_fallback_lookups_from_rows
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


def test_build_enriched_event_stream_derives_event_timestamp_and_projects_merchandising_fields(
    spark: SparkSession,
    sample_silver_inputs: tuple[DataFrame, DataFrame],
) -> None:
    """Verify build_enriched_event_stream derives event_timestamp from event_timestamp_ms and joins product fields."""
    raw_df, dim_products_df = sample_silver_inputs
    p2p_schema = T.StructType(
        [
            T.StructField("anchor_product_id", T.StringType(), nullable=False),
            T.StructField("top_30_candidates", T.StringType(), nullable=True),
        ]
    )
    p2p_df = spark.createDataFrame([("PRD-001", "[]")], schema=p2p_schema)

    enriched = run_realtime_carousel_stream.build_enriched_event_stream(raw_df, dim_products_df, p2p_df)
    expected_cols = {
        "event_id",
        "user_id",
        "product_id",
        "product_name",
        "brand",
        "product_description",
        "category",
        "subcategory",
        "target_gender",
        "target_age_group",
        "unit_price_usd",
        "price_category",
        "image_volume_path",
        "event_type",
        "event_points",
        "event_timestamp_ms",
        "event_timestamp",
        "top_30_candidates",
    }
    assert set(enriched.columns) == expected_cols
    rows = [r.asDict() for r in enriched.filter("event_id = 'evt-buy'").collect()]
    assert len(rows) == 1
    assert rows[0]["event_timestamp"] is not None
    assert rows[0]["event_points"] == 100.0
    assert rows[0]["brand"]
    assert rows[0]["product_name"] != "PRD-002"


@pytest.mark.parametrize(
    ("trigger_mode", "expected_trigger_kwargs"),
    [
        (None, {"availableNow": True}),
        ("available_now", {"availableNow": True}),
        ("processing_time", {"processingTime": "2 seconds"}),
    ],
    ids=["default_available_now", "explicit_available_now", "classic_processing_time"],
)
def test_launch_realtime_carousel_stream_configures_native_lakebase_sink(
    mocker: MockerFixture,
    trigger_mode: str | None,
    expected_trigger_kwargs: dict[str, Any],
) -> None:
    """Verify launch_realtime_carousel_stream configures native format('postgresql') sink and trigger mode."""
    fake_spark = mocker.MagicMock()
    fake_spark.read.table.return_value.collect.return_value = []

    fake_writer = mocker.MagicMock()
    fake_writer.format.return_value = fake_writer
    fake_writer.queryName.return_value = fake_writer
    fake_writer.outputMode.return_value = fake_writer
    fake_writer.option.return_value = fake_writer
    fake_writer.trigger.return_value = fake_writer
    fake_query = mocker.MagicMock(name="StreamingQuery")
    fake_writer.start.return_value = fake_query

    fake_projected_df = mocker.MagicMock()
    fake_projected_df.writeStream = fake_writer

    mocker.patch(
        "src.python.pipelines.run_realtime_carousel_stream.build_enriched_event_stream",
        return_value=mocker.MagicMock(),
    )
    mocker.patch(
        "src.python.pipelines.run_realtime_carousel_stream.apply_user_recommender_stateful_transform",
        return_value=mocker.MagicMock(),
    )
    mocker.patch(
        "src.python.pipelines.run_realtime_carousel_stream.project_carousel_stream_for_lakebase_sink",
        return_value=fake_projected_df,
    )

    config = RecommenderProjectConfig(catalog="recommender_dev")
    option_kwargs: dict[str, Any] = {
        "lakebase_endpoint_ref": "recommender-oltp-dev.production.primary",
        "lakebase_database": "databricks_postgres",
        "sink_mode": "native",
        "sink_batch_size": 500,
        "sink_batch_interval": "100 milliseconds",
        "trigger_seconds": 2,
    }
    if trigger_mode is not None:
        option_kwargs["trigger_mode"] = trigger_mode
    result = run_realtime_carousel_stream.launch_realtime_carousel_stream(
        spark=fake_spark,
        config=config,
        options=run_realtime_carousel_stream.CarouselStreamOptions(**option_kwargs),
    )

    assert result is fake_query
    fake_writer.format.assert_called_once_with("postgresql")
    fake_writer.outputMode.assert_called_once_with("update")
    fake_writer.trigger.assert_called_once_with(**expected_trigger_kwargs)
    option_map = {call.args[0]: call.args[1] for call in fake_writer.option.call_args_list}
    assert option_map["endpoint"] == "recommender-oltp-dev.production.primary"
    assert option_map["database"] == "databricks_postgres"
    assert option_map["dbtable"] == "public.user_realtime_recommendations"
    assert option_map["upsertkey"] == "user_id"
    assert option_map["batchsize"] == "500"
    assert option_map["batchinterval"] == "100 milliseconds"
    assert option_map["checkpointLocation"].endswith("/realtime_carousel_v2_native")


def test_realtime_carousel_stream_defaults_to_available_now_trigger() -> None:
    """Verify CarouselStreamOptions and Click CLI --trigger-mode both default to available_now."""
    assert run_realtime_carousel_stream.CarouselStreamOptions().trigger_mode == "available_now"
    trigger_opt = next(param for param in run_realtime_carousel_stream.main.params if param.name == "trigger_mode")
    assert trigger_opt.default == "available_now"


@pytest.mark.parametrize(
    ("max_workers",),
    [(1,), (4,)],
    ids=["sequential", "multithreaded"],
)
def test_sync_product_thumbnails_to_volume_copies_studio_assets(
    tmp_path: Path,
    max_workers: int,
) -> None:
    """Verify DAB-synced studio WebP copies and synthesized fallback cards match across sequential and threaded runs."""
    src_dir = tmp_path / f"sliced_thumbnails_{max_workers}"
    dst_dir = tmp_path / f"volume_images_{max_workers}"
    src_dir.mkdir()
    (src_dir / "PRD-001.webp").write_bytes(b"RIFF-webp-1")
    (src_dir / "PRD-002.webp").write_bytes(b"RIFF-webp-2")
    (src_dir / "README.txt").write_text("ignore me", encoding="utf-8")

    sample_products = [
        {
            "product_id": "PRD-001",
            "product_name": "Boot One",
            "brand": "Velaire",
            "category": "Women_Footwear",
            "subcategory": "Women_Boots",
            "unit_price_usd": 170.0,
        },
        {
            "product_id": "PRD-002",
            "product_name": "Boot Two",
            "brand": "Velaire",
            "category": "Women_Footwear",
            "subcategory": "Women_Boots",
            "unit_price_usd": 190.0,
        },
        {
            "product_id": "PRD-003",
            "product_name": "Boot Three",
            "brand": "Velaire",
            "category": "Women_Footwear",
            "subcategory": "Women_Boots",
            "unit_price_usd": 210.0,
        },
    ]
    copied_studio, fallback_written = bootstrap_catalog_and_backfill._sync_product_thumbnails_to_volume(
        products=sample_products,
        volume_dir=dst_dir,
        sliced_thumbnails_dir=src_dir,
        max_workers=max_workers,
    )
    assert copied_studio == 2
    assert fallback_written == 1
    assert (dst_dir / "PRD-001.webp").read_bytes() == b"RIFF-webp-1"
    assert (dst_dir / "PRD-002.webp").read_bytes() == b"RIFF-webp-2"
    assert (dst_dir / "PRD-003.webp").is_file()
    assert (dst_dir / "PRD-001.svg").is_file()
    assert (dst_dir / "PRD-003.svg").is_file()
    assert not (dst_dir / "README.txt").exists()


def test_sync_product_thumbnails_to_volume_propagates_worker_os_error(
    tmp_path: Path,
    mocker: MockerFixture,
) -> None:
    """Verify OSError raised by a thumbnail sync worker thread propagates cleanly."""
    mocker.patch(
        "src.python.pipelines.bootstrap_catalog_and_backfill._sync_single_product_thumbnail",
        side_effect=OSError("simulated UC Volume FUSE error"),
    )
    sample_products = [{"product_id": "PRD-001"}, {"product_id": "PRD-002"}]
    with pytest.raises(OSError, match="simulated UC Volume FUSE error"):
        bootstrap_catalog_and_backfill._sync_product_thumbnails_to_volume(
            products=sample_products,
            volume_dir=tmp_path / "vol",
            sliced_thumbnails_dir=None,
            max_workers=2,
        )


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
            options=bootstrap_catalog_and_backfill.BackfillRunOptions(
                num_users=5,
                sessions_per_user=1,
                write_fallback_images=False,
                force_overwrite_raw=False,
            ),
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
        lookups=CarouselLookupTables(
            p2p_candidates={},
            subcat_sim_lookup=subcat_l,
            cat_sim_lookup=cat_l,
            bestsellers_lookup=bs_l,
        ),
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


def test_bootstrap_ensures_lakebase_deploy_role_when_configured(mocker: MockerFixture) -> None:
    """Verify bootstrap helper invokes ensure_lakebase_service_principal_role when project & SP are set."""
    ensure_mock = mocker.patch(
        "src.python.pipelines.bootstrap_catalog_and_backfill.ensure_lakebase_service_principal_role",
        return_value=True,
    )
    opts = bootstrap_catalog_and_backfill.BackfillRunOptions(
        ingest_service_principal_id="sp-uuid-123",
        lakebase_project_id="recommender-oltp-dev",
        lakebase_branch_id="production",
    )
    assert bootstrap_catalog_and_backfill._ensure_lakebase_deploy_role(opts) is True
    ensure_mock.assert_called_once()
    spec = ensure_mock.call_args.args[0]
    assert spec.project_id == "recommender-oltp-dev"
    assert spec.branch_id == "production"
    assert spec.service_principal_id == "sp-uuid-123"


def test_train_and_stream_delegate_active_sp_lakebase_role_check(
    mocker: MockerFixture,
) -> None:
    """Verify training and streaming startup helpers delegate Lakebase SP role checks cleanly."""
    train_ensure = mocker.patch(
        "src.python.pipelines.train_similarity_and_ranker.ensure_active_sp_lakebase_role",
        return_value=True,
    )
    stream_ensure = mocker.patch(
        "src.python.pipelines.run_realtime_carousel_stream.ensure_active_sp_lakebase_role",
        return_value=True,
    )
    train_similarity_and_ranker._ensure_active_sp_lakebase_role(
        train_similarity_and_ranker.TrainRankerPipelineOptions(
            lakebase_project_id="recommender-oltp-dev",
            lakebase_branch_id="production",
        )
    )
    run_realtime_carousel_stream._ensure_stream_sp_lakebase_role(
        resolved_endpoint="recommender-oltp-dev.production.primary",
        lakebase_project_id=None,
        lakebase_branch_id="production",
    )
    train_ensure.assert_called_once_with(project_id="recommender-oltp-dev", branch_id="production")
    stream_ensure.assert_called_once_with(project_id="recommender-oltp-dev", branch_id="production")
