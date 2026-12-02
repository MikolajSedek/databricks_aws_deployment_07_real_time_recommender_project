"""Unit and PySpark tests for native Lakebase Structured Streaming sink, foreachBatch fallback, and dim sync."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import pytest
from pyspark.sql import SparkSession
from pyspark.sql import types as T
from pytest_mock import MockerFixture

from src.python.modules.streaming.lakebase_sink import (
    LakebaseConnectionSpec,
    LakebaseSyncOptions,
    NativeLakebaseSinkConfig,
    _normalize_timestamp,
    _open_lakebase_connection,
    build_native_lakebase_sink_options,
    project_carousel_stream_for_lakebase_sink,
    project_recent_events_for_lakebase_sink,
    seed_lakebase_initial_state,
    sync_dimensions_to_lakebase,
    upsert_batch_to_lakebase,
)
from src.python.modules.streaming.stateful_processor import STREAM_CAROUSEL_OUTPUT_SCHEMA
from src.python.modules.utils.lakebase_auth import LakebaseTokenProvider


@pytest.fixture()
def sample_snapshot_rows() -> list[dict[str, Any]]:
    """Provide atomic streaming output snapshot dicts ready for Lakebase upsert."""
    return [
        {
            "user_id": "USR-00001",
            "carousel_version": 3,
            "last_trigger_event_id": "evt-9",
            "updated_at_ms": 1764000200000,
            "excluded_counts_json": json.dumps(
                {"excluded_30m": 1, "excluded_cart_wishlist": 1, "excluded_90d_purchased": 2}
            ),
            "top_10_carousel_json": json.dumps(
                [
                    {
                        "rank": 1,
                        "product_id": "PRD-010",
                        "product_name": "Velaire Chestnut Boot",
                        "brand": "Velaire",
                        "product_description": "Velaire premium chestnut boot.",
                        "category": "Women_Footwear",
                        "subcategory": "Women_Boots",
                        "target_gender": "Women",
                        "target_age_group": "Adult_25_44",
                        "unit_price_usd": 170.0,
                        "price_category": "PREMIUM",
                        "image_volume_path": "/Volumes/recommender_dev/gold/product_images/PRD-010.webp",
                        "score": 0.94,
                        "provenance_tier": "P2P_LGBM",
                        "explanation": "Similar to recent interaction",
                        "is_new": True,
                        "rank_delta": None,
                    }
                ]
            ),
            "recent_events_20_json": json.dumps(
                [
                    {
                        "event_id": "evt-9",
                        "product_id": "PRD-001",
                        "product_name": "Velaire Chestnut Chelsea Boots",
                        "brand": "Velaire",
                        "product_description": "Velaire premium chestnut leather ankle boots for women.",
                        "category": "Women_Footwear",
                        "subcategory": "Women_Boots",
                        "target_gender": "Women",
                        "target_age_group": "Adult_25_44",
                        "unit_price_usd": 170.0,
                        "price_category": "PREMIUM",
                        "image_volume_path": "/Volumes/recommender_dev/gold/product_images/PRD-001.webp",
                        "event_type": "PRODUCT_CLICK",
                        "event_points": 15.0,
                        "event_timestamp_ms": 1764000200000,
                    }
                ]
            ),
        }
    ]


@pytest.mark.parametrize(
    ("raw_value", "expected_year"),
    [
        (datetime(2026, 5, 1, 12, 0, tzinfo=UTC), 2026),
        (datetime(2026, 5, 1, 12, 0), 2026),
        (1764000200000, 2025),
        ("2026-05-01T12:00:00Z", 2026),
        ("2026-05-01T12:00:00", 2026),
    ],
    ids=["aware_dt", "naive_dt", "epoch_ms", "iso_z", "iso_naive"],
)
def test_normalize_timestamp_parses_valid_inputs(raw_value: Any, expected_year: int) -> None:
    """Verify valid datetime, epoch-ms, and ISO-8601 values convert to UTC datetimes."""
    parsed = _normalize_timestamp(raw_value)
    assert parsed.tzinfo == UTC
    assert parsed.year == expected_year


@pytest.mark.parametrize(
    "bad_value",
    [None, "", "   ", True, object()],
    ids=["none", "empty_str", "whitespace_str", "bool_value", "arbitrary_object"],
)
def test_normalize_timestamp_rejects_invalid_values(bad_value: Any) -> None:
    """Verify invalid or missing timestamps raise ValueError instead of fabricating now() (ST-9)."""
    with pytest.raises(ValueError, match="Unsupported or missing timestamp"):
        _normalize_timestamp(bad_value)


def test_build_native_lakebase_sink_options_returns_documented_keys() -> None:
    """Verify native Lakebase sink options strictly match documented DBR 18 LTS keys."""
    opts = build_native_lakebase_sink_options(
        NativeLakebaseSinkConfig(
            endpoint_ref="recommender-oltp-dev.production.primary",
            database="databricks_postgres",
            dbtable="public.user_realtime_recommendations",
            upsert_key="user_id",
            batch_size=500,
            batch_interval="100 milliseconds",
        )
    )
    assert opts == {
        "endpoint": "recommender-oltp-dev.production.primary",
        "database": "databricks_postgres",
        "dbtable": "public.user_realtime_recommendations",
        "upsertkey": "user_id",
        "batchsize": "500",
        "batchinterval": "100 milliseconds",
    }


@pytest.mark.parametrize(
    ("kwargs", "error_pattern"),
    [
        ({"endpoint_ref": "bad-endpoint"}, "Native Lakebase sink requires endpoint"),
        ({"endpoint_ref": "p.b.e", "database": "  "}, "non-empty database and dbtable"),
        ({"endpoint_ref": "p.b.e", "dbtable": ""}, "non-empty database and dbtable"),
        ({"endpoint_ref": "p.b.e", "batch_size": 0}, "batch_size must be positive"),
        ({"endpoint_ref": "p.b.e", "batch_interval": "   "}, "batch_interval must be a Spark duration"),
    ],
    ids=["bad_endpoint", "empty_database", "empty_dbtable", "non_positive_batch_size", "empty_batch_interval"],
)
def test_build_native_lakebase_sink_options_rejects_invalid_inputs(
    kwargs: dict[str, Any],
    error_pattern: str,
) -> None:
    """Verify invalid native Lakebase sink option values fail fast with descriptive ValueErrors."""
    with pytest.raises(ValueError, match=error_pattern):
        build_native_lakebase_sink_options(NativeLakebaseSinkConfig(**kwargs))


def test_project_carousel_stream_for_lakebase_sink_maps_jsonb_and_timestamptz(
    spark: SparkSession,
    sample_snapshot_rows: list[dict[str, Any]],
) -> None:
    """Verify native sink projection maps JSON strings to Spark Map/Array<Struct> (JSONB) and TimestampType."""
    stream_df = spark.createDataFrame(sample_snapshot_rows, schema=STREAM_CAROUSEL_OUTPUT_SCHEMA)
    projected = project_carousel_stream_for_lakebase_sink(stream_df)

    fields = {f.name: f.dataType for f in projected.schema.fields}
    assert set(fields.keys()) == {
        "user_id",
        "carousel_version",
        "last_trigger_event_id",
        "updated_at",
        "excluded_counts",
        "top_10_carousel",
        "recent_events_20",
    }
    assert isinstance(fields["updated_at"], T.TimestampType)
    assert isinstance(fields["excluded_counts"], T.MapType)
    assert isinstance(fields["top_10_carousel"], T.ArrayType)
    assert isinstance(fields["recent_events_20"], T.ArrayType)

    row = projected.collect()[0]
    assert row["user_id"] == "USR-00001"
    assert row["carousel_version"] == 3
    assert row["excluded_counts"]["excluded_90d_purchased"] == 2
    assert row["top_10_carousel"][0]["product_id"] == "PRD-010"
    assert row["recent_events_20"][0]["event_id"] == "evt-9"


def test_project_recent_events_for_lakebase_sink_explodes_with_smallint_rank(
    spark: SparkSession,
    sample_snapshot_rows: list[dict[str, Any]],
) -> None:
    """Verify optional recent_events native sink projection explodes 1-based ShortType event_rank + TimestampType."""
    stream_df = spark.createDataFrame(sample_snapshot_rows, schema=STREAM_CAROUSEL_OUTPUT_SCHEMA)
    projected = project_recent_events_for_lakebase_sink(stream_df)

    fields = {f.name: f.dataType for f in projected.schema.fields}
    assert isinstance(fields["event_rank"], T.ShortType)
    assert isinstance(fields["event_timestamp"], T.TimestampType)

    rows = projected.collect()
    assert len(rows) == 1
    assert rows[0]["user_id"] == "USR-00001"
    assert rows[0]["event_rank"] == 1
    assert rows[0]["product_id"] == "PRD-001"
    assert rows[0]["brand"] == "Velaire"


def test_open_lakebase_connection_enforces_tls_and_identity(
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
) -> None:
    """Verify Lakebase connection requires real DB identity and enforces TLS sslmode=require + timeout."""
    monkeypatch.delenv("PGUSER", raising=False)
    monkeypatch.delenv("DATABRICKS_CLIENT_ID", raising=False)
    monkeypatch.delenv("PGSSLMODE", raising=False)
    mocker.patch("src.python.modules.utils.lakebase_auth._resolve_workspace_current_user", return_value="")
    provider = LakebaseTokenProvider(token_fetcher=lambda: "mock-oauth-token")

    with pytest.raises(ValueError, match="db_user, PGUSER, or DATABRICKS_CLIENT_ID"):
        _open_lakebase_connection(
            LakebaseConnectionSpec(
                lakebase_host="lakebase.example.local",
                database_name="databricks_postgres",
                token_provider=provider,
            )
        )

    connect_mock = mocker.patch("src.python.modules.streaming.lakebase_psycopg_sink.psycopg.connect")
    _open_lakebase_connection(
        LakebaseConnectionSpec(
            lakebase_host="lakebase.example.local",
            database_name="databricks_postgres",
            token_provider=provider,
            db_user="sp-streaming-id",
        )
    )
    connect_mock.assert_called_once_with(
        host="lakebase.example.local",
        port=5432,
        dbname="databricks_postgres",
        user="sp-streaming-id",
        password="mock-oauth-token",  # pragma: allowlist secret
        sslmode="require",
        connect_timeout=10,
        application_name="recommender_streaming_sink",
        options="-c statement_timeout=30000",
    )


def test_upsert_batch_to_lakebase_executes_version_guarded_two_table_upsert(
    sample_snapshot_rows: list[dict[str, Any]],
    mocker: MockerFixture,
) -> None:
    """Verify foreachBatch runs version-guarded recommendations UPSERT (with recent_events_20), UNNEST, and delete."""
    fake_cursor = mocker.MagicMock()
    fake_cursor.fetchone.return_value = ("USR-00001",)
    fake_conn = mocker.MagicMock()
    fake_conn.cursor.return_value.__enter__.return_value = fake_cursor
    fake_conn.transaction.return_value.__enter__.return_value = None

    fake_row = mocker.MagicMock()
    fake_row.asDict.return_value = sample_snapshot_rows[0]
    fake_batch_df = mocker.MagicMock()
    fake_batch_df.collect.return_value = [fake_row]

    provider = LakebaseTokenProvider(token_fetcher=lambda: "mock-oauth-token")
    count = upsert_batch_to_lakebase(
        batch_df=fake_batch_df,
        batch_id=7,
        conn_spec=LakebaseConnectionSpec(
            lakebase_host="lakebase.example.local",
            database_name="databricks_postgres",
            token_provider=provider,
            connection_factory=lambda: fake_conn,
        ),
    )
    assert count == 1
    fake_conn.transaction.assert_called_once()
    executed_calls = fake_cursor.execute.call_args_list
    executed_sqls = [call.args[0] for call in executed_calls]
    rec_sql = next(sql for sql in executed_sqls if "INSERT INTO public.user_realtime_recommendations" in sql)
    assert "recent_events_20" in rec_sql
    assert "WHERE EXCLUDED.carousel_version >= public.user_realtime_recommendations.carousel_version" in rec_sql
    assert "RETURNING user_id" in rec_sql

    unnest_calls = [call for call in executed_calls if "SELECT * FROM UNNEST" in call.args[0]]
    assert len(unnest_calls) == 1
    unnest_sql, unnest_params = unnest_calls[0].args
    for expected_col in ("brand", "target_gender", "target_age_group", "unit_price_usd", "price_category"):
        assert expected_col in unnest_sql
    assert len(unnest_params) == 17
    assert unnest_params[5] == ["Velaire"]
    assert unnest_params[9] == ["Women"]
    assert unnest_params[10] == ["Adult_25_44"]
    assert unnest_params[11] == [170.0]
    assert unnest_params[12] == ["PREMIUM"]

    assert any("DELETE FROM public.user_recent_events_20" in sql for sql in executed_sqls)
    fake_conn.close.assert_called_once()


def test_upsert_batch_skips_recent_events_when_version_guard_rejects_stale_snapshot(
    sample_snapshot_rows: list[dict[str, Any]],
    mocker: MockerFixture,
) -> None:
    """Verify late/replayed snapshots rejected by carousel_version guard do not overwrite recent_events (ST-2)."""
    fake_cursor = mocker.MagicMock()
    fake_cursor.fetchone.return_value = None  # WHERE carousel_version guard rejected stale row
    fake_conn = mocker.MagicMock()
    fake_conn.cursor.return_value.__enter__.return_value = fake_cursor
    fake_conn.transaction.return_value.__enter__.return_value = None

    fake_pool = mocker.MagicMock()
    fake_pool.connection.return_value.__enter__.return_value = fake_conn

    fake_row = mocker.MagicMock()
    fake_row.asDict.return_value = sample_snapshot_rows[0]
    fake_batch_df = mocker.MagicMock()
    fake_batch_df.collect.return_value = [fake_row]

    provider = LakebaseTokenProvider(token_fetcher=lambda: "mock-oauth-token")
    applied = upsert_batch_to_lakebase(
        batch_df=fake_batch_df,
        batch_id=8,
        conn_spec=LakebaseConnectionSpec(
            lakebase_host="lakebase.example.local",
            database_name="databricks_postgres",
            token_provider=provider,
            connection_pool=fake_pool,
        ),
    )
    assert applied == 0
    executed_sqls = [call.args[0] for call in fake_cursor.execute.call_args_list]
    assert len(executed_sqls) == 1
    assert "user_realtime_recommendations" in executed_sqls[0]


def test_sync_dimensions_to_lakebase_upserts_users_and_products(mocker: MockerFixture) -> None:
    """Verify sync_dimensions_to_lakebase executes UNNEST upserts for dim_users_online and dim_products_online."""
    fake_cursor = mocker.MagicMock()
    fake_conn = mocker.MagicMock()
    fake_conn.cursor.return_value.__enter__.return_value = fake_cursor
    fake_conn.transaction.return_value.__enter__.return_value = None

    provider = LakebaseTokenProvider(token_fetcher=lambda: "mock-oauth-token")
    counts = sync_dimensions_to_lakebase(
        dim_users_rows=[
            {
                "user_id": "USR-00001",
                "gender": "FEMALE",
                "age_group": "ADULT_35_54",
                "persona_segment": "WOMEN_FASHION_PROFESSIONAL",
                "budget_tier": "HIGH",
            }
        ],
        dim_products_rows=[
            {
                "product_id": "PRD-001",
                "product_name": "Velaire Chestnut Chelsea Boots",
                "brand": "Velaire",
                "product_description": "Italian calfskin boots",
                "category": "Women_Footwear",
                "subcategory": "Women_Boots",
                "target_gender": "FEMALE",
                "target_age_group": "ADULT_35_54",
                "unit_price_usd": 195.0,
                "price_category": "PREMIUM",
                "color_palette_hex": "#8B4513",
                "image_volume_path": "/Volumes/recommender_dev/gold/product_images/PRD-001.webp",
            }
        ],
        conn_spec=LakebaseConnectionSpec(
            lakebase_host="lakebase.example.local",
            database_name="databricks_postgres",
            token_provider=provider,
            connection_factory=lambda: fake_conn,
        ),
        options=LakebaseSyncOptions(ensure_schema=False),
    )
    assert counts == {"users_synced": 1, "products_synced": 1}
    executed_sqls = [call.args[0] for call in fake_cursor.execute.call_args_list]
    assert any("INSERT INTO public.dim_users_online" in sql for sql in executed_sqls)
    assert any("INSERT INTO public.dim_products_online" in sql for sql in executed_sqls)
    fake_conn.close.assert_called_once()


def test_seed_lakebase_initial_state_bootstraps_ddls_and_chunks_users(
    sample_snapshot_rows: list[dict[str, Any]],
    mocker: MockerFixture,
) -> None:
    """Verify warm-seeder creates Lakebase serving tables/indexes and commits snapshots in chunks."""
    fake_cursor = mocker.MagicMock()
    fake_cursor.fetchone.return_value = ("USR-00001",)
    fake_conn = mocker.MagicMock()
    fake_conn.cursor.return_value.__enter__.return_value = fake_cursor
    fake_conn.transaction.return_value.__enter__.return_value = None

    provider = LakebaseTokenProvider(token_fetcher=lambda: "mock-oauth-token")
    snapshots = [{**sample_snapshot_rows[0], "user_id": f"USR-{i:05d}"} for i in range(1, 6)]
    seeded = seed_lakebase_initial_state(
        initial_snapshots=snapshots,
        conn_spec=LakebaseConnectionSpec(
            lakebase_host="lakebase.example.local",
            database_name="databricks_postgres",
            token_provider=provider,
            connection_factory=lambda: fake_conn,
        ),
        options=LakebaseSyncOptions(chunk_size=2, ensure_schema=True),
    )
    assert seeded == 5
    # 1 schema DDL tx + 3 chunk transactions (2 + 2 + 1)
    assert fake_conn.transaction.call_count == 4
