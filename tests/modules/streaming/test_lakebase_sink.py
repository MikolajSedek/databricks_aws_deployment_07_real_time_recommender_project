"""Unit tests for the atomic 2-table Lakebase Postgres upsert sink and 2,000-user warm-seeder."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import pytest
from pytest_mock import MockerFixture

from src.python.modules.streaming.lakebase_sink import (
    _normalize_timestamp,
    _open_lakebase_connection,
    seed_lakebase_initial_state,
    upsert_batch_to_lakebase,
)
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
                        "brand": "Velaire",
                        "price_category": "PREMIUM",
                        "target_gender": "Women",
                        "target_age_group": "Adult_25_44",
                        "unit_price_usd": 170.0,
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


def test_open_lakebase_connection_enforces_tls_and_identity(
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
) -> None:
    """Verify Lakebase connection requires real DB identity and enforces sslmode=verify-full + timeout."""
    monkeypatch.delenv("PGUSER", raising=False)
    monkeypatch.delenv("DATABRICKS_CLIENT_ID", raising=False)
    monkeypatch.delenv("PGSSLMODE", raising=False)
    provider = LakebaseTokenProvider(token_fetcher=lambda: "mock-oauth-token")

    with pytest.raises(ValueError, match="db_user, PGUSER, or DATABRICKS_CLIENT_ID"):
        _open_lakebase_connection("lakebase.example.local", "databricks_postgres", provider)

    connect_mock = mocker.patch("src.python.modules.streaming.lakebase_sink.psycopg.connect")
    _open_lakebase_connection(
        "lakebase.example.local",
        "databricks_postgres",
        provider,
        db_user="sp-streaming-id",
    )
    connect_mock.assert_called_once_with(
        host="lakebase.example.local",
        port=5432,
        dbname="databricks_postgres",
        user="sp-streaming-id",
        password="mock-oauth-token",
        sslmode="verify-full",
        connect_timeout=10,
        application_name="recommender_streaming_sink",
        options="-c statement_timeout=30000",
    )


def test_upsert_batch_to_lakebase_executes_version_guarded_two_table_upsert(
    sample_snapshot_rows: list[dict[str, Any]],
    mocker: MockerFixture,
) -> None:
    """Verify foreachBatch executes version-guarded recommendations UPSERT, 17-col UNNEST, and stale delete."""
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
        lakebase_host="lakebase.example.local",
        database_name="databricks_postgres",
        token_provider=provider,
        connection_factory=lambda: fake_conn,
    )
    assert count == 1
    fake_conn.transaction.assert_called_once()
    executed_calls = fake_cursor.execute.call_args_list
    executed_sqls = [call.args[0] for call in executed_calls]
    rec_sql = next(sql for sql in executed_sqls if "INSERT INTO public.user_realtime_recommendations" in sql)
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
        lakebase_host="lakebase.example.local",
        database_name="databricks_postgres",
        token_provider=provider,
        connection_pool=fake_pool,
    )
    assert applied == 0
    executed_sqls = [call.args[0] for call in fake_cursor.execute.call_args_list]
    assert len(executed_sqls) == 1
    assert "user_realtime_recommendations" in executed_sqls[0]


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
        lakebase_host="lakebase.example.local",
        database_name="databricks_postgres",
        token_provider=provider,
        chunk_size=2,
        ensure_schema=True,
        connection_factory=lambda: fake_conn,
    )
    assert seeded == 5
    # 1 schema DDL tx + 3 chunk transactions (2 + 2 + 1)
    assert fake_conn.transaction.call_count == 4
