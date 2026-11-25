"""Unit tests for the atomic 2-table Lakebase Postgres upsert sink and 2,000-user warm-seeder."""

from __future__ import annotations

import json
from typing import Any

import pytest
from pytest_mock import MockerFixture

from src.python.modules.streaming.lakebase_sink import seed_lakebase_initial_state, upsert_batch_to_lakebase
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
            "top_10_carousel_json": json.dumps([{"rank": 1, "product_id": "PRD-010"}]),
            "recent_events_20_json": json.dumps(
                [
                    {
                        "event_id": "evt-9",
                        "product_id": "PRD-001",
                        "product_name": "Chelsea Boots",
                        "product_description": "Leather boots",
                        "category": "Women_Footwear",
                        "subcategory": "Women_Boots",
                        "image_volume_path": "/Volumes/recommender_dev/gold/product_images/PRD-001.webp",
                        "event_type": "PRODUCT_CLICK",
                        "event_points": 15.0,
                        "event_timestamp_ms": 1764000200000,
                    }
                ]
            ),
        }
    ]


def test_upsert_batch_to_lakebase_executes_single_transaction_two_table_upsert(
    sample_snapshot_rows: list[dict[str, Any]],
    mocker: MockerFixture,
) -> None:
    """Verify foreachBatch executes recommendations UPSERT, UNNEST recent events UPSERT, and stale delete in 1 tx."""
    fake_cursor = mocker.MagicMock()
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
    executed_sqls = [call.args[0] for call in fake_cursor.execute.call_args_list]
    assert any("INSERT INTO public.user_realtime_recommendations" in sql for sql in executed_sqls)
    assert any("SELECT * FROM UNNEST" in sql for sql in executed_sqls)
    assert any("DELETE FROM public.user_recent_events_20" in sql for sql in executed_sqls)
    fake_conn.close.assert_called_once()


def test_seed_lakebase_initial_state_bootstraps_ddls_and_chunks_users(
    sample_snapshot_rows: list[dict[str, Any]],
    mocker: MockerFixture,
) -> None:
    """Verify warm-seeder creates Lakebase serving tables/indexes and commits snapshots in chunks."""
    fake_cursor = mocker.MagicMock()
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
