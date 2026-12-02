"""Mirrored pipeline tests for src/python/pipelines/train_similarity_and_ranker.py (M2, L8)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from click.testing import CliRunner
from pyspark.sql import DataFrame
from pytest_mock import MockerFixture

from src.python.modules.training.lgbm_similarity_experiment import RankerTrainingOutcome
from src.python.modules.utils.config import RecommenderProjectConfig
from src.python.pipelines import train_similarity_and_ranker


@pytest.fixture()
def mock_ranker_outcome() -> RankerTrainingOutcome:
    """Provide a deterministic Champion RankerTrainingOutcome fixture."""
    return RankerTrainingOutcome(
        run_id="run-12345",
        model_version="1",
        val_ndcg_at_10=0.81,
        test_ndcg_at_10=0.79,
        test_map_at_10=0.74,
        promoted_alias="Champion",
        governance_reason="Promoted initial Champion above holdout floor.",
    )


@pytest.mark.parametrize(
    ("has_visual_sim", "expected_visual_pairs", "lakebase_host"),
    [
        (True, 3600, "lakebase.dev.internal"),
        (False, 0, None),
    ],
    ids=["with_visual_similarity_and_lakebase_seed", "without_visual_similarity_no_lakebase"],
)
def test_run_train_similarity_and_ranker_wires_visual_sim_and_telemetry(
    mocker: MockerFixture,
    mock_ranker_outcome: RankerTrainingOutcome,
    has_visual_sim: bool,
    expected_visual_pairs: int,
    lakebase_host: str | None,
) -> None:
    """Verify M2/L8: visual_sim_df reaches fold/candidate builders and visual_pairs_available is passed to MLflow."""
    config = RecommenderProjectConfig(catalog="recommender_dev")
    fake_spark = mocker.MagicMock()

    products_df = mocker.MagicMock(spec=DataFrame, name="dim_products_df")
    products_df.collect.return_value = []
    users_df = mocker.MagicMock(spec=DataFrame, name="dim_users_df")
    users_df.collect.return_value = []
    silver_events_df = mocker.MagicMock(spec=DataFrame, name="silver_events_df")
    user_seed_df = mocker.MagicMock(spec=DataFrame, name="user_seed_df")
    user_seed_df.collect.return_value = []

    visual_sim_df = mocker.MagicMock(spec=DataFrame, name="visual_sim_df") if has_visual_sim else None
    if visual_sim_df is not None:
        visual_sim_df.count.return_value = expected_visual_pairs

    table_map = {
        config.dim_products_fqn: products_df,
        config.dim_users_fqn: users_df,
        config.table_fqn(config.silver_schema, config.silver_events_table): silver_events_df,
        config.table_fqn(config.silver_schema, config.initial_state_seed_view): user_seed_df,
    }
    fake_spark.table.side_effect = lambda fqn: table_map[fqn]

    read_opt_spy = mocker.patch(
        "src.python.pipelines.train_similarity_and_ranker.read_optional_table",
        return_value=visual_sim_df,
    )
    folds_spy = mocker.patch(
        "src.python.pipelines.train_similarity_and_ranker.build_disjoint_ranking_folds",
        return_value=(mocker.MagicMock(), mocker.MagicMock(), mocker.MagicMock()),
    )
    exp_spy = mocker.patch(
        "src.python.pipelines.train_similarity_and_ranker.run_lgbm_similarity_ranker_experiment",
        return_value=mock_ranker_outcome,
    )

    saved_tables: list[str] = []

    def _make_mock_df(name: str) -> Any:
        df = mocker.MagicMock(spec=DataFrame, name=name)
        df.collect.return_value = []
        writer = df.write.format.return_value.mode.return_value
        writer.saveAsTable.side_effect = lambda fqn: saved_tables.append(fqn)
        return df

    scored_events_df = _make_mock_df("scored_events_df")
    bestsellers_df = _make_mock_df("bestsellers_df")
    subcat_sim_df = _make_mock_df("subcat_sim_df")
    cat_sim_df = _make_mock_df("cat_sim_df")
    candidates_df = _make_mock_df("candidates_df")
    scored_p2p_df = _make_mock_df("scored_p2p_df")
    packed_p2p_df = _make_mock_df("packed_p2p_df")

    mocker.patch(
        "src.python.pipelines.train_similarity_and_ranker.score_events_with_points_and_decay",
        return_value=scored_events_df,
    )
    mocker.patch(
        "src.python.pipelines.train_similarity_and_ranker.build_category_subcategory_bestsellers",
        return_value=bestsellers_df,
    )
    mocker.patch(
        "src.python.pipelines.train_similarity_and_ranker.build_subcategory_and_category_similarities",
        return_value=(subcat_sim_df, cat_sim_df),
    )
    candidates_spy = mocker.patch(
        "src.python.pipelines.train_similarity_and_ranker.build_product_to_product_candidates",
        return_value=candidates_df,
    )
    mocker.patch(
        "src.python.pipelines.train_similarity_and_ranker.score_candidates_with_champion_ranker",
        return_value=scored_p2p_df,
    )
    mocker.patch(
        "src.python.pipelines.train_similarity_and_ranker.pack_product_to_product_top30",
        return_value=packed_p2p_df,
    )
    warm_seed_spy = mocker.patch(
        "src.python.pipelines.train_similarity_and_ranker.seed_lakebase_initial_state",
        return_value=0,
    )
    sync_dims_spy = mocker.patch(
        "src.python.pipelines.train_similarity_and_ranker.sync_dimensions_to_lakebase",
        return_value=(0, 0),
    )

    outcome = train_similarity_and_ranker.run_train_similarity_and_ranker(
        spark=fake_spark,
        config=config,
        options=train_similarity_and_ranker.TrainRankerPipelineOptions(
            n_trials=2,
            spark_parallelism=1,
            lakebase_host=lakebase_host,
            lakebase_database="databricks_postgres",
            reference_time=datetime(2026, 11, 25, 12, 0, 0, tzinfo=UTC),
        ),
    )

    assert outcome is mock_ranker_outcome
    read_opt_spy.assert_called_once_with(fake_spark, config.visual_similarity_fqn)
    assert folds_spy.call_args.kwargs["visual_sim_df"] is visual_sim_df
    assert candidates_spy.call_args.kwargs["aux_tables"].visual_sim_df is visual_sim_df
    assert exp_spy.call_args.kwargs["options"].visual_pairs_available == expected_visual_pairs

    assert saved_tables == [
        config.table_fqn(config.feature_schema, config.bestsellers_table),
        config.table_fqn(config.feature_schema, config.subcat_similarity_table),
        config.table_fqn(config.feature_schema, config.cat_similarity_table),
        config.table_fqn(config.feature_schema, config.p2p_similarity_table),
        config.table_fqn(config.feature_schema, config.p2p_packed_table),
    ]
    if lakebase_host:
        warm_seed_spy.assert_called_once()
        sync_dims_spy.assert_called_once()
    else:
        warm_seed_spy.assert_not_called()
        sync_dims_spy.assert_not_called()


def test_train_similarity_and_ranker_cli_invokes_orchestrator(
    mocker: MockerFixture,
    mock_ranker_outcome: RankerTrainingOutcome,
) -> None:
    """Verify CLI main() parses options and forwards to run_train_similarity_and_ranker."""
    mocker.patch(
        "src.python.pipelines.train_similarity_and_ranker.SparkSession.getActiveSession",
        return_value=mocker.MagicMock(),
    )
    run_spy = mocker.patch(
        "src.python.pipelines.train_similarity_and_ranker.run_train_similarity_and_ranker",
        return_value=mock_ranker_outcome,
    )

    runner = CliRunner()
    result = runner.invoke(
        train_similarity_and_ranker.main,
        ["--catalog", "recommender_dev", "--n-trials", "4", "--spark-parallelism", "2"],
    )
    assert result.exit_code == 0, result.output
    run_spy.assert_called_once()
    assert "Training complete" in result.output
