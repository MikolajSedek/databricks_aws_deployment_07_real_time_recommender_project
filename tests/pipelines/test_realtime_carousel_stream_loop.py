"""Unit tests for the Serverless warm availableNow polling loop and empty-batch watchdog."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from pytest_mock import MockerFixture

from src.python.modules.utils.config import RecommenderProjectConfig
from src.python.pipelines import run_realtime_carousel_stream


def _progress_event(*, run_id: str, batch_id: int, num_rows: int) -> SimpleNamespace:
    """Create a lightweight fake StreamingQueryListener progress event."""
    return SimpleNamespace(
        progress=SimpleNamespace(
            name="realtime_carousel_native_lakebase_dev",
            runId=run_id,
            batchId=batch_id,
            numInputRows=num_rows,
            inputRowsPerSecond=float(num_rows),
            processedRowsPerSecond=float(num_rows),
            batchDuration=100,
        )
    )


def test_metrics_listener_tracks_and_resets_consecutive_empty_batches() -> None:
    """Verify listener increments empty count on 0-row batches and resets on non-empty batches."""
    listener = run_realtime_carousel_stream.RecommenderStreamingMetricsListener()
    listener.onQueryStarted(SimpleNamespace(name="q", id="id1", runId="r1"))
    assert listener.get_consecutive_empty_batches("r1") == 0

    listener.onQueryProgress(_progress_event(run_id="r1", batch_id=0, num_rows=0))
    assert listener.get_consecutive_empty_batches("r1") == 1

    listener.onQueryProgress(_progress_event(run_id="r1", batch_id=1, num_rows=250))
    assert listener.get_consecutive_empty_batches("r1") == 0

    listener.onQueryProgress(_progress_event(run_id="r1", batch_id=2, num_rows=0))
    listener.onQueryProgress(_progress_event(run_id="r1", batch_id=3, num_rows=0))
    assert listener.get_consecutive_empty_batches("r1") == 2

    listener.onQueryTerminated(SimpleNamespace(id="id1", runId="r1", exception=None))
    assert listener.get_consecutive_empty_batches("r1") == 0


def test_await_available_now_query_stops_after_consecutive_empty_batches() -> None:
    """Verify watchdog stops a hung ProcessingTime availableNow query after 2 consecutive empty batches."""
    listener = run_realtime_carousel_stream.RecommenderStreamingMetricsListener()
    listener.onQueryStarted(SimpleNamespace(name="q", id="id1", runId="run-stuck"))

    class _FakeHungQuery:
        runId = "run-stuck"
        isActive = True
        stopped = False
        _polls = 0

        def awaitTermination(self, timeout: float | None = None) -> bool:  # noqa: N802
            _ = timeout
            self._polls += 1
            if self._polls == 1:
                listener.onQueryProgress(_progress_event(run_id="run-stuck", batch_id=1, num_rows=0))
            elif self._polls == 2:
                listener.onQueryProgress(_progress_event(run_id="run-stuck", batch_id=2, num_rows=100))
            elif self._polls == 3:
                listener.onQueryProgress(_progress_event(run_id="run-stuck", batch_id=3, num_rows=0))
            elif self._polls == 4:
                listener.onQueryProgress(_progress_event(run_id="run-stuck", batch_id=4, num_rows=0))
            return False

        def stop(self) -> None:
            self.stopped = True
            self.isActive = False

        def exception(self) -> None:
            return None

    fake_query = _FakeHungQuery()
    run_realtime_carousel_stream._await_available_now_query(
        fake_query, listener, max_empty_batches=2, poll_interval_s=0.001
    )
    assert fake_query.stopped is True
    assert fake_query._polls == 4


def test_warm_available_now_loop_refreshes_only_when_delta_version_advances(mocker: MockerFixture) -> None:
    """Verify warm Serverless loop skips idle polling ticks and starts a new cycle on new Delta versions."""
    fake_spark = SimpleNamespace(
        conf=SimpleNamespace(set=mocker.MagicMock()),
        streams=SimpleNamespace(addListener=mocker.MagicMock()),
    )
    mocker.patch.object(run_realtime_carousel_stream, "_build_stateful_carousel_stream", return_value="STREAM")
    mocker.patch.object(run_realtime_carousel_stream.time, "sleep")

    # Version 10 -> cycle 1, Version 10 (idle skip), Version 11 -> cycle 2
    mocker.patch.object(
        run_realtime_carousel_stream,
        "_get_latest_delta_version",
        side_effect=[10, 10, 11],
    )

    started_queries: list[Any] = []

    def _fake_start(*args: Any, **kwargs: Any) -> Any:
        _ = (args, kwargs)
        q = SimpleNamespace(
            runId=f"run-{len(started_queries) + 1}",
            isActive=False,
            lastProgress={"name": "q", "batchId": len(started_queries), "numInputRows": 50, "batchDuration": 10},
            awaitTermination=lambda timeout=None: True,
            exception=lambda: None,
        )
        started_queries.append(q)
        return q

    start_mock = mocker.patch.object(run_realtime_carousel_stream, "_start_sink_for_mode", side_effect=_fake_start)
    run_realtime_carousel_stream._run_warm_available_now_loop(
        spark=fake_spark,  # type: ignore[arg-type]
        config=RecommenderProjectConfig(catalog="data_engineering_dev"),
        options=run_realtime_carousel_stream.CarouselStreamOptions(
            sink_mode="native",
            lakebase_endpoint_ref="recommender-oltp-dev.production.primary",
            lakebase_host=None,
            lakebase_database="databricks_postgres",
            sink_batch_size=500,
            sink_batch_interval="100 milliseconds",
            sync_recent_events_table=False,
            checkpoint_subdir="realtime_carousel_v3_native",
            trigger_seconds=2,
            max_cycles=2,
        ),
    )
    assert start_mock.call_count == 2
    fake_spark.conf.set.assert_called_once_with(run_realtime_carousel_stream.NO_DATA_MICROBATCHES_CONF_KEY, "false")
