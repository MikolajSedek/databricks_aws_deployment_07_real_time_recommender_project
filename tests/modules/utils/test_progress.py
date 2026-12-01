"""Unit tests for LogBar progress bar logging and Loguru ASCII milestone telemetry."""

from __future__ import annotations

from typing import Any

import pytest
from pytest_mock import MockerFixture

from src.python.modules.utils.progress import (
    ProgressDisplayOptions,
    ProgressTracker,
    format_ascii_progress_bar,
    iter_with_progress,
)


@pytest.fixture()
def fake_logbar_client(mocker: MockerFixture) -> tuple[Any, Any]:
    """Provide a mocked LogBar client and manual progress bar handle."""
    fake_pb = mocker.MagicMock()
    fake_pb.title.return_value = fake_pb
    fake_pb.manual.return_value = fake_pb
    fake_client = mocker.MagicMock()
    fake_client.pb.return_value = fake_pb
    return fake_client, fake_pb


@pytest.mark.parametrize(
    ("completed", "total", "elapsed", "unit", "expected_substrings"),
    [
        (5, 10, 2.0, "sku", ["[##########----------]", "50.0%", "(5/10 skus", "2.5 sku/s)"]),
        (10, 10, 0.5, "item", ["[####################]", "100.0%", "(10/10 items"]),
        (12, None, 3.0, "event", ["[running]", "12 events", "4.0 event/s)"]),
    ],
    ids=["halfway_known_total", "complete_known_total", "indeterminate_stream"],
)
def test_format_ascii_progress_bar_formats_known_and_indeterminate_totals(
    completed: int,
    total: int | None,
    elapsed: float,
    unit: str,
    expected_substrings: list[str],
) -> None:
    """Verify ASCII bar formatting handles known totals, completion, and indeterminate streams."""
    rendered = format_ascii_progress_bar(completed, total, elapsed_seconds=elapsed, unit=unit)
    for snippet in expected_substrings:
        assert snippet in rendered


def test_iter_with_progress_drives_logbar_and_emits_loguru_milestones(
    fake_logbar_client: tuple[Any, Any],
    mocker: MockerFixture,
) -> None:
    """Verify iter_with_progress yields all items, advances LogBar, and logs Loguru milestones."""
    fake_client, fake_pb = fake_logbar_client
    info_spy = mocker.patch("src.python.modules.utils.progress.logger.info")

    items = list(range(10))
    collected = list(
        iter_with_progress(
            items,
            desc="Processing test items",
            unit="sku",
            options=ProgressDisplayOptions(
                log_interval_pct=50,
                show_bar=True,
                logbar_client=fake_client,
            ),
        )
    )

    assert collected == items
    fake_client.pb.assert_called_once()
    fake_pb.title.assert_called_once_with("Processing test items")
    fake_pb.manual.assert_called_once()
    assert fake_pb.next.call_count == 10
    assert fake_pb.draw.call_count == 10
    fake_pb.close.assert_called_once()
    # Milestones at 50% and 100%
    assert info_spy.call_count == 2


def test_progress_tracker_handles_indeterminate_and_zero_step_updates(
    mocker: MockerFixture,
) -> None:
    """Verify ProgressTracker ignores non-positive updates and logs indeterminate completion summary."""
    info_spy = mocker.patch("src.python.modules.utils.progress.logger.info")

    with ProgressTracker(
        "Streaming items",
        total=None,
        unit="msg",
        options=ProgressDisplayOptions(log_interval_items=3, show_bar=False),
    ) as tracker:
        tracker.update(0)
        tracker.update(-1)
        for _ in range(5):
            tracker.update(1)

    # 1 milestone at 3 items + 1 completion summary at exit for 5 items
    assert info_spy.call_count == 2
