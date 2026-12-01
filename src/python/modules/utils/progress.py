"""Reusable progress bar logging powered by optional `LogBar` (`logbar`) with `loguru` milestone telemetry."""

from __future__ import annotations

import dataclasses
import sys
import time
from collections.abc import Iterable, Iterator, Sized
from typing import Any, TypeVar

from loguru import logger

try:
    from logbar import LogBar as _LogBar
except ImportError:  # pragma: no cover - Databricks classic runtimes omit sdist-only logbar
    _LogBar = None

T = TypeVar("T")

DEFAULT_BAR_WIDTH: int = 20  # Character width of ASCII progress bar logged via loguru
DEFAULT_LOG_INTERVAL_PCT: int = 20  # Loguru milestone step in percent (e.g., 20 -> 20%, 40%, 60%, 80%, 100%)
DEFAULT_LOGBAR_OUTPUT_INTERVAL: int = 1  # Refresh cadence (in steps) passed to LogBar.pb
DEFAULT_MIN_ITEMS_FOR_BAR: int = 2  # Minimum item count before opening a LogBar progress bar


@dataclasses.dataclass(frozen=True)
class ProgressDisplayOptions:
    """Optional cadence, bar width, and LogBar backend overrides for progress reporting."""

    log_interval_pct: int = DEFAULT_LOG_INTERVAL_PCT
    log_interval_items: int = 250
    bar_width: int = DEFAULT_BAR_WIDTH
    show_bar: bool | None = None
    logbar_client: Any | None = None


def format_ascii_progress_bar(
    completed: int,
    total: int | None,
    *,
    bar_width: int = DEFAULT_BAR_WIDTH,
    elapsed_seconds: float = 0.0,
    unit: str = "item",
) -> str:
    """Format a compact, single-line ASCII progress bar string suitable for Loguru and Databricks job logs."""
    rate = (completed / elapsed_seconds) if elapsed_seconds > 1e-6 else 0.0
    if total is not None and total > 0:
        ratio = min(1.0, max(0.0, completed / float(total)))
        filled = int(round(ratio * bar_width))
        bar = f"[{'#' * filled}{'-' * (bar_width - filled)}]"
        pct = ratio * 100.0
        return f"{bar} {pct:5.1f}% ({completed}/{total} {unit}s, {rate:.1f} {unit}/s)"
    return f"[running] {completed} {unit}s ({rate:.1f} {unit}/s)"


class ProgressTracker:
    """Context-managed progress tracker driving optional `LogBar` progress bars plus periodic `loguru` milestones."""

    def __init__(
        self,
        desc: str,
        total: int | None = None,
        *,
        unit: str = "item",
        options: ProgressDisplayOptions | None = None,
    ) -> None:
        """Initialize progress tracker with description, optional total count, and display options."""
        opts = options or ProgressDisplayOptions()
        self._desc = desc
        self._total = total
        self._unit = unit
        self._log_interval_pct = max(1, min(100, int(opts.log_interval_pct)))
        self._log_interval_items = max(1, int(opts.log_interval_items))
        self._bar_width = max(5, int(opts.bar_width))
        self._completed = 0
        self._started_at = time.monotonic()
        self._next_pct_milestone = self._log_interval_pct
        self._next_item_milestone = self._log_interval_items
        is_tty = bool(getattr(sys.stdout, "isatty", lambda: False)() or getattr(sys.stderr, "isatty", lambda: False)())
        self._use_logbar = is_tty if opts.show_bar is None else bool(opts.show_bar)
        self._logbar_client = opts.logbar_client
        self._pb: Any | None = None

    def __enter__(self) -> ProgressTracker:
        """Start timing and open an optional `LogBar` progress bar when total is known and available."""
        self._started_at = time.monotonic()
        if self._use_logbar and self._total is not None and self._total >= DEFAULT_MIN_ITEMS_FOR_BAR:
            client = self._logbar_client or (_LogBar.shared() if _LogBar is not None else None)
            if client is not None:
                output_step = max(DEFAULT_LOGBAR_OUTPUT_INTERVAL, self._total // 50)
                self._pb = client.pb(range(self._total), output_interval=output_step).title(self._desc).manual()
        return self

    def update(self, n: int = 1) -> None:
        """Advance progress by `n` items, update `LogBar`, and emit a `loguru` milestone when due."""
        if n <= 0:
            return
        self._completed += n
        if self._pb is not None:
            remaining = n
            if self._total is not None:
                remaining = min(n, max(0, self._total - (self._completed - n)))
            for _ in range(remaining):
                self._pb.next()
            self._pb.draw()
        self._maybe_log_milestone()

    def _maybe_log_milestone(self) -> None:
        """Emit a structured Loguru ASCII progress bar when crossing percentage or count thresholds."""
        elapsed = time.monotonic() - self._started_at
        if self._total is not None and self._total >= DEFAULT_MIN_ITEMS_FOR_BAR:
            pct = (self._completed / float(self._total)) * 100.0
            if pct >= self._next_pct_milestone or self._completed >= self._total:
                bar_str = format_ascii_progress_bar(
                    self._completed,
                    self._total,
                    bar_width=self._bar_width,
                    elapsed_seconds=elapsed,
                    unit=self._unit,
                )
                logger.info("{} | {}", self._desc, bar_str)
                while self._next_pct_milestone <= pct:
                    self._next_pct_milestone += self._log_interval_pct
        elif self._total is None and self._completed >= self._next_item_milestone:
            bar_str = format_ascii_progress_bar(
                self._completed,
                None,
                bar_width=self._bar_width,
                elapsed_seconds=elapsed,
                unit=self._unit,
            )
            logger.info("{} | {}", self._desc, bar_str)
            self._next_item_milestone += self._log_interval_items

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        """Close the `LogBar` instance and emit final completion summary for indeterminate streams."""
        if self._pb is not None:
            self._pb.close()
            self._pb = None
        if exc_type is None and self._completed > 0 and self._total is None:
            elapsed = time.monotonic() - self._started_at
            bar_str = format_ascii_progress_bar(
                self._completed,
                self._completed,
                bar_width=self._bar_width,
                elapsed_seconds=elapsed,
                unit=self._unit,
            )
            logger.info("{} | {}", self._desc, bar_str)


def iter_with_progress(
    items: Iterable[T],
    desc: str,
    *,
    total: int | None = None,
    unit: str = "item",
    options: ProgressDisplayOptions | None = None,
) -> Iterator[T]:
    """Iterate over `items` with an optional `LogBar` progress bar and Loguru ASCII milestone progress logging."""
    resolved_total = total
    if resolved_total is None and isinstance(items, Sized):
        resolved_total = len(items)

    with ProgressTracker(desc=desc, total=resolved_total, unit=unit, options=options) as tracker:
        for item in items:
            yield item
            tracker.update(1)
