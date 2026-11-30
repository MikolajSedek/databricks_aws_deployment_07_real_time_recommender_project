"""Zero-dependency logging compatibility shim returning `loguru.logger` with stdlib `{}` fallback for Lakeflow SDP."""

from __future__ import annotations

import logging
from typing import Any


class _BraceLoggerAdapter:
    """Minimal stdlib logging adapter accepting Loguru-style `{}` positional format strings."""

    def __init__(self, std_logger: logging.Logger) -> None:
        """Bind adapter to an underlying standard library logger."""
        self._logger = std_logger

    @staticmethod
    def _format(message: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> str:
        """Render `{}` placeholders safely without raising on unformatted messages."""
        if not args and not kwargs:
            return message
        try:
            return message.format(*args, **kwargs)
        except Exception:  # noqa: BLE001
            return f"{message} {args} {kwargs}"

    def debug(self, message: str, *args: Any, **kwargs: Any) -> None:
        """Emit a DEBUG log message."""
        self._logger.debug("%s", self._format(message, args, kwargs))

    def info(self, message: str, *args: Any, **kwargs: Any) -> None:
        """Emit an INFO log message."""
        self._logger.info("%s", self._format(message, args, kwargs))

    def warning(self, message: str, *args: Any, **kwargs: Any) -> None:
        """Emit a WARNING log message."""
        self._logger.warning("%s", self._format(message, args, kwargs))

    def error(self, message: str, *args: Any, **kwargs: Any) -> None:
        """Emit an ERROR log message."""
        self._logger.error("%s", self._format(message, args, kwargs))


def get_compat_logger(name: str = "recommender") -> Any:
    """Return `loguru.logger` when available, otherwise a Loguru-compatible stdlib logging adapter."""
    try:
        from loguru import logger as loguru_logger

        return loguru_logger
    except ImportError:  # pragma: no cover - classic Lakeflow SDP runtimes without loguru installed
        return _BraceLoggerAdapter(logging.getLogger(name))
