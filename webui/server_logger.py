"""Structured logger facade for the web UI server."""

from __future__ import annotations

from collections.abc import Sequence

from configuration.shared    import IoNames
from tools.monitoring.logger import Logger


class ServerLogger:
    """Thin wrapper around the shared Logger scoped to the web UI log directory."""

    def __init__(self) -> None:
        """Initializes the underlying Logger instance for the web UI."""
        self.logger = Logger(log_dir=str(IoNames.project_root / IoNames.logs_dir / IoNames.webui_dir), name=IoNames.webui_log)

    def info(self, message: str) -> None:
        """Logs an informational message."""
        self.logger.info(message)

    def ok(self, message: str) -> None:
        """Logs a success message."""
        self.logger.ok(message)

    def warning(self, message: str) -> None:
        """Logs a warning message."""
        self.logger.warning(message)

    def error(self, message: str) -> None:
        """Logs an error message."""
        self.logger.error(message)

    def section(self, title: str) -> None:
        """Logs a formatted section header."""
        self.logger.section(title)

    def banner(self, title: str, lines: Sequence[str]) -> None:
        """Logs a titled banner followed by informational lines.

        Args:
            title : Banner heading text.
            lines : Sequence of informational lines to log under the heading.
        """
        self.logger.section(title)
        for line in lines:
            self.logger.info(line)
