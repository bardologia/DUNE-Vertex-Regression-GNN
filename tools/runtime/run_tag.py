"""Timestamp formatting and JSON run-completion markers."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime        import datetime
from pathlib         import Path

from configuration.shared import IoNames, LogSettings


class RunTag:
    """Formats wall-clock timestamps for directory tags and log metadata."""

    @staticmethod
    def now() -> str:
        """Return the current local time formatted for run directory tags."""
        return datetime.now().strftime(IoNames.run_tag_format)

    @staticmethod
    def timestamp() -> str:
        """Return the current local time formatted as a human-readable timestamp."""
        return datetime.now().strftime(LogSettings.timestamp_format)


class CompletionMarker:
    """Reads, writes, checks, and clears run completion JSON markers."""

    @staticmethod
    def is_complete(directory: str | Path) -> bool:
        """Return whether a completion marker file exists inside directory."""
        return CompletionMarker.path(directory).is_file()

    @staticmethod
    def clear(directory: str | Path) -> None:
        """Delete the completion marker inside directory if present."""
        CompletionMarker.path(directory).unlink(missing_ok=True)

    @staticmethod
    def read(directory: str | Path) -> dict[str, object]:
        """Load and decode the JSON completion marker inside directory."""
        return json.loads(CompletionMarker.path(directory).read_text(encoding="utf-8"))

    @staticmethod
    def stamp(directory: str | Path, payload: Mapping[str, object]) -> Path:
        """Write a timestamped completion marker JSON file into directory."""
        path = CompletionMarker.path(directory)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"completed_at": RunTag.timestamp(), **payload}, indent=IoNames.json_indent), encoding="utf-8")
        return path

    @staticmethod
    def path(directory: str | Path) -> Path:
        """Return the canonical completion marker file path for directory."""
        return Path(directory) / IoNames.completion_file
