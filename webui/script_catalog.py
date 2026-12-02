"""Catalog of runnable entry scripts exposed by the web UI."""

from __future__ import annotations

from typing import Any

from configuration.webui.general import ScriptRegistry
from webui.project_paths         import ProjectPaths


class ScriptCatalog:
    """Provides metadata and source listings for registered repository entry scripts."""

    def __init__(self, paths: ProjectPaths) -> None:
        """Initializes the catalog with the repository path resolver."""
        self.paths = paths

    def get(self, key: str) -> dict[str, Any] | None:
        """Returns catalog metadata for a single script if it exists on disk.

        Args:
            key : Registered script key.

        Returns:
            Script metadata dictionary, or None if unavailable.
        """
        entry = self.paths.script_entry(key)
        if entry is None or not entry["path"].exists():
            return None

        metadata = dict(ScriptRegistry.metadata)[key]

        return {
            "key"          : key,
            "file"         : entry["relative"],
            "label"        : metadata["label"],
            "category"     : metadata["category"],
            "purpose"      : metadata["purpose"],
            "has_config"   : entry["has_config"],
            "config_class" : entry["entry_config_class"],
        }

    def source(self, key: str) -> dict[str, Any]:
        """Reads the Python source code of a registered entry script.

        Args:
            key : Registered script key.

        Returns:
            Result payload containing the source text or an error message.
        """
        entry = self.paths.script_entry(key)
        if entry is None or not entry["path"].exists():
            return {"ok": False, "error": f"unknown script '{key}'"}

        return {"ok": True, "file": entry["relative"], "source": entry["path"].read_text(encoding="utf-8")}

    def list(self) -> list[dict[str, Any]]:
        """Lists all existing registered entry scripts in display order."""
        scripts : list[dict[str, Any]] = []
        for key in ScriptRegistry.order:
            description = self.get(key)
            if description is not None:
                scripts.append(description)
        return scripts
