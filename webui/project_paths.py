"""Repository path resolution and Python interpreter discovery for the web UI."""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from dataclasses     import dataclass
from pathlib         import Path
from typing          import Any

from configuration.shared        import IoNames
from configuration.webui.general import LaunchSettings, ScriptRegistry


@dataclass(frozen=True)
class _InterpreterLabels:
    """Label prefixes used to describe discovered Python interpreters."""

    conda_base   : str = "conda:base"
    conda_prefix : str = "conda:"
    current      : str = "current"


class ProjectPaths:
    """Resolves repository directories, registered entry scripts, and Python interpreters."""

    def __init__(self) -> None:
        """Initializes all standard repository, run, log, and cache paths."""
        self.repo_root          = IoNames.project_root
        self.webui_root         = self.repo_root / IoNames.webui_dir
        self.main_dir           = self.repo_root / IoNames.main_dir
        self.static_dir         = self.webui_root / IoNames.static_dir
        self.runs_dir           = self.repo_root / IoNames.runs_dir
        self.logs_dir           = self.repo_root / IoNames.logs_dir
        self.webui_logs_dir     = self.logs_dir / IoNames.webui_dir
        self.explorer_cache_dir = self.repo_root / IoNames.data_frames_dir / IoNames.event_explorer_dir

    def script_keys(self) -> list[str]:
        """Returns the registered entry script keys."""
        return list(dict(ScriptRegistry.entry_configs).keys())

    def script_entry(self, key: str) -> dict[str, Any] | None:
        """Builds metadata and path details for a registered entry script.

        Args:
            key : Registered script key.

        Returns:
            Dictionary describing the script, or None if the key is unknown.
        """
        specification = dict(ScriptRegistry.entry_configs).get(key)
        if specification is None:
            return None

        file = f"{key}{IoNames.python_suffix}"

        return {
            "key"                 : key,
            "path"                : self.main_dir / file,
            "relative"            : f"{IoNames.main_dir}/{file}",
            "entry_config_module" : specification["entry_config_module"],
            "entry_config_class"  : specification["entry_config_class"],
            "has_config"          : specification["entry_config_class"] is not None,
        }

    def discover_interpreters(self) -> list[dict[str, Any]]:
        """Discovers available Conda and active Python interpreters on the host.

        Returns:
            List of interpreter descriptors containing label, path, and active flag.
        """
        discovered : list[dict[str, Any]] = []
        seen       : set[str]             = set()
        current                           = str(Path(sys.executable))

        home  = Path.home()
        bases = [home / base for base in IoNames.conda_bases]

        for base in bases:
            base_python = base / IoNames.interpreter_bin_dir / IoNames.python_executable
            if base_python.exists() and str(base_python) not in seen:
                discovered.append({"label": _InterpreterLabels.conda_base, "path": str(base_python), "current": str(base_python) == current})
                seen.add(str(base_python))

            environments_directory = base / IoNames.conda_envs_dir
            if environments_directory.is_dir():
                for environment in sorted(environments_directory.iterdir()):
                    environment_python = environment / IoNames.interpreter_bin_dir / IoNames.python_executable
                    if environment_python.exists() and str(environment_python) not in seen:
                        discovered.append({"label": f"{_InterpreterLabels.conda_prefix}{environment.name}", "path": str(environment_python), "current": str(environment_python) == current})
                        seen.add(str(environment_python))

        if current not in seen and Path(current).exists():
            discovered.insert(0, {"label": _InterpreterLabels.current, "path": current, "current": True})

        return discovered

    def preferred_interpreter(self, interpreters: Sequence[Mapping[str, Any]] | None = None) -> str:
        """Selects the preferred Python interpreter path from discovered candidates.

        Args:
            interpreters : Optional pre-discovered interpreter descriptors.

        Returns:
            Absolute path to the preferred interpreter executable.
        """
        candidates = interpreters if interpreters is not None else self.discover_interpreters()

        for candidate in candidates:
            if candidate["label"] == LaunchSettings.preferred_environment:
                return str(candidate["path"])

        return str(candidates[0]["path"]) if candidates else sys.executable
