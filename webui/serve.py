"""Command-line entry point for launching the DUNE-GNN web control console."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from configuration.webui.general   import ServerSettings
from tools.runtime.warnings_filter import ThirdPartyWarnings
from webui.web_ui_server           import WebUIServer


class RepositoryPath:
    """Registers the repository root on sys.path for direct entry-point execution."""

    @staticmethod
    def register() -> None:
        """Prepends the repository root directory to sys.path when not already present."""
        repository_root = str(Path(__file__).resolve().parent.parent)
        if repository_root not in sys.path:
            sys.path.insert(0, repository_root)


class ServeEntry:
    """Parses CLI arguments, initializes runtime bootstrap hooks, and starts WebUIServer."""

    def __init__(self) -> None:
        """Configures the command-line argument parser with default host and port."""
        self.parser = argparse.ArgumentParser(description="DUNE-GNN control console")
        self.parser.add_argument("--host", default=ServerSettings.host)
        self.parser.add_argument("--port", type=int, default=ServerSettings.port)

    def run(self) -> None:
        """Registers repository bootstrap state, parses CLI flags, and starts the HTTP server."""
        RepositoryPath.register()
        ThirdPartyWarnings.silence()

        arguments = self.parser.parse_args()
        server    = WebUIServer(host=arguments.host, port=arguments.port)
        server.serve()


if __name__ == "__main__":
    ServeEntry().run()
