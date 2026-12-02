"""Subprocess execution and out-of-process source introspection helpers."""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Iterable, Sequence
from datetime        import datetime
from pathlib         import Path
from typing          import Any

from configuration.shared        import IoNames
from configuration.webui.general import LaunchSettings
from webui.project_paths         import ProjectPaths
from webui.server_logger         import ServerLogger


class SubprocessRunner:
    """Runs repository export scripts synchronously and writes combined output logs."""

    def __init__(self, paths: ProjectPaths, logger: ServerLogger) -> None:
        """Initializes the runner with project paths and the server logger.

        Args:
            paths  : Project path resolver.
            logger : Web UI server logger.
        """
        self.paths  = paths
        self.logger = logger

    @staticmethod
    def environment(interpreter: str) -> dict[str, str]:
        """Builds a subprocess environment configured for the target Python interpreter.

        Args:
            interpreter : Path to the Python executable to run.

        Returns:
            Environment mapping with unbuffered output and interpreter library path.
        """
        environment                     = dict(os.environ)
        environment["PYTHONUNBUFFERED"] = "1"

        library_directory = os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(interpreter))), IoNames.interpreter_lib_dir)
        library_path      = environment.get("LD_LIBRARY_PATH", "")
        if library_directory not in library_path.split(":"):
            environment["LD_LIBRARY_PATH"] = library_directory + (":" + library_path if library_path else "")

        return environment

    def spawn(self, script: Path, argv_tail: Sequence[str], log_stem: str, output: Path) -> None:
        """Executes a script synchronously and verifies that its expected output file exists.

        Args:
            script    : Path to the Python script to execute.
            argv_tail : Command-line arguments appended after the script path.
            log_stem  : Prefix for the timestamped log file.
            output    : Expected output file that must exist on completion.

        Raises:
            RuntimeError      : If the subprocess exits with a non-zero status code.
            FileNotFoundError : If the script succeeds without producing the expected output file.
        """
        interpreter = self.paths.preferred_interpreter()
        argv        = [interpreter, "-u", str(script), *argv_tail]

        self.paths.webui_logs_dir.mkdir(parents=True, exist_ok=True)
        stamp    = datetime.now().strftime(IoNames.run_tag_format)
        log_path = self.paths.webui_logs_dir / f"{log_stem}_{stamp}{IoNames.output_log_suffix}"

        with open(log_path, "ab") as sink:
            process = subprocess.run(
                argv,
                cwd    = str(self.paths.repo_root),
                stdout = sink,
                stderr = subprocess.STDOUT,
                stdin  = subprocess.DEVNULL,
                env    = self.environment(interpreter),
            )

        if process.returncode != 0:
            raise RuntimeError(f"{script.name} exited with code {process.returncode}; see {log_path}")
        if not output.is_file():
            raise FileNotFoundError(f"export finished but {output} was not produced; check the export log")


class SourceIntrospection:
    """Runs short-lived Python introspection commands and tracks source file signatures."""

    def __init__(self, paths: ProjectPaths, label: str) -> None:
        """Initializes introspection helper state.

        Args:
            paths : Project path resolver.
            label : Short label identifying the subsystem in error messages.
        """
        self.paths = paths
        self.label = label

    def signature(self, watched: Iterable[Path]) -> tuple[tuple[str, int], ...]:
        """Computes a modification-time signature across watched source files.

        Args:
            watched : Iterable of source file paths to inspect.

        Returns:
            Tuple of (filename, mtime_ns) pairs for existing files.
        """
        stamps : list[tuple[str, int]] = []
        for path in watched:
            try:
                stamps.append((path.name, path.stat().st_mtime_ns))
            except OSError:
                continue
        return tuple(stamps)

    def run(self, argv: Sequence[str]) -> dict[str, Any]:
        """Executes an introspection command and parses the trailing JSON line from stdout.

        Args:
            argv : Full command vector to invoke.

        Returns:
            Result mapping with ok status and either payload or error text.
        """
        try:
            completed = subprocess.run(argv, cwd=str(self.paths.repo_root), capture_output=True, text=True, timeout=LaunchSettings.introspection_timeout_s)
        except (OSError, subprocess.TimeoutExpired) as error:
            return {"ok": False, "error": f"{self.label} introspection failed: {error}"}

        if completed.returncode != 0:
            tail = "\n".join(completed.stderr.strip().splitlines()[-LaunchSettings.introspection_error_lines:])
            return {"ok": False, "error": f"{self.label} introspection failed:\n{tail}"}

        try:
            payload = json.loads(completed.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            return {"ok": False, "error": f"{self.label} introspection produced no output"}

        return {"ok": True, "payload": payload}
