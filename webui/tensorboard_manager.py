"""Managed TensorBoard process lifecycle and health probing for the web UI."""

from __future__ import annotations

import shutil
import socket
import subprocess
import threading
import time
import urllib.request
import uuid
from collections.abc import Mapping
from datetime        import datetime
from pathlib         import Path
from typing          import Any

from configuration.shared        import IoNames
from configuration.webui.general import TensorboardSettings
from webui.project_paths         import ProjectPaths
from webui.server_logger         import ServerLogger


class TensorboardManager:
    """Starts, probes, lists, and terminates managed TensorBoard subprocesses."""

    def __init__(self, paths: ProjectPaths, logger: ServerLogger) -> None:
        """Initializes the manager with project paths, logger, and instance registry.

        Args:
            paths  : Project path resolver.
            logger : Web UI server logger.
        """
        self.paths     = paths
        self.logger    = logger
        self.instances : dict[str, dict[str, Any]] = {}
        self.lock      = threading.Lock()

    def default_logdir(self) -> str:
        """Returns the resolved root runs directory used as the default TensorBoard logdir."""
        return str(self.paths.runs_dir.resolve())

    def resolve_run_logdir(self, run_directory: str) -> str | None:
        """Resolves a run path inside runs_dir to its TensorBoard log directory if valid.

        Args:
            run_directory : Relative or absolute path pointing inside runs_dir.

        Returns:
            Resolved TensorBoard log directory path string, or None if invalid.
        """
        candidate = Path(run_directory).expanduser()
        if not candidate.is_absolute():
            candidate = self.paths.runs_dir / run_directory

        candidate = candidate.resolve()
        if not candidate.is_relative_to(self.paths.runs_dir.resolve()):
            return None
        if not candidate.is_dir():
            return None

        tensorboard_directory = candidate / IoNames.tensorboard_dir
        return str(tensorboard_directory if tensorboard_directory.is_dir() else candidate)

    def _find_active(self, logdir: str) -> dict[str, Any] | None:
        """Returns a view of an already starting or running TensorBoard instance for logdir."""
        with self.lock:
            for record in self.instances.values():
                if record["logdir"] == logdir and record["status"] in ("starting", "running") and record["process"].poll() is None:
                    return self._view(record)
        return None

    def _free_port(self) -> int:
        """Allocates an ephemeral free TCP port bound to the TensorBoard host interface."""
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind((TensorboardSettings.host, 0))
            return int(probe.getsockname()[1])

    def _build_command(self, logdir: str, port: int, tb_id: str) -> list[str]:
        """Constructs the TensorBoard command line for a log directory and proxy prefix.

        Args:
            logdir : Target log directory path.
            port   : Ephemeral TCP port to listen on.
            tb_id  : Short unique identifier used in the proxy path prefix.

        Returns:
            Command vector suitable for subprocess.Popen.
        """
        binary  = shutil.which(IoNames.tensorboard_executable)
        command = [binary] if binary else [self.paths.preferred_interpreter(), "-m", IoNames.tensorboard_module]
        return command + [
            "--logdir",          logdir,
            "--host",            TensorboardSettings.host,
            "--port",            str(port),
            "--path_prefix",     f"{TensorboardSettings.path_prefix}{tb_id}",
            "--reload_interval", TensorboardSettings.reload_interval,
        ]

    def _log_tail(self, record: Mapping[str, Any]) -> str:
        """Reads the trailing characters of a TensorBoard instance's captured log file."""
        text = record["log_path"].read_text(errors="replace").strip()
        return text[-TensorboardSettings.log_tail_chars:] if text else "no output captured"

    def _probe(self, record: dict[str, Any]) -> None:
        """Polls a starting TensorBoard HTTP endpoint until ready, exited, or timed out.

        Args:
            record : Mutable instance record tracked by TensorboardManager.
        """
        url      = f"http://{TensorboardSettings.host}:{record['port']}{TensorboardSettings.path_prefix}{record['id']}/"
        deadline = time.monotonic() + TensorboardSettings.startup_timeout_s

        while time.monotonic() < deadline:
            if record["process"].poll() is not None:
                record["status"] = "failed"
                self.logger.error(f"tensorboard {record['id']} exited during startup: {self._log_tail(record)}")
                return

            try:
                with urllib.request.urlopen(url, timeout=TensorboardSettings.probe_timeout_s):
                    record["status"] = "running"
                    self.logger.ok(f"tensorboard {record['id']} ready at {TensorboardSettings.path_prefix}{record['id']}/")
                    return
            except OSError:
                time.sleep(TensorboardSettings.probe_interval_s)

        record["status"] = "failed"
        if record["process"].poll() is None:
            record["process"].terminate()
        self.logger.error(f"tensorboard {record['id']} failed to start within {TensorboardSettings.startup_timeout_s:.0f}s: {self._log_tail(record)}")

    def _build_record(self, tb_id: str, logdir: str, port: int, owner_pid: int | None, process: subprocess.Popen[bytes], log_path: Path) -> dict[str, Any]:
        """Creates the internal tracking record for a newly launched TensorBoard instance."""
        return {
            "id"        : tb_id,
            "logdir"    : logdir,
            "port"      : port,
            "pid"       : process.pid,
            "owner_pid" : owner_pid,
            "status"    : "starting",
            "started"   : datetime.now().isoformat(timespec="seconds"),
            "process"   : process,
            "log_path"  : log_path,
        }

    def ensure(self, logdir: str, owner_pid: int | None = None) -> dict[str, Any]:
        """Reuses an active TensorBoard instance for logdir or spawns a new one.

        Args:
            logdir    : Directory served by TensorBoard.
            owner_pid : Optional job PID whose exit triggers automatic shutdown.

        Returns:
            Result payload describing the TensorBoard instance or spawn error.
        """
        logdir = str(logdir)

        active = self._find_active(logdir)
        if active is not None:
            return {"ok": True, **active}

        port     = self._free_port()
        tb_id    = uuid.uuid4().hex[:TensorboardSettings.id_length]
        argv     = self._build_command(logdir, port, tb_id)
        log_path = self.paths.webui_logs_dir / IoNames.tensorboard_log.format(id=tb_id)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            with open(log_path, "wb") as log_handle:
                process = subprocess.Popen(argv, cwd=str(self.paths.repo_root), stdout=log_handle, stderr=subprocess.STDOUT)
        except OSError as error:
            return {"ok": False, "error": str(error)}

        record = self._build_record(tb_id, logdir, port, owner_pid, process, log_path)

        with self.lock:
            self.instances[tb_id] = record

        self.logger.ok(f"tensorboard {tb_id} starting on port {port} for {logdir}")
        threading.Thread(target=self._probe, args=(record,), daemon=True).start()

        return {"ok": True, **self._view(record)}

    def get(self, tb_id: str) -> dict[str, Any] | None:
        """Retrieves the raw instance record for a TensorBoard identifier."""
        with self.lock:
            return self.instances.get(tb_id)

    def list_instances(self) -> list[dict[str, Any]]:
        """Lists all known TensorBoard instances ordered from newest to oldest."""
        with self.lock:
            records = list(self.instances.values())
        return [self._view(record) for record in sorted(records, key=lambda item: item["started"], reverse=True)]

    def _view(self, record: dict[str, Any]) -> dict[str, Any]:
        """Serializes a TensorBoard record into its public API representation."""
        if record["status"] == "running" and record["process"].poll() is not None:
            record["status"] = "stopped"
        return {
            "id"      : record["id"],
            "logdir"  : record["logdir"],
            "port"    : record["port"],
            "pid"     : record["pid"],
            "status"  : record["status"],
            "started" : record["started"],
            "url"     : f"{TensorboardSettings.path_prefix}{record['id']}/",
        }

    def stop(self, tb_id: str) -> dict[str, Any]:
        """Stops a single managed TensorBoard instance by identifier.

        Args:
            tb_id : TensorBoard instance identifier.

        Returns:
            Status dictionary confirming termination or reporting an unknown ID.
        """
        with self.lock:
            record = self.instances.get(tb_id)

        if record is None:
            return {"ok": False, "error": "unknown tensorboard instance"}

        self._terminate(record)
        self.logger.warning(f"tensorboard {tb_id} stopped")
        return {"ok": True}

    def stop_for_owner(self, owner_pid: int) -> None:
        """Stops all active TensorBoard instances associated with an exited job PID."""
        with self.lock:
            records = [record for record in self.instances.values() if record["owner_pid"] == owner_pid and record["status"] != "stopped"]

        for record in records:
            self._terminate(record)
            self.logger.info(f"tensorboard {record['id']} stopped: owning job {owner_pid} exited")

    def stop_all(self) -> None:
        """Stops all tracked TensorBoard instances during server shutdown."""
        with self.lock:
            records = list(self.instances.values())

        for record in records:
            self._terminate(record)

    def _terminate(self, record: dict[str, Any]) -> None:
        """Terminates a TensorBoard process gracefully and escalates to kill on timeout."""
        process = record["process"]

        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=TensorboardSettings.shutdown_grace_s)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        else:
            process.wait()

        record["status"] = "stopped"
