"""Subprocess job launcher, output streaming fan-out, and process lifecycle manager."""

from __future__ import annotations

import codecs
import os
import queue
import re
import shlex
import signal
import subprocess
import threading
import time
from collections     import deque
from collections.abc import Callable, Mapping, Sequence
from datetime        import datetime
from typing          import Any

from configuration.shared        import LogSettings
from configuration.webui.general import ProcessSettings
from webui.project_paths         import ProjectPaths
from webui.server_logger         import ServerLogger
from webui.subprocess_runner     import SubprocessRunner


class JobStream:
    """Thread-safe ring buffer and pub-sub fan-out queue for one job's SSE stream."""

    def __init__(self) -> None:
        """Initializes the bounded history buffer and active subscriber list."""
        self.buffer      : deque[dict[str, Any]]             = deque(maxlen=LogSettings.job_stream_buffer)
        self.subscribers : list[queue.Queue[dict[str, Any]]] = []
        self.lock                                            = threading.Lock()

    def publish(self, event: dict[str, Any]) -> None:
        """Appends an event to history and delivers it to every subscriber without blocking.

        Args:
            event : Serializable event payload dictionary.
        """
        with self.lock:
            self.buffer.append(event)
            for subscriber in list(self.subscribers):
                try:
                    subscriber.put_nowait(event)
                except queue.Full:
                    pass

    def subscribe(self) -> queue.Queue[dict[str, Any]]:
        """Creates a subscriber queue prefilled with buffered history events."""
        subscriber : queue.Queue[dict[str, Any]] = queue.Queue(maxsize=LogSettings.job_stream_queue)
        with self.lock:
            for event in self.buffer:
                subscriber.put_nowait(event)
            self.subscribers.append(subscriber)
        return subscriber

    def unsubscribe(self, subscriber: queue.Queue[dict[str, Any]]) -> None:
        """Removes a subscriber queue from future event broadcasts."""
        with self.lock:
            if subscriber in self.subscribers:
                self.subscribers.remove(subscriber)


class ProcessManager:
    """Launches entry scripts, streams output logs, and manages running process groups."""

    def __init__(self, paths: ProjectPaths, logger: ServerLogger) -> None:
        """Initializes process tables, stream registry, and exit listener callbacks.

        Args:
            paths  : Project path resolver.
            logger : Web UI server logger.
        """
        self.paths          = paths
        self.logger         = logger
        self.processes      : dict[int, dict[str, Any]]            = {}
        self.streams        : dict[int, JobStream]                 = {}
        self.exit_listeners : list[Callable[[int, int], None]]     = []
        self.lock                                                  = threading.Lock()

    def add_exit_listener(self, callback: Callable[[int, int], None]) -> None:
        """Registers a callback invoked with (pid, exit_code) whenever a job finishes."""
        self.exit_listeners.append(callback)

    def _is_permitted_interpreter(self, interpreter: str) -> bool:
        """Checks that the requested interpreter is in the discovered host allowlist."""
        permitted = {candidate["path"] for candidate in self.paths.discover_interpreters()}
        return interpreter in permitted

    def _clean_overrides(self, overrides: Mapping[str, Any] | None) -> dict[str, str]:
        """Filters CLI override keys against the allowed identifier pattern and stringifies values."""
        cleaned : dict[str, str] = {}
        for path, value in (overrides or {}).items():
            if not isinstance(path, str) or not re.match(ProcessSettings.override_name_pattern, path):
                continue
            cleaned[path] = str(value)
        return cleaned

    def _build_argv(self, interpreter: str, entry: Mapping[str, Any], overrides: Mapping[str, str]) -> list[str]:
        """Builds the command vector for launching an entry script with CLI overrides."""
        argv = [interpreter, "-u", str(entry["path"])]
        for path, value in overrides.items():
            argv += [f"--{path}", value]
        return argv

    def _runtime_environment(self, interpreter: str) -> dict[str, str]:
        """Builds the runtime environment with color and terminal dimensions enabled."""
        environment                = SubprocessRunner.environment(interpreter)
        environment["FORCE_COLOR"] = "1"
        environment["COLUMNS"]     = str(LogSettings.terminal_columns)
        environment["LINES"]       = LogSettings.terminal_lines
        return environment

    def _render_command(self, interpreter: str, entry: Mapping[str, Any], overrides: Mapping[str, str]) -> str:
        """Formats a shell-quoted preview string of the launched command."""
        parts = [interpreter, "-u", str(entry["relative"])]
        for path, value in overrides.items():
            parts += [f"--{path}", shlex.quote(value)]
        return " ".join(parts)

    def _build_record(self, script_key: str, interpreter: str, entry: Mapping[str, Any], overrides: Mapping[str, str], process: subprocess.Popen[bytes]) -> dict[str, Any]:
        """Creates the internal tracking record for a newly spawned job process.

        Args:
            script_key  : Registered script key.
            interpreter : Python interpreter executable path.
            entry       : Script descriptor from ProjectPaths.
            overrides   : Sanitized CLI override mapping.
            process     : Running Popen handle.

        Returns:
            Mutable job record dictionary.
        """
        return {
            "pid"         : process.pid,
            "script"      : script_key,
            "command"     : self._render_command(interpreter, entry, overrides),
            "interpreter" : interpreter,
            "overrides"   : dict(overrides),
            "status"      : "running",
            "started"     : datetime.now().isoformat(timespec="seconds"),
            "exit_code"   : None,
            "process"     : process,
        }

    def _prune_finished(self) -> None:
        """Evicts the oldest completed jobs once finished history exceeds the configured cap."""
        finished = [record for record in self.processes.values() if record["status"] != "running"]
        if len(finished) <= ProcessSettings.finished_history:
            return

        finished.sort(key=lambda record: record["started"])
        for record in finished[: len(finished) - ProcessSettings.finished_history]:
            self.processes.pop(record["pid"])
            self.streams.pop(record["pid"])

    def _pump(self, pid: int, process: subprocess.Popen[bytes], stream: JobStream) -> None:
        """Reads child process output chunks into its JobStream and emits completion events.

        Args:
            pid     : Operating system process identifier.
            process : Child Popen handle with piped stdout.
            stream  : JobStream receiving output chunks and status events.
        """
        assert process.stdout is not None
        decoder = codecs.getincrementaldecoder("utf-8")("replace")

        with process.stdout as pipe:
            descriptor = pipe.fileno()
            while True:
                chunk = os.read(descriptor, ProcessSettings.pipe_read_bytes)
                if not chunk:
                    break
                text = decoder.decode(chunk)
                if text:
                    stream.publish({"type": "chunk", "data": text})

        tail = decoder.decode(b"", final=True)
        if tail:
            stream.publish({"type": "chunk", "data": tail})

        process.wait()
        code = int(process.returncode)

        with self.lock:
            record              = self.processes[pid]
            record["status"]    = "finished" if code == 0 else "failed"
            record["exit_code"] = code
            record["process"]   = None
            self._prune_finished()

        self.logger.info(f"process {pid} exited with code {code}")
        stream.publish({"type": "status", "status": record["status"], "code": code, "verdict": "ok" if code == 0 else "error"})
        stream.publish({"type": "end"})

        for callback in self.exit_listeners:
            callback(pid, code)

    def _spawn_process(self, argv: Sequence[str], environment: Mapping[str, str]) -> subprocess.Popen[bytes]:
        """Spawns a child process in a new session with combined piped output."""
        return subprocess.Popen(
            argv,
            cwd               = str(self.paths.repo_root),
            stdout            = subprocess.PIPE,
            stderr            = subprocess.STDOUT,
            stdin             = subprocess.DEVNULL,
            env               = dict(environment),
            start_new_session = True,
        )

    def launch(self, script_key: str, overrides: Mapping[str, Any] | None, interpreter: str) -> dict[str, Any]:
        """Validates inputs, spawns a script in its own session, and starts its output pump.

        Args:
            script_key  : Registered entry script key.
            overrides   : Optional mapping of configuration override keys to values.
            interpreter : Path to a discovered Python interpreter.

        Returns:
            Result payload containing the spawned PID or an error message.
        """
        if not self._is_permitted_interpreter(interpreter):
            return {"ok": False, "error": "interpreter not permitted"}

        entry = self.paths.script_entry(script_key)
        if entry is None or not entry["path"].exists():
            return {"ok": False, "error": "script not found"}

        cleaned_overrides = self._clean_overrides(overrides) if entry["has_config"] else {}
        argv              = self._build_argv(interpreter, entry, cleaned_overrides)
        environment       = self._runtime_environment(interpreter)

        try:
            process = self._spawn_process(argv, environment)
        except OSError as error:
            return {"ok": False, "error": str(error)}

        record = self._build_record(script_key, interpreter, entry, cleaned_overrides, process)
        stream = JobStream()

        with self.lock:
            self.processes[process.pid] = record
            self.streams[process.pid]   = stream

        self.logger.ok(f"launched {script_key} as pid {process.pid}")
        stream.publish({"type": "status", "status": "running", "pid": process.pid})
        threading.Thread(target=self._pump, args=(process.pid, process, stream), daemon=True).start()

        return {"ok": True, "pid": process.pid}

    def _view(self, record: Mapping[str, Any]) -> dict[str, Any]:
        """Projects an internal process record to its JSON-serializable API view."""
        return {
            "pid"         : record["pid"],
            "script"      : record["script"],
            "command"     : record["command"],
            "interpreter" : record["interpreter"],
            "status"      : record["status"],
            "started"     : record["started"],
            "exit_code"   : record["exit_code"],
        }

    def list(self) -> list[dict[str, Any]]:
        """Lists all tracked jobs ordered from most recently started to oldest."""
        with self.lock:
            records = list(self.processes.values())
        return [self._view(record) for record in sorted(records, key=lambda item: item["started"], reverse=True)]

    def get_stream(self, pid: int) -> JobStream | None:
        """Returns the JobStream associated with a tracked PID if present."""
        with self.lock:
            return self.streams.get(pid)

    def kill(self, pid: int) -> dict[str, Any]:
        """Sends SIGTERM to a running job's process group.

        Args:
            pid : Process identifier of the job to stop.

        Returns:
            Status dictionary confirming signal delivery or reporting an error.
        """
        with self.lock:
            record = self.processes.get(pid)

        if record is None:
            return {"ok": False, "error": "unknown process"}
        if record["status"] != "running":
            return {"ok": False, "error": "process is not running"}

        self._signal_group(pid, signal.SIGTERM)
        self.logger.warning(f"stop requested for pid {pid}")
        return {"ok": True}

    def stop_all(self) -> None:
        """Terminates all running jobs gracefully and escalates to SIGKILL after the grace window."""
        with self.lock:
            running = [record for record in self.processes.values() if record["status"] == "running"]

        for record in running:
            self._signal_group(record["pid"], signal.SIGTERM)
            self.logger.warning(f"shutdown stop for pid {record['pid']}")

        deadline = time.monotonic() + ProcessSettings.stop_grace_s
        for record in running:
            remaining = max(0.0, deadline - time.monotonic())
            process   = record["process"]
            if process is None:
                continue
            try:
                process.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                self._signal_group(record["pid"], signal.SIGKILL)
                self.logger.warning(f"escalated to SIGKILL for pid {record['pid']}")

    @staticmethod
    def _signal_group(pid: int, requested_signal: signal.Signals) -> None:
        """Delivers a signal to a process group, falling back to the single PID on lookup error."""
        try:
            os.killpg(pid, requested_signal)
            return
        except (ProcessLookupError, PermissionError):
            pass

        try:
            os.kill(pid, requested_signal)
        except (ProcessLookupError, PermissionError):
            pass
