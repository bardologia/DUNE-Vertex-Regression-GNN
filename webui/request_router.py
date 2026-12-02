"""HTTP request routing, static file serving, SSE streaming, and TensorBoard proxying."""

from __future__ import annotations

import contextlib
import http.client
import json
import mimetypes
import queue
import threading
from collections.abc import Callable, Mapping
from datetime        import datetime
from http            import HTTPStatus
from http.server     import BaseHTTPRequestHandler
from pathlib         import Path
from typing          import Any
from urllib.parse    import parse_qs, urlparse

from configuration.shared          import IoNames
from configuration.webui.general   import ApiRoutes, HttpSettings, LaunchSettings, SystemMonitorSettings, TensorboardSettings
from pipelines.shared.run_metadata import RunPaths
from webui.config_registry         import ConfigRegistry
from webui.event_explorer          import EventExplorer
from webui.model_library           import ModelLibrary
from webui.preprocessing_preview   import PreprocessingPreview
from webui.process_manager         import ProcessManager
from webui.project_paths           import ProjectPaths
from webui.results_browser         import ResultsBrowser
from webui.script_catalog          import ScriptCatalog
from webui.server_logger           import ServerLogger
from webui.system_monitor          import GpuWatchdog, SystemMonitor
from webui.tensorboard_manager     import TensorboardManager


class RequestRouter:
    """Dispatches web UI HTTP requests to backend services, static assets, and proxies."""

    def __init__(self, paths: ProjectPaths, logger: ServerLogger, catalog: ScriptCatalog, configs: ConfigRegistry, processes: ProcessManager, system: SystemMonitor, gpu_watchdog: GpuWatchdog, tensorboard: TensorboardManager, results: ResultsBrowser, models: ModelLibrary, events: EventExplorer, preprocess: PreprocessingPreview) -> None:
        """Wires all backend service collaborators and registers the job exit hook.

        Args:
            paths        : Project path resolver.
            logger       : Web UI server logger.
            catalog      : Entry script catalog.
            configs      : Configuration schema registry.
            processes    : Subprocess job manager.
            system       : Host system telemetry monitor.
            gpu_watchdog : Background GPU polling watchdog.
            tensorboard  : Managed TensorBoard instance manager.
            results      : Training run results browser.
            models       : Model architecture family catalog.
            events       : Event explorer service.
            preprocess   : Interactive preprocessing preview service.
        """
        self.paths        = paths
        self.logger       = logger
        self.catalog      = catalog
        self.configs      = configs
        self.processes    = processes
        self.system       = system
        self.gpu_watchdog = gpu_watchdog
        self.tensorboard  = tensorboard
        self.results      = results
        self.models       = models
        self.events       = events
        self.preprocess   = preprocess

        self.processes.add_exit_listener(self._on_job_exit)

    def _on_job_exit(self, pid: int, code: int) -> None:
        """Stops any TensorBoard instance owned by an exited job process."""
        self.tensorboard.stop_for_owner(pid)

    def _proxy_tensorboard(self, handler: BaseHTTPRequestHandler) -> None:
        """Reverse-proxies HTTP requests under /tb/<id>/ to the managed TensorBoard instance.

        Args:
            handler : Active HTTP request handler.
        """
        segments = handler.path.split("/")
        tb_id    = segments[2].split("?")[0] if len(segments) > 2 else ""
        record   = self.tensorboard.get(tb_id)

        if record is None:
            self._send_json(handler, {"error": "unknown tensorboard instance"}, HTTPStatus.NOT_FOUND)
            return

        length = int(handler.headers.get("Content-Length", 0) or 0)
        body   = handler.rfile.read(length) if length > 0 else None

        headers = {"Host": f"{TensorboardSettings.host}:{record['port']}", "Accept-Encoding": TensorboardSettings.proxy_accept_encoding}
        for name in TensorboardSettings.proxy_request_headers:
            value = handler.headers.get(name)
            if value:
                headers[name] = value

        try:
            with contextlib.closing(http.client.HTTPConnection(TensorboardSettings.host, record["port"], timeout=TensorboardSettings.proxy_timeout_s)) as connection:
                connection.request(handler.command, handler.path, body=body, headers=headers)
                response = connection.getresponse()
                payload  = response.read()
                status   = response.status
                passthru = {name: response.getheader(name) for name in TensorboardSettings.proxy_response_headers}
        except OSError as error:
            self._send_json(handler, {"error": f"tensorboard unreachable: {error}"}, HTTPStatus.BAD_GATEWAY)
            return

        handler.send_response(status)
        for name, value in passthru.items():
            if value:
                handler.send_header(name, value)
        handler.send_header("Content-Length", str(len(payload)))
        handler.end_headers()
        handler.wfile.write(payload)

    def _serve_static(self, handler: BaseHTTPRequestHandler, relative: str) -> None:
        """Serves a static asset file strictly contained inside the static directory."""
        target = (self.paths.static_dir / relative).resolve()
        if not target.is_relative_to(self.paths.static_dir.resolve()):
            self._send_json(handler, {"error": "forbidden"}, HTTPStatus.FORBIDDEN)
            return
        if not target.is_file():
            self._send_json(handler, {"error": "not found"}, HTTPStatus.NOT_FOUND)
            return

        self._send_file(handler, target, HttpSettings.no_cache_control)

    def _system_payload(self) -> dict[str, Any]:
        """Merges live host telemetry with the latest GPU watchdog metadata."""
        payload  = self.system.status()
        watchdog = self.gpu_watchdog.latest()

        payload["watchdog"] = {
            "armed"     : watchdog["armed"],
            "interval"  : SystemMonitorSettings.gpu_poll_interval_s,
            "gpu_count" : len(payload["gpus"]),
            "updated"   : watchdog["updated"],
        }
        return payload

    def _route_get_catalog(self, handler: BaseHTTPRequestHandler, path: str) -> bool:
        """Handles GET endpoints for interpreters, scripts, configuration schemas, and models.

        Args:
            handler : Active HTTP request handler.
            path    : Normalized request path without trailing slash.

        Returns:
            True if the path matched and a response was sent, else False.
        """
        if path == ApiRoutes.interpreters:
            interpreters = self.paths.discover_interpreters()
            self._send_json(handler, {"interpreters": interpreters, "preferred": self.paths.preferred_interpreter(interpreters)})
            return True
        if path == ApiRoutes.scripts:
            self._send_json(handler, {"scripts": self.catalog.list()})
            return True
        if path.startswith(ApiRoutes.scripts_prefix) and path.endswith(ApiRoutes.config_suffix):
            key    = path[len(ApiRoutes.scripts_prefix):-len(ApiRoutes.config_suffix)]
            result = self.configs.schema(key, self.paths.preferred_interpreter())
            self._send_result(handler, result)
            return True
        if path.startswith(ApiRoutes.scripts_prefix) and path.endswith(ApiRoutes.source_suffix):
            key    = path[len(ApiRoutes.scripts_prefix):-len(ApiRoutes.source_suffix)]
            result = self.catalog.source(key)
            self._send_result(handler, result, HTTPStatus.NOT_FOUND)
            return True
        if path == ApiRoutes.models:
            result = self.models.list(self.paths.preferred_interpreter())
            self._send_result(handler, result)
            return True
        return False

    def _serve_run_file(self, handler: BaseHTTPRequestHandler, raw_path: str) -> None:
        """Serves an artifact file strictly contained inside the runs directory."""
        runs_root = self.paths.runs_dir.resolve()
        target    = (runs_root / raw_path) if not Path(raw_path).is_absolute() else Path(raw_path)
        target    = target.resolve()

        if not target.is_relative_to(runs_root) or not target.is_file():
            self._send_json(handler, {"error": "not found"}, HTTPStatus.NOT_FOUND)
            return

        self._send_file(handler, target, HttpSettings.run_file_cache_control)

    def _send_file(self, handler: BaseHTTPRequestHandler, target: Path, cache_control: str) -> None:
        """Streams a file from disk with guessed MIME type and cache-control header."""
        data         = target.read_bytes()
        content_type = mimetypes.guess_type(str(target))[0] or HttpSettings.binary_content_type

        handler.send_response(HTTPStatus.OK)
        handler.send_header("Content-Type", content_type)
        handler.send_header("Content-Length", str(len(data)))
        handler.send_header("Cache-Control", cache_control)
        handler.end_headers()
        handler.wfile.write(data)

    def _write_stream_headers(self, handler: BaseHTTPRequestHandler) -> None:
        """Writes HTTP response headers for a server-sent events stream."""
        handler.send_response(HTTPStatus.OK)
        handler.send_header("Content-Type", HttpSettings.stream_content_type)
        handler.send_header("Cache-Control", HttpSettings.no_cache_control)
        handler.send_header("Connection", HttpSettings.stream_connection)
        handler.send_header("Access-Control-Allow-Origin", HttpSettings.stream_allowed_origin)
        handler.end_headers()

    def _stream_process(self, handler: BaseHTTPRequestHandler, identifier: str) -> None:
        """Streams server-sent events for a running or finished process until completion.

        Args:
            handler    : Active HTTP request handler.
            identifier : String PID extracted from the stream route path.
        """
        try:
            pid = int(identifier)
        except ValueError:
            self._send_json(handler, {"error": "invalid pid"}, HTTPStatus.BAD_REQUEST)
            return

        stream = self.processes.get_stream(pid)
        if stream is None:
            self._send_json(handler, {"error": "unknown process"}, HTTPStatus.NOT_FOUND)
            return

        self._write_stream_headers(handler)

        subscriber = stream.subscribe()
        try:
            while True:
                try:
                    event = subscriber.get(timeout=HttpSettings.stream_keepalive_s)
                except queue.Empty:
                    handler.wfile.write(b": keepalive\n\n")
                    handler.wfile.flush()
                    continue

                payload = json.dumps(event)
                handler.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                handler.wfile.flush()

                if event["type"] == "end":
                    break
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            stream.unsubscribe(subscriber)

    def _route_get_runtime(self, handler: BaseHTTPRequestHandler, path: str) -> bool:
        """Handles GET endpoints for runs, run files, processes, streams, and TensorBoard.

        Args:
            handler : Active HTTP request handler.
            path    : Normalized request path without trailing slash.

        Returns:
            True if the path matched and a response was sent, else False.
        """
        if path == ApiRoutes.runs:
            self._send_json(handler, self.results.list_runs())
            return True
        if path == ApiRoutes.runs_file:
            target = (parse_qs(urlparse(handler.path).query).get("path") or [""])[0]
            self._serve_run_file(handler, target)
            return True
        if path == ApiRoutes.processes:
            self._send_json(handler, {"processes": self.processes.list()})
            return True
        if path.startswith(ApiRoutes.processes_prefix) and path.endswith(ApiRoutes.stream_suffix):
            identifier = path[len(ApiRoutes.processes_prefix):-len(ApiRoutes.stream_suffix)]
            self._stream_process(handler, identifier)
            return True
        if path == ApiRoutes.tensorboard:
            self._send_json(handler, {"instances": self.tensorboard.list_instances()})
            return True
        return False

    def _route_get_data(self, handler: BaseHTTPRequestHandler, path: str) -> bool:
        """Handles GET endpoints for the event explorer and preprocessing preview services.

        Args:
            handler : Active HTTP request handler.
            path    : Normalized request path without trailing slash.

        Returns:
            True if the path matched and a response was sent, else False.
        """
        if path == ApiRoutes.events_sources:
            self._send_json(handler, self.events.list_sources())
            return True
        if path == ApiRoutes.events_status:
            self._send_json(handler, self.events.load_status())
            return True
        if path == ApiRoutes.events_list:
            query  = parse_qs(urlparse(handler.path).query)
            result = self.events.events((query.get("kind") or [""])[0], (query.get("name") or [""])[0], (query.get("split") or [""])[0])
            self._send_result(handler, result)
            return True
        if path == ApiRoutes.events_detail:
            query = parse_qs(urlparse(handler.path).query)
            try:
                index = int((query.get("index") or ["-1"])[0])
            except ValueError:
                index = -1
            result = self.events.detail((query.get("kind") or [""])[0], (query.get("name") or [""])[0], (query.get("split") or [""])[0], index)
            self._send_result(handler, result)
            return True
        if path == ApiRoutes.preprocess_status:
            self._send_json(handler, self.preprocess.load_status())
            return True
        if path == ApiRoutes.preprocess_events:
            self._send_result(handler, self.preprocess.events())
            return True
        return False

    def _route_get(self, handler: BaseHTTPRequestHandler, path: str) -> None:
        """Dispatches HTTP GET requests across static assets, telemetry, and API groups.

        Args:
            handler : Active HTTP request handler.
            path    : Normalized request path without trailing slash.
        """
        if path == ApiRoutes.index:
            self._serve_static(handler, IoNames.index_file)
            return
        if path.startswith(ApiRoutes.static_prefix):
            self._serve_static(handler, path[len(ApiRoutes.static_prefix):])
            return
        if path == ApiRoutes.system_status or path == ApiRoutes.system:
            self._send_json(handler, self._system_payload())
            return
        if path == ApiRoutes.system_gpu:
            self._send_json(handler, self.gpu_watchdog.latest())
            return
        if self._route_get_catalog(handler, path):
            return
        if self._route_get_runtime(handler, path):
            return
        if self._route_get_data(handler, path):
            return

        self._send_json(handler, {"error": "not found"}, HTTPStatus.NOT_FOUND)

    def _read_json(self, handler: BaseHTTPRequestHandler) -> dict[str, Any]:
        """Reads and parses a JSON request body, returning an empty mapping if absent or invalid."""
        length = int(handler.headers.get("Content-Length", 0) or 0)
        if length <= 0:
            return {}
        raw = handler.rfile.read(length)
        try:
            return json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return {}

    @staticmethod
    def _tensorboard_requested(overrides: Mapping[str, Any]) -> bool:
        """Checks whether launch overrides request automatic TensorBoard startup."""
        return str(overrides.get("tensorboard", "")).strip().lower() in LaunchSettings.tensorboard_flags

    def _train_config_defaults(self, interpreter: str) -> dict[str, Any]:
        """Builds a path-to-default mapping for the training entry configuration."""
        schema = self.configs.schema("train", interpreter)
        return {leaf["path"]: leaf["value"] for leaf in schema["leaves"]}

    def _scoped_train_logdir(self, overrides: Mapping[str, Any], interpreter: str) -> str:
        """Computes the TensorBoard directory path for a launched training run."""
        defaults    = self._train_config_defaults(interpreter)
        model_name  = overrides.get("model_name")               or defaults["model_name"]
        base_logdir = overrides.get("training.io.log_base_dir") or defaults["training.io.log_base_dir"]

        base = Path(base_logdir)
        if not base.is_absolute():
            base = self.paths.repo_root / base

        return str(RunPaths(base, model_name, overrides["run_name"]).tensorboard_dir)

    def _handle_launch(self, handler: BaseHTTPRequestHandler, body: Mapping[str, Any]) -> None:
        """Launches a script job and optionally starts a scoped TensorBoard instance."""
        script      = body.get("script", "")
        overrides   = dict(body.get("overrides", {}))
        interpreter = body.get("interpreter") or self.paths.preferred_interpreter()

        if script == "train" and not overrides.get("run_name"):
            overrides["run_name"] = datetime.now().strftime(IoNames.run_stamp_format)

        result = self.processes.launch(script, overrides, interpreter)

        if result["ok"] and script == "train" and self._tensorboard_requested(overrides):
            logdir = self._scoped_train_logdir(overrides, interpreter)
            threading.Thread(target=self.tensorboard.ensure, args=(logdir, result["pid"]), daemon=True).start()

        self._send_result(handler, result)

    def _with_pid(self, identifier: str, action: Callable[[int], dict[str, Any]]) -> dict[str, Any]:
        """Parses a string PID and invokes action, returning an error payload on invalid input."""
        try:
            pid = int(identifier)
        except ValueError:
            return {"ok": False, "error": "invalid pid"}
        return action(pid)

    def _handle_tensorboard_post(self, handler: BaseHTTPRequestHandler, path: str, body: Mapping[str, Any]) -> bool:
        """Handles POST endpoints for starting and stopping TensorBoard instances.

        Args:
            handler : Active HTTP request handler.
            path    : Normalized request path without trailing slash.
            body    : Parsed JSON request payload.

        Returns:
            True if the path matched and a response was sent, else False.
        """
        if path == ApiRoutes.tensorboard_start:
            self._send_result(handler, self.tensorboard.ensure(self.tensorboard.default_logdir()))
            return True
        if path == ApiRoutes.tensorboard:
            logdir = self.tensorboard.resolve_run_logdir(body.get("run", ""))
            if logdir is None:
                self._send_json(handler, {"ok": False, "error": "run directory not found under runs/"}, HTTPStatus.BAD_REQUEST)
                return True
            self._send_result(handler, self.tensorboard.ensure(logdir))
            return True
        if path.startswith(ApiRoutes.tensorboard_prefix) and path.endswith(ApiRoutes.stop_suffix):
            tb_id = path[len(ApiRoutes.tensorboard_prefix):-len(ApiRoutes.stop_suffix)]
            self._send_result(handler, self.tensorboard.stop(tb_id))
            return True
        return False

    def _handle_data_post(self, handler: BaseHTTPRequestHandler, path: str, body: Mapping[str, Any]) -> bool:
        """Handles POST endpoints for event loading and preprocessing previews.

        Args:
            handler : Active HTTP request handler.
            path    : Normalized request path without trailing slash.
            body    : Parsed JSON request payload.

        Returns:
            True if the path matched and a response was sent, else False.
        """
        if path == ApiRoutes.events_load:
            result = self.events.start_load(body.get("kind", "run"), body.get("name", ""), body.get("split", "test"))
            self._send_result(handler, result)
            return True
        if path == ApiRoutes.preprocess_load:
            self._send_result(handler, self.preprocess.start_load())
            return True
        if path == ApiRoutes.preprocess_preview:
            try:
                index = int(body.get("index", -1))
            except (TypeError, ValueError):
                index = -1
            self._send_result(handler, self.preprocess.preview(index, body.get("config", {})))
            return True
        return False

    def _route_post(self, handler: BaseHTTPRequestHandler, path: str) -> None:
        """Dispatches HTTP POST requests across launch, process control, TensorBoard, and data APIs.

        Args:
            handler : Active HTTP request handler.
            path    : Normalized request path without trailing slash.
        """
        body = self._read_json(handler)

        if path == ApiRoutes.launch:
            self._handle_launch(handler, body)
            return
        if path.startswith(ApiRoutes.processes_prefix) and path.endswith(ApiRoutes.kill_suffix):
            identifier = path[len(ApiRoutes.processes_prefix):-len(ApiRoutes.kill_suffix)]
            self._send_result(handler, self._with_pid(identifier, self.processes.kill))
            return
        if self._handle_tensorboard_post(handler, path, body):
            return
        if self._handle_data_post(handler, path, body):
            return

        self._send_json(handler, {"error": "not found"}, HTTPStatus.NOT_FOUND)

    def _send_result(self, handler: BaseHTTPRequestHandler, result: Mapping[str, Any], failure: HTTPStatus = HTTPStatus.BAD_REQUEST) -> None:
        """Sends a JSON response with HTTP 200 on ok=True or the failure status otherwise."""
        self._send_json(handler, result, HTTPStatus.OK if result["ok"] else failure)

    def _send_json(self, handler: BaseHTTPRequestHandler, payload: Mapping[str, Any], status: int = HTTPStatus.OK) -> None:
        """Encodes a mapping as UTF-8 JSON and writes the HTTP response."""
        encoded = json.dumps(payload).encode("utf-8")
        handler.send_response(status)
        handler.send_header("Content-Type", HttpSettings.json_content_type)
        handler.send_header("Content-Length", str(len(encoded)))
        handler.end_headers()
        handler.wfile.write(encoded)

    def route(self, handler: BaseHTTPRequestHandler) -> None:
        """Routes an incoming HTTP request to the proxy, GET handler, or POST handler.

        Args:
            handler : Active HTTP request handler instance.
        """
        parsed = urlparse(handler.path)
        path   = parsed.path.rstrip("/") or ApiRoutes.index
        method = handler.command

        try:
            if parsed.path.startswith(TensorboardSettings.path_prefix):
                self._proxy_tensorboard(handler)
            elif method == "GET":
                self._route_get(handler, path)
            elif method == "POST":
                self._route_post(handler, path)
            else:
                self._send_json(handler, {"error": "method not allowed"}, HTTPStatus.METHOD_NOT_ALLOWED)
        except BrokenPipeError:
            pass
        except Exception as error:
            self.logger.error(f"router error on {method} {path}: {error}")
            try:
                self._send_json(handler, {"error": str(error)}, HTTPStatus.INTERNAL_SERVER_ERROR)
            except OSError:
                pass
