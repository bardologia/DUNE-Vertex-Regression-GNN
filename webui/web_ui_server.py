"""Threaded HTTP server wiring all web UI services and graceful shutdown hooks."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing      import Any

from configuration.webui.general import ServerSettings
from webui.config_registry       import ConfigRegistry
from webui.event_explorer        import EventExplorer
from webui.model_library         import ModelLibrary
from webui.preprocessing_preview import PreprocessingPreview
from webui.process_manager       import ProcessManager
from webui.project_paths         import ProjectPaths
from webui.request_router        import RequestRouter
from webui.results_browser       import ResultsBrowser
from webui.script_catalog        import ScriptCatalog
from webui.server_logger         import ServerLogger
from webui.system_monitor        import GpuWatchdog, SystemMonitor
from webui.tensorboard_manager   import TensorboardManager


class _RouterHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer carrying a typed reference to the application RequestRouter."""

    def __init__(self, server_address: tuple[str, int], handler_class: type[BaseHTTPRequestHandler], router: RequestRouter) -> None:
        """Initializes the HTTP server and attaches the router instance.

        Args:
            server_address : Host and port pair to bind.
            handler_class  : Request handler subclass instantiated per connection.
            router         : RequestRouter dispatching incoming HTTP requests.
        """
        self.router         = router
        self.daemon_threads = True
        super().__init__(server_address, handler_class)


class _Handler(BaseHTTPRequestHandler):
    """HTTP request handler delegating GET and POST requests to the server router."""

    protocol_version = ServerSettings.protocol_version
    server           : _RouterHTTPServer

    def do_GET(self) -> None:
        """Delegates an HTTP GET request to RequestRouter."""
        self.server.router.route(self)

    def do_POST(self) -> None:
        """Delegates an HTTP POST request to RequestRouter."""
        self.server.router.route(self)

    def log_message(self, format_string: str, *arguments: Any) -> None:
        """Suppresses standard stderr request logging in favor of ServerLogger."""
        return


class WebUIServer:
    """Composes all web UI services and runs the control console HTTP server."""

    def __init__(self, host: str = ServerSettings.host, port: int = ServerSettings.port) -> None:
        """Initializes all backend managers, monitors, and the request router.

        Args:
            host : Bind host address for the HTTP server.
            port : Bind TCP port for the HTTP server.
        """
        self.host   = host
        self.port   = port
        self.logger = ServerLogger()
        self.paths  = ProjectPaths()

        self.catalog      = ScriptCatalog(self.paths)
        self.configs      = ConfigRegistry(self.paths)
        self.processes    = ProcessManager(self.paths, self.logger)
        self.system       = SystemMonitor(self.paths)
        self.gpu_watchdog = GpuWatchdog(self.system, self.logger)
        self.tensorboard  = TensorboardManager(self.paths, self.logger)
        self.results      = ResultsBrowser(self.paths, self.logger)
        self.models       = ModelLibrary(self.paths)
        self.events       = EventExplorer(self.paths, self.logger)
        self.preprocess   = PreprocessingPreview(self.paths, self.logger)

        self.router = RequestRouter(
            paths        = self.paths,
            logger       = self.logger,
            catalog      = self.catalog,
            configs      = self.configs,
            processes    = self.processes,
            system       = self.system,
            gpu_watchdog = self.gpu_watchdog,
            tensorboard  = self.tensorboard,
            results      = self.results,
            models       = self.models,
            events       = self.events,
            preprocess   = self.preprocess,
        )

    def _report_ready(self) -> None:
        """Logs the startup banner summarizing bind URL, scripts, and discovered environments."""
        interpreters = self.paths.discover_interpreters()
        preferred    = self.paths.preferred_interpreter(interpreters)

        self.logger.banner("DUNE-GNN Control Console", [
            f"url          http://{self.host}:{self.port}",
            f"repo root    {self.paths.repo_root}",
            f"scripts      {len(self.catalog.list())} entry points",
            f"interpreter  {preferred}",
            f"envs found   {len(interpreters)}",
        ])

    def serve(self) -> None:
        """Starts the GPU watchdog, serves HTTP traffic until interrupted, and cleans up children."""
        self._report_ready()
        self.gpu_watchdog.start()

        with _RouterHTTPServer((self.host, self.port), _Handler, self.router) as server:
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                self.logger.warning("shutting down")
            finally:
                self.processes.stop_all()
                self.tensorboard.stop_all()
