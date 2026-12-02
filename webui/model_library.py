"""Model architecture catalog discovery and family grouping for the web UI."""

from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence
from typing          import Any

from configuration.shared        import IoNames
from configuration.webui.general import ModelFamilies
from webui.project_paths         import ProjectPaths
from webui.subprocess_runner     import SourceIntrospection


class ModelLibrary:
    """Introspects registered model architectures and groups them into display families."""

    BOOTSTRAP = (
        "import dataclasses, json, sys\n"
        "repository_root = sys.argv[1]\n"
        "sys.path.insert(0, repository_root)\n"
        "from models import ModelFactory\n"
        "from configuration.architectures import ModelConfigRegistry\n"
        "def encode(value):\n"
        "    if isinstance(value, (list, tuple)):\n"
        "        return [encode(item) for item in value]\n"
        "    if isinstance(value, dict):\n"
        "        return {key: encode(item) for key, item in value.items()}\n"
        "    if isinstance(value, (bool, int, float, str)) or value is None:\n"
        "        return value\n"
        "    return str(value)\n"
        "models = []\n"
        "for name in ModelFactory.by_name():\n"
        "    defaults = encode(dataclasses.asdict(ModelConfigRegistry.by_name()[name]()))\n"
        "    models.append({'name': name, 'config_defaults': defaults})\n"
        "print(json.dumps({'models': models}))\n"
    )

    def __init__(self, paths: ProjectPaths) -> None:
        """Initializes the model library cache and introspection runner."""
        self.paths         = paths
        self.cache         : tuple[tuple[tuple[str, int], ...], dict[str, Any]] | None = None
        self.lock          = threading.Lock()
        self.introspection = SourceIntrospection(paths, "model")

    def _signature(self) -> tuple[tuple[str, int], ...]:
        """Computes a modification-time signature across model and architecture sources."""
        watched  = sorted((self.paths.repo_root / IoNames.models_dir).rglob(IoNames.python_glob))
        watched += sorted((self.paths.repo_root / IoNames.configuration_dir / IoNames.architectures_dir).rglob(IoNames.python_glob))
        return self.introspection.signature(watched)

    def _run_bootstrap(self, interpreter: str) -> dict[str, Any]:
        """Runs the introspection bootstrap script to query registered model defaults.

        Args:
            interpreter : Python interpreter executable path.

        Returns:
            Result payload containing model entries or an error message.
        """
        introspected = self.introspection.run([interpreter, "-c", self.BOOTSTRAP, str(self.paths.repo_root)])
        if not introspected["ok"]:
            return introspected

        return {"ok": True, "models": introspected["payload"]["models"]}

    def _families(self, models: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Groups introspected models into declared UI families and verifies completeness.

        Args:
            models : Introspected model records containing name and config_defaults.

        Returns:
            Payload listing model families, or an error if registry and families diverge.
        """
        defaults  = {model["name"]: model["config_defaults"] for model in models}
        described = {entry["key"] for family in ModelFamilies.families for entry in family["models"]}

        missing = sorted(set(defaults) - described)
        unknown = sorted(described - set(defaults))
        if missing or unknown:
            problems : list[str] = []
            if missing:
                problems.append(f"models with no family entry: {', '.join(missing)}")
            if unknown:
                problems.append(f"family entries for unknown models: {', '.join(unknown)}")
            return {"ok": False, "error": "; ".join(problems)}

        families : list[dict[str, Any]] = []
        for family in ModelFamilies.families:
            entries : list[dict[str, Any]] = []
            for entry in family["models"]:
                entries.append({
                    "key"         : entry["key"],
                    "name"        : entry["name"],
                    "blurb"       : entry["blurb"],
                    "capacity"    : self._capacity(defaults[entry["key"]]),
                    "recommended" : bool(entry.get("recommended", False)),
                    "head_type"   : defaults[entry["key"]]["head_type"],
                })
            families.append({"family": family["family"], "models": entries})

        return {"ok": True, "families": families}

    def _capacity(self, defaults: Mapping[str, Any]) -> str:
        """Formats the default hidden dimension and layer count as a short summary."""
        return f"{defaults['hidden_dim']} dim, {defaults['num_layers']} layers"

    def list(self, interpreter: str) -> dict[str, Any]:
        """Returns cached or freshly introspected model families.

        Args:
            interpreter : Python interpreter executable path.

        Returns:
            Payload containing grouped model families or an error description.
        """
        signature = self._signature()

        with self.lock:
            if self.cache is not None and self.cache[0] == signature:
                return self.cache[1]

        introspected = self._run_bootstrap(interpreter)
        if not introspected["ok"]:
            return introspected

        result = self._families(introspected["models"])
        if result["ok"]:
            with self.lock:
                self.cache = (signature, result)
        return result
