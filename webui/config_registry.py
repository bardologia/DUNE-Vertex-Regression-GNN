"""Out-of-process configuration schema discovery and caching for launch forms."""

from __future__ import annotations

import threading
from collections.abc import Mapping
from typing          import Any

from configuration.shared    import IoNames
from webui.launch_layout     import LaunchLayout, LayoutError
from webui.project_paths     import ProjectPaths
from webui.subprocess_runner import SourceIntrospection


class ConfigRegistry:
    """Introspects entry-script configuration dataclasses and pairs them with launch layouts."""

    BOOTSTRAP = (
        "import ast, inspect, json, sys, textwrap\n"
        "from dataclasses import fields, is_dataclass\n"
        "from pathlib import Path\n"
        "repository_root = sys.argv[1]\n"
        "sys.path.insert(0, repository_root)\n"
        "from configuration.tools import CliSettings\n"
        "module = __import__(sys.argv[2], fromlist=[sys.argv[3]])\n"
        "configuration = getattr(module, sys.argv[3])()\n"
        "block_cache = {}\n"
        "def blocks_for(cls):\n"
        "    if cls in block_cache:\n"
        "        return block_cache[cls]\n"
        "    mapping = {}\n"
        "    try:\n"
        "        body  = ast.parse(textwrap.dedent(inspect.getsource(cls))).body[0].body\n"
        "        group = 0\n"
        "        previous = None\n"
        "        for item in body:\n"
        "            if not isinstance(item, ast.AnnAssign) or not isinstance(item.target, ast.Name):\n"
        "                continue\n"
        "            if previous is not None and item.lineno - previous > 1:\n"
        "                group += 1\n"
        "            previous = item.end_lineno\n"
        "            mapping[item.target.id] = group\n"
        "    except Exception:\n"
        "        pass\n"
        "    block_cache[cls] = mapping\n"
        "    return mapping\n"
        "def walk(node, prefix, section):\n"
        "    blocks = blocks_for(type(node))\n"
        "    for field_definition in fields(node):\n"
        "        value = getattr(node, field_definition.name)\n"
        "        path  = prefix + field_definition.name\n"
        "        if is_dataclass(value):\n"
        "            yield from walk(value, path + '.', path)\n"
        "        else:\n"
        "            yield path, value, section, blocks.get(field_definition.name, 0)\n"
        "leaves = []\n"
        "for path, value, section, block in walk(configuration, '', ''):\n"
        "    editable = value is None or isinstance(value, CliSettings.supported_types)\n"
        "    if isinstance(value, Path):\n"
        "        rendered = str(value)\n"
        "    elif isinstance(value, (list, tuple)):\n"
        "        rendered = str(list(value))\n"
        "    elif value is None:\n"
        "        rendered = 'None'\n"
        "    else:\n"
        "        rendered = str(value)\n"
        "    kind = 'none' if value is None else type(value).__name__\n"
        "    leaves.append({'path': path, 'value': rendered, 'type': kind, 'editable': editable, 'section': section, 'block': block})\n"
        "print(json.dumps({'class': sys.argv[3], 'leaves': leaves}))\n"
    )

    def __init__(self, paths: ProjectPaths) -> None:
        """Initializes the configuration schema registry and cache lock."""
        self.paths         = paths
        self.cache         : dict[tuple[str, str], tuple[tuple[tuple[str, int], ...], dict[str, Any]]] = {}
        self.lock          = threading.Lock()
        self.layout        = LaunchLayout()
        self.introspection = SourceIntrospection(paths, "config")

    def _entry(self, script_key: str) -> dict[str, Any] | None:
        """Looks up a script entry that exposes a configuration dataclass."""
        entry = self.paths.script_entry(script_key)
        if entry is None or not entry["has_config"]:
            return None
        return entry

    def _signature(self) -> tuple[tuple[str, int], ...]:
        """Computes a file modification signature across configuration and layout sources."""
        watched = sorted((self.paths.repo_root / IoNames.configuration_dir).rglob(IoNames.python_glob))
        watched.append(self.paths.repo_root / IoNames.tools_dir / IoNames.runtime_dir / IoNames.config_cli_file)
        watched.append(self.paths.webui_root / IoNames.launch_layout_file)
        return self.introspection.signature(watched)

    def _run_bootstrap(self, entry: Mapping[str, Any], interpreter: str) -> dict[str, Any]:
        """Runs the introspection bootstrap script to extract configuration leaf defaults.

        Args:
            entry       : Script metadata mapping from ProjectPaths.
            interpreter : Python interpreter executable path.

        Returns:
            Result payload containing config_class and leaves, or an error description.
        """
        introspected = self.introspection.run([interpreter, "-c", self.BOOTSTRAP, str(self.paths.repo_root), entry["entry_config_module"], entry["entry_config_class"]])
        if not introspected["ok"]:
            return introspected

        payload = introspected["payload"]
        return {"ok": True, "config_class": payload["class"], "leaves": payload["leaves"]}

    def _with_layout(self, script_key: str, result: dict[str, Any]) -> dict[str, Any]:
        """Attaches the validated launch form layout to an introspection result.

        Args:
            script_key : Registered script key.
            result     : Result dictionary produced by _run_bootstrap.

        Returns:
            Result dictionary augmented with layout, or an error payload on LayoutError.
        """
        if not result["ok"]:
            return result

        try:
            return {**result, "layout": self.layout.build(script_key, result["leaves"])}
        except LayoutError as error:
            return {"ok": False, "error": str(error)}

    def schema(self, script_key: str, interpreter: str) -> dict[str, Any]:
        """Returns the cached or freshly introspected configuration schema for a script.

        Args:
            script_key  : Registered script key.
            interpreter : Python interpreter executable path.

        Returns:
            Schema payload with leaves and launch layout, or an error response.
        """
        entry = self._entry(script_key)
        if entry is None:
            return {"ok": False, "error": "unknown or configuration-free script"}

        signature = self._signature()
        cache_key = (script_key, interpreter)

        with self.lock:
            cached = self.cache.get(cache_key)
            if cached is not None and cached[0] == signature:
                return cached[1]

        result = self._with_layout(script_key, self._run_bootstrap(entry, interpreter))
        if result["ok"]:
            with self.lock:
                self.cache[cache_key] = (signature, result)
        return result
