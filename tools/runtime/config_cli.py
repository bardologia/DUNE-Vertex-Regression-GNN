"""Dataclass-driven CLI override parsing, resolved-config serialization, and process detachment."""

from __future__ import annotations

import argparse
import ast
import json
import os
import signal
import subprocess
import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses     import fields, is_dataclass
from datetime        import datetime
from pathlib         import Path
from typing          import Generic, TypeVar

from configuration.shared    import IoNames, LogSettings
from configuration.tools     import CliSettings
from tools.monitoring.logger import Logger


ConfigType = TypeVar("ConfigType")


class Detacher:
    """Relaunches a CLI invocation in a detached session immune to terminal hangup."""

    def __init__(self, log_dir: str | Path = IoNames.logs_dir) -> None:
        """Initialize the detacher with the directory receiving detached output logs."""
        self.log_dir = Path(log_dir)

    def active(self) -> bool:
        """Return whether the current process is already running in detached mode."""
        return os.environ.get(CliSettings.detach_env_flag) == "1"

    def requested(self, argv: Sequence[str] | None = None) -> bool:
        """Return whether any detach flag appears in argv (or sys.argv[1:] by default)."""
        tokens = sys.argv[1:] if argv is None else argv
        return any(flag in tokens for flag in CliSettings.detach_flags)

    def ensure(self) -> None:
        """Ignore SIGHUP when already detached, or spawn a detached child and exit cleanly."""
        if self.active():
            signal.signal(signal.SIGHUP, signal.SIG_IGN)
            return

        if not self.requested():
            return

        self.log_dir.mkdir(parents=True, exist_ok=True)

        stamp    = datetime.now().strftime(IoNames.run_tag_format)
        name     = Path(sys.argv[0]).stem
        log_path = self.log_dir / f"{IoNames.detached_log.format(script=name, stamp=stamp)}{IoNames.output_log_suffix}"

        env                              = dict(os.environ)
        env[CliSettings.detach_env_flag] = "1"
        env["PYTHONUNBUFFERED"]          = "1"
        env.setdefault("FORCE_COLOR", "1")
        env.setdefault("COLUMNS", str(LogSettings.terminal_columns))

        with open(log_path, "ab") as sink:
            process = subprocess.Popen(
                [sys.executable, CliSettings.unbuffered_flag, *sys.argv],
                cwd               = os.getcwd(),
                stdout            = sink,
                stderr            = subprocess.STDOUT,
                stdin             = subprocess.DEVNULL,
                env               = env,
                start_new_session = True,
            )

        logger = Logger(log_dir="", name=name)
        logger.info(f"detached {name} as pid {process.pid}, immune to hangup")
        logger.info(f"output: {log_path}")
        logger.info(f"follow: tail -f {log_path}")

        raise SystemExit(0)


class ConfigCli(Generic[ConfigType]):
    """Generates dotted --<path> CLI flags from nested dataclasses and handles JSON persistence."""

    def __init__(self, config: ConfigType, description: str | None = None) -> None:
        """Register CLI override flags for every editable leaf field in config.

        Args:
            config      : Nested dataclass instance serving as schema and defaults.
            description : Optional CLI description passed to argparse.ArgumentParser.
        """
        self.config    : ConfigType        = config
        self.overrides : dict[str, object] = {}
        self.parser                        = argparse.ArgumentParser(description=description, add_help=False, allow_abbrev=False)

        self.parser.add_argument(CliSettings.help_config_flag, action="store_true", dest="_help_config")
        self.parser.add_argument(*CliSettings.detach_flags, action="store_true", dest="_detach")

        for path, value in self._leaves(config):
            if not self._editable(value):
                continue

            options = [f"--{path}"]
            dashed  = f"--{path.replace('_', '-')}"
            if dashed not in options:
                options.append(dashed)

            self.parser.add_argument(*options, dest=path, type=str, default=None)

    def _reject_unknown_options(self, leftover: Sequence[str]) -> None:
        """Raise ValueError if any unrecognized CLI option flag remains after parsing."""
        offenders: list[str] = []

        for token in leftover:
            if not token.startswith("-"):
                continue

            name = token.split("=", 1)[0]
            if name in CliSettings.bootstrap_flags:
                continue

            offenders.append(name)

        if offenders:
            keys = ", ".join(sorted(set(offenders)))
            raise ValueError(f"Unrecognized override option(s): {keys}. Known overrides: --<path> from {type(self.config).__name__}; bootstrap flags: {', '.join(CliSettings.bootstrap_flags)}")

    def _log_config_help(self) -> None:
        """Render a formatted table of all editable configuration override flags."""
        rows   = [{"Option": f"--{path}", "Type": type(value).__name__ if value is not None else "any", "Default": repr(value)} for path, value in self._leaves(self.config)]
        logger = Logger(log_dir="", name=Path(sys.argv[0]).stem)

        logger.metrics_table(rows, list(rows[0]), title=f"Configuration overrides for {type(self.config).__name__} (pass as --<path> <value>)")
        logger.kv_table({"--detach (alias --nohup)": "relaunch detached from the terminal, output to logs/<script>_<stamp>.out"}, title="Execution flags", key_header="Flag", value_header="Effect")

    @staticmethod
    def _coerce_bool(raw: str) -> bool:
        """Parse a boolean CLI token against CliSettings true and false word lists."""
        lowered = raw.strip().lower()
        if lowered in CliSettings.true_words:
            return True
        if lowered in CliSettings.false_words:
            return False
        raise ValueError(f"Cannot parse boolean from '{raw}'")

    @staticmethod
    def _coerce_list(raw: str) -> list[object]:
        """Parse a Python literal list/tuple or comma-separated token list."""
        try:
            parsed = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            return [token.strip() for token in raw.split(",") if token.strip()]
        return list(parsed) if isinstance(parsed, (list, tuple)) else [parsed]

    def _coerce(self, raw: str, current: object) -> object:
        """Convert a raw CLI string into the runtime type of current.

        Args:
            raw     : Raw CLI option value string.
            current : Current field value determining target coercion type.

        Returns:
            Parsed value coerced to match the type of current.
        """
        if isinstance(current, bool):
            return self._coerce_bool(raw)
        if isinstance(current, int):
            return int(raw)
        if isinstance(current, float):
            return float(raw)
        if isinstance(current, Path):
            return Path(raw)
        if isinstance(current, list):
            return self._coerce_list(raw)
        if isinstance(current, dict):
            return ast.literal_eval(raw)
        if isinstance(current, tuple):
            parsed = ast.literal_eval(raw)
            return tuple(parsed) if isinstance(parsed, (list, tuple)) else (parsed,)
        if current is None:
            try:
                return ast.literal_eval(raw)
            except (ValueError, SyntaxError):
                return raw

        return raw

    def apply(self, argv: Sequence[str] | None = None) -> ConfigType:
        """Parse CLI arguments, apply overrides onto self.config, and record them in self.overrides."""
        args, leftover = self.parser.parse_known_args(argv)

        self._reject_unknown_options(leftover)

        if args._help_config:
            self._log_config_help()
            raise SystemExit(0)

        if args._detach:
            Detacher().ensure()

        for path, current in list(self._leaves(self.config)):
            if not self._editable(current):
                continue

            raw = getattr(args, path)
            if raw is None:
                continue

            value = self._coerce(raw, current)
            self.set_path(self.config, path, value)
            self.overrides[path] = value

        return self.config

    @classmethod
    def apply_overrides(cls, config: ConfigType, overrides: Mapping[str, object]) -> ConfigType:
        """Apply a mapping of dotted paths and typed values onto config in place."""
        for path, value in overrides.items():
            cls.set_path(config, path, value)
        return config

    @staticmethod
    def to_argv(overrides: Mapping[str, object]) -> list[str]:
        """Serialize a mapping of dotted override paths into CLI argument tokens."""
        argv: list[str] = []
        for path, value in overrides.items():
            if isinstance(value, bool):
                rendered = "true" if value else "false"
            elif isinstance(value, tuple):
                rendered = str(list(value))
            else:
                rendered = str(value)
            argv += [f"--{path}", rendered]
        return argv

    @classmethod
    def to_mapping(cls, config: object) -> dict[str, object]:
        """Flatten editable dataclass leaves into a JSON-serializable dotted-key mapping."""
        mapping: dict[str, object] = {}
        for path, value in cls._leaves(config):
            if isinstance(value, Path):
                mapping[path] = str(value)
            elif isinstance(value, tuple):
                mapping[path] = list(value)
            elif cls._editable(value):
                mapping[path] = value
        return mapping

    @classmethod
    def save_resolved(cls, config: object, path: Path) -> Path:
        """Write a resolved configuration dataclass as indented JSON to path."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(cls.to_mapping(config), handle, indent=IoNames.json_indent)
        return path

    @classmethod
    def load_resolved(cls, config: ConfigType, path: Path) -> ConfigType:
        """Populate config from a resolved JSON snapshot, rejecting schema drift loudly.

        Args:
            config : Fresh target dataclass instance whose schema is validated.
            path   : Path to the saved resolved_config.json file.

        Returns:
            The populated config instance.

        Raises:
            KeyError : If the JSON file contains unknown keys or misses schema fields.
        """
        with open(path, "r", encoding="utf-8") as handle:
            mapping = json.load(handle)

        known   = {leaf for leaf, _ in cls._leaves(config)}
        unknown = sorted(set(mapping) - known)
        if unknown:
            raise KeyError(f"Unknown key(s) in resolved config {path}: {', '.join(unknown)}. Known keys belong to {type(config).__name__}")

        missing = sorted(known - set(mapping))
        if missing:
            raise KeyError(f"Resolved config {path} is missing key(s): {', '.join(missing)}. It predates the current {type(config).__name__} schema; re-run the training that produced it.")

        for leaf, current in list(cls._leaves(config)):
            value = mapping[leaf]
            if isinstance(current, Path) and isinstance(value, str):
                value = Path(value)
            elif isinstance(current, tuple) and isinstance(value, list):
                value = tuple(value)

            cls.set_path(config, leaf, value)

        return config

    @staticmethod
    def set_path(config: object, path: str, value: object) -> None:
        """Assign value to a dotted attribute path on config."""
        parts  = path.split(".")
        target = config
        for part in parts[:-1]:
            target = getattr(target, part)
        setattr(target, parts[-1], value)

    @staticmethod
    def _editable(value: object) -> bool:
        """Return whether a leaf value has a CLI-editable type."""
        return value is None or isinstance(value, CliSettings.supported_types)

    @classmethod
    def _leaves(cls, config: object, prefix: str = "") -> Iterator[tuple[str, object]]:
        """Yield (dotted_path, value) pairs for all non-dataclass leaf fields in config."""
        for definition in fields(config):
            value = getattr(config, definition.name)
            path  = f"{prefix}{definition.name}"

            if is_dataclass(value):
                yield from cls._leaves(value, prefix=f"{path}.")
            else:
                yield path, value
