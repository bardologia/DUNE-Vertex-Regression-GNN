"""Sensor-geometry fingerprint persistence and compatibility checks for runs and caches."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses     import dataclass
from pathlib         import Path

import numpy as np

from configuration.shared import IoNames


@dataclass(frozen=True)
class _StoreGeometryKeys:
    """Serialization keys and encoding used for geometry fingerprint records."""

    fingerprint   : str = "geometry_fingerprint"
    channel_count : str = "channel_count"
    encoding      : str = "utf-8"


class StoreGeometryRecord:
    """Reads, writes, and validates the Parquet store geometry metadata of a run.

    Attributes:
        path : Path to the ``store_geometry.json`` file inside a metadata directory.
    """

    def __init__(self, directory: Path | str) -> None:
        """Bind the record to a metadata directory.

        Args:
            directory : Metadata directory holding ``store_geometry.json``.
        """
        self.path = Path(directory) / IoNames.store_geometry_file

    @classmethod
    def for_run(cls, run_directory: Path | str) -> StoreGeometryRecord:
        """Load and verify that a completed run directory carries a geometry record.

        Args:
            run_directory : Root directory of a completed training run.

        Returns:
            Validated ``StoreGeometryRecord`` instance for the run.

        Raises:
            FileNotFoundError : If the metadata directory or geometry record is absent.
        """
        record = cls(Path(run_directory) / IoNames.metadata_dir)
        record.recorded()
        return record

    def save(self, store_geometry: Mapping[str, object]) -> Path:
        """Write a store-geometry dictionary to disk.

        Args:
            store_geometry : Mapping describing the geometry fingerprint and channel count.

        Returns:
            Path to the written JSON file.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(dict(store_geometry), indent=IoNames.json_indent), encoding=_StoreGeometryKeys.encoding)
        return self.path

    def require(self, store_geometry: Mapping[str, object]) -> None:
        """Verify that the recorded geometry fingerprint matches the active store.

        Args:
            store_geometry : Active store geometry mapping to compare against disk.

        Raises:
            FileNotFoundError : If the recorded metadata directory or file is missing.
            ValueError        : If the recorded fingerprint differs from ``store_geometry``.
        """
        recorded        = self.recorded()
        fingerprint_key = _StoreGeometryKeys.fingerprint
        count_key       = _StoreGeometryKeys.channel_count

        if recorded[fingerprint_key] != store_geometry[fingerprint_key]:
            raise ValueError(f"{self.path.parent} was built on store geometry {recorded[fingerprint_key]} ({recorded[count_key]} channels) but the store in use has {store_geometry[fingerprint_key]} ({store_geometry[count_key]} channels); a checkpoint, its statistics and its results only hold for the sensor geometry they were trained on.")

    def recorded(self) -> dict[str, object]:
        """Read and return the recorded store-geometry metadata from disk.

        Returns:
            Deserialized store-geometry dictionary.

        Raises:
            FileNotFoundError : If the metadata directory or ``store_geometry.json`` is missing.
        """
        if not self.path.parent.is_dir():
            raise FileNotFoundError(f"{self.path.parent} does not exist; pass the directory of a completed run.")

        if not self.path.is_file():
            raise FileNotFoundError(f"{self.path.parent} holds no {IoNames.store_geometry_file}: the run was trained on a Parquet store built before the documented channel mapping, whose sensor positions are wrong for every odd raw row and which kept the three face totals as channels. Its checkpoint and statistics cannot be evaluated, resumed or reused on the rebuilt store; train a new run.")

        return json.loads(self.path.read_text(encoding=_StoreGeometryKeys.encoding))


class CacheGeometryStamp:
    """Stamps and validates geometry fingerprints stored inside NumPy cache archives."""

    @staticmethod
    def payload(fingerprint: str) -> dict[str, np.ndarray]:
        """Build the NumPy archive entry storing a geometry fingerprint.

        Args:
            fingerprint : Hex digest identifying the Parquet store sensor geometry.

        Returns:
            Single-entry mapping suitable for unpacking into ``np.savez_compressed``.
        """
        return {_StoreGeometryKeys.fingerprint: np.array(fingerprint)}

    @staticmethod
    def require(archive: Mapping[str, object], cache_path: Path, fingerprint: str) -> None:
        """Verify that a loaded archive carries the expected geometry fingerprint.

        Args:
            archive     : Loaded ``NpzFile`` or mapping containing cached arrays.
            cache_path  : Filesystem path of the archive, used in error messages.
            fingerprint : Expected store geometry fingerprint.

        Raises:
            ValueError : If the fingerprint entry is absent or does not match ``fingerprint``.
        """
        fingerprint_key = _StoreGeometryKeys.fingerprint
        keys            = archive.files if hasattr(archive, "files") else list(archive)

        if fingerprint_key not in keys:
            raise ValueError(f"{cache_path} carries no {fingerprint_key}: it was built from a Parquet store before the documented channel mapping, with misplaced sensors and the three face totals as channels. Delete it and let the console rebuild it from the current store.")

        stamped = str(archive[fingerprint_key])
        if stamped != fingerprint:
            raise ValueError(f"{cache_path} was built from store geometry {stamped} but the current store has {fingerprint}. Delete it and let the console rebuild it from the current store.")
