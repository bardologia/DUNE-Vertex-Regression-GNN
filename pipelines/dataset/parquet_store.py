"""Parquet dataset store writer and event reader for canonical detector geometry and events."""

from __future__ import annotations

import hashlib
import itertools
from collections.abc    import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses        import dataclass
from pathlib            import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pa_parquet

from configuration.data.general        import ChannelBins, CoordinateAxes, StoreLayout
from configuration.shared              import IoNames, MeasurementUnits
from pipelines.dataset.detector_layout import ChannelMapping, CoordinateTransform
from tools.monitoring.logger           import Logger


@dataclass(frozen=True)
class _StoreColumns:
    """Parquet and CSV column identifiers read and written by the event store."""

    raw_channel_index : str = "raw_channel_index"
    ly_amount         : str = "ly_amount"
    event_id          : str = "event_id"
    source_filename   : str = "source_filename"
    target_x          : str = "target_x"
    target_y          : str = "target_y"
    target_z          : str = "target_z"
    light             : str = "light"
    base_event_id     : str = "base_event_id"
    octant            : str = "octant"
    sign_x            : str = "sign_x"
    sign_y            : str = "sign_y"
    sign_z            : str = "sign_z"
    bin               : str = "bin"


@dataclass(frozen=True)
class _StoreFormat:
    """Serialization format constants used for filename parsing and fingerprinting."""

    filename_separator : str = "_"
    text_encoding      : str = "utf-8"
    line_separator     : str = "\n"


class ParquetDatasetWriter:
    """Converts raw per-event CSV files into a compact canonical Parquet event store.

    Attributes:
        input_directory : Directory containing raw simulation CSV event files.
        store_directory : Output directory holding geometry, events, and octants Parquet tables.
        geometry_path   : Path to ``geometry.parquet``.
        events_path     : Path to ``events.parquet``.
        octants_path    : Path to ``octants.parquet``.
        worker_count    : Maximum worker processes for parallel CSV ingestion.
        logger          : Logger used for progress reporting and size summaries.
        channel_mapping : Validator mapping raw histogram bins onto documented modules.
    """

    def __init__(self, input_directory: Path | str, output_directory: Path | str, worker_count: int, logger: Logger) -> None:
        """Initializes store paths, worker count, logger, and channel mapping validator."""
        self.input_directory = Path(input_directory)
        self.store_directory = Path(output_directory) / IoNames.parquet_dir
        self.geometry_path   = self.store_directory / IoNames.geometry_table_file
        self.events_path     = self.store_directory / IoNames.events_table_file
        self.octants_path    = self.store_directory / IoNames.octants_table_file

        self.worker_count    = worker_count
        self.logger          = logger
        self.channel_mapping = ChannelMapping(logger)

    def discover_files(self) -> list[Path]:
        """Discovers and sorts all raw CSV event files in ``input_directory``."""
        self.logger.section("[Parquet Store]")
        discovered_files = sorted(self.input_directory.glob(IoNames.raw_event_glob))
        self.logger.subsection(f"Discovered {len(discovered_files)} raw CSV files in {self.input_directory}")
        return discovered_files

    def build_canonical_geometry(self, reference_file: Path) -> tuple[pd.DataFrame, str]:
        """Builds the validated canonical channel table and MD5 hash of the raw layout.

        Args:
            reference_file : Reference raw event CSV used to define the shared geometry.

        Returns:
            Tuple ``(geometry_frame, geometry_hash)`` for the canonical channels and raw layout digest.
        """
        reference_frame = pd.read_csv(reference_file)
        raw_frame       = reference_frame[list(ChannelBins.raw_columns)].reset_index(drop=True)

        canonical_bytes = np.ascontiguousarray(raw_frame.values)
        geometry_hash   = hashlib.md5(canonical_bytes.tobytes()).hexdigest()
        geometry_frame  = self.channel_mapping.build(raw_frame)

        self.logger.subsection(f"Canonical geometry: {len(geometry_frame)} channels of {len(raw_frame)} raw bins (stored once)")
        return geometry_frame, geometry_hash

    def read_all_events(self, discovered_files: Sequence[Path], geometry_hash: str, geometry_frame: pd.DataFrame) -> tuple[list[str], np.ndarray, np.ndarray]:
        """Reads all raw CSV events in parallel and packs their targets and kept photon counts.

        Args:
            discovered_files : Ordered sequence of raw event CSV paths.
            geometry_hash    : Expected MD5 digest of every event's raw geometry columns.
            geometry_frame   : Canonical channel geometry providing ``raw_channel_index`` ordering.

        Returns:
            Tuple ``(source_names, target_array, light_matrix)`` aligned to ``discovered_files``.
        """
        kept_rows     = geometry_frame[_StoreColumns.raw_channel_index].to_numpy(dtype=np.int64)
        source_names  = [""] * len(discovered_files)
        target_array  = np.zeros((len(discovered_files), len(CoordinateAxes.names)), dtype=np.float32)
        light_matrix  = np.zeros((len(discovered_files), kept_rows.shape[0]), dtype=np.int32)
        index_by_path = {str(path): position for position, path in enumerate(discovered_files)}

        with self.logger.track() as progress:
            task_id = progress.add_task("Reading events into store", total=len(discovered_files))
            with ProcessPoolExecutor(max_workers=self.worker_count) as executor:
                futures = {executor.submit(self.read_event, str(path), geometry_hash): str(path) for path in discovered_files}
                for future in as_completed(futures):
                    position                                                = index_by_path[futures[future]]
                    source_name, sensor_x, sensor_y, sensor_z, light_vector = future.result()

                    source_names[position] = source_name
                    target_array[position] = (sensor_x, sensor_y, sensor_z)
                    light_matrix[position] = light_vector[kept_rows]
                    progress.advance(task_id)

        return source_names, target_array, light_matrix

    @staticmethod
    def read_event(source_path_string: str, geometry_hash: str) -> tuple[str, float, float, float, np.ndarray]:
        """Reads and validates one raw event CSV file in a worker process.

        Args:
            source_path_string : Filesystem path string of the raw event CSV.
            geometry_hash      : Expected MD5 digest of the raw geometry columns.

        Returns:
            Tuple ``(filename, sensor_x, sensor_y, sensor_z, light_vector)``.

        Raises:
            ValueError : If the raw geometry differs from ``geometry_hash`` or counts are non-integer.
        """
        source_path = Path(source_path_string)
        transform   = CoordinateTransform()

        tokens   = source_path.stem.split(_StoreFormat.filename_separator)
        target_x = float(tokens[1])
        target_y = float(tokens[2])
        target_z = float(tokens[3])

        sensor_x, sensor_y, sensor_z = transform.apply_to_target(target_x, target_y, target_z)

        event_frame    = pd.read_csv(source_path)
        geometry_bytes = np.ascontiguousarray(event_frame[list(ChannelBins.raw_columns)].values)
        event_hash     = hashlib.md5(geometry_bytes.tobytes()).hexdigest()
        if event_hash != geometry_hash:
            raise ValueError(f"Geometry mismatch in {source_path.name}; the store assumes one shared raw layout.")

        light_values = event_frame[_StoreColumns.ly_amount].values
        if not np.all(np.mod(light_values, 1.0) == 0.0):
            raise ValueError(f"Non-integer photon count in {source_path.name}; light is expected to be integer counts.")
        light_vector = light_values.astype(np.int32)

        return source_path.name, sensor_x, sensor_y, sensor_z, light_vector

    def _deduplicate_events(
        self,
        source_names : Sequence[str],
        target_array : np.ndarray,
        light_matrix : np.ndarray,
    ) -> tuple[list[str], np.ndarray, np.ndarray]:
        """Drops duplicate raw events sharing identical rounded vertices and photon counts.

        Args:
            source_names : Ordered raw CSV source filenames.
            target_array : Base-event sensor-frame targets with shape ``(E, 3)``.
            light_matrix : Base-event integer photon counts with shape ``(E, C)``.

        Returns:
            Deduplicated ``(source_names, target_array, light_matrix)`` preserving canonical order.
        """
        groups : dict[tuple[tuple[float, ...], bytes], list[int]] = {}
        rounded                                                   = np.round(target_array, StoreLayout.reflection_decimals) + 0.0

        for index in range(len(source_names)):
            key = (tuple(float(value) for value in rounded[index]), light_matrix[index].tobytes())
            groups.setdefault(key, []).append(index)

        dropped_indices : set[int]  = set()
        dropped_names   : list[str] = []
        for indices in groups.values():
            if len(indices) == 1:
                continue
            canonical = min(indices, key=lambda idx: (len(source_names[idx]), source_names[idx]))
            for index in indices:
                if index != canonical:
                    dropped_indices.add(index)
                    dropped_names.append(source_names[index])

        if not dropped_indices:
            return list(source_names), target_array, light_matrix

        self.logger.warning(f"Dropped {len(dropped_names)} duplicate raw event(s) with identical vertex and photon counts: {', '.join(sorted(dropped_names))}")
        kept = [index for index in range(len(source_names)) if index not in dropped_indices]
        return [source_names[index] for index in kept], target_array[kept], light_matrix[kept]

    def build_octant_index(self, target_array: np.ndarray) -> list[tuple[int, str, int, int, int, float, float, float]]:
        """Expands unique base events across all distinct detector octant reflections.

        Args:
            target_array : Base-event sensor-frame targets with shape ``(E, 3)``.

        Returns:
            List of ``(event_id, octant_tag, sign_x, sign_y, sign_z, x, y, z)`` tuples.
        """
        octant_rows : list[tuple[int, str, int, int, int, float, float, float]] = []
        symbol                                                                  = dict(StoreLayout.octant_symbols)

        for event_id in range(len(target_array)):
            base_x, base_y, base_z                 = target_array[event_id]
            emitted_targets : set[tuple[float, ...]] = set()
            for sign_x, sign_y, sign_z in itertools.product(StoreLayout.octant_signs, repeat=len(CoordinateAxes.names)):
                reflected_x = float(sign_x * base_x) + 0.0
                reflected_y = float(sign_y * base_y) + 0.0
                reflected_z = float(sign_z * base_z) + 0.0

                target_key = tuple(round(value, StoreLayout.reflection_decimals) for value in (reflected_x, reflected_y, reflected_z))
                if target_key in emitted_targets:
                    continue
                emitted_targets.add(target_key)

                octant_tag = symbol[sign_x] + symbol[sign_y] + symbol[sign_z]
                octant_rows.append((event_id, octant_tag, sign_x, sign_y, sign_z, reflected_x, reflected_y, reflected_z))

        self.logger.subsection(f"Octant index: {len(target_array)} events expanded to {len(octant_rows)} full-volume events")
        return octant_rows

    def write_parquet(
        self,
        geometry_frame : pd.DataFrame,
        source_names   : Sequence[str],
        target_array   : np.ndarray,
        light_matrix   : np.ndarray,
        octant_rows    : Sequence[tuple[int, str, int, int, int, float, float, float]],
    ) -> None:
        """Writes the geometry, events, and octants Arrow tables to compressed Parquet files.

        Args:
            geometry_frame : Canonical detector channel geometry DataFrame.
            source_names   : Ordered raw CSV source filenames.
            target_array   : Base-event sensor-frame targets with shape ``(E, 3)``.
            light_matrix   : Base-event integer photon counts with shape ``(E, C)``.
            octant_rows    : Deduplicated octant-reflection index rows.
        """
        self.store_directory.mkdir(parents=True, exist_ok=True)

        pa_parquet.write_table(self.geometry_table(geometry_frame),                          self.geometry_path, compression=IoNames.parquet_compression)
        pa_parquet.write_table(self._events_table(source_names, target_array, light_matrix), self.events_path,   compression=IoNames.parquet_compression)
        pa_parquet.write_table(self._octants_table(octant_rows),                             self.octants_path,  compression=IoNames.parquet_compression)

        self.logger.subsection(f"Geometry written to {self.geometry_path}")
        self.logger.subsection(f"Events written to {self.events_path}")
        self.logger.subsection(f"Octants written to {self.octants_path}")

    @classmethod
    def geometry_table(cls, geometry_frame: pd.DataFrame) -> pa.Table:
        """Converts a canonical geometry DataFrame into its strongly typed PyArrow table."""
        columns = {}
        for name, alias in zip(StoreLayout.geometry_columns, StoreLayout.geometry_types):
            arrow_type    = pa.type_for_alias(alias)
            values        = geometry_frame[name].tolist() if pa.types.is_string(arrow_type) else geometry_frame[name].to_numpy()
            columns[name] = pa.array(values, type=arrow_type)
        return pa.table(columns)

    @staticmethod
    def _events_table(source_names: Sequence[str], target_array: np.ndarray, light_matrix: np.ndarray) -> pa.Table:
        """Constructs the PyArrow events table containing targets and fixed-size light vectors."""
        channel_count = light_matrix.shape[1]
        light_values  = pa.array(light_matrix.reshape(-1), type=pa.int32())
        light_list    = pa.FixedSizeListArray.from_arrays(light_values, channel_count)

        return pa.table({
            _StoreColumns.event_id        : pa.array(np.arange(len(source_names), dtype=np.int32)),
            _StoreColumns.source_filename : pa.array(source_names, type=pa.string()),
            _StoreColumns.target_x        : pa.array(target_array[:, 0], type=pa.float32()),
            _StoreColumns.target_y        : pa.array(target_array[:, 1], type=pa.float32()),
            _StoreColumns.target_z        : pa.array(target_array[:, 2], type=pa.float32()),
            _StoreColumns.light           : light_list,
        })

    @staticmethod
    def _octants_table(octant_rows: Sequence[tuple[int, str, int, int, int, float, float, float]]) -> pa.Table:
        """Constructs the PyArrow octant index table from reflection tuples."""
        octant_frame = pd.DataFrame(octant_rows, columns=list(StoreLayout.octant_columns))

        return pa.table({
            _StoreColumns.base_event_id : pa.array(octant_frame[_StoreColumns.base_event_id].values, type=pa.int32()),
            _StoreColumns.octant        : pa.array(octant_frame[_StoreColumns.octant].values,        type=pa.string()),
            _StoreColumns.sign_x        : pa.array(octant_frame[_StoreColumns.sign_x].values,        type=pa.int8()),
            _StoreColumns.sign_y        : pa.array(octant_frame[_StoreColumns.sign_y].values,        type=pa.int8()),
            _StoreColumns.sign_z        : pa.array(octant_frame[_StoreColumns.sign_z].values,        type=pa.int8()),
            _StoreColumns.target_x      : pa.array(octant_frame[_StoreColumns.target_x].values,      type=pa.float32()),
            _StoreColumns.target_y      : pa.array(octant_frame[_StoreColumns.target_y].values,      type=pa.float32()),
            _StoreColumns.target_z      : pa.array(octant_frame[_StoreColumns.target_z].values,      type=pa.float32()),
        })

    def report_sizes(self, octant_rows: Sequence[tuple[int, str, int, int, int, float, float, float]]) -> None:
        """Logs on-disk table sizes and full-volume event count for the written store."""
        geometry_size = self.geometry_path.stat().st_size
        events_size   = self.events_path.stat().st_size
        octants_size  = self.octants_path.stat().st_size
        total_size    = geometry_size + events_size + octants_size

        self.logger.kv_table({
            IoNames.geometry_table_file : f"{geometry_size / MeasurementUnits.bytes_per_mb:.2f} MB",
            IoNames.events_table_file   : f"{events_size / MeasurementUnits.bytes_per_mb:.2f} MB",
            IoNames.octants_table_file  : f"{octants_size / MeasurementUnits.bytes_per_mb:.2f} MB",
            "total"                     : f"{total_size / MeasurementUnits.bytes_per_mb:.2f} MB",
            "full-volume events"        : f"{len(octant_rows)}",
        }, title="Parquet Store Summary")

    def run(self) -> Path:
        """Executes the end-to-end raw-CSV-to-Parquet ingestion workflow.

        Returns:
            Path to the created Parquet store directory.
        """
        discovered_files = self.discover_files()

        geometry_frame, geometry_hash            = self.build_canonical_geometry(discovered_files[0])
        source_names, target_array, light_matrix = self.read_all_events(discovered_files, geometry_hash, geometry_frame)
        source_names, target_array, light_matrix = self._deduplicate_events(source_names, target_array, light_matrix)
        octant_rows                              = self.build_octant_index(target_array)

        self.write_parquet(geometry_frame, source_names, target_array, light_matrix, octant_rows)
        self.report_sizes(octant_rows)
        return self.store_directory


class ParquetEventReader:
    """Loads validated geometry, photon-count matrices, targets, and octant rows from Parquet.

    Attributes:
        store_directory      : Directory containing the Parquet store files.
        geometry_path        : Path to ``geometry.parquet``.
        events_path          : Path to ``events.parquet``.
        octants_path         : Path to ``octants.parquet``.
        geometry_frame       : Loaded canonical channel geometry DataFrame.
        geometry_fingerprint : SHA-256 hex digest of the canonical geometry table.
        light_matrix         : Loaded base-event integer photon count array of shape ``(E, C)``.
        event_targets        : Loaded base-event vertex target array of shape ``(E, 3)``.
        octant_frame         : Loaded octant reflection index DataFrame.
    """

    def __init__(self, store_directory: Path | str) -> None:
        """Initializes paths and unloaded table placeholders for ``store_directory``."""
        self.store_directory = Path(store_directory)
        self.geometry_path   = self.store_directory / IoNames.geometry_table_file
        self.events_path     = self.store_directory / IoNames.events_table_file
        self.octants_path    = self.store_directory / IoNames.octants_table_file

        self.geometry_frame       : pd.DataFrame | None = None
        self.geometry_fingerprint : str | None          = None
        self.light_matrix         : np.ndarray | None   = None
        self.event_targets        : np.ndarray | None   = None
        self.octant_frame         : pd.DataFrame | None = None

    def load_geometry(self) -> ParquetEventReader:
        """Reads and validates ``geometry.parquet`` and computes its SHA-256 fingerprint.

        Returns:
            This reader instance with ``geometry_frame`` and ``geometry_fingerprint`` populated.

        Raises:
            ValueError : If the geometry columns do not match ``StoreLayout.geometry_columns``.
        """
        self.geometry_frame = pa_parquet.read_table(self.geometry_path).to_pandas()

        if tuple(self.geometry_frame.columns) != StoreLayout.geometry_columns:
            raise ValueError(f"The store {self.store_directory} has the geometry columns {list(self.geometry_frame.columns)}, expected {list(StoreLayout.geometry_columns)}. A store without raw_channel_index was built from the raw positions before the documented channel mapping, with misplaced sensors and the three face totals as channels; rebuild it with main/build_parquet_store.py.")

        self.geometry_fingerprint = self.fingerprint(self.geometry_frame)
        return self

    @classmethod
    def fingerprint(cls, geometry_frame: pd.DataFrame) -> str:
        """Computes a deterministic SHA-256 fingerprint over the typed canonical geometry columns."""
        table  = ParquetDatasetWriter.geometry_table(geometry_frame)
        digest = hashlib.sha256()

        for name in StoreLayout.geometry_columns:
            column = table.column(name)
            digest.update(name.encode(_StoreFormat.text_encoding))
            if pa.types.is_string(column.type):
                digest.update(_StoreFormat.line_separator.join(column.to_pylist()).encode(_StoreFormat.text_encoding))
            else:
                digest.update(np.ascontiguousarray(column.to_numpy()).tobytes())

        return digest.hexdigest()

    def load_store(self) -> ParquetEventReader:
        """Loads geometry, events, and octant index tables into memory.

        Returns:
            This reader instance with all store tables populated.
        """
        self.load_geometry()
        channel_count = len(self.geometry_frame)

        events_table       = pa_parquet.read_table(self.events_path)
        event_count        = events_table.num_rows
        flat_light         = events_table.column(_StoreColumns.light).combine_chunks().values.to_numpy()
        self.light_matrix  = flat_light.reshape(event_count, channel_count)
        self.event_targets = np.column_stack([
            events_table.column(_StoreColumns.target_x).to_numpy(),
            events_table.column(_StoreColumns.target_y).to_numpy(),
            events_table.column(_StoreColumns.target_z).to_numpy(),
        ])

        self.octant_frame = self._read_octants()
        return self

    def _read_octants(self) -> pd.DataFrame:
        """Reads ``octants.parquet`` after verifying it does not carry legacy per-octant light.

        Returns:
            Octant reflection index DataFrame.

        Raises:
            ValueError : If the octants Parquet schema still contains a ``light`` column.
        """
        schema = pa_parquet.read_schema(self.octants_path)
        if _StoreColumns.light in schema.names:
            raise ValueError(f"{self.octants_path} still carries a per-octant light column from the previous store layout. Rebuild the store with data.build_store=true; octant light is now taken from events.parquet by base_event_id.")

        return pa_parquet.read_table(self.octants_path, columns=list(StoreLayout.octant_columns)).to_pandas()

    def iterate_corrected(self) -> Iterator[tuple[pd.DataFrame, tuple[float, float, float]]]:
        """Yields sensor-frame event DataFrames paired with their 3D vertex target tuples."""
        for event_id in range(len(self.light_matrix)):
            light_vector = self.light_matrix[event_id]
            event_frame  = self._build_event_frame(light_vector, 1, 1, 1)
            target       = tuple(float(value) for value in self.event_targets[event_id])
            yield event_frame, target

    def _build_event_frame(self, light_vector: np.ndarray, sign_x: int, sign_y: int, sign_z: int) -> pd.DataFrame:
        """Assembles one event DataFrame with optionally sign-reflected sensor coordinates."""
        return pd.DataFrame({
            _StoreColumns.bin       : self.geometry_frame[_StoreColumns.bin].values,
            CoordinateAxes.names[0] : self.geometry_frame[CoordinateAxes.names[0]].values * sign_x,
            CoordinateAxes.names[1] : self.geometry_frame[CoordinateAxes.names[1]].values * sign_y,
            CoordinateAxes.names[2] : self.geometry_frame[CoordinateAxes.names[2]].values * sign_z,
            _StoreColumns.ly_amount : light_vector,
        })


__all__ = [
    "ParquetDatasetWriter",
    "ParquetEventReader",
]
