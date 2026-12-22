"""Documented APEX module geometry, coordinate transforms, and raw bin-to-channel mapping."""

from __future__ import annotations

from dataclasses import dataclass

import numpy  as np
import pandas as pd

from configuration.data.general import ApexModuleGeometry, ChannelBins, ChannelMappingChecks, CoordinateAxes
from tools.monitoring.logger    import Logger


@dataclass(frozen=True)
class _DetectorTableSchema:
    """Column names and pairing constants used by module and channel tables."""

    block             : str = "block"
    module_index      : str = "module_index"
    face              : str = "face"
    bin               : str = "bin"
    channel_index     : str = "channel_index"
    raw_channel_index : str = "raw_channel_index"
    faces_per_pair    : int = 2


class CoordinateTransform:
    """Maps simulation coordinates from the file-name frame into the sensor frame."""

    def apply_to_target(self, target_x: float, target_y: float, target_z: float) -> tuple[float, float, float]:
        """Transforms a single vertex coordinate triple into the sensor frame.

        Args:
            target_x : Vertex x coordinate in the simulation frame.
            target_y : Vertex y coordinate in the simulation frame.
            target_z : Vertex z coordinate in the simulation frame.

        Returns:
            Sensor-frame ``(x, y, z)`` coordinate tuple.
        """
        sensor_x = target_y
        sensor_y = -target_x
        sensor_z = target_z
        return sensor_x, sensor_y, sensor_z

    def apply_to_positions(self, positions: np.ndarray) -> np.ndarray:
        """Transforms an ``(N, 3)`` array of simulation positions into the sensor frame."""
        positions = np.asarray(positions, dtype=np.float64)
        return np.column_stack([positions[:, 1], -positions[:, 0], positions[:, 2]])


class ApexModuleLayout:
    """Constructs the documented wall and endcap module coordinate tables.

    Attributes:
        transform : Coordinate transform mapping simulation coordinates to sensor coordinates.
    """

    def __init__(self) -> None:
        """Initializes the layout builder with the sensor-frame coordinate transform."""
        self.transform = CoordinateTransform()

    def wall_block(self) -> pd.DataFrame:
        """Builds the sensor-frame table for all documented wall modules."""
        modules = np.arange(ApexModuleGeometry.wall_modules, dtype=np.int64)
        rings   = modules // ApexModuleGeometry.batch_size
        slots   = modules % ApexModuleGeometry.batch_size
        second  = slots % _DetectorTableSchema.faces_per_pair

        simulation = np.column_stack([
            np.where(second == 0, ApexModuleGeometry.wall_side, -ApexModuleGeometry.wall_side),
            self.drift(slots // _DetectorTableSchema.faces_per_pair),
            ApexModuleGeometry.wall_first_z + ApexModuleGeometry.wall_ring_pitch * rings,
        ])
        return self._block_frame(ApexModuleGeometry.blocks[0], modules, np.asarray(ApexModuleGeometry.wall_faces, dtype=object)[second], simulation)

    def endcap_block(self) -> pd.DataFrame:
        """Builds the sensor-frame table for all documented endcap modules."""
        modules = np.arange(ApexModuleGeometry.endcap_modules, dtype=np.int64)
        rows    = modules // ApexModuleGeometry.batch_size
        slots   = modules % ApexModuleGeometry.batch_size
        second  = slots % _DetectorTableSchema.faces_per_pair

        simulation = np.column_stack([
            ApexModuleGeometry.endcap_first_row + ApexModuleGeometry.endcap_row_pitch * rows,
            self.drift(slots // _DetectorTableSchema.faces_per_pair),
            np.where(second == 0, ApexModuleGeometry.endcap_face, -ApexModuleGeometry.endcap_face),
        ])
        return self._block_frame(ApexModuleGeometry.blocks[1], modules, np.asarray(ApexModuleGeometry.endcap_faces, dtype=object)[second], simulation)

    def drift(self, pair_slots: np.ndarray) -> np.ndarray:
        """Computes signed drift coordinates for module pair slots across both drift volumes.

        Args:
            pair_slots : Integer pair-slot indices within a module batch.

        Returns:
            Drift-axis coordinates in metres for each pair slot.
        """
        pair_slots = np.asarray(pair_slots, dtype=np.int64)
        lower      = -ApexModuleGeometry.drift_edge + ApexModuleGeometry.drift_pitch * pair_slots
        upper      = ApexModuleGeometry.drift_edge - ApexModuleGeometry.drift_pitch * (pair_slots - ApexModuleGeometry.half_slots)
        return np.where(pair_slots < ApexModuleGeometry.half_slots, lower, upper)

    def _block_frame(self, block: str, modules: np.ndarray, faces: np.ndarray, simulation: np.ndarray) -> pd.DataFrame:
        """Assembles a sensor-frame module DataFrame for one detector block."""
        sensor = self.transform.apply_to_positions(simulation)
        return pd.DataFrame({
            _DetectorTableSchema.block        : np.full(modules.shape[0], block, dtype=object),
            _DetectorTableSchema.module_index : modules,
            _DetectorTableSchema.face         : faces,
            CoordinateAxes.names[0]           : sensor[:, 0],
            CoordinateAxes.names[1]           : sensor[:, 1],
            CoordinateAxes.names[2]           : sensor[:, 2],
        })

    def module_table(self) -> pd.DataFrame:
        """Returns the concatenated wall and endcap module layout table."""
        return pd.concat([self.wall_block(), self.endcap_block()], ignore_index=True)


class RawBinMapping:
    """Maps raw histogram bin numbers onto detector blocks and module indices."""

    def raw_bins(self) -> np.ndarray:
        """Returns the sorted array of all expected raw histogram bin indices."""
        first = ChannelBins.lead_bin
        last  = ChannelBins.face_total_bins[-1]
        every = np.arange(first, last + 1, dtype=np.int64)
        return every[~np.isin(every, ChannelBins.absent_bins)]

    def assign(self, bins: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Assigns each raw bin number to its detector block and zero-based module index.

        Args:
            bins : One-dimensional array of raw histogram bin indices.

        Returns:
            Tuple ``(blocks, modules)`` of block names and integer module indices.

        Raises:
            ValueError : If any raw bin falls outside the documented module and face-total numbering.
        """
        bins    = np.asarray(bins, dtype=np.int64)
        blocks  = np.full(bins.shape[0], "", dtype=object)
        modules = np.full(bins.shape[0], -1, dtype=np.int64)

        on_wall   = (bins >= ChannelBins.wall_bins[0]) & (bins <= ChannelBins.wall_bins[1])
        on_endcap = (bins >= ChannelBins.endcap_bins[0]) & (bins <= ChannelBins.endcap_bins[1])
        lead      = bins == ChannelBins.lead_bin
        total     = np.isin(bins, ChannelBins.face_total_bins)

        blocks[on_wall | lead] = ApexModuleGeometry.blocks[0]
        blocks[on_endcap]      = ApexModuleGeometry.blocks[1]
        blocks[total]          = ChannelBins.face_total_block
        modules[on_wall]       = bins[on_wall] - ChannelBins.wall_offset
        modules[on_endcap]     = bins[on_endcap] - ChannelBins.endcap_offset
        modules[lead]          = ChannelBins.lead_module

        unknown = blocks == ""
        if unknown.any():
            raise ValueError(f"Raw bins {bins[unknown][:ChannelMappingChecks.listed_bins].tolist()} belong to no module block of the documented mapping.")

        return blocks, modules


class ChannelMapping:
    """Validates raw detector tables and resolves each kept channel to its documented position.

    Attributes:
        logger      : Logger used to report mapping summaries.
        layout      : Documented APEX module layout generator.
        bin_mapping : Raw histogram bin-to-module mapper.
    """

    def __init__(self, logger: Logger) -> None:
        """Initializes the channel mapping validator and layout builders."""
        self.logger      = logger
        self.layout      = ApexModuleLayout()
        self.bin_mapping = RawBinMapping()

    def _raw_bins(self, raw_frame: pd.DataFrame) -> np.ndarray:
        """Extracts and validates the integer raw histogram bin column.

        Args:
            raw_frame : Raw event table containing the ``bin`` column.

        Returns:
            Validated integer array of raw bin numbers.

        Raises:
            ValueError : If bins are non-integer or do not match the expected bin set.
        """
        values = raw_frame[_DetectorTableSchema.bin].to_numpy(dtype=np.float64)
        if not np.all(np.mod(values, 1.0) == 0.0):
            raise ValueError("The raw bin column holds non-integer values; the mapping reads integer histogram bins.")

        bins     = values.astype(np.int64)
        expected = self.bin_mapping.raw_bins()
        if bins.shape != expected.shape or not np.array_equal(np.sort(bins), expected):
            missing = np.setdiff1d(expected, bins)
            extra   = np.setdiff1d(bins, expected)
            raise ValueError(f"The raw bins are not exactly 12, 13, 15..5772 and 5774..6925: {bins.shape[0]} bins, missing {missing[:ChannelMappingChecks.listed_bins].tolist()}, unexpected {extra[:ChannelMappingChecks.listed_bins].tolist()}.")

        return bins

    def _check_position_sets(self, raw_frame: pd.DataFrame, modules: pd.DataFrame) -> None:
        """Verifies that raw positions match the documented module coordinate set up to ordering.

        Args:
            raw_frame : Raw event table containing sensor coordinates.
            modules   : Documented module layout table.

        Raises:
            ValueError : If counts differ or maximum coordinate discrepancy exceeds tolerance.
        """
        axes       = list(CoordinateAxes.names)
        raw        = self._sorted_positions(raw_frame[axes].to_numpy(dtype=np.float64))
        documented = self._sorted_positions(modules[axes].to_numpy(dtype=np.float64))

        if raw.shape != documented.shape:
            raise ValueError(f"The raw files hold {raw.shape[0]} positions and the document {documented.shape[0]} modules; the layouts must match one to one.")

        deviation = float(np.abs(raw - documented).max())
        if deviation > ChannelMappingChecks.position_tolerance:
            raise ValueError(f"The set of raw positions differs from the set of documented module positions by up to {deviation:.3e} m; the raw files do not hold the documented layout.")

    def _sorted_positions(self, positions: np.ndarray) -> np.ndarray:
        """Sorts 3D coordinates lexicographically after rounding to comparison precision."""
        rounded = np.round(positions, ChannelMappingChecks.position_decimals)
        return positions[np.lexsort((rounded[:, 2], rounded[:, 1], rounded[:, 0]))]

    def _map_channels(self, bins: np.ndarray, modules: pd.DataFrame) -> pd.DataFrame:
        """Drop face-total bins and attach documented positions to every kept channel.

        Args:
            bins    : One-dimensional integer array of raw bin identifiers from the CSV file.
            modules : Canonical APEX module coordinate table indexed by block and module index.

        Returns:
            DataFrame describing every active channel with documented 3D coordinates.
        """
        blocks, module_indices = self.bin_mapping.assign(bins)
        kept_rows              = np.flatnonzero(blocks != ChannelBins.face_total_block)

        lookup  = modules.set_index([_DetectorTableSchema.block, _DetectorTableSchema.module_index])
        located = lookup.loc[list(zip(blocks[kept_rows], module_indices[kept_rows]))]

        return pd.DataFrame({
            _DetectorTableSchema.channel_index     : np.arange(kept_rows.shape[0], dtype=np.int32),
            _DetectorTableSchema.raw_channel_index : kept_rows.astype(np.int32),
            _DetectorTableSchema.bin               : bins[kept_rows].astype(np.int32),
            _DetectorTableSchema.module_index      : module_indices[kept_rows].astype(np.int32),
            _DetectorTableSchema.face              : located[_DetectorTableSchema.face].to_numpy(dtype=object),
            CoordinateAxes.names[0]                : located[CoordinateAxes.names[0]].to_numpy(dtype=np.float64),
            CoordinateAxes.names[1]                : located[CoordinateAxes.names[1]].to_numpy(dtype=np.float64),
            CoordinateAxes.names[2]                : located[CoordinateAxes.names[2]].to_numpy(dtype=np.float64),
        })

    def _check_channels(self, geometry: pd.DataFrame, modules: pd.DataFrame) -> None:
        """Verifies kept channel count, uniqueness of positions, and expected empty modules.

        Args:
            geometry : Mapped canonical channel table.
            modules  : Documented module layout table.

        Raises:
            ValueError : If channel count, distinct position count, or empty modules disagree with expectations.
        """
        if len(geometry) != ChannelMappingChecks.channel_count:
            raise ValueError(f"The mapping keeps {len(geometry)} channels, expected {ChannelMappingChecks.channel_count}.")

        rounded  = np.round(geometry[list(CoordinateAxes.names)].to_numpy(dtype=np.float64), ChannelMappingChecks.position_decimals)
        distinct = np.unique(rounded, axis=0).shape[0]
        if distinct != ChannelMappingChecks.channel_count:
            raise ValueError(f"The {ChannelMappingChecks.channel_count} kept channels sit at only {distinct} distinct positions.")

        wall_block, endcap_block = ApexModuleGeometry.blocks
        on_wall                  = geometry[_DetectorTableSchema.face].isin(ApexModuleGeometry.wall_faces).to_numpy()
        wall_modules             = modules.loc[modules[_DetectorTableSchema.block] == wall_block, _DetectorTableSchema.module_index].to_numpy()
        endcap_modules           = modules.loc[modules[_DetectorTableSchema.block] == endcap_block, _DetectorTableSchema.module_index].to_numpy()

        empty_wall   = np.setdiff1d(wall_modules, geometry.loc[on_wall, _DetectorTableSchema.module_index].to_numpy()).tolist()
        empty_endcap = np.setdiff1d(endcap_modules, geometry.loc[~on_wall, _DetectorTableSchema.module_index].to_numpy()).tolist()
        if empty_wall != list(ChannelBins.empty_wall_modules) or empty_endcap != list(ChannelBins.empty_endcap_modules):
            raise ValueError(f"The modules without a channel are wall {empty_wall} and endcap {empty_endcap}, expected wall {list(ChannelBins.empty_wall_modules)} and endcap {list(ChannelBins.empty_endcap_modules)}.")

    def build(self, raw_frame: pd.DataFrame) -> pd.DataFrame:
        """Validates a raw detector layout table and builds the canonical channel geometry.

        Args:
            raw_frame : Raw event DataFrame containing ``bin``, ``x``, ``y``, and ``z`` columns.

        Returns:
            Validated canonical channel geometry DataFrame.
        """
        modules = self.layout.module_table()
        bins    = self._raw_bins(raw_frame)

        self._check_position_sets(raw_frame, modules)
        geometry = self._map_channels(bins, modules)
        self._check_channels(geometry, modules)

        self.logger.subsection(f"Documented channel mapping: {len(raw_frame)} raw bins to {len(geometry)} channels; face totals {list(ChannelBins.face_total_bins)} removed; empty modules wall {list(ChannelBins.empty_wall_modules)}, endcap {list(ChannelBins.empty_endcap_modules)}")
        return geometry


__all__ = [
    "CoordinateTransform",
    "ApexModuleLayout",
    "RawBinMapping",
    "ChannelMapping",
]
