"""End-to-end dataset pipeline coordinating Parquet loading, splitting, normalization, and loaders."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses     import dataclass

import numpy as np
import pandas as pd
from torch_geometric.data   import Data
from torch_geometric.loader import DataLoader as GraphDataLoader

from configuration.data.general      import CoordinateAxes, DatasetConfig, DatasetSplits
from configuration.shared            import IoNames
from pipelines.dataset.augmentation  import Augmentation
from pipelines.dataset.graph         import FeatureSchema, Graph
from pipelines.dataset.graph_dataset import (
    CachedGraphDataset,
    DegreeHistogramEstimator,
    GraphDataset,
    GraphNormalizer,
    SampleColumns,
    StatsEstimator,
)
from pipelines.dataset.normalization import NormalizationStats
from pipelines.dataset.parquet_store import ParquetDatasetWriter, ParquetEventReader
from pipelines.dataset.splitting     import LatticePlanes, PlaneSplitter
from tools.monitoring.logger         import Logger
from tools.runtime.reproducibility   import Reproducibility


@dataclass(frozen=True)
class _SplitKeys:
    """Canonical split dictionary keys matching ``DatasetSplits.names``."""

    train : str = "train"
    val   : str = "val"
    test  : str = "test"


@dataclass(frozen=True)
class _OctantColumns:
    """Column selections read from ``octants.parquet`` during octant expansion."""

    base_event_id  : str             = "base_event_id"
    sign_columns   : tuple[str, ...] = ("sign_x", "sign_y", "sign_z")
    target_columns : tuple[str, ...] = ("target_x", "target_y", "target_z")


@dataclass(frozen=True)
class _StoreGeometryKeys:
    """Metadata keys describing the active Parquet store geometry."""

    fingerprint   : str = "geometry_fingerprint"
    channel_count : str = "channel_count"


@dataclass(frozen=True)
class _ModelOverrideKeys:
    """Model hyperparameter keys populated from the dataset schema and target frame."""

    input_dim        : str = "input_dim"
    edge_dim         : str = "edge_dim"
    graph_dim        : str = "graph_dim"
    clamp_lower      : str = "clamp_lower"
    clamp_upper      : str = "clamp_upper"
    degree_histogram : str = "degree_histogram"


@dataclass(frozen=True)
class _PipelineDefaults:
    """Module-local loader defaults and architecture identifiers."""

    pna_model_name       : str = "pna"
    prefetch_factor      : int = 2
    bound_round_decimals : int = 3


class DatasetPipeline:
    """Orchestrates store loading, lattice splitting, normalization fitting, and DataLoader creation.

    Attributes:
        config               : Full dataset configuration.
        logger               : Logger used for progress, warnings, and split summaries.
        stats                : Fitted or externally supplied ``NormalizationStats``.
        evaluation_mode      : When True, disables training subsampling, octant expansion, and live resampling.
        geometry_positions   : Canonical float32 sensor coordinates with shape ``(C, 3)``.
        geometry_fingerprint : SHA-256 fingerprint of the loaded Parquet geometry table.
        light_matrix         : Raw integer photon counts per base event.
        event_targets        : Base-event sensor-frame vertex coordinates.
        octant_frame         : Octant reflection index DataFrame.
        samples              : Prepared base-event sample table.
        datasets             : Mapping from split name to ``GraphDataset`` or ``CachedGraphDataset``.
        split_base_ids       : Mapping from split name to lists of base event IDs.
        raw_train_graphs     : Temporary unnormalized cached train graphs reused between stats fit and dataset build.
    """

    def __init__(
        self,
        dataset_config  : DatasetConfig,
        logger          : Logger,
        stats           : NormalizationStats | None = None,
        evaluation_mode : bool                      = False,
    ) -> None:
        """Initialize pipeline configuration, logger, optional stats, and empty state.

        Args:
            dataset_config  : Dataset, physics, graph, split, and augmentation settings.
            logger          : Structured logger for dataset build progress.
            stats           : Optional pre-fitted normalization statistics to reuse.
            evaluation_mode : When ``True``, skip fitting new statistics and disable training augmentation.
        """
        self.config          = dataset_config
        self.logger          = logger
        self.stats           = stats
        self.evaluation_mode = evaluation_mode

        self.geometry_positions   : np.ndarray | None                                   = None
        self.geometry_fingerprint : str | None                                          = None
        self.light_matrix         : np.ndarray | None                                   = None
        self.event_targets        : np.ndarray | None                                   = None
        self.octant_frame         : pd.DataFrame | None                                 = None
        self.samples              : np.ndarray | None                                   = None
        self.datasets             : dict[str, GraphDataset | CachedGraphDataset] | None = None
        self.split_base_ids       : dict[str, list[int]] | None                         = None
        self.raw_train_graphs     : list[Data] | None                                   = None

    def _ensure_store(self) -> None:
        """Builds the Parquet store from raw CSV files when missing and ``data.build_store`` is enabled."""
        store_directory = self.config.data.parquet_store_dir
        if (store_directory / IoNames.events_table_file).exists() or not self.config.data.build_store:
            return

        self.logger.section("[Building Parquet Store]")
        store_parent = store_directory.parent
        ParquetDatasetWriter(self.config.data.raw_input_dir, store_parent, worker_count=self.config.data.store_worker_count, logger=self.logger).run()

    def _load_store(self) -> ParquetEventReader:
        """Loads canonical geometry, targets, light matrix, and octants from the Parquet store."""
        reader                    = ParquetEventReader(self.config.data.parquet_store_dir).load_store()
        self.geometry_positions   = reader.geometry_frame[list(self.config.data.position_columns)].values.astype(np.float32)
        self.geometry_fingerprint = reader.geometry_fingerprint
        self.event_targets        = reader.event_targets
        self.light_matrix         = reader.light_matrix
        self.octant_frame         = reader.octant_frame

        self.logger.subsection(f"Store loaded: {len(self.event_targets)} base events | {self.geometry_positions.shape[0]} channels | octant rows {len(self.octant_frame)}")
        return reader

    def _build_samples(self) -> np.ndarray:
        """Builds the unreflected 11-column float32 sample table for all base events."""
        count    = len(self.light_matrix)
        base_ids = np.arange(count, dtype=np.float32)
        ones     = np.ones(count, dtype=np.float32)
        samples  = np.column_stack([base_ids, ones, ones, ones, self.event_targets, base_ids, np.ones((count, len(CoordinateAxes.names)), dtype=np.float32)]).astype(np.float32)

        self.logger.subsection(f"Built {len(samples)} base-event samples")
        return samples

    def refresh_scored(self) -> None:
        """Recomputes per-axis lattice holdout scoring flags on ``self.samples``."""
        scored  = LatticePlanes.scored(self.event_targets, self.config.split)
        indices = self.samples[:, SampleColumns.base_event_id].astype(np.int64)

        self.samples[:, SampleColumns.scored_start : SampleColumns.scored_stop] = scored[indices]

    def prepare_samples(self) -> np.ndarray:
        """Ensures the Parquet store is loaded and base-event samples are built and scored.

        Returns:
            Prepared float32 sample array with shape ``(E, 11)``.
        """
        if self.samples is not None:
            return self.samples

        self._ensure_store()
        self._load_store()
        self.samples = self._build_samples()
        self.refresh_scored()
        return self.samples

    def store_geometry(self) -> dict[str, str | int]:
        """Returns the geometry fingerprint and channel count metadata of the loaded store."""
        return {
            _StoreGeometryKeys.fingerprint   : self.geometry_fingerprint,
            _StoreGeometryKeys.channel_count : int(self.geometry_positions.shape[0]),
        }

    def _split_samples(self, samples: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Splits ``samples`` by held-out lattice planes and records per-split base event IDs."""
        present_base_ids, target_dataframe     = self.base_event_targets(samples)
        train_rows, validation_rows, test_rows = PlaneSplitter(self.logger, self.config.split).split(target_dataframe.to_numpy(dtype=np.float32))

        self.split_base_ids = {
            _SplitKeys.train : present_base_ids[train_rows].tolist(),
            _SplitKeys.val   : present_base_ids[validation_rows].tolist(),
            _SplitKeys.test  : present_base_ids[test_rows].tolist(),
        }
        return self._partition_by_base_ids(samples, self.split_base_ids)

    def base_event_targets(self, samples: np.ndarray) -> tuple[np.ndarray, pd.DataFrame]:
        """Returns sorted unique base event IDs in ``samples`` and their canonical target DataFrame."""
        present_base_ids  = np.unique(samples[:, SampleColumns.base_event_id].astype(np.int64))
        canonical_targets = self.event_targets[present_base_ids]
        target_dataframe  = pd.DataFrame(canonical_targets, columns=list(self.config.data.coordinate_columns))
        return present_base_ids, target_dataframe

    def _partition_by_base_ids(self, samples: np.ndarray, split_base_ids: Mapping[str, Sequence[int]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Partitions ``samples`` into train, validation, and test arrays by base event ID membership."""
        sample_base_ids = samples[:, SampleColumns.base_event_id].astype(np.int64)
        train_ids       = set(split_base_ids[_SplitKeys.train])
        validation_ids  = set(split_base_ids[_SplitKeys.val])
        test_ids        = set(split_base_ids[_SplitKeys.test])

        train_mask      = np.fromiter((base_id in train_ids      for base_id in sample_base_ids), dtype=bool, count=len(sample_base_ids))
        validation_mask = np.fromiter((base_id in validation_ids for base_id in sample_base_ids), dtype=bool, count=len(sample_base_ids))
        test_mask       = np.fromiter((base_id in test_ids       for base_id in sample_base_ids), dtype=bool, count=len(sample_base_ids))

        return samples[train_mask], samples[validation_mask], samples[test_mask]

    def _subsample(self, samples: np.ndarray) -> np.ndarray:
        """Deterministically subsamples base training rows when ``data.subset_fraction`` is in ``(0, 1)``."""
        subset_fraction = self.config.data.subset_fraction
        if not (0.0 < subset_fraction < 1.0):
            return samples

        generator = np.random.default_rng(self.config.split.random_state)
        selection = np.sort(generator.choice(len(samples), size=max(1, int(len(samples) * subset_fraction)), replace=False))
        return samples[selection]

    def _octant_expand(self, base_samples: np.ndarray) -> np.ndarray:
        """Expands selected training base events into all deduplicated detector octant reflections."""
        present_ids = set(base_samples[:, SampleColumns.base_event_id].astype(np.int64).tolist())
        member_mask = self.octant_frame[_OctantColumns.base_event_id].isin(present_ids).values
        member_rows = self.octant_frame.loc[member_mask]

        light_index = np.nonzero(member_mask)[0].astype(np.float32)
        signs       = member_rows[list(_OctantColumns.sign_columns)].values.astype(np.float32)
        targets     = member_rows[list(_OctantColumns.target_columns)].values.astype(np.float32)
        base_ids    = member_rows[_OctantColumns.base_event_id].values.astype(np.float32)
        return np.column_stack([light_index, signs, targets, base_ids, np.ones((len(member_rows), len(CoordinateAxes.names)), dtype=np.float32)]).astype(np.float32)

    def _warn_on_budget_cuts(self, available_count: int, selected_count: int, row_count: int) -> None:
        """Logs warnings when subsampling drops training events or octant expansion multiplies epoch cost."""
        if selected_count < available_count:
            self.logger.warning(f"subset_fraction={self.config.data.subset_fraction} drops {available_count - selected_count} of {available_count} training base events; the persisted split records only the {selected_count} retained events, so any comparison against a full-budget run (the tabular baseline included) is not like for like.")

        if self.config.data.augment_octants:
            self.logger.warning(f"augment_octants multiplies the epoch cost {row_count / max(selected_count, 1):.1f}x. All octants of a base event share its frozen photon draw, so the mirrors add pose coverage in octants that val and test never visit, not photon-noise diversity.")

    def _record_train_base_ids(self, train_samples: np.ndarray) -> None:
        """Updates recorded training base event IDs after subsampling and expansion."""
        if self.split_base_ids is None:
            return
        self.split_base_ids[_SplitKeys.train] = np.unique(train_samples[:, SampleColumns.base_event_id].astype(np.int64)).tolist()

    def _prepare_train_samples(self, train_base_samples: np.ndarray) -> np.ndarray:
        """Applies training-only subsampling and octant reflection expansion."""
        if self.evaluation_mode:
            return train_base_samples

        selected_base_samples = self._subsample(train_base_samples)
        train_samples         = self._octant_expand(selected_base_samples) if self.config.data.augment_octants else selected_base_samples

        self._warn_on_budget_cuts(len(train_base_samples), len(selected_base_samples), len(train_samples))
        self._record_train_base_ids(train_samples)
        self.logger.subsection(f"Train samples: {len(train_samples)} rows from {len(selected_base_samples)} base events (octants={self.config.data.augment_octants}, subset_fraction={self.config.data.subset_fraction})")
        return train_samples

    def _fit_stats(self, train_samples: np.ndarray, split_names: Sequence[str]) -> None:
        """Fit normalization statistics on clean training graphs unless supplied by the caller.

        Args:
            train_samples : Training split rows from the flat sample matrix.
            split_names   : Names of splits requested for the current pipeline run.
        """
        if self.stats is not None:
            self.logger.subsection("Normalization stats reused from caller (skipping fit)")
            return

        clean_train_dataset = self._make_dataset(train_samples, augmentation=None, stats=None)
        reusable            = _SplitKeys.train in split_names and self._augmentation() is None

        if reusable:
            self.raw_train_graphs = CachedGraphDataset(clean_train_dataset, self.logger).graphs
            stats_source          = self.raw_train_graphs
        else:
            stats_source = clean_train_dataset

        self.stats = StatsEstimator(stats_source, self.config.data.stats_sample_size, self.logger, self.config).fit()

    def _build_datasets(self, train_samples: np.ndarray, validation_samples: np.ndarray, test_samples: np.ndarray, split_names: Sequence[str]) -> None:
        """Construct cached or live ``GraphDataset`` objects for all requested splits.

        Args:
            train_samples      : Sample rows assigned to training.
            validation_samples : Sample rows assigned to validation.
            test_samples       : Sample rows assigned to testing.
            split_names        : Split names to materialize in ``self.datasets``.
        """
        augmentation = self._augmentation()
        live_train   = augmentation is not None and not self.evaluation_mode

        self.logger.kv_table({
            "Train samples" : len(train_samples),
            "Val samples"   : len(validation_samples),
            "Test samples"  : len(test_samples),
            "Built splits"  : ", ".join(split_names),
            "Augmentation"  : "every split" if augmentation is not None else "off",
            "Train caching" : "live (resampled per epoch)" if live_train else "cached",
        }, title="Dataset Splits")

        self.datasets = {}
        if _SplitKeys.train in split_names:
            self.datasets[_SplitKeys.train] = self._train_dataset(train_samples, augmentation)
        if _SplitKeys.val in split_names:
            self.datasets[_SplitKeys.val] = CachedGraphDataset(self._make_dataset(validation_samples, augmentation, self.stats), self.logger)
        if _SplitKeys.test in split_names:
            self.datasets[_SplitKeys.test] = CachedGraphDataset(self._make_dataset(test_samples, augmentation, self.stats), self.logger)

    def _train_dataset(self, train_samples: np.ndarray, augmentation: Augmentation | None) -> GraphDataset | CachedGraphDataset:
        """Builds the training dataset, reusing materialized unnormalized graphs when available."""
        if self.raw_train_graphs is not None:
            base_dataset          = self._make_dataset(train_samples, None, self.stats)
            normalized_graphs     = GraphNormalizer(self.stats).apply_all(self.raw_train_graphs)
            self.raw_train_graphs = None
            return CachedGraphDataset(base_dataset, self.logger, graphs=normalized_graphs)

        dataset = self._make_dataset(train_samples, augmentation, self.stats)
        if augmentation is not None and not self.evaluation_mode:
            return dataset
        return CachedGraphDataset(dataset, self.logger)

    def _make_dataset(self, samples: np.ndarray, augmentation: Augmentation | None, stats: NormalizationStats | None) -> GraphDataset:
        """Instantiates an uncached ``GraphDataset`` for a sample array."""
        graph_builder = Graph(self.config)
        return GraphDataset(samples, self.geometry_positions, self.light_matrix, graph_builder, self.config.physics, augmentation=augmentation, stats=stats)

    def _augmentation(self) -> Augmentation | None:
        """Returns the configured ``Augmentation`` instance when enabled, else ``None``."""
        augmentation = Augmentation(self.config.augmentation)
        return augmentation if augmentation.active else None

    @staticmethod
    def _split_loader(
        dataset            : GraphDataset | CachedGraphDataset,
        batch_size         : int,
        shuffle            : bool,
        num_workers        : int,
        pin_memory         : bool,
        persistent_workers : bool,
        prefetch_factor    : int,
        seed               : int,
        logger             : Logger | None,
        split_name         : str,
    ) -> GraphDataLoader:
        """Constructs one reproducible PyTorch Geometric ``DataLoader`` for a split."""
        workers        = DatasetPipeline._split_workers(dataset, num_workers, logger, split_name)
        persistent     = persistent_workers and workers > 0
        worker_options = {"prefetch_factor": prefetch_factor, "worker_init_fn": Reproducibility.worker_init(seed)} if workers > 0 else {}
        shuffle_option = {"generator": Reproducibility.generator(seed)} if shuffle else {}

        return GraphDataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers, pin_memory=pin_memory, persistent_workers=persistent, **shuffle_option, **worker_options)

    @staticmethod
    def _split_workers(dataset: GraphDataset | CachedGraphDataset, num_workers: int, logger: Logger | None, split_name: str) -> int:
        """Overrides worker count to 0 for RAM-cached datasets to prevent copy-on-write memory blowup."""
        if num_workers == 0 or not isinstance(dataset, CachedGraphDataset):
            return num_workers

        if logger is not None:
            logger.warning(f"{split_name} split is already materialised in RAM, so num_workers={num_workers} is overridden to 0: forked workers copy the {len(dataset)} cached graphs page by page as they walk them and the host runs out of memory long before the GPU does.")
        return 0

    @staticmethod
    def build_loaders(
        datasets           : Mapping[str, GraphDataset | CachedGraphDataset],
        batch_size         : int,
        num_workers        : int           = 0,
        pin_memory         : bool          = False,
        persistent_workers : bool          = False,
        prefetch_factor    : int           = _PipelineDefaults.prefetch_factor,
        seed               : int           = 0,
        logger             : Logger | None = None,
    ) -> tuple[GraphDataLoader, GraphDataLoader, GraphDataLoader]:
        """Builds train, validation, and test PyTorch Geometric data loaders.

        Args:
            datasets           : Mapping containing ``train``, ``val``, and ``test`` datasets.
            batch_size         : Mini-batch size for every loader.
            num_workers        : Requested worker processes for uncached datasets.
            pin_memory         : Whether to pin host memory for faster GPU transfers.
            persistent_workers : Whether to keep worker processes alive across epochs.
            prefetch_factor    : Batches prefetched per worker when ``num_workers > 0``.
            seed               : Reproducibility seed for shuffling and worker RNG initialization.
            logger             : Optional logger for worker override warnings.

        Returns:
            Tuple ``(train_loader, val_loader, test_loader)``.
        """
        train_loader = DatasetPipeline._split_loader(datasets[_SplitKeys.train], batch_size, True,  num_workers, pin_memory, persistent_workers, prefetch_factor, seed, logger, _SplitKeys.train)
        val_loader   = DatasetPipeline._split_loader(datasets[_SplitKeys.val],   batch_size, False, num_workers, pin_memory, persistent_workers, prefetch_factor, seed, logger, _SplitKeys.val)
        test_loader  = DatasetPipeline._split_loader(datasets[_SplitKeys.test],  batch_size, False, num_workers, pin_memory, persistent_workers, prefetch_factor, seed, logger, _SplitKeys.test)
        return train_loader, val_loader, test_loader

    def inject_model_overrides(self, model_overrides: Mapping[str, object]) -> dict[str, object]:
        """Merges inferred tensor dimensions and normalized clamp bounds into ``model_overrides``."""
        node_dimension, edge_dimension, graph_dimension = FeatureSchema(self.config).dimensions()
        clamp_lower, clamp_upper                        = self._normalized_detector_bounds()

        return {
            **model_overrides,
            _ModelOverrideKeys.input_dim   : node_dimension,
            _ModelOverrideKeys.edge_dim    : edge_dimension,
            _ModelOverrideKeys.graph_dim   : graph_dimension,
            _ModelOverrideKeys.clamp_lower : clamp_lower,
            _ModelOverrideKeys.clamp_upper : clamp_upper,
        }

    def _normalized_detector_bounds(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Maps the physical detector half-extent envelope into the normalized target frame.

        Returns:
            Tuple ``(lower_bounds, upper_bounds)`` in normalized target coordinates.

        Raises:
            ValueError : If ``data.detector_half_extent`` axis count disagrees with the target frame.
        """
        half_extent = np.asarray(self.config.data.detector_half_extent, dtype=np.float64)
        center      = np.asarray(self.stats.target.center, dtype=np.float64)
        scale       = np.asarray(self.stats.target.scale,  dtype=np.float64)

        if half_extent.shape != center.shape:
            raise ValueError(f"data.detector_half_extent carries {half_extent.size} axes but the target frame carries {center.size}. Give one physical half extent (m) per predicted coordinate.")

        lower = (-half_extent - center) / scale
        upper = ( half_extent - center) / scale

        decimals = _PipelineDefaults.bound_round_decimals
        self.logger.subsection(f"Output clamp envelope: +-{tuple(float(value) for value in half_extent)} m maps to [{lower.round(decimals).tolist()}, {upper.round(decimals).tolist()}] in the normalized target frame")
        return tuple(lower.tolist()), tuple(upper.tolist())

    def pna_degree_histogram(self, model_name: str, dataset: GraphDataset | CachedGraphDataset) -> tuple[int, ...] | None:
        """Estimates the in-degree histogram when ``model_name`` is PNA, else returns ``None``."""
        if model_name != _PipelineDefaults.pna_model_name:
            return None
        return DegreeHistogramEstimator(dataset, self.config.data.stats_sample_size, self.logger).fit()

    def resolve_model_overrides(
        self,
        model_name      : str,
        model_overrides : Mapping[str, object],
        train_dataset   : GraphDataset | CachedGraphDataset,
    ) -> dict[str, object]:
        """Populates feature dimensions, detector clamp bounds, and PNA degree histogram overrides.

        Args:
            model_name      : Architecture registry key.
            model_overrides : Caller-provided architecture override mapping.
            train_dataset   : Training graph dataset used when estimating the PNA degree histogram.

        Returns:
            Complete model override dictionary ready for model instantiation.
        """
        overrides        = self.inject_model_overrides(model_overrides)
        degree_histogram = self.pna_degree_histogram(model_name, train_dataset)

        if degree_histogram is None:
            return overrides

        return {**overrides, _ModelOverrideKeys.degree_histogram: degree_histogram}

    def base_ids_for_indices(
        self,
        train_indices      : np.ndarray | Sequence[int],
        validation_indices : np.ndarray | Sequence[int],
        test_indices       : np.ndarray | Sequence[int],
    ) -> dict[str, list[int]]:
        """Resolves unique base event IDs corresponding to sample index arrays for each split."""
        sample_base_ids = self.samples[:, SampleColumns.base_event_id].astype(np.int64)
        return {
            _SplitKeys.train : np.unique(sample_base_ids[train_indices]).tolist(),
            _SplitKeys.val   : np.unique(sample_base_ids[validation_indices]).tolist(),
            _SplitKeys.test  : np.unique(sample_base_ids[test_indices]).tolist(),
        }

    @staticmethod
    def validate_split_names(split_names: Sequence[str]) -> tuple[str, ...]:
        """Validates requested split names against ``DatasetSplits.names``.

        Args:
            split_names : Sequence of requested dataset split names.

        Returns:
            Tuple of validated split names preserving caller order.

        Raises:
            KeyError : If any requested split name is not in ``DatasetSplits.names``.
        """
        unknown = tuple(name for name in split_names if name not in DatasetSplits.names)
        if unknown:
            raise KeyError(f"Unknown split name(s) {unknown}. Expected any of {DatasetSplits.names}.")
        return tuple(split_names)

    def run_with_indices(
        self,
        train_indices      : np.ndarray | Sequence[int],
        validation_indices : np.ndarray | Sequence[int],
        test_indices       : np.ndarray | Sequence[int],
    ) -> tuple[dict[str, GraphDataset | CachedGraphDataset], NormalizationStats]:
        """Builds fold datasets and fits fresh normalization statistics from explicit sample indices.

        Args:
            train_indices      : Sample row indices assigned to training.
            validation_indices : Sample row indices assigned to validation.
            test_indices       : Sample row indices assigned to testing.

        Returns:
            Tuple ``(datasets, stats)`` for the requested fold split.
        """
        self.logger.section("[Dataset Pipeline | Fold]")
        self.prepare_samples()
        self.refresh_scored()

        train_base         = self.samples[train_indices]
        validation_samples = self.samples[validation_indices]
        test_samples       = self.samples[test_indices]

        self.stats          = None
        self.split_base_ids = self.base_ids_for_indices(train_indices, validation_indices, test_indices)

        train_samples = self._prepare_train_samples(train_base)
        self._fit_stats(train_samples, DatasetSplits.names)
        self._build_datasets(train_samples, validation_samples, test_samples, DatasetSplits.names)
        return self.datasets, self.stats

    def _validate_split_base_ids(self, split_base_ids: Mapping[str, Sequence[int]]) -> None:
        """Verifies persisted split base IDs are disjoint, non-empty, and consistent with ``config.split``.

        Args:
            split_base_ids : Mapping from split name to base event IDs.

        Raises:
            ValueError : If splits overlap, val/test is empty, or IDs disagree with the active split masks.
        """
        masks          = LatticePlanes.masks(self.event_targets, self.config.split)
        expected_train = set(np.flatnonzero(masks.train).tolist())
        expected_val   = set(np.flatnonzero(masks.val).tolist())
        expected_test  = set(np.flatnonzero(masks.test).tolist())

        train_ids = set(split_base_ids[_SplitKeys.train])
        val_ids   = set(split_base_ids[_SplitKeys.val])
        test_ids  = set(split_base_ids[_SplitKeys.test])

        if (train_ids & val_ids) or (train_ids & test_ids) or (val_ids & test_ids):
            raise ValueError("Persisted split_base_ids are not pairwise disjoint across train, val, and test.")
        if not val_ids or not test_ids:
            raise ValueError("Persisted split_base_ids must contain non-empty val and test splits.")
        if not (train_ids <= expected_train and val_ids <= expected_val and test_ids <= expected_test):
            raise ValueError("Persisted split_base_ids do not match the expected masks for the active split configuration.")

    def run_with_base_ids(
        self,
        split_base_ids : Mapping[str, Sequence[int]],
        split_names    : Sequence[str] | None = None,
    ) -> tuple[dict[str, GraphDataset | CachedGraphDataset], NormalizationStats]:
        """Rebuilds selected dataset splits from a persisted base-event split mapping.

        Args:
            split_base_ids : Persisted mapping from split name to base event IDs.
            split_names    : Optional subset of splits to materialize; defaults to all splits.

        Returns:
            Tuple ``(datasets, stats)`` containing the requested splits and active normalizer stats.
        """
        self.logger.section("[Dataset Pipeline | Persisted Split]")
        self.prepare_samples()
        self._validate_split_base_ids(split_base_ids)

        requested           = self.validate_split_names(split_names) if split_names is not None else DatasetSplits.names
        self.split_base_ids = {name: list(ids) for name, ids in split_base_ids.items()}

        train_base, validation_samples, test_samples = self._partition_by_base_ids(self.samples, split_base_ids)
        train_samples                                = self._prepare_train_samples(train_base)
        self._fit_stats(train_samples, requested)
        self._build_datasets(train_samples, validation_samples, test_samples, requested)
        return self.datasets, self.stats

    def build_evaluation_split(self, split_base_ids: Mapping[str, Sequence[int]], split_name: str) -> CachedGraphDataset:
        """Builds one cached evaluation split reusing externally supplied normalization statistics.

        Args:
            split_base_ids : Persisted mapping from split name to base event IDs.
            split_name     : Name of the split to build.

        Returns:
            Cached ``CachedGraphDataset`` for the requested split.

        Raises:
            ValueError : If ``self.stats`` was not provided at pipeline construction.
        """
        if self.stats is None:
            raise ValueError("build_evaluation_split requires normalization stats supplied to the pipeline; physics-only re-evaluation must reuse the training-split statistics.")

        self.prepare_samples()
        self._validate_split_base_ids(split_base_ids)

        partitions    = dict(zip(DatasetSplits.names, self._partition_by_base_ids(self.samples, split_base_ids)))
        split_samples = partitions[split_name]
        split_dataset = self._make_dataset(split_samples, self._augmentation(), self.stats)
        return CachedGraphDataset(split_dataset, self.logger)

    def run_split_samples(self) -> dict[str, np.ndarray]:
        """Prepares and splits raw sample arrays without constructing PyTorch graph datasets."""
        self.logger.section("[Dataset Pipeline | Split Samples]")
        self.prepare_samples()

        train_base, validation_samples, test_samples = self._split_samples(self.samples)
        train_samples                                = self._prepare_train_samples(train_base)
        return {_SplitKeys.train: train_samples, _SplitKeys.val: validation_samples, _SplitKeys.test: test_samples}

    def run(self) -> tuple[dict[str, GraphDataset | CachedGraphDataset], NormalizationStats]:
        """Runs the full dataset pipeline to produce split datasets and fitted normalization stats.

        Returns:
            Tuple ``(datasets, stats)`` with ``train``, ``val``, and ``test`` datasets.
        """
        self.logger.section("[Dataset Pipeline]")
        self.prepare_samples()

        train_base, validation_samples, test_samples = self._split_samples(self.samples)
        train_samples                                = self._prepare_train_samples(train_base)
        self._fit_stats(train_samples, DatasetSplits.names)
        self._build_datasets(train_samples, validation_samples, test_samples, DatasetSplits.names)
        return self.datasets, self.stats
