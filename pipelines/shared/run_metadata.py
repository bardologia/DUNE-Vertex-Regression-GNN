"""Run directory layout, lightweight probe contexts, and training metadata persistence."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses     import dataclass
from datetime        import datetime
from pathlib         import Path

from torch.utils.tensorboard import SummaryWriter

from configuration.shared           import IoNames
from configuration.training.general import TrainingConfig
from tools.monitoring.logger        import Logger
from tools.monitoring.tracker       import NullTracker, Tracker
from tools.runtime.config_cli       import ConfigCli

from pipelines.dataset.normalization import NormalizationStats
from pipelines.shared.store_geometry import StoreGeometryRecord


@dataclass(frozen=True)
class _MetadataEncoding:
    """Text encoding used when persisting run metadata files."""

    utf8 : str = "utf-8"


class RunPaths:
    """Computes and creates the standard subdirectory tree for a training run.

    Attributes:
        run_directory      : Root directory of the run.
        tensorboard_dir    : Directory storing TensorBoard event files.
        logs_directory     : Directory storing log files.
        metadata_directory : Directory storing JSON and Markdown run metadata.
        checkpoint_dir     : Directory storing model checkpoints.
    """

    def __init__(self, base_logdir: Path | str, model_name: str, run_name: str) -> None:
        """Derive all standard subdirectories for a named model run.

        Args:
            base_logdir : Base directory under which runs are stored.
            model_name  : Architecture identifier included in the run folder name.
            run_name    : Run tag or timestamp suffix.
        """
        self.run_directory      = Path(base_logdir) / IoNames.run_dir.format(model=model_name, run=run_name)
        self.tensorboard_dir    = self.run_directory / IoNames.tensorboard_dir
        self.logs_directory     = self.run_directory / IoNames.logs_dir
        self.metadata_directory = self.run_directory / IoNames.metadata_dir
        self.checkpoint_dir     = self.run_directory / IoNames.checkpoints_dir

    def create(self, allow_existing: bool = False) -> None:
        """Create the run directory tree on disk.

        Args:
            allow_existing : When ``False``, refuse non-empty pre-existing run directories.

        Raises:
            FileExistsError : If the run directory already contains files and ``allow_existing`` is ``False``.
        """
        if not allow_existing and self.run_directory.exists() and any(self.run_directory.iterdir()):
            raise FileExistsError(f"Run directory {self.run_directory} already exists and is not empty; remove it or choose a different run_name so metrics, checkpoint, and logs cannot be mixed across separate runs.")

        for directory in (self.tensorboard_dir, self.logs_directory, self.metadata_directory, self.checkpoint_dir):
            directory.mkdir(parents=True, exist_ok=True)


class LightweightRunContext:
    """Minimal run context used by tuning trials, overfit checks, and preflight probes.

    Attributes:
        logger             : Logger receiving progress and diagnostics.
        tracker            : Scalar tracker or ``NullTracker`` instance.
        checkpoint_path    : Path where temporary checkpoints are saved.
        metadata_directory : Parent directory of ``checkpoint_path``.
        run_directory      : Parent directory of ``checkpoint_path``.
    """

    def __init__(self, logger: Logger, checkpoint_path: Path | str, tracker: Tracker | NullTracker | None = None) -> None:
        """Create the checkpoint parent directory and bind logger and tracker handles.

        Args:
            logger          : Logger for the temporary run.
            checkpoint_path : File path where the trainer writes its best checkpoint.
            tracker         : Optional scalar tracker; defaults to ``NullTracker``.
        """
        self.logger             = logger
        self.tracker            = tracker if tracker is not None else NullTracker()
        self.checkpoint_path    = Path(checkpoint_path)
        self.metadata_directory = self.checkpoint_path.parent
        self.run_directory      = self.checkpoint_path.parent

        self.metadata_directory.mkdir(parents=True, exist_ok=True)


class TrainingRunMetadata:
    """Manages directories, TensorBoard writer, logger, tracker, and metadata files for a run.

    Attributes:
        training_config    : Training configuration for the run.
        model_name         : Architecture name being trained.
        run_directory      : Root directory of the run.
        tensorboard_dir    : Directory storing TensorBoard event logs.
        logs_directory     : Directory storing structured text logs.
        metadata_directory : Directory storing JSON/Markdown artifacts.
        checkpoint_dir     : Directory storing model checkpoints.
        resuming           : Whether this run resumes an existing non-empty run directory.
        checkpoint_path    : Target path for the best-model checkpoint.
        writer             : TensorBoard ``SummaryWriter`` instance.
        logger             : Active ``Logger`` instance.
        tracker            : Metric ``Tracker`` writing into ``writer``.
    """

    def __init__(
        self,
        training_config : TrainingConfig,
        model_name      : str,
        base_logdir     : Path | str,
        run_name        : str | None    = None,
        logger          : Logger | None = None,
    ) -> None:
        """Create or resume the run directory and initialize logging and tracking.

        Args:
            training_config : Training configuration controlling paths, resume, and logging.
            model_name      : Architecture name used in directory and log naming.
            base_logdir     : Parent directory holding training run directories.
            run_name        : Optional explicit run name; defaults to a timestamp stamp.
            logger          : Optional external logger; creates a file logger when omitted.
        """
        self.training_config = training_config
        self.model_name      = model_name

        stamp         = datetime.now().strftime(IoNames.run_stamp_format)
        resolved_name = run_name if run_name else stamp
        run_paths     = RunPaths(base_logdir, model_name, resolved_name)

        self.run_directory      = run_paths.run_directory
        self.tensorboard_dir    = run_paths.tensorboard_dir
        self.logs_directory     = run_paths.logs_directory
        self.metadata_directory = run_paths.metadata_directory
        self.checkpoint_dir     = run_paths.checkpoint_dir
        self.resuming           = self.run_directory.exists() and any(self.run_directory.iterdir())

        if self.resuming and training_config.loop.resume:
            StoreGeometryRecord(self.metadata_directory).recorded()

        run_paths.create(allow_existing=training_config.loop.resume)

        self.checkpoint_path = self.checkpoint_dir / training_config.io.checkpoint_name
        self.writer          = SummaryWriter(log_dir=str(self.tensorboard_dir))
        self.logger          = logger if logger is not None else Logger(log_dir=str(self.logs_directory), name=model_name)
        self.tracker         = Tracker(writer=self.writer, debug=training_config.loop.log_debug)

        self.logger.section("[Run Setup]")
        self.logger.kv_table({
            "Model"         : model_name,
            "Run directory" : str(self.run_directory),
            "Logs"          : str(self.logs_directory),
            "Tensorboard"   : str(self.tensorboard_dir),
            "Checkpoint"    : str(self.checkpoint_path),
        })

    def save_store_geometry(self, store_geometry: Mapping[str, object]) -> Path:
        """Validate on resume and save the Parquet store geometry metadata.

        Args:
            store_geometry : Store geometry mapping produced by ``DatasetPipeline``.

        Returns:
            Path to the saved ``store_geometry.json`` file.
        """
        record = StoreGeometryRecord(self.metadata_directory)
        if self.resuming:
            record.require(store_geometry)

        return record.save(store_geometry)

    def save_resolved_config(self, config: object) -> Path:
        """Persist the resolved entry configuration to ``resolved_config.json``."""
        return ConfigCli.save_resolved(config, self.metadata_directory / IoNames.resolved_config_file)

    def save_normalization_stats(self, stats: NormalizationStats) -> Path:
        """Persist dataset normalization statistics into the metadata directory."""
        return stats.save(self.metadata_directory)

    def save_split(self, split_base_ids: Mapping[str, Sequence[int]]) -> Path:
        """Write base event IDs for each dataset split to ``split_base_ids.json``.

        Args:
            split_base_ids : Mapping from split name to base event IDs.

        Returns:
            Path to the written JSON file.
        """
        path = self.metadata_directory / IoNames.split_base_ids_file
        path.write_text(json.dumps({key: list(values) for key, values in split_base_ids.items()}, indent=IoNames.json_indent), encoding=_MetadataEncoding.utf8)
        return path

    def close(self) -> None:
        """Flush and close the TensorBoard summary writer."""
        self.writer.flush()
        self.writer.close()
