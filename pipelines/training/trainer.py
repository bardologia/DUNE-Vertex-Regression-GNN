"""Physics-aware loss function, per-model optimizer override applier, and training loop."""

from __future__ import annotations

import gc
import math
import time
from collections.abc import Collection, Mapping
from dataclasses     import dataclass, fields
from typing          import Any

import torch
import torch.nn.functional as F
from torch_geometric.data   import Batch
from torch_geometric.loader import DataLoader
from torch_geometric.utils  import scatter

from configuration.data.general        import CoordinateAxes
from configuration.shared              import IoNames
from configuration.training.general    import LossConfig, LossSettings, TrainerSettings, TrainingConfig
from tools.monitoring.inspection       import ModelSummary
from tools.monitoring.logger           import LiveMonitor, Logger
from tools.monitoring.resource_monitor import ResourceMonitor
from tools.runtime.run_tag             import CompletionMarker
from tools.training.checkpoint         import Checkpoint, TrainerState, WeightEma
from tools.training.gradients          import GradientClipper
from tools.training.scheduling         import LearningRateScaler, Scheduler, Warmup
from tools.training.stopping           import EarlyStopping
from tools.training.vram_reservation   import VramReservation

from pipelines.dataset.normalization    import NormalizationStats
from pipelines.shared.coordinate_errors import CoordinateErrors
from pipelines.shared.overfit_check     import RepeatedBatchLoader
from pipelines.shared.run_metadata      import LightweightRunContext, TrainingRunMetadata


@dataclass(frozen=True)
class _LossConstants:
    """Fixed data-term names, node column offsets, and reduction modes for ``Loss``."""

    mse_term       : str = "mse"
    huber_term     : str = "huber"
    no_reduction   : str = "none"
    scatter_mean   : str = "mean"
    position_end   : int = len(CoordinateAxes.names)
    light_column   : int = len(CoordinateAxes.names)
    total_loss_key : str = "total_loss"


@dataclass(frozen=True)
class _TrainerConstants:
    """Fixed runtime labels and device names used by ``Trainer``."""

    cuda_device        : str = "cuda"
    cpu_device         : str = "cpu"
    stage_name         : str = "training"
    monitor_title      : str = "Training Progress"
    optimizer_prefix   : str = "training.optimizer."
    head_group_name    : str = "regression_head"
    pool_group_name    : str = "pool"
    encoder_group_name : str = "encoder"


class Loss:
    """Composite regression loss combining masked data, Euclidean, and light-falloff terms.

    Attributes:
        config : Loss hyperparameters and term weights.
        stats  : Dataset normalization statistics used to invert predictions to physical units.
        logger : Logger receiving the loss configuration table.
    """

    def __init__(self, loss_config: LossConfig, stats: NormalizationStats, logger: Logger) -> None:
        """Initialize the composite loss and log its active weights.

        Args:
            loss_config : Configuration specifying data term type and auxiliary weights.
            stats       : Normalization statistics used by physical-space loss terms.
            logger      : Logger for loss configuration reporting.
        """
        self.config = loss_config
        self.stats  = stats
        self.logger = logger

        self.logger.section("[Loss Function]")
        self.logger.kv_table({
            "Data term"            : f"{self.config.data_term} (weight {self.config.data_weight})",
            "Euclidean weight"     : self.config.euclidean_weight,
            "Light falloff weight" : self.config.light_falloff_weight,
        })

    def _data_term(self, predictions: torch.Tensor, targets: torch.Tensor, scored: torch.Tensor) -> torch.Tensor:
        """Compute the masked mean elementwise regression loss over scored coordinates."""
        return (self._elementwise(predictions, targets) * scored).sum() / scored.sum().clamp_min(1.0)

    def _elementwise(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute unreduced per-coordinate MSE or Huber loss.

        Args:
            predictions : Predicted normalized coordinates of shape ``(B, 3)``.
            targets     : Ground-truth normalized coordinates of shape ``(B, 3)``.

        Returns:
            Unreduced elementwise loss tensor of shape ``(B, 3)``.

        Raises:
            ValueError : If ``self.config.data_term`` is not a recognized term name.
        """
        if self.config.data_term == _LossConstants.mse_term:
            return (predictions - targets).square()

        if self.config.data_term == _LossConstants.huber_term:
            return F.huber_loss(predictions, targets, delta=self.config.huber_delta, reduction=_LossConstants.no_reduction)

        raise ValueError(f"Unknown loss data_term {self.config.data_term!r}; expected '{_LossConstants.mse_term}' or '{_LossConstants.huber_term}'.")

    def _euclidean_term(self, predictions: torch.Tensor, targets: torch.Tensor, scored: torch.Tensor) -> torch.Tensor:
        """Compute the mean masked 3D-equivalent Euclidean distance error in physical coordinates."""
        axis_count      = targets.shape[1]
        scored_count    = scored.sum(dim=1).clamp_min(1.0)
        masked_sq_error = ((predictions - targets).square() * scored).sum(dim=1)
        scaled_sq_error = masked_sq_error * (axis_count / scored_count)
        return torch.sqrt(scaled_sq_error + LossSettings.epsilon).mean()

    def _light_falloff_term(self, predictions: torch.Tensor, data: Batch) -> torch.Tensor:
        """Compute the ``1 - r`` correlation penalty between observed light and inverse-square distance.

        Args:
            predictions : Normalized vertex predictions of shape ``(B, 3)``.
            data        : Batched PyG graph containing node features and graph membership indices.

        Returns:
            Mean inverse-square correlation loss across graphs in the batch.
        """
        device         = predictions.device
        physical_nodes = self.stats.node.inverse_torch(data.x, device)
        positions      = physical_nodes[:, 0:_LossConstants.position_end]
        light          = physical_nodes[:, _LossConstants.light_column]

        physical_vertex = self.stats.target.inverse_torch(predictions, device)
        vertex_per_node = physical_vertex[data.batch]

        squared_distance    = (positions - vertex_per_node).square().sum(dim=1) + self.config.light_falloff_epsilon
        predicted_intensity = 1.0 / squared_distance

        reduce         = _LossConstants.scatter_mean
        light_mean     = scatter(light, data.batch, reduce=reduce)[data.batch]
        intensity_mean = scatter(predicted_intensity, data.batch, reduce=reduce)[data.batch]

        covariance     = scatter((light - light_mean) * (predicted_intensity - intensity_mean), data.batch, reduce=reduce)
        light_variance = scatter((light - light_mean).square(), data.batch, reduce=reduce)
        intensity_var  = scatter((predicted_intensity - intensity_mean).square(), data.batch, reduce=reduce)

        correlation = covariance / torch.sqrt(light_variance * intensity_var + LossSettings.epsilon)
        return (1.0 - correlation).mean()

    def __call__(self, predictions: torch.Tensor, data: Batch) -> dict[str, torch.Tensor]:
        """Evaluate the weighted sum of enabled loss terms for one batch.

        Args:
            predictions : Model predictions in normalized target space.
            data        : PyG batch holding normalized targets, score mask, and graph attributes.

        Returns:
            Dictionary mapping ``total_loss`` to the scalar loss tensor.
        """
        targets = data.y

        data_term  = self._data_term(predictions, targets, data.scored)
        total_loss = self.config.data_weight * data_term

        if self.config.euclidean_weight > 0.0:
            physical_predictions = self.stats.target.inverse_torch(predictions, predictions.device)
            physical_targets     = self.stats.target.inverse_torch(targets, predictions.device)

            euclidean  = self._euclidean_term(physical_predictions, physical_targets, data.scored)
            total_loss = total_loss + self.config.euclidean_weight * euclidean

        if self.config.light_falloff_weight > 0.0 and hasattr(data, "batch") and data.batch is not None:
            light_falloff = self._light_falloff_term(predictions, data)
            total_loss    = total_loss + self.config.light_falloff_weight * light_falloff

        return {_LossConstants.total_loss_key: total_loss}


class OptimizerOverrideApplier:
    """Applies architecture-specific optimizer defaults without clobbering explicit CLI flags.

    Attributes:
        optimizer_config : Mutable optimizer configuration updated in place.
        overrides        : Architecture-declared optimizer field overrides.
        explicit_paths   : Dotted CLI config paths explicitly set by the caller.
        logger           : Logger reporting applied and skipped overrides.
        valid_fields     : Set of valid dataclass field names on ``optimizer_config``.
    """

    def __init__(
        self,
        training_config : TrainingConfig,
        model_config    : object,
        explicit_paths  : Collection[str] | None,
        logger          : Logger,
    ) -> None:
        """Bind optimizer configuration, model overrides, and explicit CLI path exclusions.

        Args:
            training_config : Training configuration whose ``optimizer`` block will be updated.
            model_config    : Architecture config exposing ``optimizer_overrides``.
            explicit_paths  : Dotted parameter paths passed explicitly on the CLI, or ``None``.
            logger          : Logger reporting override application.
        """
        self.optimizer_config = training_config.optimizer
        self.overrides        = dict(model_config.optimizer_overrides)
        self.explicit_paths   = set(explicit_paths or ())
        self.logger           = logger

        self.valid_fields = {definition.name for definition in fields(self.optimizer_config)}

    def _validate(self) -> None:
        """Ensure every model optimizer override refers to an existing ``OptimizerConfig`` field.

        Raises:
            ValueError : If any override key is not a valid ``OptimizerConfig`` field.
        """
        unknown = [key for key in self.overrides if key not in self.valid_fields]
        if unknown:
            raise ValueError(f"Model optimizer_overrides reference unknown OptimizerConfig field(s) {unknown}; valid fields: {sorted(self.valid_fields)}.")

    def _apply(self) -> tuple[dict[str, object], dict[str, object]]:
        """Apply non-overridden fields onto ``self.optimizer_config``.

        Returns:
            Pair of ``(applied, skipped)`` field-to-value dictionaries.
        """
        applied: dict[str, object] = {}
        skipped: dict[str, object] = {}

        for key, value in self.overrides.items():
            if f"{_TrainerConstants.optimizer_prefix}{key}" in self.explicit_paths:
                skipped[key] = getattr(self.optimizer_config, key)
                continue

            setattr(self.optimizer_config, key, value)
            applied[key] = value

        return applied, skipped

    def _report(self, applied: Mapping[str, object], skipped: Mapping[str, object]) -> None:
        """Log applied architecture optimizer defaults and preserved CLI overrides."""
        self.logger.section("[Per-Model Optimizer Overrides]")

        if applied:
            self.logger.kv_table(applied)

        for key, kept_value in skipped.items():
            self.logger.subsection(f"{key}: kept command-line value {kept_value}, model override not applied")

    def run(self) -> None:
        """Validate, apply, and log per-model optimizer overrides when present."""
        if not self.overrides:
            return

        self._validate()
        applied, skipped = self._apply()
        self._report(applied, skipped)


class Trainer:
    """Executes epoch-based GNN training with AMP, EMA, gradient clipping, and checkpointing.

    Attributes:
        config       : Full training configuration.
        run_metadata : Run metadata or lightweight probe context.
        logger       : Structured run logger.
        tracker      : Scalar and histogram tracker.
        device       : Active torch device name.
        model        : Graph neural network moved to ``device``.
        stats        : Dataset normalization statistics.
        global_step  : Total optimizer steps completed.
        train_losses : Per-epoch training losses recorded so far.
        val_losses   : Per-epoch validation losses (``nan`` on skipped epochs).
    """

    def __init__(
        self,
        model           : torch.nn.Module,
        stats           : NormalizationStats,
        training_config : TrainingConfig,
        run_metadata    : TrainingRunMetadata | LightweightRunContext,
    ) -> None:
        """Configure device, training components, state trackers, and model summary logging.

        Args:
            model           : Instantiated GNN model exposing encoder, pool, norm, and regression_head.
            stats           : Normalization statistics for physical-space evaluation and losses.
            training_config : Training loop, optimizer, scheduler, loss, and memory settings.
            run_metadata    : Run metadata or lightweight context providing logger, tracker, and paths.
        """
        self.config       = training_config
        self.run_metadata = run_metadata
        self.logger       = run_metadata.logger
        self.tracker      = run_metadata.tracker
        self.tuning_mode  = training_config.loop.tuning_mode

        self.device = training_config.loop.device if torch.cuda.is_available() else _TrainerConstants.cpu_device
        self.model  = model.to(self.device)
        self.stats  = stats

        self.epochs                  = training_config.loop.epochs
        self.validation_frequency    = training_config.loop.validation_frequency
        self.accumulation_steps      = training_config.loop.gradient_accumulation_steps
        self.abort_on_nonfinite_loss = training_config.loop.abort_on_nonfinite_loss
        self.use_amp                 = training_config.loop.use_amp and str(self.device).startswith(_TrainerConstants.cuda_device)
        self.scaler                  = torch.amp.GradScaler(_TrainerConstants.cuda_device) if self.use_amp else None

        self.resume     = training_config.loop.resume
        self.state_path = TrainerState.path(run_metadata.run_directory)

        self.global_step       = 0
        self.pending_backwards = 0

        self.train_losses : list[float] = []
        self.val_losses   : list[float] = []

        self._build_components()
        if not self.tuning_mode:
            self._log_setup()

    def _build_components(self) -> None:
        """Instantiate optimizer, scheduler, EMA, checkpointing, loss, and monitoring utilities."""
        cfg = self.config

        self.learning_rates   = LearningRateScaler(cfg.optimizer, cfg.loop)
        self.optimizer        = torch.optim.AdamW(self._build_param_groups(), betas=cfg.optimizer.betas, eps=cfg.optimizer.eps)
        base_lrs              = [group["lr"] for group in self.optimizer.param_groups]
        self.warmup           = Warmup(cfg, self.logger, self.tracker)
        self.scheduler        = Scheduler(base_lrs, self.warmup, cfg, self.logger, self.tracker)
        self.early_stopping   = EarlyStopping(cfg, self.logger, self.tracker)
        self.gradient_clipper = GradientClipper(cfg, self.logger, self.tracker, param_groups=self.optimizer.param_groups)
        self.criterion        = Loss(cfg.loss, self.stats, self.logger)
        self.checkpoint       = Checkpoint(self.logger, self.tracker, str(self.run_metadata.checkpoint_path), min_delta=cfg.early_stopping.min_delta)
        self.ema              = WeightEma(self.model, cfg.loop.ema_decay, cfg.loop.use_ema)
        self.resource_monitor = ResourceMonitor(config=cfg.resources, logger=self.logger, tracker=self.tracker, step_getter=lambda: self.global_step)
        self.vram_reservation = VramReservation(cfg.memory.reserve_vram, cfg.memory.vram_keep_free_gb, self.device, self.logger)

    def _build_param_groups(self) -> list[dict[str, Any]]:
        """Partition model parameters into head, pooling, and encoder optimizer groups.

        Returns:
            List of AdamW parameter-group dictionaries covering every model parameter.

        Raises:
            RuntimeError : If the three groups do not account for 100% of model parameters.
        """
        regression_head_parameters  = list(self.model.regression_head.parameters())
        regression_head_parameters += list(self.model.norm.parameters())
        if self.model.graph_scalars is not None:
            regression_head_parameters += list(self.model.graph_scalars.parameters())

        pool_parameters    = list(self.model.pool.parameters())
        encoder_parameters = list(self.model.encoder.parameters())

        optimizer_config = self.config.optimizer
        groups           = [
            {"params": regression_head_parameters, "lr": self.learning_rates.regression_head, "weight_decay": optimizer_config.weight_decay_regression_head, "name": _TrainerConstants.head_group_name},
            {"params": pool_parameters,            "lr": self.learning_rates.pool,            "weight_decay": optimizer_config.weight_decay_pool,            "name": _TrainerConstants.pool_group_name},
            {"params": encoder_parameters,         "lr": self.learning_rates.encoder,         "weight_decay": optimizer_config.weight_decay_encoder,         "name": _TrainerConstants.encoder_group_name},
        ]

        grouped_parameter_count = sum(parameter.numel() for group in groups for parameter in group["params"])
        total_parameter_count   = sum(parameter.numel() for parameter in self.model.parameters())
        if grouped_parameter_count != total_parameter_count:
            raise RuntimeError(f"Optimizer parameter groups cover {grouped_parameter_count} parameters but the model holds {total_parameter_count}; the encoder/pool/head partition is incomplete.")

        self.logger.section("[Optimizer Parameter Groups]")
        for group in groups:
            parameter_count = sum(parameter.numel() for parameter in group["params"])
            self.logger.subsection(f"{group['name']}: lr={group['lr']} weight_decay={group['weight_decay']} parameters={parameter_count:,}")

        return groups

    def _log_setup(self) -> None:
        """Log the resolved training configuration table and persist the model summary."""
        cfg = self.config

        self.logger.section("[Training Configuration]")
        self.logger.kv_table({
            "Device"            : self.device,
            "AMP"               : self.use_amp,
            "Epochs"            : self.epochs,
            "Validate every"    : self.validation_frequency,
            "Grad accumulation" : self.accumulation_steps,
            "EMA"               : f"{cfg.loop.use_ema} (decay {cfg.loop.ema_decay})",
            "Resume"            : self.resume,
            "LR (encoder)"      : self.learning_rates.encoder,
            "LR (pool)"         : self.learning_rates.pool,
            "LR (head)"         : self.learning_rates.regression_head,
            "Optimizer betas"   : str(cfg.optimizer.betas),
            **self.learning_rates.summary(),
        })

        summary = ModelSummary(self.logger, self.model)
        summary.run()
        summary.save_markdown(self.run_metadata.metadata_directory / IoNames.model_summary_file)

    def _maybe_resume(self, loader_generator: torch.Generator | None) -> int:
        """Restore saved trainer state when resuming and return the next epoch index.

        Args:
            loader_generator : Optional DataLoader RNG generator to restore alongside trainer state.

        Returns:
            Zero-based epoch index from which training should proceed.
        """
        if not self.resume:
            return 0

        start_epoch = TrainerState.restore(self, self.state_path, loader_generator)

        self.logger.section("[Resumed Trainer State]")
        self.logger.kv_table({
            "State path"  : str(self.state_path),
            "Next epoch"  : f"{start_epoch + 1}/{self.epochs}",
            "Global step" : self.global_step,
            "Best val"    : f"{self.checkpoint.best_val_loss:.4f} @ epoch {self.checkpoint.best_epoch + 1}",
        })

        return start_epoch

    def run_epoch(
        self,
        train_loader : DataLoader | RepeatedBatchLoader,
        val_loader   : DataLoader | RepeatedBatchLoader,
        epoch        : int,
    ) -> tuple[float, float, dict[str, float]]:
        """Run one training epoch and, when scheduled, evaluate EMA weights on validation data.

        Args:
            train_loader : Loader yielding training graph batches.
            val_loader   : Loader yielding validation graph batches.
            epoch        : Zero-based epoch index.

        Returns:
            Tuple of ``(train_loss, validation_loss, coordinate_errors)``.
        """
        self.scheduler.step(epoch)
        self._apply_learning_rates()
        train_loader.dataset.set_epoch(epoch)

        train_loss = self.train_epoch(train_loader, epoch)

        if not self._validates_at(epoch):
            return train_loss, float("nan"), {}

        with self.ema.applied(self.model):
            evaluation = self.evaluate(val_loader)

        self.scheduler.step_metric(evaluation["avg_loss"])
        return train_loss, evaluation["avg_loss"], evaluation["coordinate_errors"]

    def train_epoch(self, loader: DataLoader | RepeatedBatchLoader, epoch: int) -> float:
        """Iterate over all training batches for one epoch and return mean graph-weighted loss.

        Args:
            loader : Training DataLoader or repeated-batch probe loader.
            epoch  : Zero-based epoch index.

        Returns:
            Graph-weighted average training loss across finite batches.
        """
        self.model.train()

        weighted_loss     = 0.0
        graph_count       = 0
        number_of_batches = len(loader)
        clear_every       = self.config.memory.clear_cache_every_n_steps

        data_wait   = 0.0
        epoch_start = time.perf_counter()

        with self.logger.track() as progress:
            task_id     = progress.add_task(f"Epoch {epoch + 1}/{self.epochs} train", total=number_of_batches)
            fetch_start = time.perf_counter()

            for batch_index, data in enumerate(loader):
                data_wait += time.perf_counter() - fetch_start

                batch_weighted, batch_graphs = self._train_batch(data, batch_index, number_of_batches)
                weighted_loss               += batch_weighted
                graph_count                 += batch_graphs

                if clear_every > 0 and self.global_step % clear_every == 0:
                    self._clear_memory()

                progress.advance(task_id)
                fetch_start = time.perf_counter()

        self._log_throughput(time.perf_counter() - epoch_start, data_wait, graph_count, epoch)
        self.tracker.log_memory(self.global_step)

        return weighted_loss / max(1, graph_count)

    def _train_batch(self, data: Batch, batch_index: int, number_of_batches: int) -> tuple[float, int]:
        """Run forward, loss-finiteness check, and backward/step for a single training batch.

        Args:
            data              : Collated graph batch from the training loader.
            batch_index       : Zero-based batch index within the epoch.
            number_of_batches : Total number of batches in the epoch.

        Returns:
            Pair ``(weighted_loss_delta, graph_count_delta)`` for finite batches, or ``(0.0, 0)``.

        Raises:
            RuntimeError : If a non-finite loss occurs while ``abort_on_nonfinite_loss`` is enabled.
        """
        data         = data.to(self.device, non_blocking=True)
        _, loss_dict = self.forward(data)

        group_start      = (batch_index // self.accumulation_steps) * self.accumulation_steps
        group_size       = min(self.accumulation_steps, number_of_batches - group_start)
        batch_loss       = loss_dict[_LossConstants.total_loss_key]
        do_step          = (batch_index + 1) % self.accumulation_steps == 0 or (batch_index + 1) >= number_of_batches
        batch_loss_value = batch_loss.item()

        if math.isfinite(batch_loss_value):
            self.backward(batch_loss / group_size, do_step)
            return batch_loss_value * data.num_graphs, data.num_graphs

        if self.abort_on_nonfinite_loss:
            raise RuntimeError(f"Non-finite loss at batch {batch_index}, step {self.global_step}.")

        self.logger.warning(f"Non-finite loss at batch {batch_index}, step {self.global_step}; batch skipped because abort_on_nonfinite_loss is disabled.")
        if do_step:
            self._flush_pending_step()

        return 0.0, 0

    def backward(self, loss: torch.Tensor, do_step: bool) -> None:
        """Backpropagate a scaled loss and optionally trigger an optimizer step.

        Args:
            loss    : Scalar loss tensor normalized by accumulation group size.
            do_step : Whether this backward pass finishes an accumulation group.
        """
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()

        self.pending_backwards += 1
        if do_step:
            self._apply_step()

    def _flush_pending_step(self) -> None:
        """Apply accumulated gradients if any finite backward passes remain pending."""
        if self.pending_backwards > 0:
            self._apply_step()

    def _apply_step(self) -> None:
        """Unscale, clip gradients, step the optimizer, and reset accumulation state."""
        if self.scaler is not None:
            self.scaler.unscale_(self.optimizer)

        gradient_norm = self.gradient_clipper.maybe_clip(self.model, self.global_step)
        self.gradient_clipper.record(gradient_norm, self.global_step)

        if self.scaler is not None:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()

        self.pending_backwards = 0
        self._finish_step()

    def _finish_step(self) -> None:
        """Zero gradients, update EMA and warmup state, advance step counter, and refresh LRs."""
        self.optimizer.zero_grad(set_to_none=True)
        self.ema.update(self.model)
        self.warmup.step()
        self.global_step += 1
        self._apply_learning_rates()

    def _apply_learning_rates(self) -> None:
        """Write current scheduled learning rates onto every optimizer parameter group and log them."""
        effective_learning_rates = self.scheduler.effective_lrs()
        for group, learning_rate in zip(self.optimizer.param_groups, effective_learning_rates):
            group["lr"] = learning_rate
            self.tracker.log_scalar(f"lr/{group['name']}", learning_rate, self.global_step)

    def _log_throughput(self, epoch_time: float, data_wait: float, graph_count: int, epoch: int) -> None:
        """Log epoch throughput, duration, and DataLoader wait fraction to the tracker."""
        elapsed = max(epoch_time, TrainerSettings.minimum_elapsed)

        self.tracker.log_scalar("throughput/graphs_per_s",   graph_count / elapsed, epoch)
        self.tracker.log_scalar("throughput/epoch_time_s",   epoch_time,            epoch)
        self.tracker.log_scalar("throughput/data_wait_frac", data_wait / elapsed,   epoch)

    def evaluate(self, loader: DataLoader | RepeatedBatchLoader) -> dict[str, Any]:
        """Evaluate loss and physical coordinate errors across a validation or test loader.

        Args:
            loader : DataLoader or repeated-batch probe loader to evaluate.

        Returns:
            Dictionary containing ``avg_loss`` and ``coordinate_errors``.
        """
        self.model.eval()

        weighted_loss     = 0.0
        scored_count      = 0.0
        coordinate_errors = CoordinateErrors()

        try:
            with torch.no_grad():
                for data in loader:
                    data                   = data.to(self.device, non_blocking=True)
                    predictions, loss_dict = self.forward(data)

                    coordinate_errors.update(self._physical_residual(predictions, data.y), data.scored)

                    batch_scored   = float(data.scored.sum().item())
                    weighted_loss += loss_dict[_LossConstants.total_loss_key].item() * batch_scored
                    scored_count  += batch_scored
        finally:
            if self.config.memory.clear_cache_after_eval:
                self._clear_memory()

        return {"avg_loss": weighted_loss / max(1.0, scored_count), "coordinate_errors": coordinate_errors.results()}

    def forward(self, data: Batch) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Run the model forward pass and loss computation under the configured autocast context.

        Args:
            data : Graph batch located on ``self.device``.

        Returns:
            Tuple of normalized predictions and loss dictionary.
        """
        with torch.amp.autocast(_TrainerConstants.cuda_device, enabled=self.use_amp):
            predictions = self.model(data)
            loss_dict   = self.criterion(predictions, data)

        return predictions, loss_dict

    def _physical_residual(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Invert predictions and targets to physical coordinates and return their difference."""
        physical_predictions = self.stats.target.inverse_torch(predictions, self.device)
        physical_targets     = self.stats.target.inverse_torch(targets, self.device)
        return physical_predictions - physical_targets

    def _record_epoch(
        self,
        epoch             : int,
        train_loss        : float,
        validation_loss   : float,
        coordinate_errors : Mapping[str, float],
        live_monitor      : LiveMonitor,
        loader_generator  : torch.Generator | None,
    ) -> bool:
        """Record epoch metrics, update checkpoint and early stopping, save state, and refresh monitor.

        Args:
            epoch             : Zero-based epoch index just completed.
            train_loss        : Mean training loss for the epoch.
            validation_loss   : Validation loss, or ``nan`` if validation was skipped.
            coordinate_errors : Per-coordinate validation error metrics.
            live_monitor      : Active live terminal monitor instance.
            loader_generator  : Optional DataLoader RNG generator persisted in trainer state.

        Returns:
            ``True`` when early stopping requests halting training, otherwise ``False``.
        """
        self.train_losses.append(train_loss)
        self.val_losses.append(validation_loss)

        self.tracker.log_scalar("loss/train", train_loss, epoch)
        self.logger.subsection(f"Epoch {epoch + 1}: train_loss={train_loss:.4f} val_loss={validation_loss:.4f}")

        stopped = False
        if self._validates_at(epoch):
            self.tracker.log_scalar("loss/val", validation_loss, epoch)
            self._log_coordinate_errors(coordinate_errors, epoch)
            self.checkpoint.step(validation_loss, epoch, self)
            stopped = self.early_stopping(validation_loss, epoch)

        if self.config.memory.clear_cache_after_epoch:
            self._clear_memory()

        TrainerState.save(self, epoch, self.state_path, loader_generator)

        live_monitor.update(
            epoch         = f"{epoch + 1}/{self.epochs}",
            train_loss    = train_loss,
            val_loss      = validation_loss,
            best_val_loss = self.checkpoint.best_val_loss,
            best_epoch    = self.checkpoint.best_epoch + 1,
            lr            = self.scheduler.effective_lrs()[0],
            **self._monitor_fields(coordinate_errors),
        )

        return stopped

    def _validates_at(self, epoch: int) -> bool:
        """Return whether validation runs at the given zero-based epoch index."""
        return ((epoch + 1) % self.validation_frequency == 0) or ((epoch + 1) == self.epochs)

    def _log_coordinate_errors(self, coordinate_errors: Mapping[str, float], epoch: int) -> None:
        """Log per-axis MAE and RMSE scalars to TensorBoard and the structured log."""
        if not coordinate_errors:
            return

        for metric in TrainerSettings.error_metrics:
            for name in CoordinateAxes.names:
                self.tracker.log_scalar(f"val_{metric}/{name}", coordinate_errors[f"{metric}_{name}"], epoch)

            self.logger.subsection(f"Epoch {epoch + 1} val {metric.upper():<4} x/y/z (m) = {self._coordinate_row(coordinate_errors, metric)}")

    def capture_state(self, epoch: int) -> dict[str, Any]:
        """Snapshot evaluated EMA model weights alongside epoch and step metadata.

        Args:
            epoch : Zero-based epoch index being checkpointed.

        Returns:
            Checkpoint payload containing cloned ``params``, ``epoch``, and ``global_step``.
        """
        with self.ema.applied(self.model):
            params = {name: tensor.detach().clone() for name, tensor in self.model.state_dict().items()}

        return {
            "params"      : params,
            "epoch"       : epoch,
            "global_step" : self.global_step,
        }

    def _monitor_fields(self, coordinate_errors: Mapping[str, float]) -> dict[str, str]:
        """Format per-axis coordinate error strings for the live monitor table."""
        if not coordinate_errors:
            return {}

        return {f"val_{metric} x/y/z (m)": self._coordinate_row(coordinate_errors, metric) for metric in TrainerSettings.error_metrics}

    def _coordinate_row(self, coordinate_errors: Mapping[str, float], metric: str) -> str:
        """Format ``x / y / z`` values of one coordinate metric to three decimal places."""
        return " / ".join(f"{coordinate_errors[f'{metric}_{name}']:.3f}" for name in CoordinateAxes.names)

    def _clear_memory(self) -> None:
        """Collect Python garbage, flush cached CUDA memory, and refill VRAM reservation."""
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        self.vram_reservation.refill()

    def _finalize(self, last_epoch: int, stopped: bool) -> dict[str, Any]:
        """Restore best weights if enabled, log summary, stamp completion marker, and return results.

        Args:
            last_epoch : Zero-based index of the final executed epoch.
            stopped    : Whether early stopping terminated training before ``self.epochs``.

        Returns:
            Summary dictionary with best validation metrics, paths, and loss histories.
        """
        if self.config.early_stopping.restore_best:
            self.checkpoint.restore_best(self.model, self.device)

        self.logger.section("[Training Complete]")
        self.logger.kv_table({
            "Best val loss" : self.checkpoint.best_val_loss,
            "Best epoch"    : self.checkpoint.best_epoch + 1,
            "Epochs run"    : len(self.train_losses),
            "Checkpoint"    : str(self.run_metadata.checkpoint_path),
        })

        CompletionMarker.stamp(self.run_metadata.run_directory, {
            "stage"            : _TrainerConstants.stage_name,
            "epochs_completed" : last_epoch + 1,
            "epochs_total"     : self.epochs,
            "early_stopped"    : bool(stopped),
            "best_val_loss"    : float(self.checkpoint.best_val_loss),
            "best_epoch"       : self.checkpoint.best_epoch + 1,
        })

        return {
            "best_val_loss"   : self.checkpoint.best_val_loss,
            "best_epoch"      : self.checkpoint.best_epoch,
            "checkpoint_path" : str(self.run_metadata.checkpoint_path),
            "run_directory"   : str(self.run_metadata.run_directory),
            "train_losses"    : self.train_losses,
            "val_losses"      : self.val_losses,
        }

    def train(
        self,
        train_loader : DataLoader | RepeatedBatchLoader,
        val_loader   : DataLoader | RepeatedBatchLoader,
    ) -> dict[str, Any]:
        """Run the full multi-epoch training loop with resumption, monitoring, and finalization.

        Args:
            train_loader : Loader yielding training graph batches.
            val_loader   : Loader yielding validation graph batches.

        Returns:
            Training summary dictionary containing best metrics, checkpoint path, and loss curves.
        """
        self.logger.section("[Training Loop]")
        self.logger.subsection(f"train={len(train_loader)} | val={len(val_loader)}")

        CompletionMarker.clear(self.run_metadata.run_directory)
        self._clear_memory()
        self.optimizer.zero_grad()

        loader_generator = getattr(train_loader, "generator", None)
        start_epoch      = self._maybe_resume(loader_generator)
        last_epoch       = max(start_epoch - 1, 0)
        stopped          = False

        self._apply_learning_rates()
        self.vram_reservation.fill()

        if not self.tuning_mode:
            self.resource_monitor.start()

        try:
            with self.logger.live_monitor(_TrainerConstants.monitor_title, enabled=not self.tuning_mode) as live_monitor:
                for epoch in range(start_epoch, self.epochs):
                    last_epoch                                     = epoch
                    train_loss, validation_loss, coordinate_errors = self.run_epoch(train_loader, val_loader, epoch)
                    stopped                                        = self._record_epoch(epoch, train_loss, validation_loss, coordinate_errors, live_monitor, loader_generator)

                    if stopped:
                        break
        finally:
            if not self.tuning_mode:
                self.resource_monitor.stop()

        return self._finalize(last_epoch, stopped)
