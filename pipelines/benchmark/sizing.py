"""Capacity matching and maximum batch-size probing for benchmark models."""

from __future__ import annotations

import math
import traceback
from collections.abc import Mapping
from dataclasses     import dataclass, field
from typing          import Any

import torch
from torch.utils.data       import Dataset
from torch_geometric.loader import DataLoader as GraphDataLoader

from configuration.architectures             import ModelConfigRegistry
from configuration.benchmark.general         import BatchProbeSettings, BenchmarkConfig
from configuration.shared                    import MeasurementUnits
from models                                  import get_model
from pipelines.dataset.normalization         import NormalizationStats
from pipelines.training.trainer              import Loss
from tools.monitoring.logger                 import Logger
from tools.runtime.reproducibility           import Reproducibility
from tools.training.pretraining.batch_finder import BatchSizeFinder


@dataclass(frozen=True)
class _SizingLabels:
    """Status codes, diagnostic flags, and device literals for sizing stages."""

    status_skip        : str = "SKIP"
    status_fail        : str = "FAIL"
    flag_clamped_min   : str = "clamped at minimum width"
    flag_clamped_max   : str = "clamped at maximum width"
    flag_outside_tol   : str = "outside tolerance"
    cpu_device         : str = "cpu"
    cuda_device_prefix : str = "cuda"
    heads_attribute    : str = "heads"
    skipped_reason     : str = "no CUDA device available; max batch probe skipped"


@dataclass
class SizeMatchResult:
    """Outcome of matching one architecture's parameter count to a target budget.

    Attributes:
        model         : Registry name of the matched architecture.
        width         : Selected width assigned to the scaled model attribute.
        overrides     : Full keyword overrides required to instantiate the matched model.
        parameters    : Achieved trainable and non-trainable parameter count.
        target        : Reference parameter count aimed for during matching.
        deviation_pct : Signed percentage deviation relative to ``target``.
        iterations    : Number of candidate widths evaluated during bisection.
        flags         : Diagnostic warnings such as clamping or tolerance exceedance.
    """

    model         : str
    width         : int
    overrides     : dict[str, Any]
    parameters    : int
    target        : int
    deviation_pct : float
    iterations    : int
    flags         : list[str] = field(default_factory=list)


class ModelSizer:
    """Match each candidate model's parameter count to a reference architecture.

    Attributes:
        config          : Capacity-matching bounds, tolerance, and target attribute settings.
        logger          : Logger for capacity-matching diagnostics.
        attribute       : Model hyperparameter name adjusted during bisection.
        model_overrides : Per-model base instantiation overrides copied from the caller.
    """

    def __init__(self, config: BenchmarkConfig, logger: Logger, model_overrides: Mapping[str, Mapping[str, Any]]) -> None:
        """Initialize the model sizer with benchmark settings and base overrides.

        Args:
            config          : Benchmark configuration carrying ``size_match`` limits.
            logger          : Logger instance for diagnostics.
            model_overrides : Mapping from model name to required instantiation kwargs.
        """
        self.config          = config.size_match
        self.logger          = logger
        self.attribute       = self.config.scaled_attribute
        self.model_overrides = {model_name: dict(overrides) for model_name, overrides in model_overrides.items()}

    def reference_count(self) -> int:
        """Instantiate the reference architecture and return its parameter count."""
        reference = self.config.reference_model
        model, _  = get_model(reference, **self.model_overrides[reference])
        return self.parameter_count(model)

    def _alignment(self, model_name: str) -> int:
        """Return the required width divisibility step derived from attention heads."""
        config = ModelConfigRegistry.by_name()[model_name]()
        heads  = getattr(config, _SizingLabels.heads_attribute, 1)
        return max(1, int(heads))

    def _bracket_upper(self, model_name: str, target: int, alignment: int) -> int:
        """Double the aligned width until the parameter count meets ``target`` or the cap."""
        width = self._snap(self.config.minimum_width, alignment)
        while width < self.config.maximum_width and self._count_at(model_name, width) < target:
            widened = self._snap(width * 2, alignment)
            if widened <= width:
                break
            width = widened
        return width

    def _bisect_width(self, model_name: str, target: int, alignment: int, low_width: int, high_width: int) -> tuple[int, int, int]:
        """Binary-search aligned widths in ``[low_width, high_width]`` toward ``target``.

        Args:
            model_name : Architecture name in ``ModelConfigRegistry``.
            target     : Target parameter count.
            alignment  : Required width multiple.
            low_width  : Lower aligned search bound.
            high_width : Upper aligned search bound.

        Returns:
            Tuple of ``(best_width, best_count, iterations)``.
        """
        best_width     = low_width
        best_count     = self._count_at(model_name, low_width)
        best_deviation = abs(best_count - target)
        iterations     = 1

        while low_width < high_width and iterations < self.config.max_iterations:
            mid_width = self._snap((low_width + high_width) // 2, alignment)
            if mid_width in (low_width, high_width):
                break

            count       = self._count_at(model_name, mid_width)
            iterations += 1
            deviation   = abs(count - target)
            if deviation < best_deviation:
                best_width, best_count, best_deviation = mid_width, count, deviation

            if count < target:
                low_width = mid_width
            else:
                high_width = mid_width

        return best_width, best_count, iterations

    def _quality_flags(self, best_width: int, best_count: int, target: int, deviation_pct: float) -> list[str]:
        """Collect clamping and tolerance warnings for a matched candidate width."""
        flags: list[str] = []
        if best_width <= self.config.minimum_width and best_count > target:
            flags.append(_SizingLabels.flag_clamped_min)
        if best_width >= self.config.maximum_width and best_count < target:
            flags.append(_SizingLabels.flag_clamped_max)
        if abs(deviation_pct) > MeasurementUnits.percent * self.config.tolerance:
            flags.append(_SizingLabels.flag_outside_tol)
        return flags

    def _snap(self, width: int, alignment: int) -> int:
        """Round ``width`` to the nearest valid multiple of ``alignment`` within bounds."""
        floor   = math.ceil(self.config.minimum_width / alignment) * alignment
        ceiling = (self.config.maximum_width // alignment) * alignment
        aligned = max(1, int(round(width / alignment))) * alignment
        return min(ceiling, max(floor, aligned))

    def _count_at(self, model_name: str, width: int) -> int:
        """Instantiate ``model_name`` at ``width`` and return its parameter count."""
        model, _ = get_model(model_name, **{**self.model_overrides[model_name], self.attribute: int(width)})
        count    = self.parameter_count(model)
        del model
        return count

    @staticmethod
    def parameter_count(model: torch.nn.Module) -> int:
        """Return the total number of parameters in ``model``."""
        return int(sum(parameter.numel() for parameter in model.parameters()))

    def match(self, model_name: str, target: int) -> SizeMatchResult:
        """Find the aligned width whose parameter count best matches ``target``.

        Args:
            model_name : Architecture name to size.
            target     : Target parameter count from the reference model.

        Returns:
            ``SizeMatchResult`` describing the matched width, overrides, and flags.
        """
        alignment  = self._alignment(model_name)
        low_width  = self._snap(self.config.minimum_width, alignment)
        high_width = self._bracket_upper(model_name, target, alignment)

        best_width, best_count, iterations = self._bisect_width(model_name, target, alignment, low_width, high_width)
        deviation_pct                      = MeasurementUnits.percent * (best_count - target) / target if target > 0 else 0.0
        flags                              = self._quality_flags(best_width, best_count, target, deviation_pct)

        return SizeMatchResult(
            model         = model_name,
            width         = int(best_width),
            overrides     = {**self.model_overrides[model_name], self.attribute: int(best_width)},
            parameters    = int(best_count),
            target        = int(target),
            deviation_pct = float(deviation_pct),
            iterations    = int(iterations),
            flags         = flags,
        )


class MaxBatchProbe:
    """Measure the largest power-of-two training batch fitting within a VRAM budget.

    Attributes:
        config           : Benchmark configuration carrying training and probe settings.
        max_batch_config : VRAM budget, ceiling, and step count for probing.
        model_name       : Architecture name under evaluation.
        dataset          : Training subset sampled during memory measurement.
        stats            : Normalization statistics passed to the loss function.
        logger           : Logger for probe progress and errors.
        overrides        : Model instantiation overrides for the sized architecture.
        device           : Target compute device string resolved against CUDA availability.
        use_amp          : Whether automatic mixed precision is active on CUDA.
    """

    def __init__(self, config: BenchmarkConfig, model_name: str, dataset: Dataset[Any], stats: NormalizationStats, logger: Logger, overrides: Mapping[str, Any] | None = None) -> None:
        """Configure a VRAM batch-size probe for one architecture.

        Args:
            config     : Benchmark configuration with ``max_batch`` and ``training`` fields.
            model_name : Registered model name to probe.
            dataset    : Graph dataset used to form probe batches.
            stats      : Fitted normalization statistics required by ``Loss``.
            logger     : Logger for trial output and error reporting.
            overrides  : Optional keyword overrides for model instantiation.
        """
        self.config           = config
        self.max_batch_config = config.max_batch
        self.model_name       = model_name
        self.dataset          = dataset
        self.stats            = stats
        self.logger           = logger
        self.overrides        = dict(overrides) if overrides is not None else {}

        self.device  = config.training.loop.device if torch.cuda.is_available() else _SizingLabels.cpu_device
        self.use_amp = config.training.loop.use_amp and str(self.device).startswith(_SizingLabels.cuda_device_prefix)

    def _skipped(self) -> dict[str, Any]:
        """Build the result record returned when CUDA probing is unavailable."""
        return {
            "model"      : self.model_name,
            "status"     : _SizingLabels.status_skip,
            "batch_size" : None,
            "peak_gb"    : None,
            "budget_gb"  : self.max_batch_config.vram_budget_gb,
            "ceiling"    : self.max_batch_config.maximum_batch,
            "context_gb" : 0.0,
            "trials"     : [],
            "error"      : _SizingLabels.skipped_reason,
        }

    def _build_components(self) -> tuple[torch.nn.Module, torch.optim.AdamW, Loss]:
        """Instantiate the probe model, AdamW optimizer, and loss module on ``self.device``."""
        model, _  = get_model(self.model_name, **self.overrides)
        model     = model.to(self.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=BatchProbeSettings.learning_rate)
        criterion = Loss(self.config.training.loss, self.stats, self.logger)
        return model, optimizer, criterion

    def _measure(self, model: torch.nn.Module, optimizer: torch.optim.Optimizer, criterion: Loss, batch_size: int) -> float:
        """Run ``measure_steps`` training steps at ``batch_size`` and return peak reserved GiB.

        Args:
            model      : Instantiated model placed on ``self.device``.
            optimizer  : Optimizer stepping model parameters each iteration.
            criterion  : Loss module computing ``total_loss``.
            batch_size : Candidate batch size to measure.

        Returns:
            Peak reserved CUDA memory in gibibytes.
        """
        loader = GraphDataLoader(self.dataset, batch_size=batch_size, shuffle=True, generator=Reproducibility.generator(self.config.seed))

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(self.device)
        model.train()

        steps = 0
        for data in loader:
            data = data.to(self.device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(_SizingLabels.cuda_device_prefix, enabled=self.use_amp):
                predictions = model(data)
                loss_dict   = criterion(predictions, data)

            loss_dict["total_loss"].backward()
            optimizer.step()

            steps += 1
            if steps >= self.max_batch_config.measure_steps:
                break

        return float(torch.cuda.max_memory_reserved(self.device) / MeasurementUnits.bytes_per_gib)

    def _failed(self, error: str) -> dict[str, Any]:
        """Build a failure record preserving the probe metadata and traceback."""
        return {**self._skipped(), "status": _SizingLabels.status_fail, "error": error}

    def run(self) -> dict[str, Any]:
        """Execute the batch-size search or return a skip/failure status record.

        Returns:
            Dictionary describing probe status, maximum fitting batch size, and peak VRAM.
        """
        if self.device == _SizingLabels.cpu_device:
            return self._skipped()

        try:
            model, optimizer, criterion = self._build_components()

            ceiling = min(self.max_batch_config.maximum_batch, len(self.dataset))
            self.logger.subsection(f"{self.model_name}: probing batches up to {ceiling} (budget {self.max_batch_config.vram_budget_gb:.1f} GB)")

            finder = BatchSizeFinder(
                trial_step = lambda batch_size: self._measure(model, optimizer, criterion, batch_size),
                budget_gb  = self.max_batch_config.vram_budget_gb,
                ceiling    = ceiling,
                device     = torch.device(self.device),
                logger     = self.logger,
                model_name = self.model_name,
                on_oom     = torch.cuda.empty_cache,
            )
            return finder.run()

        except Exception:
            error = traceback.format_exc()
            self.logger.error(f"{self.model_name}: max batch probe failed ({error.strip().splitlines()[-1]})")
            return self._failed(error)
