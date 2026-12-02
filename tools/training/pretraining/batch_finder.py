"""GPU peak-memory probing and power-of-two maximum batch-size discovery."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch.utils.data       import Dataset
from torch_geometric.loader import DataLoader as GraphDataLoader

from configuration.shared          import MeasurementUnits
from tools.monitoring.logger       import Logger
from tools.runtime.reproducibility import Reproducibility


class TrainStepMemoryProbe:
    """Measures peak CUDA memory usage across several full forward-backward training steps."""

    def __init__(self, trainer: object, dataset: Dataset[object], measure_steps: int, device: torch.device, context_gb: float = 0.0, seed: int = 0) -> None:
        """Initialize the memory probe with trainer, dataset, step count, and CUDA overhead.

        Args:
            trainer       : Trainer instance exposing optimizer and forward(batch).
            dataset       : Dataset providing graph samples for probe batches.
            measure_steps : Number of training steps executed per batch-size trial.
            device        : Target execution device.
            context_gb    : Baseline CUDA driver context memory in GiB added to peak reserved bytes.
            seed          : Seed for deterministic probe DataLoader shuffling.
        """
        self.trainer       = trainer
        self.dataset       = dataset
        self.measure_steps = int(measure_steps)
        self.device        = device
        self.context_gb    = float(context_gb)
        self.seed          = int(seed)

    @staticmethod
    def measure_context(device: torch.device) -> float:
        """Estimate external and CUDA-context GPU memory overhead in GiB before probing."""
        if device.type != "cuda":
            return 0.0

        warm = torch.zeros(1, device=device)
        del warm
        torch.cuda.empty_cache()

        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        process_reserved        = torch.cuda.memory_reserved(device)

        return max(total_bytes - free_bytes - process_reserved, 0) / MeasurementUnits.bytes_per_gib

    def _run_step(self, batch: object) -> None:
        """Execute one forward, backward, and optimizer update on batch."""
        batch = batch.to(self.device, non_blocking=True)
        self.trainer.optimizer.zero_grad(set_to_none=True)

        _predictions, loss_dict = self.trainer.forward(batch)
        loss                    = loss_dict["total_loss"]

        loss.backward()
        self.trainer.optimizer.step()

    def __call__(self, batch_size: int) -> float:
        """Run self.measure_steps training steps at batch_size and return peak VRAM in GiB.

        Args:
            batch_size : Candidate micro-batch size to probe.

        Returns:
            Estimated total peak GPU memory in GiB (context plus allocator peak reserved).

        Raises:
            RuntimeError : If dataset holds fewer samples than one full batch_size batch.
        """
        loader = GraphDataLoader(self.dataset, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=0, generator=Reproducibility.generator(self.seed))
        if not loader:
            raise RuntimeError(f"dataset holds {len(self.dataset)} samples, fewer than one full batch of {batch_size} with drop_last=True")

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(self.device)

        iterator = iter(loader)

        for _ in range(self.measure_steps):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch    = next(iterator)

            self._run_step(batch)

        peak_reserved = torch.cuda.max_memory_reserved(self.device)

        del batch, iterator, loader

        return self.context_gb + peak_reserved / MeasurementUnits.bytes_per_gib


class BatchSizeFinder:
    """Finds the largest power-of-two batch size fitting within a specified VRAM budget."""

    def __init__(
        self,
        trial_step : Callable[[int], float],
        budget_gb  : float,
        ceiling    : int,
        device     : torch.device,
        logger     : Logger,
        model_name : str | None                = None,
        context_gb : float                     = 0.0,
        on_oom     : Callable[[], None] | None = None,
    ) -> None:
        """Initialize the batch-size search harness.

        Args:
            trial_step : Callable taking a candidate batch size and returning peak VRAM in GiB.
            budget_gb  : Maximum allowed peak VRAM in GiB.
            ceiling    : Upper bound on candidate batch sizes.
            device     : Target PyTorch device.
            logger     : Logger receiving per-candidate probe outcomes.
            model_name : Optional model label recorded in the result payload.
            context_gb : Baseline CUDA context memory recorded in the result payload.
            on_oom     : Optional cleanup hook called whenever trial_step raises OutOfMemoryError.
        """
        self.trial_step = trial_step
        self.budget_gb  = float(budget_gb)
        self.ceiling    = int(ceiling)
        self.device     = device
        self.logger     = logger
        self.model_name = model_name
        self.context_gb = float(context_gb)
        self.on_oom     = on_oom

    @staticmethod
    def candidates(ceiling: int) -> list[int]:
        """Generate powers of two up to ceiling inclusive."""
        sizes : list[int] = []
        size  : int       = 1

        while size <= ceiling:
            sizes.append(size)
            size *= 2

        return sizes

    def _record(self, batch_size: int, peak_gb: float | None, status: str) -> dict[str, int | float | str | None]:
        """Build one per-trial summary dictionary."""
        return {"batch_size": batch_size, "peak_gb": peak_gb, "status": status}

    def _probe_candidate(self, batch_size: int) -> tuple[dict[str, int | float | str | None], bool]:
        """Evaluate one candidate batch size and return its trial record and fit indicator."""
        try:
            peak_gb = self.trial_step(batch_size)
        except torch.cuda.OutOfMemoryError:
            if self.on_oom is not None:
                self.on_oom()
            self.logger.subsection(f"batch {batch_size:>5}: OOM")
            return self._record(batch_size, None, "OOM"), False

        fits   = peak_gb <= self.budget_gb
        status = "FIT" if fits else "OVER"
        self.logger.subsection(f"batch {batch_size:>5}: {peak_gb:.2f} GB {status}")
        return self._record(batch_size, peak_gb, status), fits

    def run(self) -> dict[str, object]:
        """Sweep power-of-two batch sizes until OOM or budget exceedance and return the search report."""
        trials : list[dict[str, int | float | str | None]] = []
        best   : tuple[int, float] | None                  = None

        for batch_size in self.candidates(self.ceiling):
            record, fits = self._probe_candidate(batch_size)
            trials.append(record)
            if not fits:
                break
            best = (batch_size, float(record["peak_gb"]))

        result: dict[str, object] = {
            "model"      : self.model_name,
            "status"     : "PASS" if best is not None else "FAIL",
            "batch_size" : best[0] if best is not None else None,
            "peak_gb"    : best[1] if best is not None else None,
            "budget_gb"  : self.budget_gb,
            "ceiling"    : self.ceiling,
            "context_gb" : self.context_gb,
            "trials"     : trials,
            "error"      : None if best is not None else f"batch size 1 exceeds the {self.budget_gb:g} GB budget",
        }

        return result
