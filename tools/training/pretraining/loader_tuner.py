"""Two-stage DataLoader worker-count and prefetch/pin-memory tuner."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence

import torch
import torch.nn as nn
from torch.utils.data import Dataset

from configuration.tools     import LoaderTuningSettings
from tools.benchmarking      import DataLoaderSweep, GpuFeedBenchmark, LoaderSpec, SweepReport
from tools.monitoring.logger import Logger


class LoaderTuner:
    """Selects optimal num_workers, prefetch_factor, and pin_memory for a fixed batch size."""

    def __init__(
        self,
        dataset            : Dataset[object],
        model              : nn.Module,
        to_model_input     : Callable[[object, torch.device], object],
        forward_loss       : Callable[[nn.Module, object], torch.Tensor],
        device             : torch.device,
        logger             : Logger,
        warmup_batches     : int,
        timed_batches      : int,
        worker_counts      : Sequence[int],
        prefetch_factors   : Sequence[int],
        data_wait_target   : float,
        use_amp            : bool       = False,
        seed               : int        = 0,
        gpu_index          : int | None = None,
        cpu_threads        : int | None = None,
        reference_prefetch : int        = LoaderTuningSettings.reference_prefetch,
    ) -> None:
        """Initialize the two-stage DataLoader tuner.

        Args:
            dataset            : Dataset benchmarked under candidate loader settings.
            model              : Model exercised during GPU compute steps.
            to_model_input     : Callable transferring one batch onto device.
            forward_loss       : Callable computing scalar loss from (model, model_input).
            device             : Execution device.
            logger             : Logger receiving skipped-worker and selection notices.
            warmup_batches     : Untimed warmup batches per trial.
            timed_batches      : Timed batches per trial.
            worker_counts      : Candidate DataLoader worker counts to sweep.
            prefetch_factors   : Candidate prefetch factors tested in the refinement pass.
            data_wait_target   : Target maximum data-wait share for GPU saturation.
            use_amp            : Whether bfloat16 autocast is enabled during steps.
            seed               : Random seed for reproducible shuffling.
            gpu_index          : Optional NVML GPU index for utilization sampling.
            cpu_threads        : Optional PyTorch intra-op CPU thread cap.
            reference_prefetch : Default prefetch factor held fixed during worker sweep.
        """
        self.dataset            = dataset
        self.model              = model
        self.to_model_input     = to_model_input
        self.forward_loss       = forward_loss
        self.device             = device
        self.logger             = logger
        self.use_amp            = bool(use_amp)
        self.seed               = int(seed)
        self.warmup_batches     = int(warmup_batches)
        self.timed_batches      = int(timed_batches)
        self.gpu_index          = gpu_index
        self.cpu_threads        = cpu_threads
        self.worker_counts      = tuple(worker_counts)
        self.prefetch_factors   = tuple(prefetch_factors)
        self.reference_prefetch = int(reference_prefetch)
        self.data_wait_target   = float(data_wait_target)

    def _benchmark(self) -> GpuFeedBenchmark:
        """Build a GpuFeedBenchmark configured from this tuner's fields."""
        return GpuFeedBenchmark(
            dataset        = self.dataset,
            model          = self.model,
            to_model_input = self.to_model_input,
            forward_loss   = self.forward_loss,
            device         = self.device,
            use_amp        = self.use_amp,
            seed           = self.seed,
            warmup_batches = self.warmup_batches,
            timed_batches  = self.timed_batches,
            gpu_index      = self.gpu_index,
            cpu_threads    = self.cpu_threads,
        )

    def _worker_counts(self) -> list[int]:
        """Filter candidate worker counts to those not exceeding available CPU cores."""
        cores   = os.cpu_count() or LoaderTuningSettings.fallback_cores
        kept    = [workers for workers in self.worker_counts if workers <= cores]
        dropped = [workers for workers in self.worker_counts if workers > cores]

        if dropped:
            self.logger.subsection(f"Skipping worker counts above {cores} cores: {dropped}")

        return kept or [min(self.worker_counts) if self.worker_counts else 0]

    def _worker_specs(self, batch_size: int) -> list[LoaderSpec]:
        """Build stage-1 LoaderSpecs sweeping worker counts at reference_prefetch."""
        return [
            LoaderSpec(batch_size=batch_size, num_workers=workers, prefetch_factor=self.reference_prefetch, pin_memory=True, persistent_workers=True)
            for workers in self._worker_counts()
        ]

    def _prefetch_specs(self, batch_size: int, num_workers: int) -> list[LoaderSpec]:
        """Build stage-2 LoaderSpecs sweeping prefetch_factor and pin_memory for chosen workers."""
        workers = max(1, num_workers)

        return [
            LoaderSpec(batch_size=batch_size, num_workers=workers, prefetch_factor=prefetch, pin_memory=pin_memory, persistent_workers=True)
            for prefetch in self.prefetch_factors
            for pin_memory in (True, False)
        ]

    def _refine(self, benchmark: GpuFeedBenchmark, batch_size: int, num_workers: int) -> dict[str, int | bool]:
        """Sweep prefetch_factor and pin_memory at the chosen worker count to maximize throughput."""
        refine_results = DataLoaderSweep(benchmark, self._prefetch_specs(batch_size, num_workers)).run()
        refine_report  = SweepReport(refine_results, wait_threshold=self.data_wait_target)

        prefetch_factor = self.reference_prefetch
        pin_memory      = True

        if not refine_report.ok_frame.empty:
            best            = refine_report.ok_frame.sort_values("end_to_end_samples_per_s", ascending=False).iloc[0]
            prefetch_factor = int(best["prefetch_factor"])
            pin_memory      = bool(best["pin_memory"])

        return {"prefetch_factor": prefetch_factor, "pin_memory": pin_memory}

    def run(self, batch_size: int) -> dict[str, int | bool] | None:
        """Sweep worker counts, refine prefetch/pin settings, and return chosen loader parameters."""
        benchmark = self._benchmark()

        main_results   = DataLoaderSweep(benchmark, self._worker_specs(batch_size)).run()
        recommendation = SweepReport(main_results, wait_threshold=self.data_wait_target).recommendation

        if not recommendation["found"]:
            self.logger.subsection("Loader tuner found no successful configuration; keeping current loader settings")
            return None

        num_workers = int(recommendation["num_workers"])
        refined     = self._refine(benchmark, batch_size, num_workers)

        choice: dict[str, int | bool] = {"num_workers": num_workers, "prefetch_factor": refined["prefetch_factor"], "pin_memory": refined["pin_memory"]}

        self.logger.subsection(f"Loader tuner chose workers={choice['num_workers']} prefetch={choice['prefetch_factor']} pin={int(choice['pin_memory'])} (cpu_bound={recommendation['cpu_bound']})")

        return choice
