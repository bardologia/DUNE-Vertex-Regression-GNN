"""Scoped TensorBoard scalar, figure, histogram, and GPU memory tracker."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib      import contextmanager

import matplotlib.figure as mfigure
import numpy             as np
import torch
from torch.utils.tensorboard import SummaryWriter

from configuration.shared import MeasurementUnits


class Tracker:
    """Thin scoped wrapper over a TensorBoard SummaryWriter with safe no-op mode."""

    def __init__(self, writer: SummaryWriter | None = None, debug: bool = False) -> None:
        """Initialize the tracker with an optional SummaryWriter and debug flag.

        Args:
            writer : Optional TensorBoard SummaryWriter; None disables all writes.
            debug  : Whether diagnostic gradient checks are enabled for callers.
        """
        self.writer  = writer
        self.debug   = debug
        self._step   : int       = 0
        self._scopes : list[str] = []

    @property
    def active(self) -> bool:
        """Return whether an underlying SummaryWriter is attached."""
        return self.writer is not None

    def set_step(self, step: int) -> None:
        """Set the default global step used when callers omit step."""
        self._step = int(step)

    def advance(self, n: int = 1) -> int:
        """Increment the default global step by n and return the new value."""
        self._step += n
        return self._step

    @contextmanager
    def scope(self, name: str) -> Iterator[Tracker]:
        """Push a tag prefix onto the active scope stack for the duration of a block."""
        self._scopes.append(str(name))
        try:
            yield self
        finally:
            self._scopes.pop()

    def log_scalar(self, tag: str, value: float | int, step: int | None = None) -> None:
        """Record a single scalar value under the active scope and tag."""
        self._emit("add_scalar", tag, float(value), step)

    def log_metrics(self, prefix: str, values: Mapping[str, float | int], step: int | None = None) -> None:
        """Record a mapping of scalar metrics under prefix/<metric_name>."""
        for key, value in values.items():
            self._emit("add_scalar", f"{prefix}/{key}", float(value), step)

    def log_staged(self, group: str, values: Mapping[str, float | int], stage: str, step: int | None = None) -> None:
        """Record a mapping of metrics under group/<metric_name>/<stage>."""
        for key, value in values.items():
            self._emit("add_scalar", f"{group}/{key}/{stage}", float(value), step)

    def log_figure(self, tag: str, figure: mfigure.Figure, step: int | None = None) -> None:
        """Record a Matplotlib figure and close it once rendered."""
        self._emit("add_figure", tag, figure, step, close=True)

    def log_histogram(self, tag: str, values: object, step: int | None = None, bins: str | int = "auto") -> None:
        """Record finite values from an array-like buffer as a histogram."""
        flattened = np.asarray(values, dtype=np.float32).ravel()
        finite    = flattened[np.isfinite(flattened)]
        if not finite.size:
            return
        self._emit("add_histogram", tag, finite, step, bins=bins)

    def log_memory(self, step: int | None = None, device: torch.device | int | None = None) -> None:
        """Record peak CUDA allocated memory in GiB when a GPU and writer are active."""
        if self.writer is None or not torch.cuda.is_available():
            return

        target = device if device is not None else torch.cuda.current_device()
        self.log_scalar("system/gpu_peak_alloc_gb", torch.cuda.max_memory_allocated(target) / MeasurementUnits.bytes_per_gib, step)

    def flush(self) -> None:
        """Flush buffered TensorBoard events to disk."""
        if self.writer is not None:
            self.writer.flush()

    def close(self) -> None:
        """Close the attached SummaryWriter if present."""
        if self.writer is not None:
            self.writer.close()

    def _emit(self, method: str, tag: str, payload: object, step: int | None, **kwargs: object) -> None:
        """Dispatch a write call to the attached SummaryWriter under the scoped tag."""
        if self.writer is None:
            return
        getattr(self.writer, method)(self._tag(tag), payload, self._resolve(step), **kwargs)

    def _tag(self, tag: str) -> str:
        """Join active scope prefixes with tag using forward slashes."""
        return "/".join([*self._scopes, str(tag)])

    def _resolve(self, step: int | None) -> int:
        """Return explicit step or fall back to the tracker's internal step counter."""
        return self._step if step is None else int(step)


class NullTracker(Tracker):
    """No-op Tracker subclass operating without a SummaryWriter."""

    def __init__(self, debug: bool = False) -> None:
        """Initialize a disabled tracker with optional debug flag."""
        super().__init__(writer=None, debug=debug)
