"""CUDA caching-allocator VRAM reservation utility."""

from __future__ import annotations

import torch

from configuration.shared    import MeasurementUnits
from configuration.tools     import VramReservationSettings
from tools.monitoring.logger import Logger


class VramReservation:
    """Parks spare GPU memory inside PyTorch's caching allocator while leaving a headroom buffer."""

    def __init__(self, enabled: bool, keep_free_gb: float, device: torch.device | str, logger: Logger) -> None:
        """Initialize reservation settings for a target CUDA device.

        Args:
            enabled      : Whether VRAM reservation is active (ignored on non-CUDA devices).
            keep_free_gb : Minimum device memory in GiB left unallocated for other processes.
            device       : Target PyTorch device or device string.
            logger       : Logger receiving reservation summary notices.
        """
        self.enabled         = bool(enabled) and torch.device(device).type == "cuda"
        self.keep_free_bytes = int(float(keep_free_gb) * MeasurementUnits.bytes_per_gib)
        self.device          = torch.device(device)
        self.logger          = logger
        self.filled          : bool = False

    def _free_bytes(self) -> int:
        """Return currently unallocated physical CUDA device bytes."""
        free, _total = torch.cuda.mem_get_info(self.device)
        return free

    def _claim(self) -> int:
        """Allocate and immediately release temporary uint8 chunks to populate the CUDA cache."""
        chunks  : list[torch.Tensor] = []
        claimed : int                = 0
        shrink  : int                = 1

        while True:
            spare = self._free_bytes() - self.keep_free_bytes
            if spare < VramReservationSettings.chunk_floor_bytes:
                break

            chunk = (spare // shrink // VramReservationSettings.granularity_bytes) * VramReservationSettings.granularity_bytes
            if chunk < VramReservationSettings.chunk_floor_bytes:
                break

            try:
                chunks.append(torch.empty(chunk, dtype=torch.uint8, device=self.device))
                claimed += chunk
                shrink   = 1
            except torch.cuda.OutOfMemoryError:
                shrink *= 2

        del chunks
        return claimed

    def fill(self) -> None:
        """Populate the allocator cache up to keep_free_bytes and log the reserved capacity."""
        if not self.enabled:
            return

        torch.cuda.synchronize(self.device)

        claimed     = self._claim()
        self.filled = True

        free, total = torch.cuda.mem_get_info(self.device)
        self.logger.subsection(f"VRAM reservation: parked {claimed / MeasurementUnits.bytes_per_gib:.2f} GB in the allocator cache, {free / MeasurementUnits.bytes_per_gib:.2f} GB of {total / MeasurementUnits.bytes_per_gib:.2f} GB left free (keep-free target {self.keep_free_bytes / MeasurementUnits.bytes_per_gib:.2f} GB)")

    def refill(self) -> None:
        """Reclaim freed memory into the allocator cache after a prior fill()."""
        if not (self.enabled and self.filled):
            return

        self._claim()
