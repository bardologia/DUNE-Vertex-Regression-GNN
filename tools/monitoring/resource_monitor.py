"""Background daemon monitoring host RAM, CPU, disk IO, /dev/shm, and NVML GPU telemetry."""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable, Mapping, MutableMapping
from types           import TracebackType

import psutil
import pynvml

from configuration.monitoring.general import ResourceMonitorSettings
from configuration.shared             import IoNames, MeasurementUnits
from configuration.training.general   import ResourceConfig
from tools.monitoring.logger          import Logger
from tools.monitoring.tracker         import Tracker


class ResourceMonitor:
    """Polls system and GPU telemetry in a daemon thread with peak tracking and warnings."""

    def __init__(self, config: ResourceConfig, logger: Logger, tracker: Tracker, step_getter: Callable[[], int]) -> None:
        """Initialize the resource monitor from configuration, logger, tracker, and step callback.

        Args:
            config      : Polling interval, TensorBoard flag, and warning thresholds.
            logger      : Logger receiving startup tables, threshold warnings, and peak summary.
            tracker     : TensorBoard tracker receiving system telemetry scalars.
            step_getter : Zero-argument callable returning the current training step.
        """
        self.cfg         = config
        self.logger      = logger
        self.tracker     = tracker
        self.step_getter = step_getter

        self._load_config()
        self._init_process()
        self._init_nvml()
        self._init_disk_tracking()
        self._init_threading()
        self._init_peak_tracking()

    def _load_config(self) -> None:
        """Copy typed resource monitoring thresholds and intervals from self.cfg."""
        self.enabled         = bool(self.cfg.enabled)
        self.interval        = float(self.cfg.poll_interval_sec)
        self.log_to_tb       = bool(self.cfg.log_to_tensorboard)
        self.warn_ram_pct    = float(self.cfg.warn_ram_pct)
        self.warn_vram_pct   = float(self.cfg.warn_vram_pct)
        self.warn_swap_pct   = float(self.cfg.warn_swap_pct)
        self.warn_shm_pct    = float(self.cfg.warn_shm_pct)
        self.warn_cooldown_s = float(self.cfg.warn_cooldown_sec)

    def _init_process(self) -> None:
        """Prime psutil CPU percentage counters for the current process and host."""
        self.process = psutil.Process(os.getpid())
        self.process.cpu_percent(None)
        psutil.cpu_percent(None, percpu=False)

    def _init_nvml(self) -> None:
        """Initialize NVML and cache handles for all visible NVIDIA GPUs when available."""
        self._nvml_ok     : bool         = False
        self._gpu_handles : list[object] = []
        try:
            pynvml.nvmlInit()
            device_count      = pynvml.nvmlDeviceGetCount()
            self._gpu_handles = [pynvml.nvmlDeviceGetHandleByIndex(index) for index in range(device_count)]
            self._nvml_ok     = True
        except pynvml.NVMLError:
            self._nvml_ok     = False
            self._gpu_handles = []

    def _init_disk_tracking(self) -> None:
        """Capture baseline host disk IO counters and timestamp for rate computation."""
        self._last_disk_io = psutil.disk_io_counters()
        self._last_disk_t  = time.time()

    def _init_threading(self) -> None:
        """Initialize daemon thread handle, stop event, sample counter, and warning timers."""
        self._stop_evt    : threading.Event          = threading.Event()
        self._thread      : threading.Thread | None  = None
        self._sample_idx  : int                      = 0
        self._last_warn_t : dict[str, float]         = {}

    def _init_peak_tracking(self) -> None:
        """Initialize peak-usage accumulators for summary reporting on shutdown."""
        self.peak: dict[str, float] = {
            "ram_used_gb"  : 0.0,
            "ram_pct"      : 0.0,
            "proc_rss_gb"  : 0.0,
            "swap_used_gb" : 0.0,
            "shm_used_gb"  : 0.0,
            "vram_used_gb" : 0.0,
            "vram_pct"     : 0.0,
        }

    def start(self) -> None:
        """Log monitor settings and spawn the background sampling thread when enabled."""
        if not self.enabled:
            self.logger.subsection("[ResourceMonitor] disabled by config")
            return

        if self._thread is not None and self._thread.is_alive():
            return

        self._log_startup_info()

        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._run, name="ResourceMonitor", daemon=True)
        self._thread.start()

    def _log_startup_info(self) -> None:
        """Emit startup configuration and detected NVML GPU count to the logger."""
        self.logger.section("[Resource Monitor]")
        self.logger.kv_table({
            "Enabled"         : True,
            "Poll interval"   : f"{self.interval:.1f} s",
            "NVML available"  : f"{self._nvml_ok} ({len(self._gpu_handles)} GPUs)",
            "TB logging"      : self.log_to_tb,
            "Warn thresholds" : f"RAM>={self.warn_ram_pct:.0f}%  VRAM>={self.warn_vram_pct:.0f}%  SWAP>={self.warn_swap_pct:.0f}%  SHM>={self.warn_shm_pct:.0f}%",
        })

    def _run(self) -> None:
        """Background thread loop collecting and publishing samples until stopped."""
        while not self._stop_evt.is_set():
            try:
                metrics = self.sample()
                self._publish(metrics)
                self._sample_idx += 1
            except Exception as exc:
                self.logger.warning(f"[ResourceMonitor] sample failed: {exc}")
            self._stop_evt.wait(self.interval)

    def sample(self) -> dict[str, float]:
        """Collect one snapshot of host, process, and GPU metrics and update peaks and alerts."""
        metrics: dict[str, float] = {}

        self._sample_ram_metrics(metrics)
        self._sample_swap_metrics(metrics)
        self._sample_process_memory_metrics(metrics)
        self._sample_process_stats(metrics)
        self._sample_process_children(metrics)
        self._sample_cpu_metrics(metrics)
        self._sample_shm_metrics(metrics)
        self._sample_disk_io_metrics(metrics)

        gpu_used, gpu_total, gpu_index = self._sample_gpu_nvml_metrics(metrics)

        metrics["vram_used_gb"] = gpu_used
        metrics["vram_pct"]     = (MeasurementUnits.percent * gpu_used / gpu_total) if gpu_total > 0 else 0.0

        self._update_peak_metrics(metrics)
        self._check_warnings(metrics, gpu_used, gpu_total, gpu_index)

        return metrics

    def _sample_ram_metrics(self, metrics: MutableMapping[str, float]) -> None:
        """Record system RAM usage, availability, capacity, and utilization percentage."""
        vm = psutil.virtual_memory()

        metrics["ram_used_gb"]      = self._bytes_to_gb(vm.used)
        metrics["ram_available_gb"] = self._bytes_to_gb(vm.available)
        metrics["ram_total_gb"]     = self._bytes_to_gb(vm.total)
        metrics["ram_pct"]          = float(vm.percent)

    def _sample_swap_metrics(self, metrics: MutableMapping[str, float]) -> None:
        """Record host swap usage in GiB and utilization percentage."""
        sm = psutil.swap_memory()

        metrics["swap_used_gb"] = self._bytes_to_gb(sm.used)
        metrics["swap_pct"]     = float(sm.percent)

    def _sample_process_memory_metrics(self, metrics: MutableMapping[str, float]) -> None:
        """Record current process RSS, VMS, and optional USS and shared memory in GiB."""
        try:
            mi = self.process.memory_full_info()

            metrics["proc_rss_gb"]    = self._bytes_to_gb(mi.rss)
            metrics["proc_vms_gb"]    = self._bytes_to_gb(mi.vms)
            metrics["proc_uss_gb"]    = self._bytes_to_gb(getattr(mi, "uss", 0))
            metrics["proc_shared_gb"] = self._bytes_to_gb(getattr(mi, "shared", 0))
        except (psutil.AccessDenied, psutil.NoSuchProcess):
            mi = self.process.memory_info()

            metrics["proc_rss_gb"] = self._bytes_to_gb(mi.rss)
            metrics["proc_vms_gb"] = self._bytes_to_gb(mi.vms)

    def _sample_process_stats(self, metrics: MutableMapping[str, float]) -> None:
        """Record thread count and open file descriptor count for the current process."""
        try:
            metrics["proc_num_threads"] = float(self.process.num_threads())
            metrics["proc_num_fds"]     = float(self.process.num_fds())
        except (psutil.AccessDenied, AttributeError):
            return

    def _sample_process_children(self, metrics: MutableMapping[str, float]) -> None:
        """Record count and aggregate RSS of recursive child processes."""
        try:
            children  = self.process.children(recursive=True)
            child_rss = 0
            for child in children:
                try:
                    child_rss += child.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue

            metrics["proc_num_children"]    = float(len(children))
            metrics["proc_children_rss_gb"] = self._bytes_to_gb(child_rss)
        except (psutil.AccessDenied, psutil.NoSuchProcess):
            return

    def _sample_cpu_metrics(self, metrics: MutableMapping[str, float]) -> None:
        """Record host CPU percentage, process CPU percentage, and Unix load averages."""
        metrics["cpu_pct"]      = float(psutil.cpu_percent(None, percpu=False))
        metrics["proc_cpu_pct"] = float(self.process.cpu_percent(None))
        try:
            la1, la5, la15 = os.getloadavg()

            metrics["loadavg_1m"]  = float(la1)
            metrics["loadavg_5m"]  = float(la5)
            metrics["loadavg_15m"] = float(la15)
        except (AttributeError, OSError):
            return

    def _sample_shm_metrics(self, metrics: MutableMapping[str, float]) -> None:
        """Record /dev/shm usage in GiB and utilization percentage."""
        shm_used_gb, shm_pct = self._get_shm_usage()

        metrics["shm_used_gb"] = shm_used_gb
        metrics["shm_pct"]     = shm_pct

    def _get_shm_usage(self) -> tuple[float, float]:
        """Query /dev/shm disk usage, returning zeros if the filesystem is unavailable."""
        try:
            usage = psutil.disk_usage(IoNames.shm_dir)
            return self._bytes_to_gb(usage.used), float(usage.percent)
        except OSError:
            return 0.0, 0.0

    def _sample_disk_io_metrics(self, metrics: MutableMapping[str, float]) -> None:
        """Record disk read and write throughput in MiB/s since the previous sample."""
        now = time.time()
        try:
            io = psutil.disk_io_counters()
            dt = max(now - self._last_disk_t, ResourceMonitorSettings.min_disk_interval_s)
            if io is not None and self._last_disk_io is not None:
                metrics["disk_read_mb_s"]  = (io.read_bytes - self._last_disk_io.read_bytes) / dt / MeasurementUnits.bytes_per_mib
                metrics["disk_write_mb_s"] = (io.write_bytes - self._last_disk_io.write_bytes) / dt / MeasurementUnits.bytes_per_mib
            self._last_disk_io = io
            self._last_disk_t  = now
        except OSError:
            return

    def _sample_single_gpu(self, index: int, handle: object, metrics: MutableMapping[str, float]) -> tuple[float, float, float]:
        """Query memory, utilization, temperature, and power for one NVML device handle.

        Args:
            index   : Zero-based GPU index used to prefix metric keys.
            handle  : NVML device handle returned by pynvml.
            metrics : Mutable mapping populated in place with per-GPU metrics.

        Returns:
            Tuple of (used_gb, total_gb, vram_utilization_pct) for this GPU.
        """
        mem      = pynvml.nvmlDeviceGetMemoryInfo(handle)
        util     = pynvml.nvmlDeviceGetUtilizationRates(handle)
        used_gb  = self._bytes_to_gb(mem.used)
        total_gb = self._bytes_to_gb(mem.total)
        free_gb  = self._bytes_to_gb(mem.free)
        pct      = MeasurementUnits.percent * mem.used / max(mem.total, 1)

        metrics[f"gpu{index}_vram_used_gb"]  = used_gb
        metrics[f"gpu{index}_vram_free_gb"]  = free_gb
        metrics[f"gpu{index}_vram_total_gb"] = total_gb
        metrics[f"gpu{index}_vram_pct"]      = pct
        metrics[f"gpu{index}_util_pct"]      = float(util.gpu)
        metrics[f"gpu{index}_mem_util_pct"]  = float(util.memory)

        try:
            temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
            metrics[f"gpu{index}_temp_c"] = float(temp)
        except pynvml.NVMLError:
            pass

        try:
            power = pynvml.nvmlDeviceGetPowerUsage(handle) / ResourceMonitorSettings.milliwatts_per_watt
            metrics[f"gpu{index}_power_w"] = float(power)
        except pynvml.NVMLError:
            pass

        return used_gb, total_gb, pct

    def _sample_gpu_nvml_metrics(self, metrics: MutableMapping[str, float]) -> tuple[float, float, int]:
        """Sample all NVML GPUs and return (used_gb, total_gb, index) for the busiest GPU."""
        busiest_used  = 0.0
        busiest_total = 0.0
        busiest_pct   = -1.0
        busiest_index = -1

        if not self._nvml_ok:
            return busiest_used, busiest_total, busiest_index

        for index, handle in enumerate(self._gpu_handles):
            try:
                used_gb, total_gb, pct = self._sample_single_gpu(index, handle, metrics)
            except pynvml.NVMLError:
                continue

            if pct > busiest_pct:
                busiest_used, busiest_total, busiest_pct, busiest_index = used_gb, total_gb, pct, index

        return busiest_used, busiest_total, busiest_index

    @staticmethod
    def _bytes_to_gb(byte_count: int | float) -> float:
        """Convert a byte count to gibibytes (GiB)."""
        return float(byte_count) / MeasurementUnits.bytes_per_gib

    def _update_peak_metrics(self, metrics: Mapping[str, float]) -> None:
        """Update running high-water marks across tracked memory metrics."""
        for key in list(self.peak):
            if key in metrics and metrics[key] > self.peak[key]:
                self.peak[key] = float(metrics[key])

    def _check_warnings(self, metrics: Mapping[str, float], gpu_used: float, gpu_total: float, gpu_index: int) -> None:
        """Emit cooldown-throttled warnings when RAM, VRAM, swap, or /dev/shm cross thresholds.

        Args:
            metrics   : Current snapshot mapping of sampled system metrics.
            gpu_used  : VRAM in use on the busiest GPU in GiB.
            gpu_total : Total VRAM capacity on the busiest GPU in GiB.
            gpu_index : Index of the busiest GPU.
        """
        if metrics["ram_pct"] >= self.warn_ram_pct:
            self._maybe_warn(
                "ram",
                f"RAM usage {metrics['ram_pct']:.1f}% ({metrics['ram_used_gb']:.2f}/{metrics['ram_total_gb']:.2f} GB) >= threshold {self.warn_ram_pct:.1f}% (proc RSS {metrics['proc_rss_gb']:.2f} GB, shm {metrics['shm_used_gb']:.2f} GB)",
            )

        vram_pct = (MeasurementUnits.percent * gpu_used / gpu_total) if gpu_total > 0 else 0.0
        if vram_pct >= self.warn_vram_pct and gpu_total > 0:
            self._maybe_warn(
                "vram",
                f"GPU{gpu_index} VRAM usage {vram_pct:.1f}% ({gpu_used:.2f}/{gpu_total:.2f} GB) >= threshold {self.warn_vram_pct:.1f}%",
            )

        if metrics["swap_pct"] >= self.warn_swap_pct:
            self._maybe_warn(
                "swap",
                f"Swap usage {metrics['swap_pct']:.1f}% ({metrics['swap_used_gb']:.2f} GB) >= threshold {self.warn_swap_pct:.1f}%",
            )

        if metrics["shm_pct"] >= self.warn_shm_pct:
            self._maybe_warn(
                "shm",
                f"/dev/shm usage {metrics['shm_pct']:.1f}% ({metrics['shm_used_gb']:.2f} GB) >= threshold {self.warn_shm_pct:.1f}% (DataLoader workers may exhaust shared memory)",
            )

    def _maybe_warn(self, key: str, message: str) -> None:
        """Emit a warning for key unless it fired within self.warn_cooldown_s."""
        now  = time.time()
        last = self._last_warn_t.get(key, 0.0)
        if now - last < self.warn_cooldown_s:
            return
        self._last_warn_t[key] = now
        self.logger.warning(f"[ResourceMonitor] {message}")

    def _publish(self, metrics: Mapping[str, float]) -> None:
        """Forward curated telemetry scalars to TensorBoard at the current step."""
        step = int(self.step_getter())
        if self.log_to_tb:
            self.tracker.log_metrics("system", self._tb_metrics(metrics), step)

    def _tb_metrics(self, metrics: Mapping[str, float]) -> dict[str, float]:
        """Filter metrics down to the configured set of TensorBoard system scalars."""
        allowed = set(ResourceMonitorSettings.tensorboard_scalars)
        for index in range(len(self._gpu_handles)):
            allowed.update(f"gpu{index}_{suffix}" for suffix in ResourceMonitorSettings.tensorboard_gpu_scalars)

        return {key: value for key, value in metrics.items() if key in allowed}

    def stop(self) -> None:
        """Join the background thread, log peak telemetry, and shut down NVML."""
        self._stop_thread()
        self._log_peak_metrics()
        self._shutdown_nvml()

    def _stop_thread(self) -> None:
        """Signal the background polling thread to terminate and wait up to the join timeout."""
        if self._thread is None:
            return

        self._stop_evt.set()
        self._thread.join(timeout=max(self.interval * ResourceMonitorSettings.join_interval_factor, ResourceMonitorSettings.min_join_timeout_s))
        self._thread = None

    def _log_peak_metrics(self) -> None:
        """Emit a summary table of peak resource utilization across all samples."""
        peaks: dict[str, object] = {}
        for key, value in self.peak.items():
            unit                 = "%" if key.endswith("_pct") else "GB"
            peaks[f"peak {key}"] = f"{value:.2f} {unit}"
        peaks["Total samples"] = self._sample_idx

        self.logger.section("[Resource Monitor - Peaks]")
        self.logger.kv_table(peaks)

    def _shutdown_nvml(self) -> None:
        """Shut down NVML cleanly if it was initialized by this monitor."""
        if self._nvml_ok:
            try:
                pynvml.nvmlShutdown()
            except pynvml.NVMLError:
                pass
            self._nvml_ok = False

    def __enter__(self) -> ResourceMonitor:
        """Start monitoring on context entry and return self."""
        self.start()
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None) -> bool:
        """Stop monitoring on context exit without suppressing exceptions."""
        self.stop()
        return False
