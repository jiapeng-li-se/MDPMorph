"""Low-overhead resource accounting for search-baseline experiments.

The monitor intentionally uses only the Python standard library.  GPU metrics
are collected through ``nvidia-smi`` when it is available; those values are
device-wide and are valid for method comparisons only when the GPU is used
exclusively by the measured run.
"""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable


def _working_set_bytes() -> int | None:
    """Return the current process resident set without requiring psutil."""
    if os.name == "nt":
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(ProcessMemoryCounters),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        handle = kernel32.GetCurrentProcess()
        success = psapi.GetProcessMemoryInfo(
            handle, ctypes.byref(counters), counters.cb)
        return int(counters.WorkingSetSize) if success else None

    status = Path("/proc/self/statm")
    if status.is_file():
        try:
            pages = int(status.read_text(encoding="ascii").split()[1])
            return pages * int(os.sysconf("SC_PAGE_SIZE"))
        except (OSError, ValueError, IndexError):
            return None
    return None


class ResourceMonitor:
    """Measure resources consumed between :meth:`start` and :meth:`stop`.

    CPU time is process-specific. RSS is sampled for the current process.
    ``nvidia-smi`` metrics are device-wide and therefore carry an explicit
    scope marker in the result. Candidate/rollout counts are supplied by the
    caller through ``workload_provider``.
    """

    def __init__(self, sample_interval_seconds: float = 0.25,
                 gpu_sample_interval_seconds: float = 1.0,
                 workload_provider: Callable[[], dict[str, Any]] | None = None):
        if sample_interval_seconds <= 0 or gpu_sample_interval_seconds <= 0:
            raise ValueError("resource sample intervals must be positive")
        self.sample_interval = float(sample_interval_seconds)
        self.gpu_sample_interval = float(gpu_sample_interval_seconds)
        self.workload_provider = workload_provider
        self.metrics: dict[str, Any] = {}
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._started_wall = 0.0
        self._started_cpu = 0.0
        self._peak_rss = 0
        self._rss_samples = 0
        self._gpu_samples = 0
        self._gpu_util_sum = 0.0
        self._gpu_util_peak = 0.0
        self._gpu_memory_peak_mib = 0.0
        self._gpu_power_sum_watts = 0.0
        self._gpu_power_peak_watts = 0.0
        self._nvidia_smi = shutil.which("nvidia-smi")
        self._running = False

    def start(self) -> "ResourceMonitor":
        if self._running:
            raise RuntimeError("resource monitor is already running")
        self.metrics.clear()
        self._stop_event.clear()
        self._started_wall = time.perf_counter()
        self._started_cpu = time.process_time()
        current = _working_set_bytes()
        self._peak_rss = int(current or 0)
        self._rss_samples = 1 if current is not None else 0
        self._running = True
        self._thread = threading.Thread(
            target=self._sample_loop, name="search-resource-monitor", daemon=True)
        self._thread.start()
        return self

    def _sample_gpu(self) -> None:
        if not self._nvidia_smi:
            return
        command = [
            self._nvidia_smi,
            "--query-gpu=utilization.gpu,memory.used,power.draw",
            "--format=csv,noheader,nounits",
        ]
        startupinfo = None
        creationflags = 0
        if os.name == "nt":
            startupinfo = subprocess.STARTUPINFO()
            startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            completed = subprocess.run(
                command, capture_output=True, text=True, timeout=5,
                startupinfo=startupinfo, creationflags=creationflags, check=False)
        except (OSError, subprocess.SubprocessError):
            return
        if completed.returncode:
            return
        rows = []
        for line in completed.stdout.splitlines():
            try:
                values = [float(item.strip()) for item in line.split(",")]
                if len(values) == 3:
                    rows.append(values)
            except ValueError:
                continue
        if not rows:
            return
        # Sum memory and power across devices, and use the busiest device's
        # utilization. This remains well-defined on multi-GPU machines.
        utilization = max(row[0] for row in rows)
        memory_mib = sum(row[1] for row in rows)
        power_watts = sum(row[2] for row in rows)
        self._gpu_samples += 1
        self._gpu_util_sum += utilization
        self._gpu_util_peak = max(self._gpu_util_peak, utilization)
        self._gpu_memory_peak_mib = max(self._gpu_memory_peak_mib, memory_mib)
        self._gpu_power_sum_watts += power_watts
        self._gpu_power_peak_watts = max(self._gpu_power_peak_watts, power_watts)

    def _sample_loop(self) -> None:
        # Delay the first GPU query so sub-second smoke tests do not pay the
        # cost of launching nvidia-smi. Real search runs are sampled normally.
        next_gpu = time.perf_counter() + self.gpu_sample_interval
        while not self._stop_event.is_set():
            current = _working_set_bytes()
            if current is not None:
                self._rss_samples += 1
                self._peak_rss = max(self._peak_rss, int(current))
            now = time.perf_counter()
            if now >= next_gpu:
                self._sample_gpu()
                next_gpu = now + self.gpu_sample_interval
            self._stop_event.wait(self.sample_interval)

    def snapshot(self) -> dict[str, Any]:
        current = _working_set_bytes()
        if current is not None:
            self._peak_rss = max(self._peak_rss, int(current))
        result = {
            "wall_seconds": time.perf_counter() - self._started_wall,
            "process_cpu_seconds": time.process_time() - self._started_cpu,
            "current_rss_mib": None if current is None else current / (1024 ** 2),
            "peak_rss_mib": None if not self._rss_samples else self._peak_rss / (1024 ** 2),
            "gpu_samples": self._gpu_samples,
            "gpu_utilization_average_percent": (
                self._gpu_util_sum / self._gpu_samples if self._gpu_samples else None),
            "gpu_utilization_peak_percent": (
                self._gpu_util_peak if self._gpu_samples else None),
            "gpu_memory_peak_mib_device_wide": (
                self._gpu_memory_peak_mib if self._gpu_samples else None),
        }
        if self.workload_provider is not None:
            result["workload"] = dict(self.workload_provider())
        return result

    def stop(self) -> dict[str, Any]:
        if not self._running:
            return self.metrics
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=max(5.0, self.gpu_sample_interval + 1.0))
        final = self.snapshot()
        wall_seconds = float(final["wall_seconds"])
        average_power = (
            self._gpu_power_sum_watts / self._gpu_samples
            if self._gpu_samples else None)
        final.update({
            "schema_version": 1,
            "process_id": os.getpid(),
            "logical_cpu_count": os.cpu_count(),
            "platform": platform.platform(),
            "rss_sample_count": self._rss_samples,
            "gpu_monitor_available": bool(self._nvidia_smi),
            "gpu_metric_scope": (
                "device-wide; compare only when the measured run has exclusive GPU use"
                if self._gpu_samples else "unavailable"),
            "gpu_power_average_watts_device_wide": average_power,
            "gpu_power_peak_watts_device_wide": (
                self._gpu_power_peak_watts if self._gpu_samples else None),
            "gpu_energy_joules_estimated_device_wide": (
                average_power * wall_seconds if average_power is not None else None),
        })
        if self.workload_provider is not None:
            final["workload"] = dict(self.workload_provider())
        self.metrics.update(final)
        self._running = False
        return self.metrics

    def __enter__(self) -> "ResourceMonitor":
        return self.start()

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.stop()
