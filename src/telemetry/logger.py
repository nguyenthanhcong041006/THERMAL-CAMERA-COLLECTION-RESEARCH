"""
Enhanced Telemetry Logger v2.
Compliant with TATO v2 Section 9.
"""
import time
import threading
import logging
from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np

from ..hardware import get_hardware_monitor, CPUSystemMonitor
from .slope import temperature_slope_c_per_s

logger = logging.getLogger(__name__)


class EnhancedTelemetryLogger:
    """
    Thread-safe 1Hz telemetry recorder capturing NVIDIA NVML metrics,
    system CPU/RAM utilization, temperature dynamics, and throttling bitmask.
    """

    def __init__(
        self,
        interval: float = 1.0,
        device_index: int = 0,
        force_mock: bool = False,
        ambient_temp_c: Optional[float] = 28.0
    ):
        self.interval = interval
        self.records: List[Dict[str, Any]] = []
        self.running = False
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None

        self.gpu_monitor = get_hardware_monitor(device_index=device_index, force_mock=force_mock)
        self.cpu_monitor = CPUSystemMonitor()
        self.ambient_temp_c = ambient_temp_c

        # Source metadata
        self.gpu_source = "NVML" if not getattr(self.gpu_monitor, "workload_level", None) else "MOCK_NVML"
        self.cpu_source = "psutil"

    def sample(self) -> Dict[str, Any]:
        """Collects one time-synchronized sample across GPU and CPU."""
        now = time.time()
        gpu_data = self.gpu_monitor.sample()
        cpu_data = self.cpu_monitor.sample()

        record = {
            "timestamp": now,
            "gpu_source": self.gpu_source,
            "cpu_source": self.cpu_source,
            "ambient_temp_c": self.ambient_temp_c,
            **gpu_data,
            **cpu_data
        }
        return record

    def start(self):
        """Starts background daemon logging loop."""
        if self.running:
            return

        self.running = True

        def _loop():
            logger.info("Telemetry logger thread started (interval=%.2fs).", self.interval)
            while self.running:
                loop_start = time.time()
                try:
                    snap = self.sample()
                    with self._lock:
                        self.records.append(snap)
                except Exception as exc:
                    logger.error("Error sampling telemetry: %s", exc)
                    with self._lock:
                        self.records.append({
                            "timestamp": time.time(),
                            "logger_error": str(exc)
                        })

                elapsed = time.time() - loop_start
                sleep_time = max(0.01, self.interval - elapsed)
                time.sleep(sleep_time)

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def stop(self, path: Optional[str] = None) -> pd.DataFrame:
        """Stops background logging and optionally writes records to a CSV file."""
        self.running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

        with self._lock:
            df = pd.DataFrame(list(self.records))

        if path and not df.empty:
            df.to_csv(path, index=False)
            logger.info("Saved %d telemetry records to %s", len(df), path)

        return df

    def get_recent_window(self, seconds: float = 60.0) -> List[Dict[str, Any]]:
        """Returns records captured within the last N seconds."""
        cutoff = time.time() - seconds
        with self._lock:
            return [r for r in self.records if r.get("timestamp", 0) >= cutoff]

    def compute_window_stats(self, seconds: float = 60.0) -> Dict[str, Any]:
        """
        Computes summary statistics over the last N seconds window.
        Used for pre-run thermal/performance state and online observed state.
        """
        window = self.get_recent_window(seconds=seconds)
        if not window:
            return {
                "gpu_temp_mean_c": None,
                "gpu_temp_max_c": None,
                "gpu_temp_slope_c_per_s": None,
                "gpu_power_mean_w": None,
                "gpu_util_mean": None,
                "cpu_temp_mean_c": None,
                "cpu_util_mean": None,
                "throttle_count": 0,
                "throttle_ratio": 0.0,
                "num_samples": 0
            }

        timestamps = [r["timestamp"] for r in window if "timestamp" in r]
        gpu_temps = [r["gpu_temp_current_c"] for r in window if r.get("gpu_temp_current_c") is not None]
        gpu_powers = [r["gpu_power_w"] for r in window if r.get("gpu_power_w") is not None]
        gpu_utils = [r["gpu_util"] for r in window if r.get("gpu_util") is not None]
        cpu_temps = [r["cpu_temp_current_c"] for r in window if r.get("cpu_temp_current_c") is not None]
        cpu_utils = [r["cpu_util"] for r in window if r.get("cpu_util") is not None]
        throttles = [r.get("gpu_throttled", 0) for r in window if r.get("gpu_throttled") is not None]

        slope = temperature_slope_c_per_s(timestamps, [r.get("gpu_temp_current_c", np.nan) for r in window])

        return {
            "gpu_temp_mean_c": float(np.mean(gpu_temps)) if gpu_temps else None,
            "gpu_temp_max_c": float(np.max(gpu_temps)) if gpu_temps else None,
            "gpu_temp_slope_c_per_s": float(slope) if np.isfinite(slope) else None,
            "gpu_power_mean_w": float(np.mean(gpu_powers)) if gpu_powers else None,
            "gpu_util_mean": float(np.mean(gpu_utils)) if gpu_utils else None,
            "cpu_temp_mean_c": float(np.mean(cpu_temps)) if cpu_temps else None,
            "cpu_util_mean": float(np.mean(cpu_utils)) if cpu_utils else None,
            "throttle_count": int(sum(throttles)) if throttles else 0,
            "throttle_ratio": float(np.mean(throttles)) if throttles else 0.0,
            "num_samples": len(window)
        }

    def close(self):
        """Cleanup."""
        self.stop()
        if hasattr(self.gpu_monitor, "close"):
            self.gpu_monitor.close()

