"""
CPU and System Hardware Monitor using psutil.
Compliant with TATO v2 Section 9.
"""
import time
from typing import Dict, Any, Optional

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False


class CPUSystemMonitor:
    """Monitors CPU utilization, memory, and available CPU temperatures."""

    def __init__(self):
        if not HAS_PSUTIL:
            raise RuntimeError("psutil package is not installed.")
        # Prime psutil cpu_percent
        psutil.cpu_percent(interval=None)

    def get_cpu_temp(self) -> Optional[float]:
        """Attempts to retrieve CPU package or core temperature."""
        try:
            if not hasattr(psutil, "sensors_temperatures"):
                return None
            temps = psutil.sensors_temperatures()
            if not temps:
                return None

            for name, entries in temps.items():
                for entry in entries:
                    label = (entry.label or "").lower()
                    if "package id 0" in label or "tctl" in label or "core" in label or "cpu" in label:
                        return float(entry.current)
                # Fallback to first entry if available
                if entries:
                    return float(entries[0].current)
            return None
        except Exception:
            return None

    def sample(self) -> Dict[str, Any]:
        """Collects CPU and system memory metrics."""
        vm = psutil.virtual_memory()
        return {
            "cpu_util": psutil.cpu_percent(interval=None) / 100.0,
            "cpu_temp_current_c": self.get_cpu_temp(),
            "ram_used_gb": vm.used / (1024 ** 3),
            "ram_total_gb": vm.total / (1024 ** 3),
            "ram_util": vm.percent / 100.0
        }

