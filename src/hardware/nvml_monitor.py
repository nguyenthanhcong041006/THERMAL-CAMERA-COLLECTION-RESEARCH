"""
NVML Hardware Monitor for NVIDIA GPUs.
Compliant with TATO v2 Section 9 (Telemetry Logger v2).
"""
import time
from typing import Dict, Any, Optional

try:
    import pynvml
    HAS_PYNVML = True
except ImportError:
    HAS_PYNVML = False


class NVMLHardwareMonitor:
    """Monitors NVIDIA GPU performance, thermal status, power, and clock throttling."""

    def __init__(self, device_index: int = 0):
        if not HAS_PYNVML:
            raise RuntimeError("pynvml package is not installed.")

        pynvml.nvmlInit()
        self.device_index = device_index
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)

        # Throttle constants
        self.HW_THERMAL_SLOWDOWN = getattr(
            pynvml, "nvmlClocksEventReasonHwThermalSlowdown", 0x0000000000000040
        )
        self.SW_THERMAL_SLOWDOWN = getattr(
            pynvml, "nvmlClocksEventReasonSwThermalSlowdown", 0x0000000000000020
        )
        self.SW_POWER_CAP = getattr(
            pynvml, "nvmlClocksEventReasonSwPowerCap", 0x0000000000000004
        )

    def get_throttle_state(self) -> Dict[str, Any]:
        """Queries NVML clock throttle reasons bitmask and categorizes thermal vs power capping."""
        try:
            reasons = pynvml.nvmlDeviceGetCurrentClocksThrottleReasons(self.handle)
            thermal_throttled = bool(
                reasons & (self.HW_THERMAL_SLOWDOWN | self.SW_THERMAL_SLOWDOWN)
            )
            power_capped = bool(reasons & self.SW_POWER_CAP)

            return {
                "gpu_throttled": int(thermal_throttled),
                "gpu_power_capped": int(power_capped),
                "gpu_throttle_bitmask": int(reasons),
                "gpu_throttle_measurement_valid": True,
                "gpu_throttle_error": None
            }
        except pynvml.NVMLError as exc:
            return {
                "gpu_throttled": None,
                "gpu_power_capped": None,
                "gpu_throttle_bitmask": None,
                "gpu_throttle_measurement_valid": False,
                "gpu_throttle_error": str(exc)
            }

    def sample(self) -> Dict[str, Any]:
        """Collects one instant telemetry snapshot from NVML."""
        data: Dict[str, Any] = {"gpu_sample_timestamp": time.time()}

        # GPU Power
        try:
            data["gpu_power_w"] = pynvml.nvmlDeviceGetPowerUsage(self.handle) / 1000.0
        except pynvml.NVMLError as exc:
            data["gpu_power_w"] = None
            data["gpu_power_error"] = str(exc)

        # GPU Temperature
        try:
            data["gpu_temp_current_c"] = float(
                pynvml.nvmlDeviceGetTemperature(self.handle, pynvml.NVML_TEMPERATURE_GPU)
            )
        except pynvml.NVMLError as exc:
            data["gpu_temp_current_c"] = None
            data["gpu_temp_error"] = str(exc)

        # GPU SM Clock
        try:
            data["gpu_clock_mhz"] = float(
                pynvml.nvmlDeviceGetClockInfo(self.handle, pynvml.NVML_CLOCK_SM)
            )
        except pynvml.NVMLError as exc:
            data["gpu_clock_mhz"] = None
            data["gpu_clock_error"] = str(exc)

        # GPU Utilization
        try:
            util = pynvml.nvmlDeviceGetUtilizationRates(self.handle)
            data["gpu_util"] = util.gpu / 100.0
            data["gpu_mem_util"] = util.memory / 100.0
        except pynvml.NVMLError as exc:
            data["gpu_util"] = None
            data["gpu_mem_util"] = None
            data["gpu_util_error"] = str(exc)

        # GPU Memory Clock
        try:
            data["gpu_mem_clock_mhz"] = float(
                pynvml.nvmlDeviceGetClockInfo(self.handle, pynvml.NVML_CLOCK_MEM)
            )
        except Exception:
            data["gpu_mem_clock_mhz"] = None

        # GPU Fan Speed
        try:
            data["gpu_fan_speed_pct"] = float(pynvml.nvmlDeviceGetFanSpeed(self.handle))
        except Exception:
            data["gpu_fan_speed_pct"] = None

        # GPU Enforced Power Limit
        try:
            data["gpu_power_limit_w"] = float(pynvml.nvmlDeviceGetEnforcedPowerLimit(self.handle)) / 1000.0
        except Exception:
            data["gpu_power_limit_w"] = None

        # GPU VRAM Info
        try:
            mem = pynvml.nvmlDeviceGetMemoryInfo(self.handle)
            data["gpu_mem_used_gb"] = mem.used / (1024 ** 3)
            data["gpu_mem_total_gb"] = mem.total / (1024 ** 3)
        except pynvml.NVMLError as exc:
            data["gpu_mem_used_gb"] = None
            data["gpu_mem_total_gb"] = None
            data["gpu_mem_error"] = str(exc)

        # Throttle state
        data.update(self.get_throttle_state())

        return data

    def close(self):
        """Releases NVML resources."""
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass

