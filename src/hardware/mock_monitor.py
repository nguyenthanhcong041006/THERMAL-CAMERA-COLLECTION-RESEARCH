"""
Mock Hardware Monitor for CPU/Integrated GPU systems and automated testing.
Provides simulated thermal dynamics and NVML telemetry matching TATO v2 specs.
"""
import time
import math
import random
from typing import Dict, Any, Optional


class MockHardwareMonitor:
    """
    Simulates NVIDIA GPU telemetry with realistic physical thermal accumulation,
    cooling dynamics, power draw, and clock throttling under stress.
    """

    def __init__(
        self,
        ambient_temp_c: float = 28.0,
        initial_temp_c: float = 55.0,
        throttle_temp_c: float = 87.0
    ):
        self.ambient_temp_c = ambient_temp_c
        self.current_temp_c = initial_temp_c
        self.throttle_temp_c = throttle_temp_c
        self.workload_level = "idle"  # "idle", "light", "medium", "heavy"
        self.last_sample_time = time.time()
        self.gpu_clock_base_mhz = 1750.0

    def set_workload(self, level: str):
        """Sets simulated workload intensity: 'idle', 'light', 'medium', 'heavy'."""
        self.workload_level = level

    def reset_temperature(self, temp_c: float):
        """Resets simulated temperature (e.g. for Cold/Warm/Pre-stressed start)."""
        self.current_temp_c = temp_c
        self.last_sample_time = time.time()

    def get_throttle_state(self) -> Dict[str, Any]:
        """Calculates simulated throttling state based on current temperature."""
        is_throttled = self.current_temp_c >= self.throttle_temp_c
        bitmask = 0x0000000000000040 if is_throttled else 0  # HW thermal slowdown bit

        return {
            "gpu_throttled": int(is_throttled),
            "gpu_power_capped": 0,
            "gpu_throttle_bitmask": bitmask,
            "gpu_throttle_measurement_valid": True,
            "gpu_throttle_error": None
        }

    def sample(self) -> Dict[str, Any]:
        """Advances thermal dynamics and returns simulated telemetry record."""
        now = time.time()
        dt = max(0.01, now - self.last_sample_time)
        self.last_sample_time = now

        # Workload-based parameters
        if self.workload_level == "heavy":
            target_equilibrium = 86.0 + random.uniform(-1.0, 2.0)
            target_power = 60.0 + random.uniform(-2.0, 3.0)
            target_util = 0.95 + random.uniform(-0.03, 0.04)
            tau = 45.0  # thermal time constant in seconds
        elif self.workload_level == "medium":
            target_equilibrium = 74.0 + random.uniform(-1.0, 1.5)
            target_power = 42.0 + random.uniform(-1.5, 2.0)
            target_util = 0.80 + random.uniform(-0.04, 0.05)
            tau = 50.0
        elif self.workload_level == "light":
            target_equilibrium = 62.0 + random.uniform(-1.0, 1.0)
            target_power = 25.0 + random.uniform(-1.0, 1.5)
            target_util = 0.45 + random.uniform(-0.03, 0.03)
            tau = 60.0
        else:  # idle / cooling
            target_equilibrium = self.ambient_temp_c + 12.0
            target_power = 12.0 + random.uniform(-0.5, 0.5)
            target_util = 0.01 + random.uniform(0.0, 0.02)
            tau = 70.0

        # Thermal ODE step: dT/dt = (T_eq - T) / tau
        self.current_temp_c += ((target_equilibrium - self.current_temp_c) / tau) * dt
        # Add slight sensor noise
        sensor_temp = round(self.current_temp_c + random.gauss(0, 0.15), 2)

        # Throttling state
        throttle_state = self.get_throttle_state()
        if throttle_state["gpu_throttled"]:
            clock = self.gpu_clock_base_mhz * 0.65
        else:
            clock = self.gpu_clock_base_mhz * (0.9 + 0.1 * target_util)

        return {
            "gpu_sample_timestamp": now,
            "gpu_power_w": round(target_power, 2),
            "gpu_temp_current_c": sensor_temp,
            "gpu_clock_mhz": round(clock, 1),
            "gpu_util": round(min(1.0, max(0.0, target_util)), 4),
            "gpu_mem_util": round(min(1.0, max(0.0, target_util * 0.8)), 4),
            "gpu_mem_clock_mhz": 6000.0,
            "gpu_fan_speed_pct": round(min(100.0, max(20.0, (sensor_temp - 40.0) * 2.0)), 1),
            "gpu_power_limit_w": 60.0,
            "gpu_mem_used_gb": round(1.2 + 2.0 * (target_util ** 0.5), 2),
            "gpu_mem_total_gb": 4.0,
            **throttle_state
        }

    def close(self):
        pass

