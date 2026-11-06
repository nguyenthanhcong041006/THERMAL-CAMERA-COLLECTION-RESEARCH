"""
Unit tests for Telemetry Logger v2 and Temperature Slope.
"""
import time
import math
import numpy as np
import pytest

from src.telemetry.slope import temperature_slope_c_per_s
from src.hardware.mock_monitor import MockHardwareMonitor
from src.hardware.nvml_monitor import NVMLHardwareMonitor
from src.hardware import get_hardware_monitor
from src.telemetry.logger import EnhancedTelemetryLogger


def test_temperature_slope_linear_increase():
    timestamps = [0.0, 1.0, 2.0, 3.0, 4.0]
    temps = [60.0, 61.0, 62.0, 63.0, 64.0]
    slope = temperature_slope_c_per_s(timestamps, temps)
    assert np.isclose(slope, 1.0, atol=1e-5)


def test_temperature_slope_negative():
    timestamps = [10.0, 20.0, 30.0]
    temps = [80.0, 78.0, 76.0]
    slope = temperature_slope_c_per_s(timestamps, temps)
    assert np.isclose(slope, -0.2, atol=1e-5)


def test_temperature_slope_invalid_cases():
    # Fewer than 2 points
    assert np.isnan(temperature_slope_c_per_s([1.0], [70.0]))
    # Empty
    assert np.isnan(temperature_slope_c_per_s([], []))
    # Zero time delta
    assert np.isnan(temperature_slope_c_per_s([1.0, 1.0], [70.0, 75.0]))
    # NaNs
    assert np.isnan(temperature_slope_c_per_s([1.0, 2.0], [np.nan, np.nan]))


def test_mock_hardware_monitor():
    monitor = MockHardwareMonitor(initial_temp_c=50.0, throttle_temp_c=85.0)
    monitor.set_workload("heavy")

    snap = monitor.sample()
    assert "gpu_temp_current_c" in snap
    assert "gpu_power_w" in snap
    assert "gpu_clock_mhz" in snap
    assert snap["gpu_throttled"] == 0

    # Trigger throttle artificially
    monitor.reset_temperature(88.0)
    snap_throttled = monitor.sample()
    assert snap_throttled["gpu_throttled"] == 1
    assert snap_throttled["gpu_throttle_bitmask"] > 0
    assert snap_throttled["gpu_throttle_measurement_valid"] is True


def test_enhanced_telemetry_logger_lifecycle():
    logger = EnhancedTelemetryLogger(interval=0.1, force_mock=True)

    # Initial sample
    sample = logger.sample()
    assert "timestamp" in sample
    assert "gpu_temp_current_c" in sample
    assert "cpu_util" in sample
    assert "gpu_throttled" in sample

    # Start logging
    logger.start()
    time.sleep(0.4)
    stats = logger.compute_window_stats(seconds=5.0)
    assert stats["num_samples"] >= 2
    assert stats["gpu_temp_mean_c"] is not None

    # Stop logging
    df = logger.stop()
    assert len(df) >= 2
    assert "gpu_temp_current_c" in df.columns
    assert "timestamp" in df.columns

