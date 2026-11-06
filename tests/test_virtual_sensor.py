"""
Unit tests for Virtual Surface Sensor and UTi120 Camera Adapter.
Compliant with TATO v2 Section 10.
"""
import pytest
from src.predictors.virtual_sensor import VirtualSurfaceThermalSensor
from src.hardware.uti120_adapter import UTi120CameraAdapter


def test_virtual_surface_sensor():
    sensor = VirtualSurfaceThermalSensor()
    # Fit with synthesized calibration data
    sensor.fit(df=None)

    telemetry = {
        "gpu_temp_current_c": 68.0,
        "gpu_temp_mean_60s_c": 67.5,
        "gpu_temp_slope_60s_c_per_s": 0.02,
        "cpu_temp_current_c": 64.0,
        "gpu_power_mean_w": 40.0,
        "ambient_temp_c": 28.0
    }

    pred = sensor.predict_surface_temp(telemetry)
    assert "surface_temp_virtual_c" in pred
    assert pred["surface_temp_source"] == "virtual_sensor"
    # Surface temp should be between ambient (28°C) and GPU temp (68°C)
    assert 30.0 <= pred["surface_temp_virtual_c"] <= 65.0


def test_uti120_adapter_fallback():
    sensor = VirtualSurfaceThermalSensor()
    adapter = UTi120CameraAdapter(fallback_virtual_sensor=sensor)

    telemetry = {
        "gpu_temp_current_c": 72.0,
        "cpu_temp_current_c": 68.0,
        "gpu_power_mean_w": 45.0,
        "ambient_temp_c": 28.0
    }

    res = adapter.capture_surface_temperature(current_telemetry=telemetry)
    assert res["surface_temp_source"] in ["thermal_camera", "virtual_sensor"]
    if res["surface_temp_source"] == "virtual_sensor":
        assert res["surface_temp_virtual_c"] is not None
        assert res["surface_temp_measured_c"] is None

