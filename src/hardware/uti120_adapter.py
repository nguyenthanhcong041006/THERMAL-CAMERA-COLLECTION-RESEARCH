"""
UNI-T UTi120 Thermal Camera Hardware Adapter.
Provides snapshot surface temperature readings and fallback to Virtual Surface Sensor.
Compliant with TATO v2 Section 10.
"""
import os
import sys
import logging
from typing import Dict, Any, Optional

from ..thermal_cam import UTi120Camera, FrameProcessor, ThermalCollector

logger = logging.getLogger(__name__)


class UTi120CameraAdapter:
    """
    Adapter for UNI-T UTi120Mobile thermal camera supporting:
    - Snapshot capture during profiling
    - Graceful fallback to Virtual Surface Sensor
    - Schema compliance with Section 10.4
    """

    def __init__(self, fallback_virtual_sensor: Optional[Any] = None):
        self.virtual_sensor = fallback_virtual_sensor
        self.collector = ThermalCollector(auto_connect=True)

    def capture_surface_temperature(
        self,
        current_telemetry: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Captures surface temperature.
        Returns:
            Dict containing:
            - surface_temp_measured_c (if camera available)
            - surface_temp_virtual_c (if virtual sensor used)
            - surface_temp_source: "thermal_camera" | "virtual_sensor" | "unavailable"
        """
        # 1. Physical camera snapshot
        if self.collector.is_connected and self.collector.camera is not None:
            try:
                _, stats = self.collector.capture_frame(force_mock=False)
                if not stats.get("is_mock"):
                    return {
                        "surface_temp_measured_c": round(float(stats["max_temp"]), 1),
                        "surface_temp_virtual_c": None,
                        "surface_temp_source": "thermal_camera"
                    }
            except Exception as exc:
                logger.warning("Failed to capture frame from UTi120 camera: %s", exc)

        # 2. Virtual Surface Thermal Sensor Fallback
        if self.virtual_sensor is not None and current_telemetry is not None:
            v_res = self.virtual_sensor.predict_surface_temp(current_telemetry)
            return {
                "surface_temp_measured_c": None,
                "surface_temp_virtual_c": v_res.get("surface_temp_virtual_c"),
                "surface_temp_source": "virtual_sensor"
            }

        # 3. Unavailable mode (Section 10.2: No camera during deployment)
        return {
            "surface_temp_measured_c": None,
            "surface_temp_virtual_c": None,
            "surface_temp_source": "unavailable"
        }
