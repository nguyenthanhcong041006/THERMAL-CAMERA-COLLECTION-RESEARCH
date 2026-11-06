"""
Telemetry module providing enhanced logging v2 and OLS slope calculation.
"""
from .logger import EnhancedTelemetryLogger
from .slope import temperature_slope_c_per_s

__all__ = ["EnhancedTelemetryLogger", "temperature_slope_c_per_s"]

