"""
Hardware monitoring module providing NVIDIA NVML and Mock hardware abstraction.
"""
import logging
from typing import Union
from .nvml_monitor import NVMLHardwareMonitor, HAS_PYNVML
from .cpu_monitor import CPUSystemMonitor
from .mock_monitor import MockHardwareMonitor

logger = logging.getLogger(__name__)


def get_hardware_monitor(
    device_index: int = 0,
    force_mock: bool = False
) -> Union[NVMLHardwareMonitor, MockHardwareMonitor]:
    """
    Factory function returning an appropriate GPU hardware monitor.
    Falls back gracefully to MockHardwareMonitor if NVML or NVIDIA GPU is unavailable.
    """
    if force_mock or not HAS_PYNVML:
        logger.info("Using MockHardwareMonitor (force_mock=%s, HAS_PYNVML=%s)", force_mock, HAS_PYNVML)
        return MockHardwareMonitor()

    try:
        monitor = NVMLHardwareMonitor(device_index=device_index)
        # Test sample to ensure GPU responds
        test_sample = monitor.sample()
        if test_sample.get("gpu_temp_current_c") is None and test_sample.get("gpu_power_w") is None:
            logger.warning("NVML initialized but returned null values; falling back to MockHardwareMonitor.")
            monitor.close()
            return MockHardwareMonitor()
        return monitor
    except Exception as exc:
        logger.warning("Could not initialize NVML (%s). Falling back to MockHardwareMonitor.", exc)
        return MockHardwareMonitor()


__all__ = [
    "NVMLHardwareMonitor",
    "CPUSystemMonitor",
    "MockHardwareMonitor",
    "get_hardware_monitor"
]

