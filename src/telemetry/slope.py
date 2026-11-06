"""
Temperature slope calculation using Ordinary Least Squares (OLS).
Compliant with TATO v2 Section 9.3.
"""
from typing import Sequence, Union
import numpy as np


def temperature_slope_c_per_s(
    timestamps_s: Sequence[Union[float, int]],
    temperatures_c: Sequence[Union[float, int]]
) -> float:
    """
    Computes the temperature slope (rate of change) in degrees Celsius per second (°C/s)
    using first-degree polynomial Ordinary Least Squares fit over actual elapsed timestamps.

    Args:
        timestamps_s: Sequence of real wall-clock timestamps in seconds.
        temperatures_c: Sequence of temperature measurements in °C.

    Returns:
        Slope in °C/s. Returns np.nan if fewer than 2 valid finite points or ptp(t) == 0.
    """
    t = np.asarray(timestamps_s, dtype=float)
    y = np.asarray(temperatures_c, dtype=float)

    valid = np.isfinite(t) & np.isfinite(y)
    t = t[valid]
    y = y[valid]

    if len(t) < 2 or np.ptp(t) == 0:
        return float(np.nan)

    return float(np.polyfit(t - t[0], y, 1)[0])

