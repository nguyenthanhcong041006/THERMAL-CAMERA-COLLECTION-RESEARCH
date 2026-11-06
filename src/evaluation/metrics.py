"""
Comparative Evaluation Metrics for TATO v2.
Compliant with TATO v2 Section 14.2.
"""
from typing import Dict, Any, List
import numpy as np


def compute_relative_savings(
    baseline_value: float,
    tato_value: float
) -> float:
    """
    Computes percentage saving: ((baseline - tato) / baseline) * 100%.
    """
    if baseline_value <= 0 or np.isnan(baseline_value) or np.isnan(tato_value):
        return 0.0
    return float(((baseline_value - tato_value) / baseline_value) * 100.0)


def compute_benchmark_summary(
    results: List[Dict[str, Any]]
) -> Dict[str, float]:
    """
    Summarizes policy performance across test cases:
    - Target Success Rate (%)
    - Mean Energy to Target (Wh)
    - Mean Time to Target (min)
    - Throttle Rate (%)
    """
    total = len(results)
    if total == 0:
        return {}

    reached_count = sum(1 for r in results if r.get("target_reached", 0) == 1)
    throttled_count = sum(1 for r in results if r.get("throttled", 0) == 1)

    energies = [r["energy_wh"] for r in results if r.get("target_reached", 0) == 1 and not np.isnan(r.get("energy_wh", np.nan))]
    times = [r["time_min"] for r in results if r.get("target_reached", 0) == 1 and not np.isnan(r.get("time_min", np.nan))]

    return {
        "total_runs": total,
        "target_success_rate_pct": round((reached_count / total) * 100.0, 1),
        "throttle_rate_pct": round((throttled_count / total) * 100.0, 1),
        "mean_energy_to_target_wh": round(float(np.mean(energies)), 2) if energies else np.nan,
        "mean_time_to_target_min": round(float(np.mean(times)), 2) if times else np.nan
    }

