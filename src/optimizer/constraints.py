"""
Constraints and Feasibility Filter for TATO v2.
Compliant with TATO v2 Sections 1, 3.3, 3.4, and 7.
"""
from typing import Dict, Any, Tuple, Optional


def evaluate_candidate_feasibility(
    prediction: Dict[str, float],
    thermal_constraints: Dict[str, Any],
    task_constraints: Dict[str, Any],
    min_target_probability: float = 0.70,
    max_throttle_probability: float = 0.20
) -> Tuple[bool, Optional[str]]:
    """
    Evaluates if a candidate configuration satisfies quality, thermal, and budget constraints.
    Returns (is_feasible, rejection_reason).
    """
    prob_target = float(prediction["target_probability"])
    prob_throttle = float(prediction["throttle_probability"])
    peak_temp = float(prediction["predicted_peak_gpu_temp_c"])
    pred_energy = float(prediction["predicted_energy_to_target_wh"])
    pred_time_min = float(prediction["predicted_time_to_target_min"])

    # Thresholds
    min_prob = float(task_constraints.get("min_target_probability", min_target_probability))
    max_thr_prob = float(thermal_constraints.get("max_throttle_probability", max_throttle_probability))
    safe_temp = float(thermal_constraints.get("safe_gpu_temp_c", 88.0))
    max_time_min = task_constraints.get("max_training_time_min")
    max_energy_wh = task_constraints.get("max_energy_wh")

    # 1. Target quality reachability check
    if prob_target < min_prob:
        return False, (
            f"Predicted probability of reaching target ({prob_target:.2f}) "
            f"is below threshold ({min_prob:.2f})."
        )

    # 2. Thermal throttling risk check
    if prob_throttle > max_thr_prob:
        return False, (
            f"Predicted throttle probability ({prob_throttle:.2f}) "
            f"exceeds allowed risk limit ({max_thr_prob:.2f})."
        )

    # 3. Peak GPU temperature check
    if peak_temp > safe_temp:
        return False, (
            f"Predicted peak GPU temperature ({peak_temp:.1f}°C) "
            f"exceeds safe operating limit ({safe_temp:.1f}°C)."
        )

    # 4. Time budget check
    if max_time_min is not None and pred_time_min > float(max_time_min):
        return False, (
            f"Predicted time-to-target ({pred_time_min:.1f} min) "
            f"exceeds time budget ({float(max_time_min):.1f} min)."
        )

    # 5. Energy budget check
    if max_energy_wh is not None and pred_energy > float(max_energy_wh):
        return False, (
            f"Predicted energy-to-target ({pred_energy:.1f} Wh) "
            f"exceeds energy budget ({float(max_energy_wh):.1f} Wh)."
        )

    return True, None

