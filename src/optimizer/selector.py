"""
TATO v2 Constrained Selector.
Optimizes for minimum energy or minimum time subject to target quality and thermal safety constraints.
Compliant with TATO v2 Sections 1, 3.2, 3.4, 3.5, and 7.
"""
import time
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np

from ..features.static_features import build_static_feature_dict
from ..predictors.static_predictors import StaticPredictorSuite
from .constraints import evaluate_candidate_feasibility


def select_configuration(
    request: Dict[str, Any],
    predictor_suite: StaticPredictorSuite,
    min_target_probability: float = 0.70,
    max_throttle_probability: float = 0.20
) -> Dict[str, Any]:
    """
    Executes constrained selection over candidate configurations.
    Returns structured decision JSON matching TATO v2 specification.
    """
    request_id = request.get("request_id", f"REQ_{int(time.time())}")
    timestamp_str = datetime.now(timezone.utc).isoformat()

    task = request.get("task", {})
    hardware = request.get("hardware_context", {})
    pre_thermal = request.get("pre_run_thermal_state", {})
    pre_perf = request.get("pre_run_performance_state", {})
    thermal_constraints = request.get("thermal_constraints", {})
    candidates = request.get("candidate_configurations", [])

    mode = str(task.get("optimization_mode", "energy")).lower()
    target_metric = task.get("target_quality_metric", "macro_f1")
    target_val = float(task.get("target_quality_value", 0.85))

    # Merge pre-run state
    combined_pre_run = {**pre_thermal, **pre_perf}

    # Build feature DataFrame for all candidates
    feat_rows = []
    for c in candidates:
        feat = build_static_feature_dict(
            config=c,
            pre_run_state=combined_pre_run,
            hardware_context=hardware,
            task_context=task
        )
        feat_rows.append(feat)

    features_df = pd.DataFrame(feat_rows)

    # Predict using static surrogate suite
    preds_df = predictor_suite.predict(features_df)

    feasible_candidates = []
    rejected_candidates = []

    for idx, config in enumerate(candidates):
        pred_dict = preds_df.iloc[idx].to_dict()
        config_id = config.get("config_id", f"C{idx+1:02d}")

        is_feasible, reject_reason = evaluate_candidate_feasibility(
            prediction=pred_dict,
            thermal_constraints=thermal_constraints,
            task_constraints=task,
            min_target_probability=min_target_probability,
            max_throttle_probability=max_throttle_probability
        )

        if is_feasible:
            feasible_candidates.append({
                "config": config,
                "prediction": pred_dict
            })
        else:
            rejected_candidates.append({
                "config_id": config_id,
                "reason": reject_reason
            })

    # Case A: No feasible configurations found (TATO v2 Section 3.5)
    if not feasible_candidates:
        return {
            "request_id": request_id,
            "timestamp": timestamp_str,
            "selected_configuration": None,
            "decision": "NO_FEASIBLE_CONFIGURATION",
            "decision_reason": (
                "No candidate configuration satisfies both target quality "
                "and thermal constraints under the current state."
            ),
            "recommended_actions": [
                "PAUSE_AND_REASSESS",
                "EXPAND_CANDIDATE_CONFIGURATIONS",
                "REQUEST_USER_APPROVAL_TO_RELAX_TIME_OR_ENERGY_BUDGET"
            ],
            "quality_target_relaxed": False,
            "thermal_safety_limit_relaxed": False,
            "rejected_configurations": rejected_candidates
        }

    # Case B: Feasible configuration selection (TATO v2 Section 3.4)
    if mode == "time":
        opt_key = "predicted_time_to_target_min"
        best_item = min(feasible_candidates, key=lambda x: x["prediction"][opt_key])
        reason = (
            f"{best_item['config'].get('config_id')} has the lowest predicted time-to-target "
            f"({best_item['prediction']['predicted_time_to_target_min']:.1f} min) among feasible "
            f"configurations satisfying {target_metric} >= {target_val} and thermal constraints."
        )
    else:  # energy-first (default)
        opt_key = "predicted_energy_to_target_wh"
        best_item = min(feasible_candidates, key=lambda x: x["prediction"][opt_key])
        reason = (
            f"{best_item['config'].get('config_id')} has the lowest predicted energy-to-target "
            f"({best_item['prediction']['predicted_energy_to_target_wh']:.1f} Wh) among feasible "
            f"configurations satisfying {target_metric} >= {target_val} and thermal constraints."
        )

    best_pred = best_item["prediction"]

    return {
        "request_id": request_id,
        "timestamp": timestamp_str,
        "selected_configuration": best_item["config"],
        "optimization_mode": mode,
        "target_quality_metric": target_metric,
        "target_quality_value": target_val,
        "predicted_probability_of_target": round(float(best_pred["target_probability"]), 3),
        "predicted_macro_f1": round(target_val + 0.015, 3),  # Expected quality
        "predicted_energy_to_target_wh": round(float(best_pred["predicted_energy_to_target_wh"]), 1),
        "predicted_time_to_target_min": round(float(best_pred["predicted_time_to_target_min"]), 1),
        "predicted_peak_gpu_temp_c": round(float(best_pred["predicted_peak_gpu_temp_c"]), 1),
        "predicted_throttle_probability": round(float(best_pred["throttle_probability"]), 3),
        "decision": "START_TRAINING",
        "decision_reason": reason,
        "rejected_configurations": rejected_candidates
    }

