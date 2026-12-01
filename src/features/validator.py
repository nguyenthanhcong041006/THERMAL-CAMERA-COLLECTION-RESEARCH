"""
Data Leakage Validator for TATO v2.
Compliant with TATO v2 Section 2 (Data leakage prevention principles).
"""
import re
from typing import Sequence, List, Set


FORBIDDEN_STATIC_FEATURE_NAMES = {
    "f1_at_epoch_1",
    "f1_at_epoch_3",
    "loss_slope_early",
    "images_per_sec_mean_full_run",
    "step_time_mean_full_run",
    "gpu_power_mean_full_run",
    "gpu_temp_mean_full_run",
    "gpu_temp_max_full_run",
    "throttle_count_full_run",
    "throttle_duration_full_run",
    "full_run_gpu_temp_max_c",
    "full_run_gpu_temp_mean_c",
    "total_time_s",
    "total_energy_wh",
    "final_macro_f1",
    "best_macro_f1",
    "best_epoch"
}

FORBIDDEN_PATTERNS = [
    re.compile(r"^observed_.*"),
    re.compile(r"^full_run_.*"),
    re.compile(r".*_at_epoch_.*"),
    re.compile(r".*_full_run.*")
]


class DataLeakageError(ValueError):
    """Raised when forbidden future or in-run features are used in static models."""
    pass


def validate_static_feature_names(feature_names: Sequence[str]) -> bool:
    """
    Scans a list of feature column names intended for Static Predictors.
    Raises DataLeakageError if any forbidden feature or pattern is found.
    """
    leaked_features: List[str] = []

    for name in feature_names:
        clean_name = name.strip()
        if clean_name in FORBIDDEN_STATIC_FEATURE_NAMES:
            leaked_features.append(clean_name)
            continue

        for pat in FORBIDDEN_PATTERNS:
            if pat.match(clean_name):
                leaked_features.append(clean_name)
                break

    if leaked_features:
        raise DataLeakageError(
            f"DATA LEAKAGE VIOLATION DETECTED! The following {len(leaked_features)} feature(s) "
            f"are forbidden in Static Predictors as they represent in-run or future statistics: "
            f"{leaked_features}. See TATO v2 Section 2 for anti-leakage rules."
        )

    return True

