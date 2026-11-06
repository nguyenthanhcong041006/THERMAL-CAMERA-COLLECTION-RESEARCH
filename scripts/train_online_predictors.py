"""
Trainer for TATO v2 Online Surrogate Predictors.
Generates epoch-level snapshot features and trains remaining-cost and thermal-horizon models.
Compliant with TATO v2 Section 6.
"""
import os
import sys

# Ensure repository root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import argparse
import random
import numpy as np
import pandas as pd

from src.predictors.online_predictors import OnlinePredictorSuite


def synthesize_online_snapshot_dataset(
    static_dataset_path: str = "data/processed/static_profiling_dataset.csv",
    n_epochs_per_run: int = 10
) -> pd.DataFrame:
    """Creates epoch-level snapshot rows combining static features with observed in-run state."""
    static_df = pd.read_csv(static_dataset_path)
    snapshot_records = []

    for _, row in static_df.iterrows():
        run_id = row["run_id"]
        reached = row["target_reached"] == 1
        target_time = row["target_time_to_target_s"] if reached else (row.get("total_time_s") or 1500.0)
        target_energy = row["target_energy_to_target_wh"] if reached else (row.get("total_energy_wh") or 35.0)

        # Base static features
        static_feats = {
            k: v for k, v in row.items()
            if (k.startswith(("config_", "hardware_", "dataset_", "pre_run_"))
                and not k.endswith("_id") and not isinstance(v, str))
        }

        # Simulate trajectory of observed metrics
        for ep in range(1, n_epochs_per_run + 1):
            progress = ep / float(n_epochs_per_run)
            elapsed_time_s = progress * target_time
            cum_energy_wh = progress * target_energy

            current_f1 = min(0.90, 0.40 + (progress ** 0.6) * 0.48 + random.uniform(-0.02, 0.02))
            current_temp = row["pre_run_gpu_temp_current_c"] + progress * 20.0 + random.uniform(-1.0, 1.0)
            slope = max(-0.05, 0.08 * (1.0 - progress) + random.uniform(-0.02, 0.02))

            # Horizon thermal risk: will temp exceed 85°C in next 2 epochs?
            future_temp = current_temp + slope * 120.0
            horizon_thermal_event = int(future_temp >= 85.0 or row["throttled"] == 1)

            rem_time = max(0.0, target_time - elapsed_time_s) if reached else np.nan
            rem_energy = max(0.0, target_energy - cum_energy_wh) if reached else np.nan

            snapshot_records.append({
                "run_id": run_id,
                "epoch": ep,
                **static_feats,
                # Observed features (TATO v2 Section 6.2)
                "observed_epoch": ep,
                "observed_macro_f1": current_f1,
                "observed_gpu_temp_mean_last_60s_c": current_temp,
                "observed_gpu_temp_max_last_60s_c": current_temp + 1.2,
                "observed_gpu_temp_slope_last_60s_c_per_s": slope,
                "observed_elapsed_time_s": elapsed_time_s,
                "observed_cumulative_energy_wh": cum_energy_wh,
                "observed_throttled_current": int(current_temp >= 87.0),
                # Targets (TATO v2 Section 6.3)
                "remaining_time_to_target_s": rem_time,
                "remaining_energy_to_target_wh": rem_energy,
                "thermal_event_next_horizon": horizon_thermal_event
            })

    return pd.DataFrame(snapshot_records)


def main():
    parser = argparse.ArgumentParser(description="Train TATO v2 Online Predictors")
    parser.add_argument("--static_dataset", type=str, default="data/processed/static_profiling_dataset.csv")
    parser.add_argument("--output_model", type=str, default="outputs/models/online_predictor_suite.joblib")
    args = parser.parse_args()

    print(f"[*] Synthesizing online epoch-level snapshot dataset...")
    df_online = synthesize_online_snapshot_dataset(args.static_dataset)
    print(f"[+] Created {len(df_online)} snapshot points across runs.")

    print(f"[*] Fitting OnlinePredictorSuite...")
    suite = OnlinePredictorSuite()
    suite.fit(df_online)
    suite.save(args.output_model)
    print(f"[+] Saved serialized OnlinePredictorSuite to: {args.output_model}")


if __name__ == "__main__":
    main()

