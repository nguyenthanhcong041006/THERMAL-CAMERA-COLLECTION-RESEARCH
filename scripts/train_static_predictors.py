"""
Trainer and Cross-Validation Evaluator for TATO v2 Static Surrogate Predictors.
Evaluates Ridge, Random Forest, Gaussian Process, and Constrained LightGBM across folds.
Compliant with TATO v2 Section 5.
"""
import os
import sys

# Ensure repository root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import argparse
from typing import Dict, Any, List
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    mean_absolute_error,
    root_mean_squared_error
)

from src.predictors.static_predictors import StaticPredictorSuite


def evaluate_cv(df: pd.DataFrame, model_type: str = "rf") -> Dict[str, float]:
    """Runs cross-validation across existing 'fold' assignments."""
    folds = sorted(df["fold"].unique())

    auc_target_list = []
    acc_target_list = []
    mae_energy_list = []
    rmse_energy_list = []
    mae_time_list = []
    rmse_time_list = []
    auc_throttle_list = []
    mae_temp_list = []

    for fold in folds:
        train_df = df[df["fold"] != fold].reset_index(drop=True)
        val_df = df[df["fold"] == fold].reset_index(drop=True)

        suite = StaticPredictorSuite(model_type=model_type)
        suite.fit(train_df)
        preds = suite.predict(val_df)

        # 1. Target Reachability
        y_true_target = val_df["target_reached"].values
        y_prob_target = preds["target_probability"].values
        if len(np.unique(y_true_target)) > 1:
            auc_target_list.append(roc_auc_score(y_true_target, y_prob_target))
        acc_target_list.append(accuracy_score(y_true_target, (y_prob_target >= 0.5).astype(int)))

        # 2 & 3: Energy and Time on actual reached runs
        val_success = (val_df["target_reached"] == 1) & val_df["target_energy_to_target_wh"].notna()
        if np.sum(val_success) > 0:
            y_energy_true = val_df.loc[val_success, "target_energy_to_target_wh"].values
            y_energy_pred = preds.loc[val_success, "predicted_energy_to_target_wh"].values
            mae_energy_list.append(mean_absolute_error(y_energy_true, y_energy_pred))
            rmse_energy_list.append(root_mean_squared_error(y_energy_true, y_energy_pred))

            y_time_true = val_df.loc[val_success, "target_time_to_target_s"].values / 60.0  # in min
            y_time_pred = preds.loc[val_success, "predicted_time_to_target_min"].values
            mae_time_list.append(mean_absolute_error(y_time_true, y_time_pred))
            rmse_time_list.append(root_mean_squared_error(y_time_true, y_time_pred))

        # 4. Throttling
        y_true_thr = val_df["throttled"].values
        y_prob_thr = preds["throttle_probability"].values
        if len(np.unique(y_true_thr)) > 1:
            auc_throttle_list.append(roc_auc_score(y_true_thr, y_prob_thr))

        # 5. Peak Temp
        y_temp_true = val_df["full_run_gpu_temp_max_c"].values
        y_temp_pred = preds["predicted_peak_gpu_temp_c"].values
        mae_temp_list.append(mean_absolute_error(y_temp_true, y_temp_pred))

    return {
        "model_type": model_type,
        "target_reach_auc": float(np.mean(auc_target_list)) if auc_target_list else 0.5,
        "target_reach_acc": float(np.mean(acc_target_list)),
        "energy_mae_wh": float(np.mean(mae_energy_list)) if mae_energy_list else np.nan,
        "energy_rmse_wh": float(np.mean(rmse_energy_list)) if rmse_energy_list else np.nan,
        "time_mae_min": float(np.mean(mae_time_list)) if mae_time_list else np.nan,
        "time_rmse_min": float(np.mean(rmse_time_list)) if rmse_time_list else np.nan,
        "throttle_auc": float(np.mean(auc_throttle_list)) if auc_throttle_list else 0.5,
        "peak_temp_mae_c": float(np.mean(mae_temp_list))
    }


def main():
    parser = argparse.ArgumentParser(description="TATO v2 Static Predictors Trainer")
    parser.add_argument("--dataset_path", type=str, default="data/processed/static_profiling_dataset.csv")
    parser.add_argument("--output_model", type=str, default="outputs/models/static_predictor_suite.joblib")
    parser.add_argument("--reports_dir", type=str, default="outputs/reports")
    parser.add_argument("--best_model", type=str, default="rf", choices=["rf", "lgbm", "ridge", "gpr"])
    args = parser.parse_args()

    os.makedirs(args.reports_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.output_model), exist_ok=True)

    print(f"[*] Loading dataset from: {args.dataset_path}")
    df = pd.read_csv(args.dataset_path)

    # Compare algorithms across CV folds
    models_to_test = ["ridge", "rf", "lgbm", "gpr"]
    cv_records = []

    print("\n[*] Running 5-Fold Cross-Validation across candidate surrogate models...")
    for m in models_to_test:
        res = evaluate_cv(df, model_type=m)
        cv_records.append(res)
        print(f"  -> Model {m.upper():5s} | Target AUC: {res['target_reach_auc']:.3f} | "
              f"Energy MAE: {res['energy_mae_wh']:.2f}Wh | Time MAE: {res['time_mae_min']:.2f}m | "
              f"Peak Temp MAE: {res['peak_temp_mae_c']:.2f}°C")

    cv_df = pd.DataFrame(cv_records)
    cv_df.to_csv(os.path.join(args.reports_dir, "static_predictor_cv_metrics.csv"), index=False)
    print(f"\n[+] CV evaluation report saved to: {os.path.join(args.reports_dir, 'static_predictor_cv_metrics.csv')}")

    # Fit final production model on full dataset
    print(f"[*] Fitting final model '{args.best_model.upper()}' on full profiling dataset...")
    suite = StaticPredictorSuite(model_type=args.best_model)
    suite.fit(df)
    suite.save(args.output_model)
    print(f"[+] Saved serialized StaticPredictorSuite to: {args.output_model}")


if __name__ == "__main__":
    main()

