"""
Dataset Builder & Anti-Leakage ETL for TATO v2.
Transforms raw profiling logs into clean feature datasets with GroupKFold splitting by run_id.
Compliant with TATO v2 Sections 2, 3, and 12.4.
"""
import os
import sys

# Ensure repository root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import argparse
import random
from typing import Dict, Any, List
import pandas as pd
import numpy as np
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from src.features.static_features import build_static_feature_dict
from src.features.validator import validate_static_feature_names


def synthesize_realistic_profiling_data(n_runs: int = 48) -> pd.DataFrame:
    """
    Synthesizes a realistic profiling dataset adhering to physical DL training dynamics
    (used for testing, baseline calibration, and offline surrogate validation).
    """
    random.seed(42)
    np.random.seed(42)

    from src.models.backbones import BACKBONE_SPECS
    backbones = list(BACKBONE_SPECS.keys())
    thermal_states = ["cold", "warm", "pre-stressed"]
    batch_sizes = [16, 32, 64]
    precisions = ["FP32", "AMP"]

    records = []
    for idx in range(1, n_runs + 1):
        backbone = backbones[(idx - 1) % len(backbones)]
        th_state = thermal_states[(idx - 1) % len(thermal_states)]
        batch_size = random.choice(batch_sizes)
        precision = random.choice(precisions)
        workers = random.choice([2, 4])
        seed = 42 + (idx % 3)

        # Pre-run state based on thermal conditioning
        if th_state == "cold":
            init_temp = random.uniform(42.0, 52.0)
            slope = random.uniform(-0.02, 0.02)
        elif th_state == "warm":
            init_temp = random.uniform(60.0, 68.0)
            slope = random.uniform(0.01, 0.05)
        else:  # pre-stressed
            init_temp = random.uniform(76.0, 83.0)
            slope = random.uniform(0.05, 0.12)

        pre_run = {
            "gpu_temp_current_c": init_temp,
            "gpu_temp_mean_60s_c": init_temp - random.uniform(0.1, 0.5),
            "gpu_temp_max_60s_c": init_temp + random.uniform(0.1, 0.8),
            "gpu_temp_slope_60s_c_per_s": slope,
            "cpu_temp_current_c": init_temp - random.uniform(2.0, 6.0),
            "ambient_temp_c": 28.0,
            "surface_temp_current_c": init_temp - 18.0,
            "surface_temp_mean_c": init_temp - 18.5,
            "surface_temp_max_c": init_temp - 14.0,
            "surface_temp_variance": random.uniform(1.5, 3.5),
            "surface_hotspot_ratio": 0.12 if init_temp > 70 else 0.02,
            "surface_cooling_rate": random.uniform(0.015, 0.04),
            "gpu_power_current_w": random.uniform(11.0, 16.0),
            "gpu_util_current": random.uniform(0.0, 0.05),
            "cpu_util_current": random.uniform(0.04, 0.08),
            "ram_used_gb": 4.5,
            "vram_used_gb": 0.6,
            "gpu_fan_speed_pct": random.uniform(70.0, 95.0) if th_state == "pre-stressed" else random.uniform(30.0, 50.0),
            "gpu_mem_clock_mhz": 6000.0
        }

        config = {
            "config_id": f"C{(idx % 8) + 1:02d}",
            "backbone": backbone,
            "batch_size": batch_size,
            "precision": precision,
            "workers": workers,
            "resolution": 224
        }

        # Physical outcome dynamics simulation
        specs = BACKBONE_SPECS[backbone]
        load_factor = (specs["flops_g"] / 4.0) * (batch_size / 32.0) * (0.75 if precision == "AMP" else 1.0)
        temp_rise = load_factor * 18.0 + random.gauss(0, 1.5)
        peak_temp = min(94.0, init_temp + temp_rise)

        is_throttled = int(peak_temp >= 87.0 or (init_temp > 78.0 and load_factor > 0.8))

        # Convergence dynamics
        quality_potential = 0.92 if ("EfficientNet" in backbone or "ResNet-50" in backbone) else 0.88
        if is_throttled:
            quality_potential -= 0.06

        reached_target = int(quality_potential >= 0.85 and (random.random() > 0.05 if not is_throttled else random.random() > 0.55))
        best_f1 = quality_potential + random.uniform(-0.02, 0.02)

        if reached_target:
            speed_mult = 1.35 if is_throttled else 1.0
            time_to_target_s = (1200.0 / (specs["flops_g"] + 0.5)) * speed_mult * (0.8 if precision == "AMP" else 1.0) + random.uniform(-60, 60)
            avg_pwr = 35.0 + load_factor * 25.0
            energy_to_target_wh = (avg_pwr * (time_to_target_s / 3600.0)) + random.uniform(-1.5, 1.5)
        else:
            time_to_target_s = np.nan
            energy_to_target_wh = np.nan

        run_id = f"RUN_{idx:04d}_{config['config_id']}_{th_state}_s{seed}"

        # Build strict feature vector
        feature_dict = build_static_feature_dict(
            config=config,
            pre_run_state=pre_run,
            hardware_context={"gpu_vram_gb": 4.0, "ram_gb": 16.0},
            task_context={"num_train_images": 12000, "num_val_images": 2000, "num_classes": 20}
        )

        records.append({
            "run_id": run_id,
            "config_id": config["config_id"],
            "thermal_start_state": th_state,
            "seed": seed,
            **feature_dict,
            # Target labels
            "target_reached": reached_target,
            "target_energy_to_target_wh": energy_to_target_wh,
            "target_time_to_target_s": time_to_target_s,
            "full_run_gpu_temp_max_c": peak_temp,
            "throttled": is_throttled,
            "best_macro_f1": best_f1
        })

    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description="TATO v2 Dataset Builder & Anti-Leakage Guard")
    parser.add_argument("--profiling_index", type=str, default="data/profiling/profiling_index.csv")
    parser.add_argument("--output_path", type=str, default="data/processed/static_profiling_dataset.csv")
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--synthesize", type=int, default=0, help="Synthesize N realistic runs if real profiling index is missing")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)

    if args.synthesize > 0 or not os.path.exists(args.profiling_index):
        n_synth = args.synthesize if args.synthesize > 0 else 48
        print(f"[*] Synthesizing {n_synth} realistic profiling runs with physical dynamics...")
        df = synthesize_realistic_profiling_data(n_runs=n_synth)
    else:
        print(f"[*] Loading real profiling logs from: {args.profiling_index}")
        raw_df = pd.read_csv(args.profiling_index)

        def _val(row_obj, key, default):
            v = row_obj.get(key, default)
            return default if pd.isna(v) else v

        # Process each row into strict static feature vector
        records = []
        for _, row in raw_df.iterrows():
            config = {
                "config_id": _val(row, "config_id", "C01"),
                "backbone": _val(row, "backbone", "ResNet-50"),
                "batch_size": _val(row, "batch_size", 16),
                "precision": _val(row, "precision", "FP32"),
                "workers": _val(row, "workers", 4),
                "resolution": _val(row, "resolution", 224)
            }
            pre_run = {
                "gpu_temp_current_c": _val(row, "pre_run_gpu_temp_current_c", 50.0),
                "gpu_temp_mean_60s_c": _val(row, "pre_run_gpu_temp_mean_60s_c", _val(row, "pre_run_gpu_temp_current_c", 50.0)),
                "gpu_temp_max_60s_c": _val(row, "pre_run_gpu_temp_max_60s_c", _val(row, "pre_run_gpu_temp_current_c", 50.0)),
                "gpu_temp_slope_60s_c_per_s": _val(row, "pre_run_gpu_temp_slope_60s_c_per_s", 0.0),
                "cpu_temp_current_c": _val(row, "pre_run_cpu_temp_current_c", None),
                "ambient_temp_c": _val(row, "pre_run_ambient_temp_c", 28.0),
                "gpu_power_current_w": _val(row, "pre_run_gpu_power_current_w", 12.0),
                "gpu_util_current": _val(row, "pre_run_gpu_util_current", 0.0),
                "cpu_util_current": _val(row, "pre_run_cpu_util_current", 0.05),
                "ram_used_gb": _val(row, "pre_run_ram_used_gb", 4.0),
                "vram_used_gb": _val(row, "pre_run_vram_used_gb", 0.6),
                "gpu_fan_speed_pct": _val(row, "pre_run_gpu_fan_speed_pct", 30.0),
                "gpu_mem_clock_mhz": _val(row, "pre_run_gpu_mem_clock_mhz", 6000.0),
                "surface_temp_mean_c": _val(row, "pre_run_surface_temp_mean_c", 38.0),
                "surface_temp_max_c": _val(row, "pre_run_surface_temp_max_c", 41.5),
                "surface_temp_variance": _val(row, "pre_run_surface_temp_variance", 2.0),
                "surface_hotspot_ratio": _val(row, "pre_run_surface_hotspot_ratio", 0.04),
                "surface_cooling_rate": _val(row, "pre_run_surface_cooling_rate", 0.02),
            }
            hw_ctx = {
                "gpu_vram_gb": _val(row, "hardware_gpu_vram_gb", 4.0),
                "ram_gb": _val(row, "hardware_ram_gb", 16.0),
                "gpu_power_limit_w": _val(row, "hardware_gpu_power_limit_w", 60.0),
            }
            task_ctx = {
                "num_train_images": _val(row, "dataset_num_train_images", 12000),
                "num_val_images": _val(row, "dataset_num_val_images", 2000),
                "num_classes": _val(row, "dataset_num_classes", 20),
            }

            feat_dict = build_static_feature_dict(
                config=config,
                pre_run_state=pre_run,
                hardware_context=hw_ctx,
                task_context=task_ctx
            )

            rec = {
                "run_id": row.get("run_id"),
                "config_id": _val(row, "config_id", "C01"),
                "thermal_start_state": _val(row, "thermal_start_state", "unknown"),
                "seed": _val(row, "seed", 42),
                **feat_dict,
                # Target labels
                "target_reached": int(_val(row, "target_reached", 0)),
                "target_energy_to_target_wh": row.get("target_energy_to_target_wh"),
                "target_time_to_target_s": row.get("target_time_to_target_s"),
                "full_run_gpu_temp_max_c": row.get("full_run_gpu_temp_max_c"),
                "throttled": int(_val(row, "throttled", 0)),
            }
            if "best_macro_f1" in row:
                rec["best_macro_f1"] = row.get("best_macro_f1")
            if "best_quality_score" in row:
                rec["best_quality_score"] = row.get("best_quality_score")
            records.append(rec)
        df = pd.DataFrame(records)

    # Validate feature names against data leakage
    feature_cols = [c for c in df.columns if c.startswith(("config_", "hardware_", "dataset_", "pre_run_")) and not c.endswith("_id")]
    validate_static_feature_names(feature_cols)
    print(f"[+] Anti-leakage validation PASSED for all {len(feature_cols)} static input features.")

    # GroupKFold partitioning by run_id (TATO v2 Section 12.4)
    n_groups = int(df["run_id"].nunique()) if "run_id" in df.columns else len(df)
    effective_splits = min(args.n_splits, n_groups) if n_groups >= 2 else 1
    if effective_splits >= 2:
        gkf = GroupKFold(n_splits=effective_splits)
        df["fold"] = -1
        groups = df["run_id"].values
        for fold_idx, (train_idx, val_idx) in enumerate(gkf.split(df, groups=groups)):
            df.loc[val_idx, "fold"] = fold_idx
    else:
        df["fold"] = 0

    # Save processed dataset
    df.to_csv(args.output_path, index=False)
    print(f"[+] Processed static profiling dataset saved to: {args.output_path}")
    print(f"[+] Total runs: {len(df)} | Folds: {effective_splits} | Features: {len(feature_cols)}")

    # Generate and save RQ2 Ablation Datasets (Telemetry-only vs Telemetry + Thermography)
    from src.features.static_features import get_ablation_feature_subsets
    subsets = get_ablation_feature_subsets(feature_cols)
    out_dir = os.path.dirname(args.output_path)

    meta_cols = ["run_id", "config_id", "thermal_start_state", "seed", "fold",
                 "target_reached", "target_energy_to_target_wh", "target_time_to_target_s",
                 "full_run_gpu_temp_max_c", "throttled", "best_macro_f1", "best_quality_score"]
    meta_cols_present = [c for c in meta_cols if c in df.columns]

    df_tel_only = df[meta_cols_present + subsets["telemetry_only"]]
    ablation_tel_path = os.path.join(out_dir, "ablation_telemetry_only.csv")
    df_tel_only.to_csv(ablation_tel_path, index=False)
    print(f"[+] Ablation dataset (Model A: Telemetry-Only) saved to: {ablation_tel_path} ({len(subsets['telemetry_only'])} features)")

    df_tel_ir = df[meta_cols_present + subsets["telemetry_plus_ir"]]
    ablation_ir_path = os.path.join(out_dir, "ablation_telemetry_plus_ir.csv")
    df_tel_ir.to_csv(ablation_ir_path, index=False)
    print(f"[+] Ablation dataset (Model B: Telemetry + IR Thermography) saved to: {ablation_ir_path} ({len(subsets['telemetry_plus_ir'])} features)")


if __name__ == "__main__":
    main()
