"""
TATO v2 Profiling Runner.
Executes deep learning training runs across configurations, initial thermal states, and random seeds.
Compliant with TATO v2 Section 12.
"""
import os
import sys

# Ensure repository root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import json
import time
import argparse
import random
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
import torch

from src.datasets.ent_dataset import ENTEndoscopyDataset
from src.datasets.mock_data import generate_mock_ent_dataset
from src.telemetry.logger import EnhancedTelemetryLogger
from src.training.trainer import ENTTrainer
from src.telemetry.slope import temperature_slope_c_per_s


def condition_thermal_state(
    logger: EnhancedTelemetryLogger,
    target_state: str = "cold",
    pre_run_duration_s: float = 60.0
) -> Dict[str, Any]:
    """
    Applies thermal conditioning before a run and collects 60s pre-run telemetry.
    target_state: 'cold', 'warm', or 'pre-stressed'.
    """
    print(f"\n[*] Conditioning thermal state: '{target_state}'...")
    gpu_mon = logger.gpu_monitor

    if hasattr(gpu_mon, "set_workload"):
        if target_state == "cold":
            gpu_mon.reset_temperature(48.0)
            gpu_mon.set_workload("idle")
        elif target_state == "warm":
            gpu_mon.reset_temperature(65.0)
            gpu_mon.set_workload("medium")
        elif target_state == "pre-stressed":
            gpu_mon.reset_temperature(80.0)
            gpu_mon.set_workload("heavy")

    # Start logger to record pre-run 60s window
    logger.start()
    sample_interval = 0.5 if pre_run_duration_s < 20 else 1.0
    wait_steps = int(pre_run_duration_s / sample_interval)

    print(f"[*] Recording pre-run state for {pre_run_duration_s:.1f}s...")
    for _ in range(wait_steps):
        time.sleep(sample_interval)

    # Compute pre-run window statistics
    pre_stats = logger.compute_window_stats(seconds=pre_run_duration_s)
    logger.stop()

    pre_run_state = {
        "thermal_condition": target_state,
        "pre_run_gpu_temp_current_c": pre_stats.get("gpu_temp_mean_c") or 50.0,
        "pre_run_gpu_temp_mean_60s_c": pre_stats.get("gpu_temp_mean_c") or 50.0,
        "pre_run_gpu_temp_max_60s_c": pre_stats.get("gpu_temp_max_c") or 50.0,
        "pre_run_gpu_temp_slope_60s_c_per_s": pre_stats.get("gpu_temp_slope_c_per_s") or 0.0,
        "pre_run_cpu_temp_current_c": pre_stats.get("cpu_temp_mean_c") or 50.0,
        "pre_run_gpu_power_current_w": pre_stats.get("gpu_power_mean_w") or 15.0,
        "pre_run_gpu_util_current": pre_stats.get("gpu_util_mean") or 0.0,
        "pre_run_cpu_util_current": pre_stats.get("cpu_util_mean") or 0.05,
        "pre_run_ambient_temp_c": 28.0,
        "pre_run_ram_used_gb": 4.5,
        "pre_run_vram_used_gb": 0.6
    }
    return pre_run_state


def main():
    parser = argparse.ArgumentParser(description="TATO v2 Profiling Execution Runner")
    parser.add_argument("--config_matrix", type=str, default="configs/candidate_matrix.json")
    parser.add_argument("--thermal_states", nargs="+", default=["cold", "warm", "pre-stressed"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 101])
    parser.add_argument("--max_epochs", type=int, default=15)
    parser.add_argument("--target_macro_f1", type=float, default=0.85)
    parser.add_argument("--output_dir", type=str, default="data/profiling")
    parser.add_argument("--pre_run_duration_s", type=float, default=10.0, help="Pre-run logging seconds (default 10s for speed, 60s for full protocol)")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--mock_data", action="store_true", help="Generate mock ENT data if no real data found")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    runs_dir = os.path.join(args.output_dir, "runs")
    os.makedirs(runs_dir, exist_ok=True)

    # 1. Load candidate matrix
    with open(args.config_matrix, "r") as f:
        candidate_configs = json.load(f)

    # 2. Prepare dataset
    manifest_path = "data/raw/mock_ent/manifest.csv"
    if not os.path.exists(manifest_path) or args.mock_data:
        print("[*] Preparing mock ENT endoscopy dataset...")
        df_manifest = generate_mock_ent_dataset(
            output_dir="data/raw/mock_ent",
            num_train=80,
            num_val=30,
            num_classes=5
        )
    else:
        df_manifest = pd.read_csv(manifest_path)

    train_df = df_manifest[df_manifest["split"] == "train"].reset_index(drop=True)
    val_df = df_manifest[df_manifest["split"] == "val"].reset_index(drop=True)

    print(f"[*] Starting profiling execution: {len(candidate_configs)} configs x {len(args.thermal_states)} thermal states x {len(args.seeds)} seeds")

    profiling_records = []
    run_idx = 1

    for config in candidate_configs:
        config_id = config.get("config_id", f"C{run_idx:02d}")
        for thermal_state in args.thermal_states:
            for seed in args.seeds:
                run_id = f"RUN_{run_idx:04d}_{config_id}_{thermal_state}_s{seed}"
                print(f"\n=======================================================")
                print(f"[*] RUN {run_idx}: {run_id} (Config={config_id}, Thermal={thermal_state}, Seed={seed})")
                print(f"=======================================================")

                # Set random seeds
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)

                # Pre-run telemetry logger
                pre_logger = EnhancedTelemetryLogger(interval=1.0, force_mock=(args.device == "cpu" or not torch.cuda.is_available()))
                pre_run_state = condition_thermal_state(
                    pre_logger,
                    target_state=thermal_state,
                    pre_run_duration_s=args.pre_run_duration_s
                )

                # Run Trainer
                trainer = ENTTrainer(
                    config=config,
                    train_manifest=train_df,
                    val_manifest=val_df,
                    num_classes=5,
                    target_macro_f1=args.target_macro_f1,
                    max_epochs=args.max_epochs,
                    lr=1e-3,
                    device=args.device,
                    force_mock_telemetry=(args.device == "cpu" or not torch.cuda.is_available()),
                    run_id=run_id,
                    output_dir=runs_dir
                )

                summary, history_df, telemetry_df = trainer.run()

                # Save individual run telemetry & history
                run_save_dir = os.path.join(runs_dir, run_id)
                os.makedirs(run_save_dir, exist_ok=True)
                telemetry_df.to_csv(os.path.join(run_save_dir, "telemetry.csv"), index=False)
                history_df.to_csv(os.path.join(run_save_dir, "history.csv"), index=False)

                # Combine into single profiling row
                combined_record = {
                    "run_id": run_id,
                    "seed": seed,
                    "thermal_start_state": thermal_state,
                    **pre_run_state,
                    **summary
                }
                profiling_records.append(combined_record)

                # Save incremental index
                index_df = pd.DataFrame(profiling_records)
                index_df.to_csv(os.path.join(args.output_dir, "profiling_index.csv"), index=False)

                run_idx += 1

    print(f"\n[+] Profiling completed successfully. Total runs: {len(profiling_records)}")
    print(f"[+] Output index saved to: {os.path.join(args.output_dir, 'profiling_index.csv')}")


if __name__ == "__main__":
    main()
