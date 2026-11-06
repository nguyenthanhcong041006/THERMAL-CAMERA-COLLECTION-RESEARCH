"""
End-to-End Live TATO v2 Execution Pipeline.
Orchestrates live telemetry conditioning, constrained configuration selection,
and training execution with early stopping.
Compliant with TATO v2 Section 3, 4, 7, and 16.
"""
import os
import sys

# Ensure repository root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import time
import json
import argparse
import pandas as pd
import torch

from src.hardware import get_hardware_monitor
from src.hardware.uti120_adapter import UTi120CameraAdapter
from src.predictors.virtual_sensor import VirtualSurfaceThermalSensor
from src.predictors.static_predictors import StaticPredictorSuite
from src.optimizer.selector import select_configuration
from src.training.trainer import ENTTrainer
from src.datasets.mock_data import generate_mock_ent_dataset
from src.telemetry.logger import EnhancedTelemetryLogger


def main():
    parser = argparse.ArgumentParser(description="TATO v2 End-to-End Live Pipeline Runner")
    parser.add_argument("--mode", type=str, default="energy", choices=["energy", "time"], help="Optimization objective")
    parser.add_argument("--target_macro_f1", type=float, default=0.85, help="Target quality metric threshold Q*")
    parser.add_argument("--safe_temp", type=float, default=88.0, help="Safe GPU temperature limit in °C")
    parser.add_argument("--max_time_min", type=float, default=45.0, help="Time budget in minutes")
    parser.add_argument("--max_energy_wh", type=float, default=35.0, help="Energy budget in Wh")
    parser.add_argument("--pre_run_duration_s", type=float, default=5.0, help="Seconds to sample pre-run hardware state")
    parser.add_argument("--model_suite", type=str, default="outputs/models/static_predictor_suite.joblib")
    parser.add_argument("--config_matrix", type=str, default="configs/candidate_matrix.json")
    parser.add_argument("--max_epochs", type=int, default=5)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    print("=" * 65)
    print("      TATO v2 — Thermal-Aware Training Optimizer Live Pipeline")
    print("=" * 65)

    # 1. Check or load Static Predictor Suite
    if not os.path.exists(args.model_suite):
        raise FileNotFoundError(f"Model suite '{args.model_suite}' not found. Please run train_static_predictors.py first.")

    print(f"[*] Loading StaticPredictorSuite from {args.model_suite}...")
    suite = StaticPredictorSuite.load(args.model_suite)

    # 2. Load candidate configurations
    with open(args.config_matrix, "r") as f:
        candidates = json.load(f)

    # 3. Sample Pre-run Hardware and Thermal Telemetry
    print(f"[*] Measuring live pre-run hardware state ({args.pre_run_duration_s:.1f}s window)...")
    is_cuda = torch.cuda.is_available() and args.device != "cpu"
    logger = EnhancedTelemetryLogger(interval=0.5, force_mock=(not is_cuda))
    logger.start()
    time.sleep(args.pre_run_duration_s)
    pre_stats = logger.compute_window_stats(seconds=args.pre_run_duration_s)
    logger.stop()

    # Query surface temperature (UTi120 camera or Virtual Sensor)
    v_sensor = VirtualSurfaceThermalSensor()
    v_sensor.fit(df=None)
    camera_adapter = UTi120CameraAdapter(fallback_virtual_sensor=v_sensor)
    surface_data = camera_adapter.capture_surface_temperature(current_telemetry=pre_stats)

    gpu_curr = pre_stats.get("gpu_temp_mean_c") or 55.0
    pre_run_state = {
        "gpu_temp_current_c": gpu_curr,
        "gpu_temp_mean_60s_c": pre_stats.get("gpu_temp_mean_c") or gpu_curr,
        "gpu_temp_max_60s_c": pre_stats.get("gpu_temp_max_c") or gpu_curr,
        "gpu_temp_slope_60s_c_per_s": pre_stats.get("gpu_temp_slope_c_per_s") or 0.0,
        "cpu_temp_current_c": pre_stats.get("cpu_temp_mean_c") or 50.0,
        "surface_temp_current_c": surface_data.get("surface_temp_virtual_c") or surface_data.get("surface_temp_measured_c") or 38.0,
        "ambient_temp_c": 28.0,
        "gpu_power_current_w": pre_stats.get("gpu_power_mean_w") or 14.0,
        "gpu_util_current": pre_stats.get("gpu_util_mean") or 0.0,
        "cpu_util_current": pre_stats.get("cpu_util_mean") or 0.05,
        "ram_used_gb": 4.5,
        "vram_used_gb": 0.6
    }

    print(f"[+] Pre-run State: GPU Temp = {pre_run_state['gpu_temp_current_c']:.1f}°C, "
          f"Slope = {pre_run_state['gpu_temp_slope_60s_c_per_s']:.3f}°C/s, "
          f"Surface = {pre_run_state['surface_temp_current_c']}°C ({surface_data['surface_temp_source']})")

    # 4. Formulate Request and Call Constrained Selector
    request = {
        "request_id": f"LIVE_REQ_{int(time.time())}",
        "task": {
            "dataset_id": "ENTRep_v1",
            "num_classes": 5,
            "num_train_images": 100,
            "num_val_images": 30,
            "target_quality_metric": "macro_f1",
            "target_quality_value": args.target_macro_f1,
            "optimization_mode": args.mode,
            "max_training_time_min": args.max_time_min,
            "max_energy_wh": args.max_energy_wh
        },
        "hardware_context": {
            "machine_id": "Current_Node",
            "gpu_vram_gb": 4.0,
            "ram_gb": 16.0
        },
        "pre_run_thermal_state": pre_run_state,
        "pre_run_performance_state": pre_run_state,
        "thermal_constraints": {
            "safe_gpu_temp_c": args.safe_temp,
            "safe_cpu_temp_c": 90.0,
            "max_throttle_probability": 0.20
        },
        "candidate_configurations": candidates
    }

    print(f"\n[*] Executing TATO Constrained Selector (Objective: min {args.mode.upper()})...")
    decision = select_configuration(request, predictor_suite=suite)

    print("\n" + "=" * 25 + " TATO DECISION " + "=" * 25)
    print(f"Decision: {decision['decision']}")
    print(f"Reason:   {decision['decision_reason']}")

    if decision["decision"] != "START_TRAINING":
        print("\n[!] Execution safely halted: No feasible configuration satisfies safety constraints.")
        print(f"Recommended actions: {decision.get('recommended_actions')}")
        return

    best_cfg = decision["selected_configuration"]
    print(f"Selected: Config {best_cfg['config_id']} -> Backbone={best_cfg['backbone']}, "
          f"Batch={best_cfg['batch_size']}, Precision={best_cfg['precision']}, Workers={best_cfg['workers']}")
    print(f"Predicted Metrics: Reach Prob={decision['predicted_probability_of_target']}, "
          f"Energy={decision['predicted_energy_to_target_wh']}Wh, Time={decision['predicted_time_to_target_min']}m, "
          f"Peak Temp={decision['predicted_peak_gpu_temp_c']}°C")
    print("=" * 65 + "\n")

    # 5. Execute Training with Selected Configuration
    print("[*] Launching training with selected configuration...")
    manifest_path = "data/raw/mock_ent/manifest.csv"
    if not os.path.exists(manifest_path):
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

    trainer = ENTTrainer(
        config=best_cfg,
        train_manifest=train_df,
        val_manifest=val_df,
        num_classes=5,
        target_macro_f1=args.target_macro_f1,
        max_epochs=args.max_epochs,
        lr=1e-3,
        device=args.device,
        force_mock_telemetry=(not is_cuda),
        run_id=f"LIVE_RUN_{best_cfg['config_id']}"
    )

    summary, history_df, telemetry_df = trainer.run()

    print("\n" + "=" * 25 + " RUN SUMMARY " + "=" * 25)
    print(f"Target Reached:       {'YES' if summary['target_reached'] else 'NO'}")
    print(f"Final Validation F1:  {summary['final_macro_f1']:.4f}")
    print(f"Total Elapsed Time:   {summary['total_time_s']:.1f}s")
    print(f"Cumulative Energy:    {summary['total_energy_wh']:.2f}Wh")
    print(f"Peak GPU Temp:        {summary['full_run_gpu_temp_max_c']:.1f}°C")
    print(f"Thermal Throttled:    {'YES' if summary['throttled'] else 'NO'}")
    print("=" * 65)


if __name__ == "__main__":
    main()

