"""
CLI Entrypoint for TATO v2 Static Selection.
Compliant with TATO v2 Sections 3.2, 3.4, and 7.
"""
import os
import sys

# Ensure repository root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import json
import argparse
from typing import Dict, Any

from src.predictors.static_predictors import StaticPredictorSuite
from src.optimizer.selector import select_configuration


def get_default_sample_request() -> Dict[str, Any]:
    """Returns sample request matching Section 3.2 of TATO v2 specification."""
    return {
        "request_id": "REQ_20261106_001",
        "timestamp": "2026-11-06T17:09:00+07:00",
        "task": {
            "dataset_id": "ENTRep_v1",
            "num_classes": 20,
            "num_train_images": 12000,
            "num_val_images": 2000,
            "target_quality_metric": "macro_f1",
            "target_quality_value": 0.85,
            "optimization_mode": "energy",
            "max_training_time_min": 45,
            "max_energy_wh": 35
        },
        "hardware_context": {
            "machine_id": "Laptop_A",
            "cpu_model": "Intel Core i7-12700H",
            "gpu_model": "RTX 3050 Laptop",
            "gpu_vram_gb": 4.0,
            "ram_gb": 16.0,
            "gpu_power_limit_w": 60.0,
            "os": "Windows 11",
            "cuda_version": "12.4",
            "pytorch_version": "2.5.1"
        },
        "pre_run_thermal_state": {
            "gpu_temp_current_c": 58.2,
            "cpu_temp_current_c": 55.4,
            "surface_temp_current_c": 36.4,
            "surface_temp_mean_c": 36.2,
            "surface_temp_max_c": 39.8,
            "surface_temp_variance": 1.85,
            "surface_hotspot_ratio": 0.02,
            "surface_cooling_rate": 0.025,
            "ambient_temp_current_c": 28.0,
            "gpu_temp_mean_60s_c": 57.8,
            "gpu_temp_max_60s_c": 59.0,
            "gpu_temp_slope_60s_c_per_s": 0.01
        },
        "pre_run_performance_state": {
            "gpu_util_current": 0.0,
            "cpu_util_current": 0.05,
            "gpu_power_current_w": 12.0,
            "system_power_current_w": 25.0,
            "ram_used_gb": 5.2,
            "vram_used_gb": 0.6,
            "gpu_fan_speed_pct": 35.0,
            "gpu_mem_clock_mhz": 6000.0
        },
        "thermal_constraints": {
            "safe_gpu_temp_c": 88.0,
            "safe_cpu_temp_c": 90.0,
            "safe_surface_temp_c": 48.0,
            "max_throttle_probability": 0.20
        },
        "candidate_configurations": [
            {
                "config_id": "C01",
                "backbone": "MobileNetV3-Small",
                "batch_size": 16,
                "precision": "FP32",
                "workers": 2,
                "resolution": 224
            },
            {
                "config_id": "C02",
                "backbone": "MobileNetV3-Small",
                "batch_size": 32,
                "precision": "AMP",
                "workers": 4,
                "resolution": 224
            },
            {
                "config_id": "C03",
                "backbone": "EfficientNet-B0",
                "batch_size": 16,
                "precision": "FP32",
                "workers": 4,
                "resolution": 224
            },
            {
                "config_id": "C04",
                "backbone": "EfficientNet-B0",
                "batch_size": 32,
                "precision": "AMP",
                "workers": 4,
                "resolution": 224
            },
            {
                "config_id": "C05",
                "backbone": "EfficientNet-B0",
                "batch_size": 64,
                "precision": "AMP",
                "workers": 4,
                "resolution": 224
            },
            {
                "config_id": "C06",
                "backbone": "ResNet-18",
                "batch_size": 32,
                "precision": "FP32",
                "workers": 4,
                "resolution": 224
            },
            {
                "config_id": "C07",
                "backbone": "ResNet-50",
                "batch_size": 16,
                "precision": "AMP",
                "workers": 4,
                "resolution": 224
            },
            {
                "config_id": "C08",
                "backbone": "ResNet-50",
                "batch_size": 32,
                "precision": "AMP",
                "workers": 4,
                "resolution": 224
            }
        ]
    }


def main():
    parser = argparse.ArgumentParser(description="TATO v2 Static Configuration Selector")
    parser.add_argument("--request_file", type=str, default=None, help="Path to input JSON request")
    parser.add_argument("--model_path", type=str, default="outputs/models/static_predictor_suite.joblib")
    parser.add_argument("--output_file", type=str, default=None, help="Optional output JSON path")
    parser.add_argument("--mode", type=str, choices=["energy", "time"], default=None, help="Override optimization mode")
    args = parser.parse_args()

    # Load request
    if args.request_file and os.path.exists(args.request_file):
        with open(args.request_file, "r") as f:
            request = json.load(f)
    else:
        print("[*] No request file provided. Using canonical TATO v2 Section 3.2 sample request.")
        request = get_default_sample_request()

    if args.mode:
        request["task"]["optimization_mode"] = args.mode

    # Load model suite
    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"Model file not found: {args.model_path}. Please run train_static_predictors.py first.")

    suite = StaticPredictorSuite.load(args.model_path)

    # Run selection
    decision = select_configuration(request, predictor_suite=suite)

    # Print formatted output JSON
    output_json_str = json.dumps(decision, indent=2)
    print("\n================ TATO v2 DECISION OUTPUT ================")
    print(output_json_str)
    print("=========================================================\n")

    if args.output_file:
        os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
        with open(args.output_file, "w") as f:
            f.write(output_json_str)
        print(f"[+] Decision written to: {args.output_file}")


if __name__ == "__main__":
    main()

