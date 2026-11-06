"""
ENT Model Selection and Training CLI.
Supports:
1. Explicit model selection (MobileNetV3, EfficientNet, ResNet, DenseNet, ConvNeXt)
2. Automated Thermal-Aware Model Selection via TATO (auto_tato)
3. Multi-model comparative training benchmark on ENT datasets (train_all)
Compliant with TATO v2 Section 3, 4, 7, 8, 12, and 16.
"""
import os
import sys

# Ensure repository root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import json
import time
import argparse
import pandas as pd
import torch

from src.models import list_supported_models, BACKBONE_SPECS
from src.datasets import prepare_ent_manifest, generate_mock_ent_dataset
from src.training.trainer import ENTTrainer
from src.predictors.static_predictors import StaticPredictorSuite
from src.optimizer.selector import select_configuration
from src.telemetry.logger import EnhancedTelemetryLogger


def show_models():
    """Prints table of all available deep learning backbones."""
    print("=" * 65)
    print("     SUPPORTED ENT CLASSIFICATION MODELS & COMPLEXITY")
    print("=" * 65)
    print(f"{'Model Backbone':22s} | {'Parameters (M)':15s} | {'FLOPs (G)':10s}")
    print("-" * 65)
    for name, specs in BACKBONE_SPECS.items():
        print(f"{name:22s} | {specs['params_m']:15.2f} | {specs['flops_g']:10.2f}")
    print("=" * 65)
    print("Usage: python scripts/train_model.py --model <Model_Name> --data_dir <path>")


def train_single_model(
    model_name: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    class_names: list,
    args
) -> dict:
    """Trains one specific model on the ENT dataset."""
    print(f"\n[*] Initializing Training for: {model_name}")
    print(f"    - Training Images:   {len(train_df)}")
    print(f"    - Validation Images: {len(val_df)}")
    print(f"    - Target Classes:    {len(class_names)} ({class_names})")

    config = {
        "config_id": f"RUN_{model_name.replace('-', '_')}",
        "backbone": model_name,
        "batch_size": args.batch_size,
        "precision": args.precision,
        "workers": args.workers,
        "resolution": args.resolution,
        "safe_gpu_temp_c": args.safe_temp
    }

    is_cuda = torch.cuda.is_available() and args.device != "cpu"

    trainer = ENTTrainer(
        config=config,
        train_manifest=train_df,
        val_manifest=val_df,
        num_classes=len(class_names),
        target_macro_f1=args.target_macro_f1,
        max_epochs=args.epochs,
        lr=args.lr,
        device=args.device,
        force_mock_telemetry=(not is_cuda),
        run_id=f"RUN_{model_name}_{int(time.time())}"
    )

    summary, history_df, telemetry_df = trainer.run()

    # Save model weights checkpoint
    ckpt_dir = "outputs/checkpoints"
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, f"{model_name.replace('-', '_')}_best.pth")
    torch.save({
        "model_state_dict": trainer.model.state_dict(),
        "config": config,
        "class_names": class_names,
        "best_macro_f1": summary["best_macro_f1"],
        "final_macro_f1": summary["final_macro_f1"]
    }, ckpt_path)

    # Save training history
    hist_dir = "outputs/reports/training_histories"
    os.makedirs(hist_dir, exist_ok=True)
    hist_path = os.path.join(hist_dir, f"{model_name}_history.csv")
    history_df.to_csv(hist_path, index=False)

    print("\n" + "=" * 25 + f" {model_name} RESULTS " + "=" * 25)
    print(f"Target Reached ($Q^* \\ge {args.target_macro_f1}$): {'YES' if summary['target_reached'] else 'NO'}")
    print(f"Best Validation Macro-F1:     {summary['best_macro_f1']:.4f} (Epoch {summary['best_epoch']})")
    print(f"Final Validation Macro-F1:    {summary['final_macro_f1']:.4f}")
    print(f"Total Elapsed Time:           {summary['total_time_s']:.1f} s")
    print(f"Cumulative Energy:            {summary['total_energy_wh']:.2f} Wh")
    print(f"Peak GPU Temperature:         {summary['full_run_gpu_temp_max_c']:.1f} °C")
    print(f"Saved Checkpoint:             {ckpt_path}")
    print("=" * 65)

    return summary


def run_auto_tato_selection(train_df, val_df, class_names, args):
    """Uses TATO Constrained Selector to automatically select the optimal model & config."""
    print("\n[*] Querying TATO Thermal-Aware Optimizer for optimal model recommendation...")

    is_cuda = torch.cuda.is_available() and args.device != "cpu"
    logger = EnhancedTelemetryLogger(interval=0.5, force_mock=(not is_cuda))
    logger.start()
    time.sleep(3.0)
    pre_stats = logger.compute_window_stats(seconds=3.0)
    logger.stop()

    gpu_curr = pre_stats.get("gpu_temp_mean_c") or 55.0
    pre_run_state = {
        "gpu_temp_current_c": gpu_curr,
        "gpu_temp_mean_60s_c": pre_stats.get("gpu_temp_mean_c") or gpu_curr,
        "gpu_temp_max_60s_c": pre_stats.get("gpu_temp_max_c") or gpu_curr,
        "gpu_temp_slope_60s_c_per_s": pre_stats.get("gpu_temp_slope_c_per_s") or 0.0,
        "cpu_temp_current_c": pre_stats.get("cpu_temp_mean_c") or 50.0,
        "ambient_temp_c": 28.0,
        "gpu_power_current_w": pre_stats.get("gpu_power_mean_w") or 14.0,
        "gpu_util_current": 0.0,
        "cpu_util_current": 0.05,
        "ram_used_gb": 4.5,
        "vram_used_gb": 0.6
    }

    # Load candidate matrix
    matrix_path = "configs/candidate_matrix.json"
    with open(matrix_path, "r") as f:
        candidates = json.load(f)

    # Load static predictor suite
    model_suite_path = "outputs/models/static_predictor_suite.joblib"
    suite = StaticPredictorSuite.load(model_suite_path)

    request = {
        "request_id": f"AUTO_TATO_{int(time.time())}",
        "task": {
            "dataset_id": "Custom_ENT",
            "num_classes": len(class_names),
            "num_train_images": len(train_df),
            "num_val_images": len(val_df),
            "target_quality_metric": "macro_f1",
            "target_quality_value": args.target_macro_f1,
            "optimization_mode": args.mode
        },
        "hardware_context": {"gpu_vram_gb": 4.0, "ram_gb": 16.0},
        "pre_run_thermal_state": pre_run_state,
        "pre_run_performance_state": pre_run_state,
        "thermal_constraints": {
            "safe_gpu_temp_c": args.safe_temp,
            "max_throttle_probability": 0.20
        },
        "candidate_configurations": candidates
    }

    decision = select_configuration(request, predictor_suite=suite)
    if decision["decision"] != "START_TRAINING":
        print(f"[!] TATO Decision: {decision['decision']}")
        print(f"[!] Reason: {decision['decision_reason']}")
        return

    best_cfg = decision["selected_configuration"]
    print(f"\n[+] TATO Selected Model: {best_cfg['backbone']} (Config {best_cfg['config_id']})")
    print(f"    - Batch Size: {best_cfg['batch_size']} | Precision: {best_cfg['precision']} | Workers: {best_cfg['workers']}")
    print(f"    - Decision Reason: {decision['decision_reason']}")

    # Override arguments and train selected model
    args.batch_size = best_cfg["batch_size"]
    args.precision = best_cfg["precision"]
    args.workers = best_cfg["workers"]

    train_single_model(best_cfg["backbone"], train_df, val_df, class_names, args)


def run_train_all(train_df, val_df, class_names, args):
    """Trains a multi-model benchmark across key backbones."""
    models_to_benchmark = ["MobileNetV3-Small", "EfficientNet-B0", "ResNet-18", "ResNet-50"]
    print(f"\n[*] Starting multi-model benchmark across: {models_to_benchmark}")

    results = []
    for m in models_to_benchmark:
        res = train_single_model(m, train_df, val_df, class_names, args)
        results.append({
            "Model": m,
            "Target Reached": "YES" if res["target_reached"] else "NO",
            "Best Macro-F1": round(res["best_macro_f1"], 4),
            "Energy (Wh)": round(res["total_energy_wh"], 2),
            "Time (s)": round(res["total_time_s"], 1),
            "Peak Temp (°C)": round(res["full_run_gpu_temp_max_c"], 1)
        })

    summary_df = pd.DataFrame(results)
    out_path = "outputs/reports/models_benchmark_summary.csv"
    summary_df.to_csv(out_path, index=False)
    print("\n" + "=" * 30 + " ALL MODELS SUMMARY " + "=" * 30)
    print(summary_df.to_string(index=False))
    print(f"\n[+] Saved summary table to: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="ENT Deep Learning Model Selection and Training CLI")
    parser.add_argument("--list_models", action="store_true", help="List all supported deep learning model backbones")
    parser.add_argument("--model", type=str, default="EfficientNet-B0", help="Model backbone to train")
    parser.add_argument("--auto_tato", action="store_true", help="Let TATO automatically pick the optimal model & configuration")
    parser.add_argument("--train_all", action="store_true", help="Train and benchmark all major models sequentially")
    parser.add_argument("--data_dir", type=str, default="data/raw/mock_ent", help="Path to ENT dataset folder or CSV manifest")
    parser.add_argument("--epochs", type=int, default=10, help="Maximum training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--precision", type=str, default="AMP", choices=["AMP", "FP32"], help="Numerical precision")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--workers", type=int, default=0, help="PyTorch DataLoader worker count")
    parser.add_argument("--resolution", type=int, default=224, help="Image resolution")
    parser.add_argument("--target_macro_f1", type=float, default=0.85, help="Quality target metric threshold Q*")
    parser.add_argument("--safe_temp", type=float, default=88.0, help="Safe GPU temperature limit in °C")
    parser.add_argument("--mode", type=str, default="energy", choices=["energy", "time"], help="TATO optimization mode")
    parser.add_argument("--device", type=str, default=None, help="Device ('cuda' or 'cpu')")
    args = parser.parse_args()

    if args.list_models:
        show_models()
        return

    # Prepare dataset
    if not os.path.exists(args.data_dir):
        print(f"[*] Dataset not found at '{args.data_dir}'. Generating synthetic mock ENT dataset...")
        generate_mock_ent_dataset(
            output_dir="data/raw/mock_ent",
            num_train=80,
            num_val=30,
            num_classes=5
        )
        args.data_dir = "data/raw/mock_ent"

    manifest_or_csv = os.path.join(args.data_dir, "manifest.csv") if os.path.exists(os.path.join(args.data_dir, "manifest.csv")) else args.data_dir
    train_df, val_df, class_names = prepare_ent_manifest(manifest_or_csv)

    if args.auto_tato:
        run_auto_tato_selection(train_df, val_df, class_names, args)
    elif args.train_all:
        run_train_all(train_df, val_df, class_names, args)
    else:
        train_single_model(args.model, train_df, val_df, class_names, args)


if __name__ == "__main__":
    main()

