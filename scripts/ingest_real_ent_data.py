"""
Real ENT Data ETL & Synchronization Pipeline for TATO v2.
Fuses UNI-T UTi120M thermal camera sessions (frames.csv + memmap temps.raw),
Linux AMD Radeon RX 570 / CPU-RAM telemetry logs, and ENT training outputs
(Throat BAGLS segmentation + Ear/Nose classification), supporting both Unix timestamp
alignment and relative-time (t_rel_s) alignment when Linux/Windows clocks differ.
"""
import os
import sys
import json
from typing import Dict, Any, List, Optional, Tuple
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd

from src.models.backbones import normalize_backbone_name
from src.thermal_cam.roi import ThermalROIExtractor

REPO_ROOT = Path(__file__).resolve().parents[1]
VIDEOS_DIR = REPO_ROOT / "collect_dataset" / "outputs" / "videos"
TELE_DIR = REPO_ROOT / "collect_dataset" / "outputs" / "telemetry trained"
RESULTS_DIR = REPO_ROOT / "collect_dataset" / "outputs" / "all_ent_results"
EAR_NOSE_20EP_DIR = REPO_ROOT / "collect_dataset" / "outputs" / "ban_giao_tai_mui_20ep"
THROAT_BENCHMARK_CSV = RESULTS_DIR / "hong" / "outputs" / "bagls_seg" / "benchmark_results.csv"

RUN_REGISTRY: List[Dict[str, Any]] = [
    # === PRIMARY 11 FULL-MODAL 20-EPOCH ENT RUNS ===
    # --- THROAT (BAGLS Segmentation, 28/11, FP32, 256x256, train=9440, val=950, classes=4) ---
    {"run_id": "ENT_THROAT_UNET_LITE_20261128", "config_id": "C05", "organ": "Throat", "backbone": "U-Net lite", "batch_size": 16, "precision": "FP32", "workers": 4, "resolution": 256, "dataset_num_train_images": 9440, "dataset_num_val_images": 950, "dataset_num_classes": 4, "target_metric": "val_mean_dice", "target_threshold": 0.80, "video_dir": "REC_20261128_080805_manual", "telemetry_path": "hong/hong_unet_lite_amd_rx570_20261128_080809.csv", "tele_root": "tele", "benchmark_run_id": "20261128-080815_S01_unet_lite_clahe0_s42_561301", "epoch_csv_path": None, "epoch_root": "results", "align_mode": "unix", "is_primary_20ep": True, "notes": "Primary 20ep full-modal: UTi120M + AMD RX 570 + BAGLS"},
    {"run_id": "ENT_THROAT_UNET_RESNET18_20261128", "config_id": "C06", "organ": "Throat", "backbone": "U-Net ResNet-18", "batch_size": 16, "precision": "FP32", "workers": 4, "resolution": 256, "dataset_num_train_images": 9440, "dataset_num_val_images": 950, "dataset_num_classes": 4, "target_metric": "val_mean_dice", "target_threshold": 0.80, "video_dir": "REC_20261128_105728_manual", "telemetry_path": "hong/hong_unet_resnet18_amd_rx570_20261128_105733.csv", "tele_root": "tele", "benchmark_run_id": "20261128-105736_S01_unet_resnet18_clahe0_s42_58bf06", "epoch_csv_path": None, "epoch_root": "results", "align_mode": "unix", "is_primary_20ep": True, "notes": "Primary 20ep full-modal: UTi120M + AMD RX 570 + BAGLS"},
    {"run_id": "ENT_THROAT_LRASPP_MNV3_20261128", "config_id": "C07", "organ": "Throat", "backbone": "LR-ASPP MobileNetV3", "batch_size": 16, "precision": "FP32", "workers": 4, "resolution": 256, "dataset_num_train_images": 9440, "dataset_num_val_images": 950, "dataset_num_classes": 4, "target_metric": "val_mean_dice", "target_threshold": 0.80, "video_dir": "REC_20261128_142552_manual", "telemetry_path": "hong/hong_lraspp_mobilenet_v3_amd_rx570_20261128_142557.csv", "tele_root": "tele", "benchmark_run_id": "20261128-142600_S01_lraspp_mobilenet_v3_clahe0_s42_b328c8", "epoch_csv_path": None, "epoch_root": "results", "align_mode": "unix", "is_primary_20ep": True, "notes": "Primary 20ep full-modal: UTi120M + AMD RX 570 + BAGLS"},
    # --- EAR (Ear Classification, 30/11, AMP, 224x224, train=615, val=177, classes=2) ---
    {"run_id": "ENT_EAR_RESNET50_20261130", "config_id": "C03", "organ": "Ear", "backbone": "ResNet-50", "batch_size": 16, "precision": "AMP", "workers": 4, "resolution": 224, "dataset_num_train_images": 615, "dataset_num_val_images": 177, "dataset_num_classes": 2, "target_metric": "val_macro_f1", "target_threshold": 0.85, "video_dir": "REC_20261130_160343_manual", "telemetry_path": "telemetry/telemetry_tai_resnet50_amd_rx570.csv", "tele_root": "ear_nose_20ep", "benchmark_run_id": None, "epoch_csv_path": "epoch_metrics/tai_resnet50_epoch_metrics.csv", "epoch_root": "ear_nose_20ep", "align_mode": "relative", "is_primary_20ep": True, "notes": "Primary 20ep full-modal: 1Hz UTi120M + AMD RX 570 + Ear metrics (relative sync)"},
    {"run_id": "ENT_EAR_SWIN_T_20261130", "config_id": "C04", "organ": "Ear", "backbone": "Swin-T", "batch_size": 16, "precision": "AMP", "workers": 4, "resolution": 224, "dataset_num_train_images": 615, "dataset_num_val_images": 177, "dataset_num_classes": 2, "target_metric": "val_macro_f1", "target_threshold": 0.85, "video_dir": "REC_20261130_162209_manual", "telemetry_path": "telemetry/telemetry_tai_swin_t_amd_rx570.csv", "tele_root": "ear_nose_20ep", "benchmark_run_id": None, "epoch_csv_path": "epoch_metrics/tai_swin_t_epoch_metrics.csv", "epoch_root": "ear_nose_20ep", "align_mode": "relative", "is_primary_20ep": True, "notes": "Primary 20ep full-modal: 1Hz UTi120M + AMD RX 570 + Ear metrics (relative sync)"},
    {"run_id": "ENT_EAR_MOBILENETV2_20261130", "config_id": "C01", "organ": "Ear", "backbone": "MobileNetV2", "batch_size": 16, "precision": "AMP", "workers": 4, "resolution": 224, "dataset_num_train_images": 615, "dataset_num_val_images": 177, "dataset_num_classes": 2, "target_metric": "val_macro_f1", "target_threshold": 0.85, "video_dir": "REC_20261130_164633_manual", "telemetry_path": "telemetry/telemetry_tai_mobilenetv2_amd_rx570.csv", "tele_root": "ear_nose_20ep", "benchmark_run_id": None, "epoch_csv_path": "epoch_metrics/tai_mobilenetv2_epoch_metrics.csv", "epoch_root": "ear_nose_20ep", "align_mode": "relative", "is_primary_20ep": True, "notes": "Primary 20ep full-modal: 1Hz UTi120M + AMD RX 570 + Ear metrics (relative sync)"},
    {"run_id": "ENT_EAR_DENSENET121_20261130", "config_id": "C02", "organ": "Ear", "backbone": "DenseNet-121", "batch_size": 16, "precision": "AMP", "workers": 4, "resolution": 224, "dataset_num_train_images": 615, "dataset_num_val_images": 177, "dataset_num_classes": 2, "target_metric": "val_macro_f1", "target_threshold": 0.85, "video_dir": "REC_20261130_165020_manual", "telemetry_path": "telemetry/telemetry_tai_densenet121_amd_rx570.csv", "tele_root": "ear_nose_20ep", "benchmark_run_id": None, "epoch_csv_path": "epoch_metrics/tai_densenet121_epoch_metrics.csv", "epoch_root": "ear_nose_20ep", "align_mode": "relative", "is_primary_20ep": True, "notes": "Primary 20ep full-modal: 1Hz UTi120M + AMD RX 570 + Ear metrics (relative sync)"},
    # --- NOSE (Nose Classification, 30/11, AMP, 224x224, train=3457, val=987, classes=2) ---
    {"run_id": "ENT_NOSE_RESNET50_20261130", "config_id": "C03", "organ": "Nose", "backbone": "ResNet-50", "batch_size": 16, "precision": "AMP", "workers": 4, "resolution": 224, "dataset_num_train_images": 3457, "dataset_num_val_images": 987, "dataset_num_classes": 2, "target_metric": "val_macro_f1", "target_threshold": 0.85, "video_dir": "REC_20261130_170742_manual", "telemetry_path": "telemetry/telemetry_mui_resnet50_amd_rx570.csv", "tele_root": "ear_nose_20ep", "benchmark_run_id": None, "epoch_csv_path": "epoch_metrics/mui_resnet50_epoch_metrics.csv", "epoch_root": "ear_nose_20ep", "align_mode": "relative", "is_primary_20ep": True, "notes": "Primary 20ep full-modal: 1Hz UTi120M + AMD RX 570 + Nose metrics (relative sync)"},
    {"run_id": "ENT_NOSE_SWIN_T_20261130", "config_id": "C04", "organ": "Nose", "backbone": "Swin-T", "batch_size": 16, "precision": "AMP", "workers": 4, "resolution": 224, "dataset_num_train_images": 3457, "dataset_num_val_images": 987, "dataset_num_classes": 2, "target_metric": "val_macro_f1", "target_threshold": 0.85, "video_dir": "REC_20261130_173141_manual", "telemetry_path": "telemetry/telemetry_mui_swin_t_amd_rx570.csv", "tele_root": "ear_nose_20ep", "benchmark_run_id": None, "epoch_csv_path": "epoch_metrics/mui_swin_t_epoch_metrics.csv", "epoch_root": "ear_nose_20ep", "align_mode": "relative", "is_primary_20ep": True, "notes": "Primary 20ep full-modal: 1Hz UTi120M + AMD RX 570 + Nose metrics (relative sync)"},
    {"run_id": "ENT_NOSE_MOBILENETV2_20261130", "config_id": "C01", "organ": "Nose", "backbone": "MobileNetV2", "batch_size": 16, "precision": "AMP", "workers": 4, "resolution": 224, "dataset_num_train_images": 3457, "dataset_num_val_images": 987, "dataset_num_classes": 2, "target_metric": "val_macro_f1", "target_threshold": 0.85, "video_dir": "REC_20261130_180134_manual", "telemetry_path": "telemetry/telemetry_mui_mobilenetv2_amd_rx570.csv", "tele_root": "ear_nose_20ep", "benchmark_run_id": None, "epoch_csv_path": "epoch_metrics/mui_mobilenetv2_epoch_metrics.csv", "epoch_root": "ear_nose_20ep", "align_mode": "relative", "is_primary_20ep": True, "notes": "Primary 20ep full-modal: 1Hz UTi120M + AMD RX 570 + Nose metrics (relative sync)"},
    {"run_id": "ENT_NOSE_DENSENET121_20261130", "config_id": "C02", "organ": "Nose", "backbone": "DenseNet-121", "batch_size": 16, "precision": "AMP", "workers": 4, "resolution": 224, "dataset_num_train_images": 3457, "dataset_num_val_images": 987, "dataset_num_classes": 2, "target_metric": "val_macro_f1", "target_threshold": 0.85, "video_dir": "REC_20261130_181240_manual", "telemetry_path": "telemetry/telemetry_mui_densenet121_amd_rx570.csv", "tele_root": "ear_nose_20ep", "benchmark_run_id": None, "epoch_csv_path": "epoch_metrics/mui_densenet121_epoch_metrics.csv", "epoch_root": "ear_nose_20ep", "align_mode": "relative", "is_primary_20ep": True, "notes": "Primary 20ep full-modal: 1Hz UTi120M + AMD RX 570 + Nose metrics (relative sync)"},
    # === ADDITIONAL AMD RX 570 & LEGACY RUNS (19/11 - 28/11) ===
    {"run_id": "ENT_NOSE_RESNET50_AMD_20261128", "config_id": "C03", "organ": "Nose", "backbone": "ResNet-50", "batch_size": 16, "precision": "AMP", "workers": 4, "resolution": 224, "dataset_num_train_images": 3457, "dataset_num_val_images": 987, "dataset_num_classes": 2, "target_metric": "val_macro_f1", "target_threshold": 0.85, "video_dir": None, "telemetry_path": "mui/mui_resnet50_amd_rx570_20261128_140326.csv", "tele_root": "tele", "benchmark_run_id": None, "epoch_csv_path": "tai_mui/outputs_nose_resnet50/epoch_metrics_table_nose_resnet50.csv", "epoch_root": "results", "align_mode": "unix", "is_primary_20ep": False, "notes": "Extra AMD RX 570 GPU telemetry + Nose metrics; no video"},
    {"run_id": "ENT_NOSE_RESNET50_AMD_20261119", "config_id": "C03", "organ": "Nose", "backbone": "ResNet-50", "batch_size": 16, "precision": "AMP", "workers": 4, "resolution": 224, "dataset_num_train_images": 3457, "dataset_num_val_images": 987, "dataset_num_classes": 2, "target_metric": "val_macro_f1", "target_threshold": 0.85, "video_dir": None, "telemetry_path": "mui/mui_resnet50_amd_rx570_20261119_211616.csv", "tele_root": "tele", "benchmark_run_id": None, "epoch_csv_path": "tai_mui/outputs_nose_resnet50/epoch_metrics_table_nose_resnet50.csv", "epoch_root": "results", "align_mode": "unix", "is_primary_20ep": False, "notes": "Extra AMD RX 570 GPU telemetry + Nose metrics; no video"},
]


def _integrate_trapz(y: np.ndarray, x: np.ndarray) -> float:
    """NumPy 1.x/2.x compatible trapezoidal integration."""
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))


def _compute_slope(timestamps: np.ndarray, values: np.ndarray) -> float:
    if len(timestamps) < 2 or np.ptp(timestamps) <= 0:
        return 0.0
    dt = timestamps - timestamps[0]
    slope, _ = np.polyfit(dt, values, 1)
    return float(slope)


def extract_ir_session(
    video_folder_name: str,
    t_tele_start: Optional[float] = None,
    align_mode: str = "unix"
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Reads multi-segment UTi120M frames.csv and memmapped temps.raw at 1Hz."""
    vdir = VIDEOS_DIR / video_folder_name
    session_json_path = vdir / "session.json"
    meta = json.loads(session_json_path.read_text(encoding="utf-8")) if session_json_path.exists() else {}
    cam = meta.get("camera_settings_at_start", {})
    ambient_temp = float(cam.get("ambient_temp", 23.5))
    emissivity = float(cam.get("emissivity", 0.65))

    extractor = ThermalROIExtractor(hotspot_threshold_c=ambient_temp + 5.0)
    sampled_rows: List[Dict[str, Any]] = []

    for fc in sorted(vdir.glob("*_frames.csv")):
        df = pd.read_csv(fc)
        if df.empty:
            continue
        h, w = int(df["height"].iloc[0]), int(df["width"].iloc[0])
        n_total = len(df)
        raw_path = fc.with_name(fc.name.replace("_frames.csv", "_temps.raw"))
        has_raw = raw_path.exists() and raw_path.stat().st_size == n_total * h * w * 2
        mm = np.memmap(raw_path, dtype="<i2", mode="r", shape=(n_total, h, w)) if has_raw else None

        valid_mask = pd.Series(True, index=df.index)
        if "is_new_frame" in df.columns:
            valid_mask &= df["is_new_frame"] == 1
        if "calibrating" in df.columns:
            valid_mask &= df["calibrating"] == 0
        valid_df = df[valid_mask].copy()
        if valid_df.empty:
            valid_df = df.copy()

        valid_df["sec"] = valid_df["unix_time"].astype(np.int64)
        sampled = valid_df.drop_duplicates(subset=["sec"], keep="first")

        for orig_idx, r in sampled.iterrows():
            row_rec: Dict[str, Any] = {
                "timestamp": float(r["unix_time"]),
                "surface_temp_mean_c": float(r["mean_c"]),
                "surface_temp_max_c": float(r["max_c"]),
                "surface_temp_min_c": float(r["min_c"]),
                "surface_temp_center_c": float(r["center_c"]),
                "fpa_temp_c": float(r["fpa_c"]) if "fpa_c" in r and pd.notna(r["fpa_c"]) else np.nan,
            }
            if mm is not None:
                temp_map = mm[int(orig_idx)].astype(np.float32) / 50.0
                row_rec["surface_temp_variance"] = round(float(np.var(temp_map)), 3)
                row_rec["surface_hotspot_ratio"] = round(float(np.mean(temp_map >= (ambient_temp + 5.0))), 4)
                for k, v in extractor.extract_spatial_features(temp_map).items():
                    row_rec[f"roi_{k}"] = v
            else:
                row_rec["surface_temp_variance"] = np.nan
                row_rec["surface_hotspot_ratio"] = np.nan
            sampled_rows.append(row_rec)

        if mm is not None:
            del mm

    ir_df = pd.DataFrame(sampled_rows).sort_values("timestamp").reset_index(drop=True)
    if ir_df.empty:
        raise ValueError(f"No thermal frames extracted from {vdir}")

    t_start = float(ir_df["timestamp"].iloc[0])
    t_end = float(ir_df["timestamp"].iloc[-1])
    ir_df["t_rel_s"] = (ir_df["timestamp"] - t_start).round(3)

    if align_mode == "relative":
        pre_df = ir_df[ir_df["t_rel_s"] <= 17.0]
    else:
        pre_end = min(t_tele_start + 15.0, t_start + 30.0) if (t_tele_start is not None and t_start < t_tele_start) else (t_start + 30.0)
        pre_df = ir_df[ir_df["timestamp"] <= pre_end]
    if pre_df.empty:
        pre_df = ir_df.iloc[:1]

    _, cooling_rate = extractor.compute_temporal_dynamics(
        pre_df["timestamp"].tolist(), pre_df["surface_temp_mean_c"].tolist()
    )
    head_df = ir_df[ir_df["timestamp"] <= t_start + 10.0]
    tail_df = ir_df[ir_df["timestamp"] >= t_end - 10.0]
    full_slope = _compute_slope(ir_df["timestamp"].values, ir_df["surface_temp_mean_c"].values)

    summary: Dict[str, Any] = {
        "has_ir": True,
        "ir_start_unix": t_start,
        "ir_end_unix": t_end,
        "ir_duration_s": round(t_end - t_start, 1),
        "ir_samples_1hz": int(len(ir_df)),
        "ir_emissivity": emissivity,
        "pre_run_ambient_temp_c": ambient_temp,
        "pre_run_surface_temp_mean_c": round(float(pre_df["surface_temp_mean_c"].mean()), 3),
        "pre_run_surface_temp_max_c": round(float(pre_df["surface_temp_max_c"].max()), 3),
        "pre_run_surface_temp_variance": round(float(pre_df["surface_temp_variance"].mean()), 3),
        "pre_run_surface_hotspot_ratio": round(float(pre_df["surface_hotspot_ratio"].mean()), 4),
        "pre_run_surface_cooling_rate": float(cooling_rate),
        "full_run_surface_temp_mean_c": round(float(ir_df["surface_temp_mean_c"].mean()), 3),
        "full_run_surface_temp_max_c": round(float(ir_df["surface_temp_max_c"].max()), 3),
        "full_run_surface_temp_delta_c": round(
            float(tail_df["surface_temp_mean_c"].mean() - head_df["surface_temp_mean_c"].mean()), 3
        ),
        "full_run_surface_rise_rate_c_per_s": round(full_slope, 6),
    }
    for roi_col in [c for c in ir_df.columns if c.startswith("roi_") and c.endswith("_mean_c")]:
        summary[f"pre_run_{roi_col}"] = round(float(pre_df[roi_col].mean()), 3)
    return summary, ir_df


def extract_telemetry_session(tele_rel_path: str, tele_root: str = "tele") -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Loads AMD RX 570 sysfs telemetry or fallback CPU/RAM telemetry CSV."""
    root_dir = EAR_NOSE_20EP_DIR if tele_root == "ear_nose_20ep" else TELE_DIR
    raw = pd.read_csv(root_dir / tele_rel_path)
    df = pd.DataFrame()
    df["timestamp"] = raw["timestamp"].astype(float)
    temp_col = "gpu_temp_current_c" if "gpu_temp_current_c" in raw.columns else ("gpu_temp_c" if "gpu_temp_c" in raw.columns else None)
    df["gpu_temp_current_c"] = pd.to_numeric(raw[temp_col], errors="coerce") if temp_col else np.nan

    for col in ("gpu_power_w", "gpu_clock_mhz", "gpu_mem_clock_mhz", "gpu_util", "gpu_mem_util",
                "gpu_mem_used_gb", "gpu_mem_total_gb", "cpu_temp_current_c", "cpu_util", "ram_used_gb"):
        df[col] = pd.to_numeric(raw[col], errors="coerce") if col in raw.columns else np.nan

    df["gpu_throttled"] = pd.to_numeric(raw["gpu_throttled"], errors="coerce").fillna(0).astype(int) if "gpu_throttled" in raw.columns else 0
    df = df.sort_values("timestamp").reset_index(drop=True)

    t0, t1 = float(df["timestamp"].iloc[0]), float(df["timestamp"].iloc[-1])
    df["t_rel_s"] = (df["timestamp"] - t0).round(3)
    has_gpu = bool(df["gpu_temp_current_c"].notna().any() and df["gpu_power_w"].notna().any())

    if has_gpu:
        active = df[(df["gpu_util"].fillna(0) > 0.1) | (df["gpu_power_w"].fillna(0) > 15.0)]
        t_act0 = float(active["timestamp"].iloc[0]) if not active.empty else t0
        t_act1 = float(active["timestamp"].iloc[-1]) if not active.empty else t1
        # Use genuine idle samples prior to training ramp when available (first <= 15s)
        idle_end = min(t0 + 15.0, max(t0 + 5.0, t_act0 - 1.0)) if t_act0 > t0 + 2.0 else (t0 + 10.0)
        pre = df[df["timestamp"] <= idle_end]
    else:
        t_act0, t_act1 = t0, t1
        pre = df[df["timestamp"] <= t0 + 10.0]

    if pre.empty:
        pre = df.iloc[:1]

    pre_gpu_temp = float(pre["gpu_temp_current_c"].dropna().iloc[0]) if has_gpu else np.nan
    pre_gpu_slope = (
        round(_compute_slope(pre["timestamp"].values, pre["gpu_temp_current_c"].values), 5)
        if has_gpu and pre["gpu_temp_current_c"].notna().sum() >= 2 else np.nan
    )
    if has_gpu:
        vp = df[df["gpu_power_w"].notna()]
        energy_wh = _integrate_trapz(vp["gpu_power_w"].values, vp["timestamp"].values) / 3600.0
    else:
        energy_wh = np.nan

    summary: Dict[str, Any] = {
        "has_telemetry": True,
        "has_gpu_sensor": has_gpu,
        "tele_start_unix": t0,
        "tele_end_unix": t1,
        "tele_duration_s": round(t1 - t0, 1),
        "tele_active_start_unix": t_act0,
        "tele_active_end_unix": t_act1,
        "tele_active_duration_s": round(t_act1 - t_act0, 1),
        "tele_samples_1hz": int(len(df)),
        "pre_run_gpu_temp_current_c": round(pre_gpu_temp, 2) if pd.notna(pre_gpu_temp) else np.nan,
        "pre_run_gpu_temp_mean_60s_c": round(float(pre["gpu_temp_current_c"].mean()), 2) if has_gpu else np.nan,
        "pre_run_gpu_temp_max_60s_c": round(float(pre["gpu_temp_current_c"].max()), 2) if has_gpu else np.nan,
        "pre_run_gpu_temp_slope_60s_c_per_s": pre_gpu_slope,
        "pre_run_cpu_temp_current_c": round(float(pre["cpu_temp_current_c"].mean()), 2) if pre["cpu_temp_current_c"].notna().any() else np.nan,
        "pre_run_gpu_power_current_w": round(float(pre["gpu_power_w"].mean()), 2) if has_gpu else np.nan,
        "pre_run_gpu_util_current": round(float(pre["gpu_util"].mean()), 4) if df["gpu_util"].notna().any() else np.nan,
        "pre_run_cpu_util_current": round(float(pre["cpu_util"].mean()), 4) if df["cpu_util"].notna().any() else 0.05,
        "pre_run_ram_used_gb": round(float(pre["ram_used_gb"].mean()), 3) if df["ram_used_gb"].notna().any() else np.nan,
        "pre_run_vram_used_gb": round(float(pre["gpu_mem_used_gb"].mean()), 3) if df["gpu_mem_used_gb"].notna().any() else np.nan,
        "full_run_gpu_temp_max_c": round(float(df["gpu_temp_current_c"].max()), 2) if has_gpu else np.nan,
        "full_run_gpu_temp_mean_c": round(float(df["gpu_temp_current_c"].mean()), 2) if has_gpu else np.nan,
        "full_run_gpu_power_mean_w": round(float(df["gpu_power_w"].mean()), 2) if has_gpu else np.nan,
        "full_run_gpu_power_max_w": round(float(df["gpu_power_w"].max()), 2) if has_gpu else np.nan,
        "full_run_energy_wh": round(float(energy_wh), 4) if pd.notna(energy_wh) else np.nan,
        "throttled": int(df["gpu_throttled"].max() > 0) if has_gpu else 0,
    }
    return summary, df


def _compute_energy_up_to(tele_df: pd.DataFrame, t_start: float, duration_s: float) -> float:
    if tele_df.empty or pd.isna(duration_s) or not tele_df["gpu_power_w"].notna().any():
        return np.nan
    t_win_start = max(float(tele_df["timestamp"].iloc[0]), float(t_start))
    t_win_end = min(float(tele_df["timestamp"].iloc[-1]), t_win_start + float(duration_s))
    sub = tele_df[(tele_df["timestamp"] >= t_win_start) & (tele_df["timestamp"] <= t_win_end)]
    if len(sub) < 2:
        sub = tele_df[tele_df["timestamp"] <= float(tele_df["timestamp"].iloc[0]) + float(duration_s)]
    valid = sub[sub["gpu_power_w"].notna()]
    if len(valid) < 2:
        return np.nan
    return round(_integrate_trapz(valid["gpu_power_w"].values, valid["timestamp"].values) / 3600.0, 4)


def _infer_thermal_start_state(gpu_temp: float, surface_mean: float) -> str:
    if pd.notna(gpu_temp):
        return "cold" if gpu_temp < 55.0 else ("warm" if gpu_temp < 70.0 else "pre-stressed")
    if pd.notna(surface_mean):
        return "cold" if surface_mean < 21.0 else ("warm" if surface_mean < 23.0 else "pre-stressed")
    return "unknown"


def main():
    synced_dir = REPO_ROOT / "data" / "processed" / "real_ent_synced_timeseries"
    synced_dir.mkdir(parents=True, exist_ok=True)
    (REPO_ROOT / "data" / "profiling").mkdir(parents=True, exist_ok=True)
    throat_bm = pd.read_csv(THROAT_BENCHMARK_CSV).set_index("run_id") if THROAT_BENCHMARK_CSV.exists() else pd.DataFrame()
    master_rows: List[Dict[str, Any]] = []

    print("=" * 72)
    print("  TATO v2 Real ENT ETL: 11 Full-Modal 20ep + Historical Runs")
    print("=" * 72)

    for entry in RUN_REGISTRY:
        rid = entry["run_id"]
        align_mode = entry.get("align_mode", "unix")
        print(f"[*] Processing {rid} ({entry['organ']} | {entry['backbone']} | align={align_mode})...")
        row: Dict[str, Any] = {
            "run_id": rid, "config_id": entry["config_id"], "organ": entry["organ"],
            "backbone": normalize_backbone_name(entry["backbone"]), "batch_size": entry["batch_size"],
            "precision": entry["precision"], "workers": entry["workers"], "resolution": entry["resolution"],
            "seed": 42, "is_primary_20ep": bool(entry.get("is_primary_20ep", False)),
            "align_mode": align_mode,
            "dataset_num_train_images": entry["dataset_num_train_images"],
            "dataset_num_val_images": entry["dataset_num_val_images"], "dataset_num_classes": entry["dataset_num_classes"],
            "hardware_gpu_model": "AMD Radeon RX 570 Series", "hardware_gpu_vram_gb": 8.0,
            "hardware_ram_gb": 19.37, "hardware_gpu_power_limit_w": 120.0,
            "video_session": entry["video_dir"] or "", "telemetry_file": entry["telemetry_path"] or "", "notes": entry["notes"],
        }

        tele_df = pd.DataFrame()
        t_tele_start: Optional[float] = None
        if entry["telemetry_path"]:
            tele_summary, tele_df = extract_telemetry_session(entry["telemetry_path"], tele_root=entry.get("tele_root", "tele"))
            row.update(tele_summary)
            t_tele_start = tele_summary["tele_start_unix"]
        else:
            row.update({"has_telemetry": False, "has_gpu_sensor": False})

        ir_df = pd.DataFrame()
        if entry["video_dir"]:
            ir_summary, ir_df = extract_ir_session(entry["video_dir"], t_tele_start=t_tele_start, align_mode=align_mode)
            row.update(ir_summary)
        else:
            row.update({"has_ir": False})

        if entry["benchmark_run_id"] and entry["benchmark_run_id"] in throat_bm.index:
            bm = throat_bm.loc[entry["benchmark_run_id"]]
            row["target_reached"] = int(bm["target_reached"])
            row["target_epoch"] = int(bm["target_epoch"]) if pd.notna(bm["target_epoch"]) else np.nan
            row["best_quality_score"] = round(float(bm["val_mean_dice"]), 5)
            row["best_macro_f1"] = round(float(bm["val_mean_dice"]), 5)
            row["test_quality_score"] = round(float(bm["test_mean_dice"]), 5) if pd.notna(bm.get("test_mean_dice")) else np.nan
            row["epochs_run"] = int(bm["epochs_run"]) if pd.notna(bm["epochs_run"]) else np.nan
            row["target_time_to_target_s"] = round(float(bm["target_time_to_target_s"]), 2)
            row["target_time_estimated"] = 0
            t_train_start = float(bm["training_start_unix"]) if pd.notna(bm.get("training_start_unix")) else (t_tele_start or 0.0)
            row["target_energy_to_target_wh"] = _compute_energy_up_to(tele_df, t_train_start, row["target_time_to_target_s"])
        elif entry["epoch_csv_path"]:
            ep_base = EAR_NOSE_20EP_DIR if entry.get("epoch_root") == "ear_nose_20ep" else RESULTS_DIR
            ep_df = pd.read_csv(ep_base / entry["epoch_csv_path"])
            f1_col = "val_macro_f1" if "val_macro_f1" in ep_df.columns else "val_acc"
            ep_col = "epoch" if "epoch" in ep_df.columns else "Epoch"
            best_score = float(ep_df[f1_col].max())
            hit = ep_df[ep_df[f1_col] >= entry["target_threshold"]]
            reached = int(len(hit) > 0)
            tgt_ep = int(hit.iloc[0][ep_col]) if reached else np.nan
            total_eps = int(len(ep_df))

            if reached and "time_s" in ep_df.columns and ep_df["time_s"].notna().all():
                tgt_time = round(float(ep_df.loc[ep_df[ep_col] <= tgt_ep, "time_s"].sum()), 2)
                is_est = 0
            else:
                active_dur = row.get("tele_active_duration_s") if pd.notna(row.get("tele_active_duration_s")) else (
                    row.get("tele_duration_s") if pd.notna(row.get("tele_duration_s")) else row.get("ir_duration_s")
                )
                tgt_time = round((tgt_ep / total_eps) * float(active_dur), 2) if (reached and pd.notna(active_dur)) else np.nan
                is_est = 1

            row["target_reached"] = reached
            row["target_epoch"] = tgt_ep
            row["best_quality_score"] = round(best_score, 5)
            row["best_macro_f1"] = round(best_score, 5)
            row["test_quality_score"] = np.nan
            row["epochs_run"] = total_eps
            row["target_time_to_target_s"] = tgt_time
            row["target_time_estimated"] = is_est
            if not tele_df.empty and row.get("has_gpu_sensor") and pd.notna(tgt_time):
                t_e_start = float(row.get("tele_active_start_unix", tele_df["timestamp"].iloc[0]))
                row["target_energy_to_target_wh"] = _compute_energy_up_to(tele_df, t_e_start, tgt_time)
            else:
                row["target_energy_to_target_wh"] = np.nan

        row["thermal_start_state"] = _infer_thermal_start_state(
            row.get("pre_run_gpu_temp_current_c", np.nan), row.get("pre_run_surface_temp_mean_c", np.nan)
        )
        if row.get("has_ir") and row.get("has_gpu_sensor"):
            row["modality_tier"] = "full_modal"
        elif row.get("has_gpu_sensor"):
            row["modality_tier"] = "gpu_plus_metrics"
        elif row.get("has_ir") and row.get("has_telemetry"):
            row["modality_tier"] = "ir_cpu_metrics"
        elif row.get("has_ir"):
            row["modality_tier"] = "ir_plus_metrics"
        else:
            row["modality_tier"] = "metrics_only"

        ts_path = synced_dir / f"{rid}.csv"
        if not ir_df.empty and not tele_df.empty:
            if align_mode == "relative":
                tele_renamed = tele_df.rename(columns={"timestamp": "tele_timestamp_linux"})
                merged = pd.merge_asof(
                    ir_df.sort_values("t_rel_s"),
                    tele_renamed.sort_values("t_rel_s"),
                    on="t_rel_s",
                    direction="nearest",
                    tolerance=1.5,
                )
            else:
                tele_renamed = tele_df.rename(columns={"t_rel_s": "tele_t_rel_s"})
                merged = pd.merge_asof(
                    ir_df.sort_values("timestamp"),
                    tele_renamed.sort_values("timestamp"),
                    on="timestamp",
                    direction="nearest",
                    tolerance=1.5,
                )
            merged.to_csv(ts_path, index=False)
        elif not ir_df.empty:
            ir_df.to_csv(ts_path, index=False)
        elif not tele_df.empty:
            tele_df.to_csv(ts_path, index=False)

        master_rows.append(row)

    master_df = pd.DataFrame(master_rows)
    master_out = REPO_ROOT / "data" / "profiling" / "real_ent_master_manifest.csv"
    master_df.to_csv(master_out, index=False)
    print(f"\n[+] Saved master manifest ({len(master_df)} runs): {master_out}")

    fm_df = master_df[(master_df["is_primary_20ep"] == True) & (master_df["modality_tier"] == "full_modal")].copy().reset_index(drop=True)
    fm_out = REPO_ROOT / "data" / "profiling" / "real_ent_full_modal_index.csv"
    fm_df.to_csv(fm_out, index=False)
    print(f"[+] Saved primary 20-epoch full-modal index ({len(fm_df)} runs): {fm_out}")

    gpu_df = master_df[master_df["has_gpu_sensor"] == True].copy().reset_index(drop=True)
    gpu_out = REPO_ROOT / "data" / "profiling" / "real_ent_profiling_index.csv"
    gpu_df.to_csv(gpu_out, index=False)
    print(f"[+] Saved all GPU profiling index ({len(gpu_df)} runs): {gpu_out}")

    ir_only_df = master_df[master_df["has_ir"] == True].copy().reset_index(drop=True)
    ir_out = REPO_ROOT / "data" / "profiling" / "real_ent_ir_index.csv"
    ir_only_df.to_csv(ir_out, index=False)
    print(f"[+] Saved IR camera index ({len(ir_only_df)} runs): {ir_out}")

    manifest_cols = [
        "run_id", "video_session", "organ", "backbone", "batch_size", "precision",
        "workers", "resolution", "modality_tier", "is_primary_20ep", "target_reached",
        "best_quality_score", "target_time_to_target_s", "target_energy_to_target_wh",
        "full_run_gpu_temp_max_c", "full_run_surface_temp_max_c", "thermal_start_state", "notes"
    ]
    manifest_out = REPO_ROOT / "data" / "profiling" / "training_runs_manifest.csv"
    gpu_df[[c for c in manifest_cols if c in gpu_df.columns]].to_csv(manifest_out, index=False)
    print(f"[+] Updated training_runs_manifest.csv ({len(gpu_df)} AMD GPU runs): {manifest_out}")


if __name__ == "__main__":
    main()
