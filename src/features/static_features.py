"""
Static Feature Extractor for TATO v2.
Compliant with TATO v2 Sections 2, 3.2, and 5.2.
"""
from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np

from ..models.backbones import get_backbone_specs, normalize_backbone_name, BACKBONE_SPECS
from .validator import validate_static_feature_names

SUPPORTED_BACKBONES = sorted(list(BACKBONE_SPECS.keys()))


def build_static_feature_dict(
    config: Dict[str, Any],
    pre_run_state: Dict[str, Any],
    hardware_context: Optional[Dict[str, Any]] = None,
    task_context: Optional[Dict[str, Any]] = None
) -> Dict[str, float]:
    """
    Constructs a flat numeric dictionary of features observable at t=0.
    All keys adhere to TATO v2 naming conventions.
    """
    hardware = hardware_context or {}
    task = task_context or {}

    # Extract backbone specs using normalized canonical name
    raw_backbone = str(config.get("backbone", "EfficientNet-B0")).strip()
    backbone_name = normalize_backbone_name(raw_backbone)
    specs = get_backbone_specs(backbone_name)

    features: Dict[str, float] = {}

    # 1. Config features
    features["config_batch_size"] = float(config.get("batch_size", 32))
    features["config_precision_amp"] = 1.0 if str(config.get("precision", "FP32")).upper() == "AMP" else 0.0
    features["config_workers"] = float(config.get("workers", 0))
    features["config_resolution"] = float(config.get("resolution", 224))
    features["config_params_m"] = float(specs["params_m"])
    features["config_flops_g"] = float(specs["flops_g"])

    # One-hot encoding for backbones
    for b in SUPPORTED_BACKBONES:
        col_name = f"config_backbone_{b.replace('-', '_').replace(' ', '_')}"
        features[col_name] = 1.0 if backbone_name == b else 0.0

    # 2. Hardware features
    features["hardware_gpu_vram_gb"] = float(hardware.get("gpu_vram_gb", 4.0))
    features["hardware_ram_gb"] = float(hardware.get("ram_gb", 16.0))
    features["hardware_gpu_power_limit_w"] = float(hardware.get("gpu_power_limit_w", 60.0))

    # 3. Dataset/Task features
    features["dataset_num_train_images"] = float(task.get("num_train_images", 1000))
    features["dataset_num_val_images"] = float(task.get("num_val_images", 200))
    features["dataset_num_classes"] = float(task.get("num_classes", 5))

    # 4. Pre-run thermal state
    features["pre_run_gpu_temp_current_c"] = float(pre_run_state.get("gpu_temp_current_c", 50.0))
    features["pre_run_gpu_temp_mean_60s_c"] = float(pre_run_state.get("gpu_temp_mean_60s_c", features["pre_run_gpu_temp_current_c"]))
    features["pre_run_gpu_temp_max_60s_c"] = float(pre_run_state.get("gpu_temp_max_60s_c", features["pre_run_gpu_temp_current_c"]))
    features["pre_run_gpu_temp_slope_60s_c_per_s"] = float(pre_run_state.get("gpu_temp_slope_60s_c_per_s", 0.0))

    cpu_temp = pre_run_state.get("cpu_temp_current_c")
    features["pre_run_cpu_temp_current_c"] = float(cpu_temp) if cpu_temp is not None else 50.0
    features["pre_run_ambient_temp_c"] = float(
        pre_run_state.get("ambient_temp_c", pre_run_state.get("ambient_temp_current_c", 28.0))
    )

    # 4b. Pre-run IR Thermography Features (Surface & ROI)
    surface_temp = pre_run_state.get("surface_temp_current_c", pre_run_state.get("surface_temp_mean_c", 38.0))
    features["pre_run_surface_temp_mean_c"] = float(surface_temp)
    features["pre_run_surface_temp_max_c"] = float(pre_run_state.get("surface_temp_max_c", surface_temp + 3.5))
    features["pre_run_surface_temp_variance"] = float(pre_run_state.get("surface_temp_variance", 2.0))
    features["pre_run_surface_hotspot_ratio"] = float(pre_run_state.get("surface_hotspot_ratio", 0.04))
    features["pre_run_surface_cooling_rate"] = float(pre_run_state.get("surface_cooling_rate", 0.02))

    # 5. Pre-run performance state
    features["pre_run_gpu_power_current_w"] = float(pre_run_state.get("gpu_power_current_w", 12.0))
    features["pre_run_gpu_util_current"] = float(pre_run_state.get("gpu_util_current", 0.0))
    features["pre_run_cpu_util_current"] = float(pre_run_state.get("cpu_util_current", 0.05))
    features["pre_run_ram_used_gb"] = float(pre_run_state.get("ram_used_gb", 4.0))
    features["pre_run_vram_used_gb"] = float(pre_run_state.get("vram_used_gb", 0.5))
    features["pre_run_gpu_fan_speed_pct"] = float(pre_run_state.get("gpu_fan_speed_pct", 30.0))
    features["pre_run_gpu_mem_clock_mhz"] = float(pre_run_state.get("gpu_mem_clock_mhz", 6000.0))

    # Validate against data leakage!
    validate_static_feature_names(list(features.keys()))

    return features


def build_static_feature_matrix(
    configs: List[Dict[str, Any]],
    pre_run_state: Dict[str, Any],
    hardware_context: Optional[Dict[str, Any]] = None,
    task_context: Optional[Dict[str, Any]] = None
) -> pd.DataFrame:
    """Constructs a DataFrame feature matrix for multiple candidate configurations."""
    rows = [
        build_static_feature_dict(c, pre_run_state, hardware_context, task_context)
        for c in configs
    ]
    return pd.DataFrame(rows)


def get_ablation_feature_subsets(feature_cols: List[str]) -> Dict[str, List[str]]:
    """
    Partitions features into Model A (telemetry_only) and Model B (telemetry_plus_ir)
    for Ablation Studies (TATO RQ2 / Section 3 & 6).
    """
    ir_features = {
        "pre_run_surface_temp_mean_c",
        "pre_run_surface_temp_max_c",
        "pre_run_surface_temp_variance",
        "pre_run_surface_hotspot_ratio",
        "pre_run_surface_cooling_rate"
    }
    telemetry_only = [c for c in feature_cols if c not in ir_features]
    telemetry_plus_ir = list(feature_cols)

    return {
        "telemetry_only": telemetry_only,
        "telemetry_plus_ir": telemetry_plus_ir
    }
