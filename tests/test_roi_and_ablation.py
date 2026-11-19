"""
Unit tests for Thermal ROI extraction, spatial-temporal IR features,
and ablation datasets compliance.
"""
import pytest
import numpy as np
from src.thermal_cam.roi import ThermalROIExtractor, load_default_rois
from src.features.static_features import get_ablation_feature_subsets
from src.datasets.benchmark_datasets import get_cifar10_datasets


def test_load_default_rois():
    rois = load_default_rois()
    assert "gpu_backplate" in rois
    assert "gpu_heatsink" in rois
    assert "gpu_exhaust" in rois
    assert "cpu_heatsink" in rois
    assert "enclosure" in rois


def test_roi_spatial_feature_extraction():
    extractor = ThermalROIExtractor(hotspot_threshold_c=50.0)
    # 90x120 dummy temperature map
    temp_map = np.ones((90, 120), dtype=np.float32) * 35.0
    # Simulate hot spot on GPU backplate
    temp_map[25:60, 30:65] = 55.0

    features = extractor.extract_spatial_features(temp_map)
    assert features["gpu_backplate_mean_c"] == 55.0
    assert features["gpu_backplate_max_c"] == 55.0
    assert features["gpu_backplate_hotspot_ratio"] == 1.0
    assert features["gpu_exhaust_mean_c"] == 35.0
    assert features["gpu_exhaust_hotspot_ratio"] == 0.0


def test_roi_temporal_dynamics():
    extractor = ThermalROIExtractor()
    timestamps = [0.0, 10.0, 20.0, 30.0]
    # Heating curve
    temps_rising = [40.0, 42.0, 44.0, 46.0]
    rise_rate, cooling_rate = extractor.compute_temporal_dynamics(timestamps, temps_rising)
    assert rise_rate > 0.0
    assert cooling_rate == 0.0

    # Cooling curve
    temps_cooling = [50.0, 48.0, 46.0, 44.0]
    rise_rate, cooling_rate = extractor.compute_temporal_dynamics(timestamps, temps_cooling)
    assert rise_rate == 0.0
    assert cooling_rate > 0.0


def test_ablation_feature_subsets():
    cols = [
        "config_batch_size",
        "pre_run_gpu_temp_current_c",
        "pre_run_surface_temp_mean_c",
        "pre_run_surface_temp_max_c",
        "pre_run_surface_temp_variance",
        "pre_run_surface_hotspot_ratio",
        "pre_run_surface_cooling_rate"
    ]
    subsets = get_ablation_feature_subsets(cols)
    assert len(subsets["telemetry_only"]) == 2
    assert "config_batch_size" in subsets["telemetry_only"]
    assert "pre_run_gpu_temp_current_c" in subsets["telemetry_only"]
    assert "pre_run_surface_temp_mean_c" not in subsets["telemetry_only"]

    assert len(subsets["telemetry_plus_ir"]) == 7


def test_cifar10_mock_dataset_fallback():
    train_ds, val_ds = get_cifar10_datasets(download=False, resolution=224)
    assert len(train_ds) > 0
    assert len(val_ds) > 0
    img, label = train_ds[0]
    assert img.shape == (3, 224, 224)
