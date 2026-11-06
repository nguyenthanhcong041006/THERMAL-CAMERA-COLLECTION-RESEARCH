"""
Unit tests for Anti-Data Leakage Validator.
Compliant with TATO v2 Section 2.
"""
import pytest
from src.features.validator import validate_static_feature_names, DataLeakageError
from src.features.static_features import build_static_feature_dict


def test_valid_static_features():
    valid_features = [
        "config_batch_size",
        "config_precision_amp",
        "config_flops_g",
        "pre_run_gpu_temp_current_c",
        "pre_run_gpu_temp_slope_60s_c_per_s",
        "hardware_gpu_vram_gb",
        "dataset_num_classes"
    ]
    assert validate_static_feature_names(valid_features) is True


def test_forbidden_static_feature_detection():
    # Direct forbidden name
    with pytest.raises(DataLeakageError):
        validate_static_feature_names(["config_batch_size", "f1_at_epoch_1"])

    with pytest.raises(DataLeakageError):
        validate_static_feature_names(["config_batch_size", "gpu_temp_max_full_run"])

    # Regex pattern: observed_*
    with pytest.raises(DataLeakageError):
        validate_static_feature_names(["config_batch_size", "observed_gpu_power_mean_last_60s_w"])

    # Regex pattern: full_run_*
    with pytest.raises(DataLeakageError):
        validate_static_feature_names(["config_batch_size", "full_run_gpu_temp_max_c"])


def test_build_static_feature_dict_compliance():
    config = {
        "backbone": "MobileNetV3-Small",
        "batch_size": 32,
        "precision": "AMP",
        "workers": 2,
        "resolution": 224
    }
    pre_run = {
        "gpu_temp_current_c": 58.2,
        "gpu_temp_mean_60s_c": 57.9,
        "gpu_temp_max_60s_c": 58.6,
        "gpu_temp_slope_60s_c_per_s": 0.015,
        "ambient_temp_c": 27.5
    }

    feat = build_static_feature_dict(config, pre_run)
    assert "config_batch_size" in feat
    assert "config_precision_amp" in feat
    assert feat["config_precision_amp"] == 1.0
    assert "pre_run_gpu_temp_slope_60s_c_per_s" in feat
    # Ensure all names in feat are valid
    assert validate_static_feature_names(list(feat.keys())) is True

