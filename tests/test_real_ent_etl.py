"""
Tests for real ENT ETL outputs, backbone normalization, portrait/landscape IR ROIs,
and single-class predictor fitting on real ENT datasets.
"""
import os
import numpy as np
import pandas as pd
import pytest

from src.models.backbones import normalize_backbone_name, get_backbone_specs
from src.thermal_cam.roi import ThermalROIExtractor
from src.features.validator import validate_static_feature_names
from src.predictors.static_predictors import StaticPredictorSuite


def test_normalize_backbone_name_and_specs():
    assert normalize_backbone_name("ResNet-50 (Nose)") == "ResNet-50"
    assert normalize_backbone_name("U-Net lite (Throat)") == "U-Net lite"
    assert normalize_backbone_name("lraspp_mobilenet_v3") == "LR-ASPP MobileNetV3"
    assert normalize_backbone_name("unet_resnet18") == "U-Net ResNet-18"
    assert normalize_backbone_name("mobilenetv2") == "MobileNetV2"
    assert normalize_backbone_name("swin-t") == "Swin-T"
    assert normalize_backbone_name("densenet121") == "DenseNet-121"

    specs_unet = get_backbone_specs("U-Net lite (Throat)")
    assert specs_unet["params_m"] == 1.96
    assert specs_unet["flops_g"] == 7.01

    specs_lraspp = get_backbone_specs("LR-ASPP MobileNetV3")
    assert specs_lraspp["params_m"] == 3.22
    assert specs_lraspp["flops_g"] == 0.98


def test_portrait_vs_landscape_roi_selection():
    extractor = ThermalROIExtractor(hotspot_threshold_c=30.0)

    # Portrait 120x90 (real UTi120M capture shape with rotation=270)
    portrait_map = np.ones((120, 90), dtype=np.float32) * 22.0
    # Hotspot inside calibrated portrait gpu_heatsink (rot=270, flip=True): x=55..72, y=64..82
    portrait_map[64:82, 55:72] = 35.0
    p_feats = extractor.extract_spatial_features(portrait_map)
    assert p_feats["gpu_heatsink_mean_c"] == 35.0
    assert p_feats["gpu_heatsink_hotspot_ratio"] == 1.0
    assert p_feats["cpu_heatsink_mean_c"] == 22.0


def test_real_ent_manifests_and_static_dataset():
    master_path = "data/profiling/real_ent_master_manifest.csv"
    fm_path = "data/profiling/real_ent_full_modal_index.csv"
    prof_path = "data/profiling/real_ent_profiling_index.csv"
    fm_static_path = "data/processed/real_ent_full_modal_static_dataset.csv"
    static_path = "data/processed/real_ent_static_dataset.csv"

    assert os.path.exists(master_path), "Master ENT manifest missing"
    assert os.path.exists(fm_path), "Full-modal 20ep index missing"
    assert os.path.exists(prof_path), "Real ENT GPU profiling index missing"
    assert os.path.exists(fm_static_path), "Full-modal static dataset missing"
    assert os.path.exists(static_path), "Real ENT static dataset missing"

    master_df = pd.read_csv(master_path)
    assert len(master_df) == 13
    assert (master_df["batch_size"] == 16).all()
    assert (master_df.loc[master_df["organ"] == "Throat", "precision"] == "FP32").all()
    assert (master_df.loc[master_df["organ"].isin(["Ear", "Nose"]), "precision"] == "AMP").all()

    fm_df = pd.read_csv(fm_path)
    assert len(fm_df) == 11
    assert fm_df["organ"].value_counts().to_dict() == {"Throat": 3, "Ear": 4, "Nose": 4}
    assert (fm_df["modality_tier"] == "full_modal").all()
    assert (fm_df["batch_size"] == 16).all()
    assert (fm_df["epochs_run"] == 20).all()
    assert (fm_df["target_energy_to_target_wh"] > 0).all()

    for rid in fm_df["run_id"]:
        ts_path = os.path.join("data", "processed", "real_ent_synced_timeseries", f"{rid}.csv")
        assert os.path.exists(ts_path), f"Missing synced timeseries for {rid}"
        ts_df = pd.read_csv(ts_path)
        both = ts_df.dropna(subset=["surface_temp_max_c", "gpu_temp_current_c", "gpu_power_w"])
        assert len(both) > 50, f"Too few overlapping IR+GPU samples for {rid}: {len(both)}"

    prof_df = pd.read_csv(prof_path)
    assert len(prof_df) == 13

    for spath, expected_len in [(fm_static_path, 11), (static_path, 13)]:
        sdf = pd.read_csv(spath)
        assert len(sdf) == expected_len
        feat_cols = [c for c in sdf.columns if c.startswith(("config_", "hardware_", "dataset_", "pre_run_"))]
        assert validate_static_feature_names(feat_cols) is True


def test_static_predictor_single_class_real_ent():
    fm_static_path = "data/processed/real_ent_full_modal_static_dataset.csv"
    df = pd.read_csv(fm_static_path)
    suite = StaticPredictorSuite(model_type="rf")
    suite.fit(df)
    preds = suite.predict(df)
    assert len(preds) == len(df)
    assert np.all((preds["target_probability"] >= 0.0) & (preds["target_probability"] <= 1.0))
    assert np.all((preds["throttle_probability"] >= 0.0) & (preds["throttle_probability"] <= 1.0))
    assert np.all(preds["predicted_energy_to_target_wh"] > 0.0)


def test_real_ent_paper_figures_exist():
    fig_dir = "outputs/reports/real_ent/figures"
    stems = [
        "fig1_ent_energy_time_pareto",
        "fig2_real_thermal_power_trajectories",
        "fig3_ir_thermography_rois",
        "fig4_gpu_vs_ir_thermal_coupling",
        "fig5_surrogate_cv_accuracy",
        "fig6_feature_importance_real",
        "fig7_ablation_and_cv_comparison",
        "fig8_ent_architecture_summary_heatmap",
    ]
    for stem in stems:
        for ext in (".png", ".pdf"):
            fpath = os.path.join(fig_dir, f"{stem}{ext}")
            assert os.path.exists(fpath), f"Missing paper figure: {fpath}"
            assert os.path.getsize(fpath) > 5000, f"Figure too small/empty: {fpath}"
