"""
Unit tests to guarantee that manifests and dataset paths are strictly RELATIVE paths
and never absolute paths.
"""
import os
import shutil
from pathlib import Path
import pandas as pd
import pytest

from src.datasets.mock_data import generate_mock_ent_dataset
from src.datasets.ent_dataset import prepare_ent_manifest, ENTEndoscopyDataset
from src.thermal_cam import ThermalCollector


def test_mock_dataset_manifest_is_relative(tmp_path):
    output_dir = str(tmp_path / "mock_test_dataset")
    manifest_df = generate_mock_ent_dataset(
        output_dir=output_dir,
        num_train=10,
        num_val=5,
        num_classes=2,
        resolution=32
    )

    # 1. Inspect in-memory dataframe
    for p in manifest_df["image_path"]:
        assert not os.path.isabs(p), f"Absolute path found in manifest image_path: {p}"
        assert not p.startswith("C:"), f"Windows drive absolute path found: {p}"

    for p in manifest_df["relative_path"]:
        assert not os.path.isabs(p), f"Absolute path found in manifest relative_path: {p}"

    # 2. Inspect on-disk CSV manifest
    csv_path = os.path.join(output_dir, "manifest.csv")
    assert os.path.exists(csv_path)
    disk_df = pd.read_csv(csv_path)

    for p in disk_df["image_path"]:
        assert not os.path.isabs(p), f"Absolute path on disk: {p}"
        assert "\\" not in p or not os.path.isabs(p)


def test_prepare_ent_manifest_relative_paths(tmp_path):
    output_dir = str(tmp_path / "mock_test_dataset2")
    generate_mock_ent_dataset(
        output_dir=output_dir,
        num_train=8,
        num_val=4,
        num_classes=2,
        resolution=32
    )

    # Load via prepare_ent_manifest using CSV path
    csv_path = os.path.join(output_dir, "manifest.csv")
    train_df, val_df, class_names = prepare_ent_manifest(csv_path)

    for p in train_df["image_path"]:
        assert not os.path.isabs(p), f"train_df contains absolute path: {p}"
    for p in val_df["image_path"]:
        assert not os.path.isabs(p), f"val_df contains absolute path: {p}"

    # Test loading from dataset root directory directly
    train_df2, val_df2, _ = prepare_ent_manifest(output_dir)
    for p in train_df2["image_path"]:
        assert not os.path.isabs(p), f"directory scan contains absolute path: {p}"


def test_thermal_captures_manifest_is_relative(tmp_path):
    collector = ThermalCollector(auto_connect=False)
    cap_dir = str(tmp_path / "captures")
    res = collector.save_capture(
        output_dir=cap_dir,
        filename_prefix="test_frame",
        save_tiff=True,
        save_png=True
    )

    assert "tiff_path" in res
    assert not os.path.isabs(res["tiff_path"]), f"tiff_path is absolute: {res['tiff_path']}"

    assert "png_path" in res
    assert not os.path.isabs(res["png_path"]), f"png_path is absolute: {res['png_path']}"
