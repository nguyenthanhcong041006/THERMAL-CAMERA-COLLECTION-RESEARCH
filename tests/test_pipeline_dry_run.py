"""
Integration tests for complete ENT training pipeline dry run.
"""
import os
import shutil
import numpy as np
import pandas as pd
import pytest

from src.datasets.mock_data import generate_mock_ent_dataset
from src.training.trainer import ENTTrainer


@pytest.fixture(scope="module")
def mock_dataset(tmp_path_factory):
    tmp_dir = str(tmp_path_factory.mktemp("mock_ent_data"))
    df = generate_mock_ent_dataset(
        output_dir=tmp_dir,
        num_train=16,
        num_val=8,
        num_classes=2,
        resolution=64
    )
    yield df, tmp_dir
    shutil.rmtree(tmp_dir, ignore_errors=True)


def test_ent_training_dry_run(mock_dataset):
    df, tmp_dir = mock_dataset
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)

    config = {
        "config_id": "C_TEST",
        "backbone": "MobileNetV3-Small",
        "batch_size": 8,
        "precision": "FP32",
        "workers": 0,
        "resolution": 64,
        "safe_gpu_temp_c": 95.0
    }

    trainer = ENTTrainer(
        config=config,
        train_manifest=train_df,
        val_manifest=val_df,
        num_classes=2,
        target_macro_f1=0.99,  # High target unlikely to be reached in 2 epochs
        max_epochs=2,
        lr=1e-3,
        device="cpu",
        force_mock_telemetry=True,
        telemetry_interval=0.05,
        run_id="TEST_RUN_01"
    )

    summary, history_df, telemetry_df = trainer.run()

    assert summary["run_id"] == "TEST_RUN_01"
    assert len(history_df) == 2
    assert not telemetry_df.empty
    assert "gpu_temp_current_c" in telemetry_df.columns

    # Check anti-leakage rule: if target not reached, target_time must be NaN!
    if summary["target_reached"] == 0:
        assert np.isnan(summary["target_time_to_target_s"])
        assert np.isnan(summary["target_energy_to_target_wh"])
    else:
        assert not np.isnan(summary["target_time_to_target_s"])

