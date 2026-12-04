# TATO v2 Portable Dataset Package

Portable bundle of the **25 merged and processed CSV files (~7.02 MB)** for **TATO v2** (*Thermal-Aware Training Optimizer*), collected on an **AMD Radeon RX 570 (8 GB VRAM, 120 W TDP)** paired with a **UNI-T UTi120Mobile IR camera** across three ENT endoscopic deep learning workloads (20 epochs, `batch_size=16`, `workers=4`):

- **Throat** (BAGLS segmentation, FP32, `256x256`, 3 runs): `U-Net lite`, `U-Net ResNet-18`, `LR-ASPP MobileNetV3`
- **Ear** (classification, AMP, `224x224`, 4 runs): `ResNet-50`, `Swin-T`, `MobileNetV2`, `DenseNet-121`
- **Nose** (classification, AMP, `224x224`, 6 runs): `ResNet-50`, `Swin-T`, `MobileNetV2`, `DenseNet-121` (4 full-modal + 2 telemetry-only `ResNet-50` runs)

**Total:** **13 runs** (**11 full-modal** with GPU telemetry + IR thermography + epoch metrics; **2 telemetry-only** without IR).

---

## Folder Structure & File Guide

| Path | Shape / Count | Description |
| :--- | :--- | :--- |
| `profiling/real_ent_full_modal_index.csv` | `11 x 78` | Main summary table for the 11 full-modal runs (`real_ent_ir_index.csv` is an identical backward-compatible alias). |
| `profiling/real_ent_master_manifest.csv` | `13 x 78` | All 13 runs including the 2 telemetry-only Nose runs (`real_ent_profiling_index.csv` is an identical alias). |
| `profiling/training_runs_manifest.csv` | `13 x 18` | Run-level metadata and relative source paths. |
| `processed/real_ent_full_modal_static_dataset.csv` | `11 x 56` | Main anti-leakage `t = 0` feature matrix + 5-fold `GroupKFold` labels used to train/evaluate TATO (`static_profiling_dataset.csv` is an identical default-path copy). |
| `processed/real_ent_ablation_telemetry_only.csv` | `11 x 51` | RQ2 ablation subset using GPU telemetry features only (excludes the 5 IR surface features). |
| `processed/real_ent_ablation_telemetry_plus_ir.csv` | `11 x 56` | RQ2 ablation subset combining GPU telemetry + IR surface features. |
| `processed/real_ent_static_dataset.csv` | `13 x 56` | Static `t = 0` dataset expanded to all 13 runs. |
| `processed/ablation_telemetry_only.csv` | `13 x 51` | 13-run telemetry-only ablation table. |
| `processed/ablation_telemetry_plus_ir.csv` | `13 x 56` | 13-run telemetry + IR ablation table. |
| `processed/real_ent_synced_timeseries/ENT_*.csv` | `13` files (~6.95 MB) | 1 Hz synchronized time-series per run: `42` columns for the 11 full-modal runs (GPU/CPU telemetry + full-frame IR + 5 calibrated chassis ROIs: `gpu_backplate`, `gpu_heatsink`, `gpu_exhaust`, `cpu_heatsink`, `enclosure`) and `14` columns for the 2 telemetry-only runs. |

---

## Key Column Groups

- **Static inputs at `t = 0`:** `config_*`, `hardware_*`, `dataset_*`, `pre_run_*` (strictly zero-leakage; no in-run or epoch metrics are permitted in static training/inference).
- **Target & CV columns:** `target_reached`, `target_energy_to_target_wh`, `target_time_to_target_s`, `full_run_gpu_temp_max_c`, `throttled`, `best_quality_score`, `fold`.

---

## Quick Start on Another Machine

Copy `profiling/` and `processed/` from this folder directly into `<repo>/data/`, then run:

```bash
python scripts/build_dataset.py --profiling_index data/profiling/real_ent_full_modal_index.csv --output_path data/processed/real_ent_full_modal_static_dataset.csv
python scripts/train_static_predictors.py --dataset_path data/processed/real_ent_full_modal_static_dataset.csv --output_model outputs/models/real_ent_static_predictor_suite.joblib --reports_dir outputs/reports/real_ent --best_model rf
python scripts/evaluate_results.py --dataset_path data/processed/real_ent_full_modal_static_dataset.csv --model_path outputs/models/real_ent_static_predictor_suite.joblib --reports_dir outputs/reports/real_ent
python scripts/run_tato_static.py --model_path outputs/models/real_ent_static_predictor_suite.joblib
```

> **Note:** Not included in this bundle: the 12.4 GB raw `.raw` IR recordings (required only for `scripts/ingest_real_ent_data.py` or re-rendering Figure 3) and `outputs/reports/real_ent/ablation_comparison.csv` (required for Figure 7 in `scripts/plot_paper_figures.py`).
