# TATO v2 — Hierarchical Project Context Map & Baseline Snapshot

> **Purpose:** Load-on-demand reference index for `AGENTS.md` (Context Engineering Level 2). Summarizes module boundaries, verified experimental numbers, calibrated IR ROIs, known caveats, and pending research steps so future sessions start immediately with zero rediscovery overhead.

---

## 1. Hierarchical Codebase Index

| Module / Directory | Key Files & Entrypoints | Verified Behavior & Contracts |
|---|---|---|
| **Core Features & Guards** | `src/features/static_features.py`, `src/features/validator.py` | Produces **44** static features (Model B: Telemetry + IR) or **39** (Model A: Telemetry-Only); strips parenthetical tags via `normalize_backbone_name()`, excludes `*_id` columns, rejects `observed_*`/`full_run_*` leakage. |
| **Models & Config Space** | `src/models/backbones.py`, `configs/candidate_matrix.json` | 7 ENT candidates (`C01`–`C07`, all `batch_size=16`): `MobileNetV2`, `DenseNet-121`, `ResNet-50`, `Swin-T` (Ear/Nose AMP `224px`), `U-Net lite`, `U-Net ResNet-18`, `LR-ASPP MobileNetV3` (Throat BAGLS FP32 `256px`). |
| **Thermal Camera & ROIs** | `src/thermal_cam/roi.py`, `configs/thermal_rois.json`, `src/hardware/uti120_adapter.py` | Auto-selects `rois_portrait` when frame `h > w` (`90x120`) else landscape `rois` (`120x90`). Physically calibrated for mirrored VSP PC chassis (`rot=270, flip=True`). |
| **Surrogate Predictors** | `src/predictors/static_predictors.py`, `online_predictors.py`, `virtual_sensor.py` | Fits `rf`, `ridge`, `lgbm` (`n_estimators=50, max_depth=3, num_leaves=7, min_child_samples=5`), and `gpr`. Includes single-class guards (`_target_constant_prob`, `_throttle_constant_prob`) for homogeneous outcomes. |
| **Optimizer & Evaluation** | `src/optimizer/selector.py`, `constraints.py`, `src/evaluation/{baselines,metrics,overhead}.py` | Constrained `min E_target` (`energy`) or `min T_target` (`time`) filter; returns `NO_FEASIBLE_CONFIGURATION` if empty without relaxing $Q^*$ or $T_{safe}$. |
| **Real ENT ETL & Data** | `scripts/ingest_real_ent_data.py`, `scripts/build_dataset.py` | Fuses 11 primary 20-epoch full-modal runs + 2 extra RX 570 telemetry runs (13 total) into `data/profiling/*.csv` and `data/processed/real_ent_synced_timeseries/*.csv`. Guarded `GroupKFold(n_splits)` by `run_id`. |
| **Figures & PDF Report** | `scripts/plot_paper_figures.py`, `scripts/generate_results_report_pdf.py`, `scripts/view_raw_thermal.py` | Renders 8 300-DPI figures (`fig1`–`fig8` PNG+PDF), generates 7-page pure-black-on-white serif PDF (`TATO_v2_Experimental_Results_Report.pdf`), and provides interactive `np.memmap` `.raw` frame/hover viewer. |
| **Capture & Linux Host** | `TATO.bat`, `collect_dataset/uti120/web/*`, `tools_training_host/*` | FastAPI web recorder (`start_web.bat`, port `8120`, server-side `.raw` writer) + Linux standalone 1Hz GPU logger (`train_linux_host.sh`, `run_train_with_telemetry.py`, `telemetry_logger_standalone.py`). |
| **Test Suite** | `tests/test_*.py` (6 test files, **27 tests**) | Covers anti-leakage, relative paths, dry-run early stopping, portrait/landscape ROIs, ablation splits, selector constraints, telemetry OLS slope, virtual sensor, and real ENT ETL/figures. |

---

## 2. Calibrated Portrait Thermal ROIs (`configs/thermal_rois.json`)
All real UTi120M recordings use `90x120` portrait frames (`rotation=270`, `flip=True` — mirrored left/right so PC rear exhaust faces **right**, front intake faces **left**), calibrated directly against the VSP workstation photo and Delta-T maps (`REC_20261128_105728_manual` peak `40.0 °C`, `+18.5 °C` max gain):

| ROI Key | Box `(x1, y1, x2, y2)` | Physical Component (Mirrored VSP Chassis) | 28/11 Peak Mean (°C) |
|---|---|---|---|
| `gpu_heatsink` | `(55, 64, 72, 82)` | Rear/core RX 570 heatsink & PCIe exhaust hotspot | `36.3 °C` (`+14.6 °C`) |
| `gpu_exhaust` | `(59, 39, 72, 58)` | Rear RGB exhaust fan & upper-rear hot-air outlet | `34.8 °C` (`+12.8 °C`) |
| `cpu_heatsink` | `(44, 46, 58, 64)` | Silver aluminum CPU tower cooler (upper center-right) | `32.1 °C` (`+11.2 °C`) |
| `gpu_backplate` | `(34, 66, 55, 82)` | Front-to-mid RX 570 PCB/backplate above PSU shroud | `30.3 °C` (`+9.8 °C`) |
| `enclosure` | `(14, 36, 73, 101)` | Full VSP chassis exterior silhouette (excludes wall/desk) | `30.1 °C` (`+9.6 °C`) |

---

## 3. Verified Baseline Snapshot (11 Full-Modal 20-Epoch Runs)
- **Dataset Scope:** 11 `full_modal` runs (3 `Throat` + 4 `Ear` + 4 `Nose`) plus 2 extra `Nose` `ResNet-50` telemetry runs (13 total in `real_ent_master_manifest.csv`). All 11 started in `cold` state, reached target quality (`100%`), peaked at `62.0–84.0 °C` (`< 88.0 °C`), and had **0 throttling events**.
- **Energy Span (`141x`):** Nose `MobileNetV2` reaches target in `0.36 Wh` (`24.3 s`, `7.66 Wh` full 20 epochs); Throat `U-Net ResNet-18` uses `226.12 Wh` (`33.77 Wh` to target, `89.2 W` avg) vs. `LR-ASPP MobileNetV3` `125.51 Wh` (**44.5% savings**).
- **5-Fold `GroupKFold` CV (`static_predictor_cv_metrics.csv`):**
  - `rf`: Energy MAE `4.28 Wh` (RMSE `5.77 Wh`), Time MAE `3.56 min` (RMSE `4.74 min`), Peak Temp MAE `6.68 °C` (pooled OOF in Fig 5: `4.45 Wh`, $R^2=0.63$; `3.65 min`, $R^2=0.52$; `6.42 °C`, $R^2=-0.74$).
  - `ridge`: Energy MAE `4.80 Wh`, Time MAE `3.61 min`, Peak Temp MAE `8.91 °C`.
- **RQ2 Ablation (`ablation_comparison.csv`, Model A 39 feats vs Model B 44 feats):**
  - Adding UTi120M IR lowers Peak GPU Temp MAE by **15.9%** in Ridge (`10.59 °C -> 8.91 °C`) and **6.8%** in RF (`7.16 °C -> 6.68 °C`).
- **Selector & Overhead (`decision_energy.json`, `decision_time.json`, `overhead_report.json`):**
  - Energy mode selects `C07` (`ResNet-50 bs=16 AMP`, `9.6 Wh`); Time mode selects `C02` (`MobileNetV3-Small bs=32 AMP`, `8.0 min`). Inference latency `10.84 ms`, telemetry CPU load `0.0%` (`100.68 ms` avg interval).
- **Outputs:** 8 PNG+PDF figures (`outputs/reports/real_ent/figures/`) and 7-page monochrome report (`outputs/reports/real_ent/TATO_v2_Experimental_Results_Report.pdf`). Test suite: **27/27 passed**.

---

## 4. Known Caveats & Next Experimental Steps
1. **Single-Class Cold-Start Regime (`AUC = 0.50`):** All 11 runs were `cold` starts with `batch_size=16` and 0 throttling (`throttled=0, target_reached=1`). **Action:** Collect `Warm` and `Pre-stressed` runs (higher initial temp or `batch_size=32/64`) to obtain genuine thermal-throttling and boundary cases.
2. **Cross-Task Baseline Pooling Artifact:** `outputs/reports/real_ent/baseline_comparison.csv` pools lightweight AMP tasks (`Ear`/`Nose`, ~1 Wh) with heavy FP32 segmentation (`Throat`, ~19–34 Wh) under one unconditioned average. **Action:** Partition baseline policy comparisons strictly within matching task pools (`Ear`, `Nose`, `Throat` separately).
3. **Adaptive Controller Field Validation:** Online `REDUCE_LOAD` (`micro_batch * accumulation_steps` invariance) is verified via dry-run/simulation; validate live execution on sustained high-TDP throttling workloads.
4. **Windows Host Notes:** PowerShell 5.1 forbids `&&`; `ControlledFolderAccess` in `Documents` may block direct tool writes unless Python/IDE is whitelisted; built-in `reportlab` (`TimesNR` from `C:\Windows\Fonts\times.ttf`) + `pypdfium2` are installed in `.venv` via `uv`.
