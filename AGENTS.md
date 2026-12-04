# AGENTS.md — TATO v2 Project Context & Engineering Rules

## 1. Project Identity & Research Goal
- **Project:** **TATO v2** (*Thermal-Aware Training Optimizer*) — a thermal-aware configuration selection and adaptive control framework for Ear, Nose, and Throat (ENT) endoscopic deep learning on resource-constrained GPUs.
- **Core Philosophy:** Temperature is a physical state signal and safety constraint ($T_{safe} = 88.0^\circ\text{C}$), never a blind minimization target. TATO selects configurations minimizing **energy-to-target** (Wh) or **time-to-target** (min) at $t = 0$ subject to target quality $Q^*$ and thermal safety limits.
- **Workloads & Hardware:**
  - **Training GPU Host (Linux):** AMD Radeon RX 570 (8 GB VRAM, 120 W TDP, 19.37 GB RAM). Tasks: `Throat` (BAGLS segmentation, FP32, `256x256`, Dice $\ge 0.80$), `Ear` (AMP, `224x224`, Macro-F1 $\ge 0.85$), `Nose` (AMP, `224x224`, Macro-F1 $\ge 0.85$), all at `batch_size=16`, `workers=4`.
  - **Infrared Camera Host (Windows):** UNI-T UTi120Mobile USB-C IR camera (`120x90`, captured at `rotation=270, flip=True` -> portrait `90x120`, saved as `int16` little-endian `*_temps.raw` where `temp_c = raw / 50.0`).
- **Detailed Architecture & Baseline Numbers:** See `docs/PROJECT_CONTEXT_MAP.md` (load on demand; keep active context lean).

## 2. Environment & Canonical Commands (Windows PowerShell 5.1)
- **Shell Rules:** PowerShell 5.1 does NOT support `&&`; chain with `; if ($LASTEXITCODE -eq 0) { ... }`. Never depend on global `pip` inside `.venv` (use `uv pip install --python .\.venv\Scripts\python.exe <pkg>`).
- **Run Full Test Suite (27 tests):** `.\.venv\Scripts\pytest -v`
- **Real-ENT End-to-End Pipeline:**
  1. `.\.venv\Scripts\python.exe scripts/ingest_real_ent_data.py` *(1 Hz ETL fusing IR + GPU telemetry + metrics)*
  2. `.\.venv\Scripts\python.exe scripts/build_dataset.py --profiling_index data/profiling/real_ent_full_modal_index.csv --output_path data/processed/real_ent_full_modal_static_dataset.csv`
  3. `.\.venv\Scripts\python.exe scripts/train_static_predictors.py --dataset_path data/processed/real_ent_full_modal_static_dataset.csv --output_model outputs/models/real_ent_static_predictor_suite.joblib --reports_dir outputs/reports/real_ent --best_model rf`
  4. `.\.venv\Scripts\python.exe scripts/evaluate_results.py --dataset_path data/processed/real_ent_full_modal_static_dataset.csv --model_path outputs/models/real_ent_static_predictor_suite.joblib --reports_dir outputs/reports/real_ent`
  5. `.\.venv\Scripts\python.exe scripts/plot_paper_figures.py` *(renders 8 300-DPI PNG+PDF figures)*
  6. `.\.venv\Scripts\python.exe scripts/generate_results_report_pdf.py` *(builds monochrome PDF report)*
- **Interactive Utilities:** `TATO.bat` (web IR + telemetry recorder at `http://127.0.0.1:8120`); `.\.venv\Scripts\python.exe scripts/view_raw_thermal.py` (memmapped `.raw` frame + hover °C viewer).

## 3. Non-Negotiable Engineering Boundaries
1. **Strict Zero-Leakage at $t = 0$:** Static models MUST pass `src/features/validator.py` (`validate_static_feature_names`). Permitted prefixes: `config_*`, `hardware_*`, `dataset_*`, `pre_run_*` (excluding `*_id`). Never feed `observed_*`, `full_run_*`, or epoch metrics into static training/inference.
2. **Never Silently Relax Constraints:** If no candidate meets $Q^*$ and thermal limits, `src/optimizer/selector.py` MUST return `NO_FEASIBLE_CONFIGURATION`—never silently lower $Q^*$ or raise $T_{safe}$.
3. **100% English Repository:** Keep all code, tests, docs, CSVs, and figures strictly in English using canonical organs `Throat`, `Ear`, `Nose` (`ENT_THROAT_*`, `ENT_EAR_*`, `ENT_NOSE_*`). **Do NOT rename or alter** raw collected directories under `collect_dataset/outputs/` (`ban_giao_tai_mui_20ep`, `telemetry trained`, `all_ent_results`, `videos/REC_*`).
4. **Memory-Safe `.raw` Reads:** Multi-GB `*_temps.raw` files (up to `4.8 GB`) MUST always be opened via `np.memmap(..., dtype="<i2", mode="r", shape=...)`, never `np.fromfile` into RAM. Filter out `is_new_frame == 0` and `calibrating == 1`.
5. **Cross-Host Time Alignment:** Use `align_mode="unix"` (`±1.5 s`) when clocks match (`28/11` Throat), and `align_mode="relative"` (`t_rel_s`, `±1.5 s`) when Linux/Windows clocks differ (`30/11` Ear/Nose).
6. **Calibrated Portrait ROIs (`configs/thermal_rois.json`):** `rois_portrait` (`90x120`, `rot=270, flip=True`) is physically registered to the mirrored VSP PC chassis (`gpu_heatsink`, `gpu_exhaust`, `cpu_heatsink`, `gpu_backplate`, `enclosure`). Keep landscape (`120x90`) `rois` intact for backward compatibility.
7. **Relative Manifest Paths & Report Formatting:** Store dataset/capture paths strictly relative to repo root (`tests/test_dataset_paths.py`). Keep `TATO_v2_Experimental_Results_Report.pdf` strictly monochrome black-on-white serif academic formatting.
8. **Zero Fabricated Results (Real Execution Only):** Never invent, estimate, interpolate, or hardcode experimental metrics, test outcomes, figures, or benchmark numbers. Every reported result MUST come directly from actually executed scripts/commands and generated files observed on disk; if required runs or data are missing, explicitly report the gap rather than synthesizing or guessing.
