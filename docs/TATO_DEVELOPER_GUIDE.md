# Technical Guide for TATO Core Researchers & Optimizer Developers
> **Project:** TATO v2 (Thermal-Aware Adaptive Training Optimizer for ENT Endoscopy)  
> **Audience:** Researchers and engineers working on TATO surrogate modeling, constrained optimization, thermal-energy analysis, and scientific publication.

---

## 1. Role & Scope

As the **Optimization & ML Brain**, you consume packaged multi-modal profiling datasets from the training & thermal-collection pipeline to:
1. Build and validate leak-free surrogate models predicting target reachability, energy-to-target, time-to-target, thermal throttling risk, and peak GPU temperature.
2. Solve the constrained configuration selection problem at $t=0$:
   $$\min_{c \in \mathcal{C}} \widehat{E}_{target}(c, s_0, h, d) \quad \text{s.t.} \quad \widehat{P}(Q \ge Q^*) \ge P_{\min}, \; \widehat{R} \le R_{\max}, \; \widehat{T}_{\max} \le T_{\text{safe}}$$
3. Develop the online adaptive controller preserving effective batch size via gradient accumulation (`REDUCE_LOAD`, `PAUSE_AND_REASSESS`).
4. Run baseline comparisons, RQ2 ablation studies (Telemetry-only vs Telemetry + IR), and generate 300 DPI publication-ready figures.

---

## 2. Repository Architecture & Key Modules

```text
tato_thermal_research/
├── configs/
│   ├── candidate_matrix.json         # Search space (C01 - C07 ENT configs)
│   └── thermal_rois.json             # Portrait (90x120) and landscape (120x90) UTi120M ROIs
├── data/
│   ├── profiling/                    # Real ENT manifests (real_ent_full_modal_index.csv, etc.)
│   └── processed/                    # Synced 1Hz timeseries & anti-leakage static datasets
├── src/
│   ├── predictors/
│   │   ├── static_predictors.py      # StaticPredictorSuite (RF, Constrained LGBM, Ridge, GPR)
│   │   ├── online_predictors.py      # OnlinePredictorSuite (remaining time/energy & horizon risk)
│   │   └── virtual_sensor.py         # VirtualSurfaceThermalSensor (chassis surface estimation)
│   ├── optimizer/
│   │   ├── constraints.py            # Feasibility filter (quality probability, thermal safety, budget)
│   │   └── selector.py               # Constrained selector -> START_TRAINING / NO_FEASIBLE_CONFIGURATION
│   ├── features/
│   │   ├── validator.py              # Anti-leakage guard rejecting observed_* / full_run_* features
│   │   └── static_features.py        # Normalized t=0 feature extractor (44 full-modal / 39 telemetry-only)
│   └── evaluation/
│       ├── baselines.py              # Default config, Random search, Threshold rule baselines
│       ├── metrics.py                # Energy saving %, time saving %, target success rate
│       └── overhead.py               # Inference latency & telemetry CPU overhead benchmarking
├── scripts/
│   ├── ingest_real_ent_data.py       # Real ENT 1Hz ETL (UTi120M memmap + Linux GPU telemetry + metrics)
│   ├── build_dataset.py              # Feature builder + Anti-Leakage Validator + GroupKFold split
│   ├── train_static_predictors.py    # 5-fold CV training for RF, LGBM, Ridge, GPR
│   ├── train_online_predictors.py    # Epoch-snapshot predictor training
│   ├── run_tato_static.py            # Static configuration selector CLI
│   ├── run_tato_adaptive.py          # Adaptive micro-batch load reduction simulator
│   ├── evaluate_results.py           # Baseline comparison & ablation benchmark
│   ├── visualize_results.py          # Interactive HTML dashboard generator
│   └── plot_paper_figures.py         # 8 camera-ready figures (300 DPI PNG & vector PDF)
└── outputs/
    ├── models/                       # Trained surrogate checkpoints (.joblib)
    └── reports/real_ent/figures/     # 8 publication figures (fig1..fig8 PNG & PDF)
```

---

## 3. Core Developer Workflow

### Step 1: Train Static Surrogate Predictors
```powershell
python scripts/train_static_predictors.py --dataset_path data/processed/real_ent_full_modal_static_dataset.csv --output_model outputs/models/real_ent_static_predictor_suite.joblib --reports_dir outputs/reports/real_ent --best_model rf
```
- Runs 5-fold `GroupKFold` cross-validation grouped by `run_id`.
- Compares Random Forest, Constrained LightGBM, Ridge Regression, and Gaussian Process Regressor.
- Saves CV metrics CSV and the serialized `StaticPredictorSuite`.

### Step 2: Run Constrained Configuration Selection
```powershell
# Energy-first optimization:
python scripts/run_tato_static.py --model_path outputs/models/real_ent_static_predictor_suite.joblib --mode energy --output_file outputs/reports/real_ent/decision_energy.json

# Time-first optimization:
python scripts/run_tato_static.py --model_path outputs/models/real_ent_static_predictor_suite.joblib --mode time --output_file outputs/reports/real_ent/decision_time.json

# Custom JSON request:
python scripts/run_tato_static.py --request_file path/to/my_request.json --output_file outputs/decision.json
```
- Strictly follows TATO v2 Section 3:
  - Feasible candidate exists: `decision: "START_TRAINING"` with `selected_configuration` and `decision_reason`.
  - No candidate satisfies constraints: `decision: "NO_FEASIBLE_CONFIGURATION"` with detailed rejection reasons and cooling/budget recommendations (never silently relaxes $Q^*$ or $T_{\text{safe}}$).

### Step 3: Adaptive Training Controller Simulation
```powershell
python scripts/train_online_predictors.py --static_dataset data/processed/real_ent_full_modal_static_dataset.csv
python scripts/run_tato_adaptive.py
```
- Verifies dynamic `REDUCE_LOAD` actuation under rising thermal risk while keeping optimizer effective batch size invariant:
  $$\text{effective\_batch} = \text{micro\_batch} \times \text{accumulation\_steps}$$

### Step 4: Baseline Evaluation & RQ2 Ablation Study
```powershell
python scripts/evaluate_results.py --dataset_path data/processed/real_ent_full_modal_static_dataset.csv --model_path outputs/models/real_ent_static_predictor_suite.joblib --reports_dir outputs/reports/real_ent
```
- Benchmarks TATO against *Default Configuration*, *Random Search*, and *Temperature Threshold Rule*.
- Evaluates RQ2 ablation comparing Telemetry-Only (Model A, 39 features) vs. Telemetry + UTi120M IR (Model B, 44 features).

### Step 5: Generate Publication Figures
```powershell
python scripts/plot_paper_figures.py
```
- Outputs 8 300-DPI PNG + PDF figures in `outputs/reports/real_ent/figures/` (`fig1_ent_energy_time_pareto` through `fig8_ent_architecture_summary_heatmap`).

---

## 4. Automated Test Suite

Run the full test suite before committing algorithm changes:
```powershell
pytest -v
```
Includes **27 automated tests** covering anti-leakage enforcement (`test_anti_leakage.py`), constrained selector logic (`test_selector.py`), virtual surface sensor (`test_virtual_sensor.py`), hardware telemetry & OLS slope (`test_telemetry.py`), PyTorch dry-run stopping (`test_pipeline_dry_run.py`), and real ENT ETL/ROIs/figures (`test_real_ent_etl.py`).
