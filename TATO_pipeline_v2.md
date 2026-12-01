# TATO v2 — Thermal-Aware Training Optimizer
## Thermal-Aware Adaptive Deep Learning Training for Energy-Efficient ENT Endoscopic Image Classification

TATO v2 is a **thermal-aware** training configuration selection framework for ENT (Ear, Nose, Throat) endoscopic image classification and segmentation on resource-constrained devices. TATO uses pre-run thermal state and hardware telemetry to predict target quality reachability, energy-to-target, time-to-target, and thermal throttling risk; it then selects the configuration that achieves target quality with the **lowest energy or time cost** while enforcing strict hardware thermal safety bounds.

**Design Principle:** Temperature is not a target to minimize blindly toward ambient. Temperature is a state signal and safety constraint; the primary objective is reaching target quality with minimum energy or time.

---

## 1. Problem Formulation

Let:
- $c$: Candidate training configuration (backbone, batch size, precision, workers, resolution).
- $s_t$: Thermal and performance state observed at decision time $t$.
- $h$: Hardware context.
- $d$: Dataset context.
- $Q^*$: Target quality threshold (e.g., validation macro-F1 $\ge 0.85$ or Dice $\ge 0.80$).
- $\mathcal{C}$: Candidate configuration matrix.

### Energy-First Mode
$$c^* = \arg\min_{c \in \mathcal{C}} \widehat{E}_{target}(c, s_t, h, d)$$

### Time-First Mode
$$c^* = \arg\min_{c \in \mathcal{C}} \widehat{T}_{target}(c, s_t, h, d)$$

### Constraints
$$\widehat{P}(Q(c, s_t, h, d) \ge Q^*) \ge P_{\min}$$
$$\widehat{R}(c, s_t, h, d) \le R_{\max}$$
$$\widehat{T}_{gpu,\max}(c, s_t, h, d) \le T_{\text{safe}}$$

Where:
- $\widehat{Q}$ / $\widehat{P}(Q \ge Q^*)$: Predicted quality and probability of reaching target quality within budget.
- $\widehat{E}_{target}$: Predicted energy consumed until target quality is reached.
- $\widehat{T}_{target}$: Predicted wall-clock time until target quality is reached.
- $\widehat{R}$: Predicted thermal throttling probability.
- $R_{\max}$: Maximum allowed throttling probability.
- $T_{\text{safe}}$: Safe upper GPU junction temperature limit (°C).

---

## 2. Anti-Data Leakage Principles

This rule is mandatory across TATO v2:

> **Features used for training or inference at any decision point must be strictly observable at that exact point in time during deployment.**

### 2.1. Two Predictor Tiers

| Predictor | Decision Time | Permitted Features | Targets |
|---|---|---|---|
| **Static Predictor** | Prior to training ($t = 0$) | Candidate config, hardware/dataset context, pre-run thermal & performance state (`pre_run_*`) | Target reachability, energy-to-target, time-to-target, peak GPU temp, throttling |
| **Online Predictor** | During training ($t > 0$) | All Static features + observed in-run history up to current time (`observed_*`) | Reachability within remaining budget, remaining energy/time, next-horizon thermal risk |

### 2.2. Forbidden Features in the Static Predictor
The following variables **must never appear** in the Static Predictor due to **future leakage**:
- `f1_at_epoch_1`, `f1_at_epoch_3`, `best_epoch`, `best_macro_f1`, `final_macro_f1`
- `loss_slope_early`, `observed_*`
- `images_per_sec_mean_full_run`, `step_time_mean_full_run`
- `gpu_power_mean_full_run`, `gpu_temp_mean_full_run`, `gpu_temp_max_full_run`, `full_run_*`
- `throttle_count_full_run`, `throttle_duration_full_run`, `total_time_s`, `total_energy_wh`

### 2.3. Feature Naming Conventions

| Group | Prefix | Example |
|---|---|---|
| Pre-run state | `pre_run_*` | `pre_run_gpu_temp_mean_60s_c` |
| Recently observed in-run window | `observed_*` | `observed_gpu_power_mean_last_60s_w` |
| Full-run ground-truth summary | `full_run_*` | `full_run_gpu_temp_max_c` |
| Candidate configuration | `config_*` | `config_batch_size` |
| Prediction target | `target_*` | `target_energy_to_target_wh` |

---

## 3. TATO Inputs and Outputs

### 3.1. Training Input Schema (TATO Profiling Dataset)
Each row represents a profiling run (Static Predictor) or an in-run observation window (Online Predictor):

| Group | Fields | Example |
|---|---|---|
| Identifiers | `run_id`, `session_id`, `timestamp` | `ENT_NOSE_RESNET50_20261130`, `S003` |
| Configuration | `config_backbone`, `config_batch_size`, `config_precision`, `config_workers`, `config_resolution` | `ResNet-50`, `16`, `AMP`, `4`, `224` |
| Hardware | `machine_id`, `hardware_gpu_model`, `hardware_gpu_vram_gb`, `hardware_ram_gb` | `AMD Radeon RX 570`, `8.0`, `19.37` |
| Dataset | `dataset_id`, `dataset_num_train_images`, `dataset_num_val_images`, `dataset_num_classes` | `Nose_20ep`, `3457`, `987`, `2` |
| Pre-run Thermal | `pre_run_gpu_temp_mean_60s_c`, `pre_run_cpu_temp_current_c`, `pre_run_surface_temp_mean_c`, `pre_run_ambient_temp_c` | `39.0`, `42.1`, `23.5`, `23.5` |
| Observed In-Run | `observed_gpu_temp_mean_last_60s_c`, `observed_gpu_temp_slope_last_60s_c_per_s`, `observed_gpu_power_mean_last_60s_w` | `76.2`, `0.09`, `78.4` |
| Quality | `target_reached`, `best_macro_f1`, `target_epoch` | `1`, `0.985`, `5` |
| Cost & Thermal | `target_energy_to_target_wh`, `target_time_to_target_s`, `throttled`, `full_run_gpu_temp_max_c` | `1.12`, `71.0`, `0`, `79.0` |

### 3.2. Inference Request Input
At training selection time (`t = 0`), TATO receives a JSON request specifying `task`, `hardware_context`, `pre_run_thermal_state`, `pre_run_performance_state`, `thermal_constraints`, and `candidate_configurations`.

### 3.3. Prediction Outputs per Candidate
For every candidate $c \in \mathcal{C}$, TATO predicts:
- $\widehat{P}(Q \ge Q^*)$: Probability of reaching target quality within budget
- $\widehat{E}_{target}$: Predicted energy-to-target (Wh)
- $\widehat{T}_{target}$: Predicted time-to-target (min)
- $\widehat{T}_{gpu,\max}$: Predicted peak GPU junction temperature (°C)
- $\widehat{R}$: Predicted thermal throttling probability
- `feasible`: Boolean pass/fail against quality, thermal, and budget constraints

### 3.4. Decision Output (`START_TRAINING` vs `NO_FEASIBLE_CONFIGURATION`)
If at least one candidate is feasible, TATO emits `decision: "START_TRAINING"` with `selected_configuration`, predicted metrics, `decision_reason`, and detailed `rejected_configurations`. If no candidate is feasible, TATO **must never silently relax $Q^*$ or $T_{\text{safe}}$**; instead it emits `decision: "NO_FEASIBLE_CONFIGURATION"` with actionable recommendations (`PAUSE_AND_REASSESS`, `EXPAND_CANDIDATE_CONFIGURATIONS`, `REQUEST_USER_APPROVAL_TO_RELAX_TIME_OR_ENERGY_BUDGET`).

---

## 4. System Architecture

```text
ENT Deep Learning Training Runs (PyTorch + AMP/FP32) + UTi120M IR Stream
   │
   ▼
Time-Aligned Profiling Dataset (pre_run_* + config_* + hardware_* + dataset_*)
   │
   ├──▶ Static Predictor (t = 0 feasibility, cost & temperature predictions)
   │
   ├──▶ Online Predictor (t > 0 remaining cost & short-horizon thermal risk)
   │
   ▼
Constrained Selector (min Energy or min Time subject to Q* and T_safe)
   │
   ▼
Training Execution, TargetReachedStopping & Adaptive Controller
```

---

## 5. Static Predictor

### 5.1. Purpose
Predict run outcome prior to execution (`t = 0`) using `config_*`, `hardware_*`, `dataset_*`, and `pre_run_*` features only.

### 5.2. Surrogate Targets
- `target_reached` (binary classification)
- `target_energy_to_target_wh` (regression, fitted strictly on runs with `target_reached == 1`)
- `target_time_to_target_s` (regression, fitted strictly on runs with `target_reached == 1`)
- `full_run_gpu_temp_max_c` (regression)
- `throttled` (binary classification, with safe single-class fallback guard)

### 5.3. Model Selection for Small-Sample Regimes
Prefer **Ridge Regression**, **Random Forest**, and **Constrained LightGBM** (`n_estimators=50, max_depth=3, num_leaves=7, min_child_samples=5`) over high-capacity deep GBDTs to prevent overfitting on 10–50 run profiling datasets.

---

## 6. Online Predictor

Updates remaining cost and next-horizon thermal event risk during training using static features plus `observed_*` metrics over fixed horizons (`30s`, `60s`, `5 epochs`, `10 min`).

---

## 7. Constrained Selection Policy

### 7.1. Static Selection Logic
For each $c \in \mathcal{C}$:
1. Build leak-free feature vector $x(c, s_0, h, d)$.
2. Reject if $\widehat{P}(Q \ge Q^*) < P_{\min}$, $\widehat{R} > R_{\max}$, $\widehat{T}_{gpu,\max} > T_{\text{safe}}$, $\widehat{T}_{target} > T_{\text{budget}}$, or $\widehat{E}_{target} > E_{\text{budget}}$.
3. Among feasible candidates, select $\arg\min \widehat{E}_{target}$ (`energy` mode) or $\arg\min \widehat{T}_{target}$ (`time` mode).
4. Return `NO_FEASIBLE_CONFIGURATION` if the feasible set is empty.

---

## 8. Adaptive Training Principles

### 8.1. Core Rule
Adaptive intervention extends Static Selection and must preserve optimizer semantics:
- **Allowed Actions:** `CONTINUE_TRAINING`, `REDUCE_LOAD` (lower micro-batch + increase gradient accumulation), `PAUSE_AND_REASSESS`, `STOP_TRAINING`, `ABORT_TRAINING`.
- **Forbidden In-Run Actions (v1):** Swapping backbone, changing image resolution, swapping optimizer, altering `num_workers` on Windows (`spawn`), relaxing $T_{\text{safe}}$, or silently lowering $Q^*$.
- **Effective Batch Size Preservation:**
  `micro_batch 32 × accumulation 1 = effective batch 32` $\rightarrow$ `micro_batch 16 × accumulation 2 = effective batch 32`.
- **Learning Rate:** Keep LR constant across initial adaptive trials or explicitly log controlled scaling adjustments.

---

## 9. Telemetry Logger v2 & OLS Slope

### 9.1. Hardware Telemetry Requirements
- Record real wall-clock Unix timestamps (`timestamp`).
- Record instantaneous silicon junction temperatures (never overwrite with windowed means).
- Query NVML / `amdgpu` sysfs clock frequencies and throttle flags (`HW_THERMAL_SLOWDOWN = 0x40`, `SW_THERMAL_SLOWDOWN = 0x20`, distinguished from `SW_POWER_CAP = 0x04`).
- Convert sensor read errors to `None`/`unknown` (never `0`).

### 9.2. OLS Temperature Slope
Compute $\frac{dT}{dt}$ using exact Ordinary Least Squares regression over real finite timestamps ($N \ge 2$):
```python
def temperature_slope_c_per_s(timestamps_s, temperatures_c):
    t = np.asarray(timestamps_s, dtype=float)
    y = np.asarray(temperatures_c, dtype=float)
    valid = np.isfinite(t) & np.isfinite(y)
    t, y = t[valid], y[valid]
    if len(t) < 2 or np.ptp(t) == 0:
        return np.nan
    return float(np.polyfit(t - t[0], y, 1)[0])
```

---

## 10. Surface Temperature Handling (UTi120M & Virtual Sensor)

Three explicit deployment modes:
1. **Camera-Free Deployment (`unavailable`):** Surface temperature is not a mandatory runtime blocking dependency.
2. **Continuous / Snapshot Profiling (`thermal_camera`):** Synchronized UNI-T UTi120M frames (`120×90` / `90×120` portrait) with radiometric spatial ROI extraction (`gpu_exhaust`, `gpu_heatsink`, `gpu_backplate`, `cpu_heatsink`, `enclosure`).
3. **Virtual Surface Sensor (`virtual_sensor`):** Surrogate regressor predicting chassis temperature from internal GPU/CPU/power/ambient sensors, strictly evaluated on held-out runs.

Schema naming: `surface_temp_measured_c`, `surface_temp_virtual_c`, `surface_temp_source`.

---

## 11. Windows PyTorch DataLoader Rules

On Windows, PyTorch `DataLoader` uses process spawning (`spawn`) when `num_workers > 0`.
- Select `num_workers` once at Static Selection time.
- Never alter `num_workers` mid-run during adaptive control.
- Always enable `persistent_workers=(num_workers > 0)` and `pin_memory=True`.

---

## 12. Profiling Matrix & Experimental Protocol

### 12.1. ENT Candidate Configuration Matrix (`C01` – `C07`)

| Config ID | Backbone | Task | Batch Size | Precision | Workers | Resolution |
|---|---|---|---:|---|---:|---:|
| C01 | MobileNetV2 | Ear / Nose Cls | 16 | AMP | 4 | 224 |
| C02 | DenseNet-121 | Ear / Nose Cls | 16 | AMP | 4 | 224 |
| C03 | ResNet-50 | Ear / Nose Cls | 16 | AMP | 4 | 224 |
| C04 | Swin-T | Ear / Nose Cls | 16 | AMP | 4 | 224 |
| C05 | U-Net lite | Throat Seg (BAGLS) | 16 | FP32 | 4 | 256 |
| C06 | U-Net ResNet-18 | Throat Seg (BAGLS) | 16 | FP32 | 4 | 256 |
| C07 | LR-ASPP MobileNetV3 | Throat Seg (BAGLS) | 16 | FP32 | 4 | 256 |

### 12.2. Initial Thermal States & Partitioning
Runs span `cold` (near ambient), `warm` (post-light workload), and `pre-stressed` initial thermal conditions inferred dynamically from pre-run GPU/surface readings. All windows from the same `run_id` are assigned to the same `GroupKFold` fold.

---

## 13. Target Quality Definition & Failed Runs

- **Target Reached:** Validation Macro-F1 $\ge 0.85$ (Ear/Nose) or Validation Mean Dice $\ge 0.80$ (Throat).
- **Retaining Failed Runs:** Failed or thermally aborted runs stay in `target_reached` training (`0`) with `target_time_to_target_s = NaN` and `target_energy_to_target_wh = NaN` (never imputed with full-run totals).

---

## 14. Evaluation Baselines, Metrics & Ablation

- **Metrics:**
  $$\text{Energy Saving} = \frac{E_{baseline} - E_{TATO}}{E_{baseline}} \times 100\%, \quad \text{Time Saving} = \frac{T_{baseline} - T_{TATO}}{T_{baseline}} \times 100\%, \quad \text{Target Success Rate} = \frac{\#\{\text{target reached}\}}{\#\{\text{total runs}\}}$$
- **Overheads Reported:** Selector inference latency, telemetry logger CPU overhead, profiling & cooling time.
- **Ablation Study (RQ2):** Model A (Telemetry-Only, 39 features) vs. Model B (Telemetry + UTi120M IR Thermography, 44 features).

---

## 15. Repository Layout Summary

See [`README.md`](README.md) Section 3 for the complete directory tree covering `src/`, `scripts/`, `configs/`, `collect_dataset/`, `tools_training_host/`, `data/`, `outputs/`, and `tests/`.

---

## 16. Implementation Order

1. Build ENT PyTorch pipelines with target quality and stopping rules.
2. Deploy 1Hz GPU/CPU telemetry + UTi120M synchronized radiometric capture.
3. Run time-aligned ETL (`ingest_real_ent_data.py`) & anti-leakage static builder (`build_dataset.py`).
4. Train & cross-validate Static Predictors (`Ridge`, `RF`, `LightGBM`, `GPR`).
5. Validate Constrained Static Selector, baselines, and RQ2 IR ablation.
6. Generate 300 DPI publication figures (`plot_paper_figures.py`) and run automated `pytest` verification.

---

## 17. Research Core Message

> **TATO v2 leverages multi-modal ENT deep learning profiling runs—fusing on-chip GPU/CPU telemetry with non-invasive UTi120M infrared thermography—to train leak-free pre-run surrogate predictors. At deployment time $t=0$, TATO predicts target reachability, energy-to-target, time-to-target, and thermal throttling risk using strictly observable state, and selects the configuration minimizing energy or wall-clock time under explicit thermal safety constraints.**
