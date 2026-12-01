# TATO v2 — Thermal-Aware Training Optimizer

> **Thermal-Aware Adaptive Deep Learning Training for Energy-Efficient ENT Endoscopic Image Classification & Segmentation**

TATO v2 is a **thermal-aware training configuration selection framework** for Ear, Nose, and Throat (ENT) endoscopic deep learning workloads on resource-constrained devices. TATO combines observable pre-run hardware telemetry and non-invasive infrared thermography to predict target quality reachability, energy-to-target, time-to-target, and thermal throttling risk—selecting the feasible configuration with the **lowest energy or wall-clock time cost** under explicit hardware thermal safety bounds.

---

## Table of Contents

1. [Core Principles & Mathematical Formulation](#1-core-principles--mathematical-formulation)
2. [End-to-End Pipeline Architecture](#2-end-to-end-pipeline-architecture)
3. [Repository Directory Structure](#3-repository-directory-structure)
4. [Strict Anti-Data Leakage Principles](#4-strict-anti-data-leakage-principles)
5. [Feature Dictionary & RQ2 Ablation Split](#5-feature-dictionary--rq2-ablation-split)
6. [Candidate Training Configuration Matrix](#6-candidate-training-configuration-matrix)
7. [Hardware Abstraction Layer (HAL) & Telemetry Logger v2](#7-hardware-abstraction-layer-hal--telemetry-logger-v2)
8. [Surface Temperature, UNI-T UTi120M Camera & Virtual Sensor](#8-surface-temperature-uni-t-uti120m-camera--virtual-sensor)
9. [Adaptive Training Controller](#9-adaptive-training-controller)
10. [TATO JSON Request / Decision Schema](#10-tato-json-request--decision-schema)
11. [Experimental Results, Benchmarks & Ablation Study](#11-experimental-results-benchmarks--ablation-study)
12. [Detailed CLI Operating Manual](#12-detailed-cli-operating-manual)
13. [`collect_dataset/` — Thermal Camera Data Collection App (Web & Desktop)](#13-collect_dataset--thermal-camera-data-collection-app-web--desktop)
14. [Running the TATO Pipeline on Real Thermal Camera & Telemetry Data](#14-running-the-tato-pipeline-on-real-thermal-camera--telemetry-data)

---

## 1. Core Principles & Mathematical Formulation

### 1.1. Design Philosophy
> **Temperature is not a blind objective to minimize toward ambient. Temperature is a physical state signal and a hardware safety constraint.**

TATO's primary goal is to reach target model quality $Q^*$ (e.g., validation Macro-F1 $\ge 0.85$ or Dice $\ge 0.80$) at minimum energy or runtime cost, rather than passively over-cooling hardware at the expense of throughput.

### 1.2. Constrained Optimization Formulation

Given:
- $c \in \mathcal{C}$: Candidate training configuration (Backbone, Batch Size, Precision, Workers, Resolution).
- $s_0$: Pre-run thermal and performance state observed at decision time $t=0$.
- $h$: Hardware context (GPU model, VRAM, RAM, power limit).
- $d$: Dataset context (training/validation counts, class count).
- $Q^*$: Target quality threshold.

#### Energy-First Mode:
$$c^* = \arg\min_{c \in \mathcal{C}} \widehat{E}_{target}(c, s_0, h, d)$$

#### Time-First Mode:
$$c^* = \arg\min_{c \in \mathcal{C}} \widehat{T}_{target}(c, s_0, h, d)$$

#### Safety & Feasibility Constraints:
$$\widehat{P}(Q \ge Q^*) \ge P_{min} \quad (\text{default } 0.70)$$
$$\widehat{R}(c, s_0, h, d) \le R_{\max} \quad (\text{throttling probability } \le 0.20)$$
$$\widehat{T}_{gpu,max}(c, s_0, h, d) \le T_{safe} \quad (\text{peak temp } \le 88.0^\circ\text{C})$$
$$\widehat{T}_{target} \le T_{budget}, \quad \widehat{E}_{target} \le E_{budget}$$

---

## 2. End-to-End Pipeline Architecture

```mermaid
flowchart TD
    subgraph STAGE1["Stage 1: Multi-State Profiling & Multimodal Data Collection"]
        P_RUN["Run ENT Training Matrix across Backbones x Cold/Warm/Pre-stressed States"]
        TEL["1Hz Hardware Telemetry Logger: Clocks, Power, Junction Temp, Throttling"]
        CAM["Surface IR Thermography: UNI-T UTi120M (1Hz Memmap Stream) or Virtual Sensor"]
        P_RUN --> TEL
        P_RUN --> CAM
    end

    subgraph STAGE2["Stage 2: Time-Aligned ETL & Anti-Leakage Feature Engineering"]
        RAW_LOGS["Raw Telemetry CSVs + Epoch Metrics + UTi120M Frames/RAW"]
        ALIGN["1Hz Synchronization (Unix / Relative t_rel_s) & Pre-Run t=0 Aggregation"]
        GUARD{"Anti-Leakage Validator: Block observed_*, full_run_*, f1_epoch_*"}
        SPLIT["GroupKFold Partitioning grouped by run_id (zero run-level leakage)"]
        RAW_LOGS --> ALIGN --> GUARD --> SPLIT
    end

    subgraph STAGE3["Stage 3: Surrogate Predictor Training"]
        M_QUAL["1. Classifier: P(Q >= Q*) (Target Reachability)"]
        M_ENG["2. Regressor: E_target (Energy to Target - fit on target_reached==1)"]
        M_TIME["3. Regressor: T_target (Time to Target - fit on target_reached==1)"]
        M_RISK["4. Classifier: P(Throttling) (Thermal Risk)"]
        M_TEMP["5. Regressor: Peak GPU Temperature (°C)"]
        SPLIT --> M_QUAL & M_ENG & M_TIME & M_RISK & M_TEMP
    end

    subgraph STAGE4["Stage 4: Constrained Configuration Selector"]
        REQ["JSON Request: Task (Q*, Mode), Hardware Context, Pre-run State, Candidates"]
        FILT{"Feasibility Filter:
        • P(Q >= Q*) >= 0.70
        • P(Throttle) <= 0.20
        • T_peak <= 88°C
        • Time/Energy <= Budget"}
        OPT["Objective Ranking:
        min E_target (Energy-first)
        or min T_target (Time-first)"]
        DEC_FEAS["START_TRAINING: Optimal C* + predictions + rejection log"]
        DEC_INFEAS["NO_FEASIBLE_CONFIGURATION: Never relax Q*, recommend pause/budget"]
        REQ --> FILT
        FILT -->|Feasible exists| OPT --> DEC_FEAS
        FILT -->|None feasible| DEC_INFEAS
    end

    subgraph STAGE5["Stage 5: Execution & Safe Early Stopping"]
        TRAIN_EXEC["PyTorch Training Loop: C*, AMP/FP32, Windows spawn DataLoader"]
        EVAL_STOP{"Target Quality Check: Metric >= Q*?"}
        STOP_OK["Target Reached -> Record True E_target, T_target"]
        SAFETY_ABORT["Thermal Violation / Budget Exhausted -> Safe Abort"]
        DEC_FEAS --> TRAIN_EXEC --> EVAL_STOP
        EVAL_STOP -->|Satisfied| STOP_OK
        EVAL_STOP -->|Thermal limit| SAFETY_ABORT
    end

    subgraph STAGE6["Stage 6: Online Adaptive Training Controller"]
        ONLINE_PRED["Online Predictor: Short-horizon thermal risk & remaining cost"]
        ADAPT_ACT{"Online Risk Check: dT/dt > 0.08°C/s or P(Throttle) > 0.40?"}
        REDUCE["REDUCE_LOAD: Lower micro-batch + Increase grad accumulation (preserve eff batch)"]
        PAUSE["PAUSE_AND_REASSESS: Cool-down pause (5-10s)"]
        TRAIN_EXEC -.-> ONLINE_PRED -.-> ADAPT_ACT
        ADAPT_ACT -->|Overloaded| REDUCE
        ADAPT_ACT -->|Thermal spike| PAUSE
    end
```

---

## 3. Repository Directory Structure

```text
tato_thermal_research/
├── TATO.bat                          # Unified Windows launcher for synchronized IR + Telemetry web UI
├── collect_dataset/                  # Standalone UNI-T UTi120M capture suite (Web + PyQt6 Desktop)
│   ├── start_web.bat                 # Double-click launcher -> http://127.0.0.1:8120
│   ├── run_desktop.bat               # Legacy PyQt6 desktop launcher
│   ├── scripts/setup_env.bat         # Python >= 3.10 venv & dependency setup
│   ├── uti120/                       # USB driver, image processing, calibration, FastAPI web recorder
│   └── outputs/                      # Raw recorded thermal sessions & external training logs (gitignored)
├── tools_training_host/              # Standalone utilities for remote Linux training nodes
│   ├── train_linux_host.sh           # Interactive menu wrapper for 4 ENT backbones
│   ├── run_train_with_telemetry.py   # Auto-managed 1Hz telemetry wrapper around training commands
│   └── telemetry_logger_standalone.py# Zero-dependency 1Hz GPU/CPU logger
├── configs/
│   ├── candidate_matrix.json         # Search space (C01 - C07 real ENT architectures)
│   └── thermal_rois.json             # Portrait (90x120) and landscape (120x90) thermal ROIs
├── data/
│   ├── profiling/                    # Real ENT manifests (master, full_modal, ir, profiling, summary)
│   └── processed/                    # Synced 1Hz timeseries & anti-leakage static/ablation datasets
├── src/
│   ├── thermal_cam/                  # USB UTi120M driver, portrait/landscape ROI extractor, TIFF export
│   ├── hardware/                     # HAL: NVML monitor, CPU monitor, mock ODE simulator, UTi120 adapter
│   ├── telemetry/                    # EnhancedTelemetryLogger v2 & OLS thermal slope estimator
│   ├── datasets/                     # ENT datasets & Windows spawn-safe DataLoader factory
│   ├── models/                       # ENT backbones (Classification + Throat BAGLS segmentation specs)
│   ├── training/                     # ENTTrainer (AMP + Gradient Accumulation) & early stopping
│   ├── features/                     # Static feature extractor (44 full-modal feats) & Anti-Leakage validator
│   ├── predictors/                   # StaticPredictorSuite, OnlinePredictorSuite, VirtualSurfaceSensor
│   ├── optimizer/                    # Feasibility constraints filter & constrained selector
│   └── evaluation/                   # Baselines, savings metrics & overhead benchmarks
├── scripts/                          # End-to-end ETL, training, selection, evaluation & plotting CLIs
├── tests/                            # Automated verification suite (27 tests across 6 modules)
├── docs/                             # Team data collection handbook & core developer guide
└── outputs/
    ├── models/                       # Serialized TATO surrogate suites (.joblib)
    └── reports/real_ent/             # Metrics CSVs, JSON decisions, ablation CSV & 8 PNG/PDF figures
```

---

## 4. Strict Anti-Data Leakage Principles

Per TATO v2 Section 2 (`TATO_pipeline_v2.md`):
> **Features used for training or prediction at any decision point must be strictly observable at that exact point during real-world deployment.**

- **Static Predictor ($t = 0$):** Allowed only `config_*`, `hardware_*`, `dataset_*`, and pre-run `pre_run_*` telemetry/IR features.
- **Online Predictor ($t > 0$):** Extends Static features with strictly causal in-run history (`observed_*`).
- **Strictly Forbidden in Static Models:** `f1_at_epoch_*`, `best_epoch`, `best_macro_f1`, `final_macro_f1`, `loss_slope_early`, `observed_*`, `full_run_*`, `total_time_s`, `total_energy_wh`. Module `src/features/validator.py` enforces regex & blocklist validation, raising `DataLeakageError` upon any violation.

---

## 5. Feature Dictionary & RQ2 Ablation Split

At $t = 0$, each run is represented by a clean normalized static vector (**44 features** in full-modal Model B; **39 features** in Telemetry-Only Model A):

| Group | Feature Names | Type | Description |
|---|---|---|---|
| **Config** | `config_batch_size`, `config_precision_amp`, `config_workers`, `config_resolution`, `config_params_m`, `config_flops_g`, `config_backbone_*` | Float / Binary | Candidate architecture specs & one-hot encoding (no `config_id` leakage) |
| **Hardware** | `hardware_gpu_vram_gb`, `hardware_ram_gb`, `hardware_gpu_power_limit_w` | Float | Target machine hardware specification |
| **Dataset** | `dataset_num_train_images`, `dataset_num_val_images`, `dataset_num_classes` | Float | Task scale & output dimensionality |
| **Pre-run Thermal** | `pre_run_gpu_temp_current_c`, `pre_run_gpu_temp_mean_60s_c`, `pre_run_gpu_temp_max_60s_c`, `pre_run_gpu_temp_slope_60s_c_per_s`, `pre_run_cpu_temp_current_c`, `pre_run_ambient_temp_c` | Float | Pre-run silicon temperatures & OLS thermal slope |
| **Pre-run IR (Model B)** | `pre_run_surface_temp_mean_c`, `pre_run_surface_temp_max_c`, `pre_run_surface_temp_variance`, `pre_run_surface_hotspot_ratio`, `pre_run_surface_cooling_rate` | Float | Synchronized UTi120M radiometric surface thermography features |
| **Pre-run Performance** | `pre_run_gpu_power_current_w`, `pre_run_gpu_util_current`, `pre_run_cpu_util_current`, `pre_run_ram_used_gb`, `pre_run_vram_used_gb`, `pre_run_gpu_fan_speed_pct`, `pre_run_gpu_mem_clock_mhz` | Float | Baseline idle/pre-run compute, power & memory state |

### 5.1. RQ2 Ablation Datasets
To isolate the contribution of external infrared thermography (`Model A` vs. `Model B`), `scripts/build_dataset.py` exports:
1. `data/processed/ablation_telemetry_only.csv`: **39** internal telemetry/config/hardware features (**Model A**).
2. `data/processed/ablation_telemetry_plus_ir.csv`: **44** telemetry + UTi120M IR surface features (**Model B**).

---

## 6. Candidate Training Configuration Matrix

From `configs/candidate_matrix.json`, covering 7 core ENT deep learning architectures (`batch_size=16`):

| Config ID | Backbone Architecture | ENT Task | Batch Size | Precision | Workers | Resolution | Params | FLOPs |
|---|---|---|---:|---|---:|---:|---:|---:|
| **C01** | MobileNetV2 | Ear / Nose Cls | 16 | AMP | 4 | 224 | 3.5 M | 0.30 G |
| **C02** | DenseNet-121 | Ear / Nose Cls | 16 | AMP | 4 | 224 | 8.0 M | 2.88 G |
| **C03** | ResNet-50 | Ear / Nose Cls | 16 | AMP | 4 | 224 | 25.6 M | 4.12 G |
| **C04** | Swin-T | Ear / Nose Cls | 16 | AMP | 4 | 224 | 28.3 M | 4.50 G |
| **C05** | U-Net lite | Throat Seg (BAGLS) | 16 | FP32 | 4 | 256 | 1.96 M | 7.01 G |
| **C06** | U-Net ResNet-18 | Throat Seg (BAGLS) | 16 | FP32 | 4 | 256 | 14.33 M | 10.79 G |
| **C07** | LR-ASPP MobileNetV3 | Throat Seg (BAGLS) | 16 | FP32 | 4 | 256 | 3.22 M | 0.98 G |

---

## 7. Hardware Abstraction Layer (HAL) & Telemetry Logger v2

- **NVML / `amdgpu` Sysfs Distinction:** Separates hardware/software thermal throttling (`HW_THERMAL_SLOWDOWN = 0x40`, `SW_THERMAL_SLOWDOWN = 0x20`) from TDP power capping (`SW_POWER_CAP = 0x04`).
- **Exact OLS Thermal Slope:** `src/telemetry/slope.py` computes $dT/dt = \frac{\sum (t_i - \bar{t})(T_i - \bar{T})}{\sum (t_i - \bar{t})^2}$ across finite timestamps ($N \ge 2$), returning `np.nan` when insufficient data exist.
- **Cross-Platform HAL:** Automatically selects `NVMLHardwareMonitor` on NVIDIA GPUs or `MockHardwareMonitor` (thermal ODE dynamics) in headless/CI environments.

---

## 8. Surface Temperature, UNI-T UTi120M Camera & Virtual Sensor

- **Camera Modes (`src/hardware/uti120_adapter.py`):** Supports direct physical capture (`thermal_camera`), trained regression estimation via `VirtualSurfaceThermalSensor` (`virtual_sensor`), or graceful fallback (`unavailable`) when deployed without an external IR camera.
- **Spatial ROI Extraction (`src/thermal_cam/roi.py`):** Automatically switches between portrait (`90×120` when `h > w`, matching `rotation = 270°` UTi120M captures) and landscape (`120×90`) ROI presets (`gpu_exhaust`, `gpu_heatsink`, `gpu_backplate`, `cpu_heatsink`, `enclosure`).

---

## 9. Adaptive Training Controller

When temperature slope exceeds safety thresholds or horizon throttling risk rises (`> 0.40`), `AdaptiveController` issues `REDUCE_LOAD` while preserving effective optimizer batch size:
$$\text{effective\_batch} = \text{micro\_batch} \times \text{accumulation\_steps}$$
Forbidden mid-run actions in v1: changing backbone, input resolution, optimizer, Windows `num_workers`, or silently relaxing $Q^*$ or $T_{safe}$.

---

## 10. TATO JSON Request / Decision Schema

### 10.1. Inference Request Input
```json
{
  "request_id": "REQ_20261201_001",
  "task": {
    "dataset_id": "ENT_Nose_Cls",
    "num_classes": 2,
    "num_train_images": 3457,
    "num_val_images": 987,
    "target_quality_metric": "macro_f1",
    "target_quality_value": 0.85,
    "optimization_mode": "energy",
    "max_training_time_min": 45,
    "max_energy_wh": 35
  },
  "hardware_context": {
    "machine_id": "Linux_RX570_Node",
    "gpu_model": "AMD Radeon RX 570 Series",
    "gpu_vram_gb": 8.0,
    "ram_gb": 19.37
  },
  "pre_run_thermal_state": {
    "gpu_temp_current_c": 39.0,
    "cpu_temp_current_c": 42.1,
    "surface_temp_current_c": 23.5,
    "ambient_temp_current_c": 23.5,
    "gpu_temp_mean_60s_c": 38.8,
    "gpu_temp_max_60s_c": 40.0,
    "gpu_temp_slope_60s_c_per_s": 0.01
  },
  "thermal_constraints": {
    "safe_gpu_temp_c": 88.0,
    "max_throttle_probability": 0.20
  },
  "candidate_configurations": [ "..." ]
}
```

### 10.2. Decision Output (`START_TRAINING` / `NO_FEASIBLE_CONFIGURATION`)
When at least one candidate passes all feasibility gates, TATO returns `"decision": "START_TRAINING"` with `selected_configuration`, predicted `predicted_energy_to_target_wh`, `predicted_time_to_target_min`, `predicted_peak_gpu_temp_c`, and a per-candidate rejection audit log. If none are feasible, TATO **never silently lowers $Q^*$ or raises $T_{safe}$**; it emits `"decision": "NO_FEASIBLE_CONFIGURATION"` with cooling/budget recommendations.

---

## 11. Experimental Results, Benchmarks & Ablation Study

### 11.1. 5-Fold GroupKFold Cross-Validation on 11 Real ENT Runs
Extracted from [`outputs/reports/real_ent/static_predictor_cv_metrics.csv`](outputs/reports/real_ent/static_predictor_cv_metrics.csv):

| Surrogate Model | Target Reach Acc | Energy MAE (Wh) | Energy RMSE (Wh) | Time MAE (min) | Peak Temp MAE (°C) |
|---|---:|---:|---:|---:|---:|
| **Random Forest (RF)** | **100.0%** | **4.28 Wh** | **5.77 Wh** | **3.56 min** | 6.68 °C |
| **Ridge Regression** | **100.0%** | 4.80 Wh | 6.86 Wh | 3.61 min | 8.91 °C |
| **Gaussian Process (GPR)** | **100.0%** | 7.92 Wh | 11.30 Wh | 5.86 min | 58.19 °C |
| **Constrained LightGBM** | **100.0%** | 10.80 Wh | 12.00 Wh | 7.79 min | **4.98 °C** |

### 11.2. RQ2 Feature Ablation Study (`Model A` vs. `Model B`)
Extracted from [`outputs/reports/real_ent/ablation_comparison.csv`](outputs/reports/real_ent/ablation_comparison.csv):

| Ablation Variant | Features | Surrogate | Energy MAE (Wh) | Time MAE (min) | Peak Temp MAE (°C) |
|---|---:|---|---:|---:|---:|
| **Model A (Telemetry-Only)** | 39 | Random Forest | 3.49 Wh | 2.96 min | 7.16 °C |
| **Model B (Telemetry + UTi120M IR)** | 44 | Random Forest | 4.28 Wh | 3.56 min | **6.68 °C** |
| **Model A (Telemetry-Only)** | 39 | Ridge | 5.00 Wh | 3.70 min | 10.59 °C |
| **Model B (Telemetry + UTi120M IR)** | 44 | Ridge | **4.80 Wh** | **3.61 min** | **8.91 °C** |

> Adding pre-run UTi120M radiometric surface thermography reduces Peak GPU Temperature prediction error for both Random Forest (`7.16 °C` -> `6.68 °C`) and Ridge (`10.59 °C` -> `8.91 °C`).

### 11.3. Operational Overhead
From [`outputs/reports/real_ent/overhead_report.json`](outputs/reports/real_ent/overhead_report.json):
- **Selector Inference Latency:** **10.56 ms**
- **Telemetry Logger CPU Overhead:** **1.0%** (`100.81 ms` average sampling interval)

---

## 12. Detailed CLI Operating Manual

```powershell
# Activate root virtual environment
.venv\Scripts\activate

# 1. Run full test suite (27 tests)
pytest -v

# 2. Launch unified TATO Web Recorder (IR + telemetry)
TATO.bat

# 3. Synthesize or run local hardware profiling
python scripts/run_profiling.py --pre_run_duration_s 60 --max_epochs 15

# 4. Run adaptive online controller simulation
python scripts/train_online_predictors.py
python scripts/run_tato_adaptive.py

# 5. Live end-to-end TATO pipeline execution
python scripts/run_tato_live.py --mode energy --target_macro_f1 0.85

# 6. Train standalone ENT models or auto-select via TATO
python scripts/train_model.py --list_models
python scripts/train_model.py --auto_tato --mode energy --target_macro_f1 0.85
```

---

## 13. `collect_dataset/` — Thermal Camera Data Collection App (Web & Desktop)

`collect_dataset/` is a standalone capture tool for the **UNI-T UTi120Mobile** USB-C thermal camera (`120×90` radiometric pixels, ~24 fps hardware stream, `−20 °C` to `400 °C`). Its browser UI (`http://127.0.0.1:8120`) supports live view, temperature probes, ROIs, isotherms, alarms, snapshots, and **multi-hour dataset recording** at configurable FPS (`1–25 fps`) with raw lossless pixel matrices.

### 13.1. One-Time Windows Setup & Launch
1. **WinUSB Driver:** Plug in the camera, open [Zadig](https://zadig.akeo.ie/), enable *Options -> List All Devices*, select **UNI-T UTi120Mobile** (`VID 5656` / `PID 1201`), and install **WinUSB**.
2. **Launch Web UI:** Double-click `TATO.bat` or `collect_dataset\start_web.bat` (auto-creates `.venv` and opens `http://127.0.0.1:8120`).
   - Flags: `--demo` (synthetic scene, no camera), `--host 0.0.0.0` (LAN access), `--port 9000`, `--no-browser`.
   - Desktop UI alternative: `collect_dataset\run_desktop.bat`.

> ⚠️ **Single-process hardware lock:** Only one program may access the UTi120M USB device at a time. Stop the web server before invoking `scripts/collect_thermal_data.py`.

### 13.2. Server-Side Recording & Output Structure
Every recording session writes to `collect_dataset/outputs/videos/REC_<timestamp>_<mode>/`:
- `NOTE.txt` & `session.json`: Session metadata, planned schedule, start/end timestamps, camera settings, and segment list.
- `events.csv`: Shutter calibrations, disconnects, setting updates, and dropped-frame notices.
- `seg001_*.mp4` / `.mkv` / `.avi`: Encoded thermal video (H.264, MPEG-4, MJPEG, or lossless FFV1).
- `seg001_*_frames.csv`: Per-frame metadata (`unix_time`, `is_new_frame`, `calibrating`, `width`, `height`, `center_c`, `max_c`, `min_c`, `mean_c`, `fpa_c`).
- `seg001_*_temps.raw`: Lossless `int16` little-endian array (`temp_c = raw / 50.0`, shape `(N, H, W)`). Read in Python:

```python
import numpy as np, pandas as pd
frames = pd.read_csv("seg001_frames.csv")
h, w = int(frames.height[0]), int(frames.width[0])
temps = np.memmap("seg001_temps.raw", dtype="<i2", mode="r", shape=(len(frames), h, w)) / 50.0
clean = temps[(frames.is_new_frame == 1) & (frames.calibrating == 0)]
```

### 13.3. Long-Run Best Practices
- Enable **Save per-pixel raw temperature matrix (.raw)** and set FPS to **`1 fps`** for long training runs (keeps `.raw` disk footprint compact while matching the `1 Hz` hardware telemetry logger rate).
- Enable **File splitting** (default `10 min`) and use a direct USB port (no passive hubs).
- Recording stops automatically and safely if disk free space drops below `1 GB`.

---

## 14. Running the TATO Pipeline on Real Thermal Camera & Telemetry Data

Once you have collected **UNI-T UTi120M infrared streams** (Windows host) and **1Hz GPU/CPU hardware telemetry + epoch training metrics** (Linux AMD RX 570 / NVIDIA node), execute the steps below from the repository root using `.\.venv\Scripts\python.exe` (Windows PowerShell).

### 14.1. Input Validation & Time Synchronization
1. **Thermal Camera (`collect_dataset/outputs/videos/REC_*`):** Requires `*_frames.csv`, `*_temps.raw` (`int16 = °C × 50`), and `session.json`. Supports both landscape `120×90` and portrait `90×120` (`rotation = 270°`) frames automatically via `configs/thermal_rois.json` and `1 Hz` `np.memmap` streaming (filtering out `is_new_frame == 0` and `calibrating == 1`).
2. **Telemetry & Epoch Metrics:** Raw 1Hz GPU telemetry CSVs (AMD `amdgpu`/`hwmon` sysfs or NVIDIA `pynvml`) and epoch validation tables under `collect_dataset/outputs/`.
3. **Cross-Host Clock Alignment:**
   - `align_mode="unix"`: Direct Unix timestamp join (`±1.5 s`) when Windows & Linux clocks are NTP-synchronized.
   - `align_mode="relative"`: Automatic relative-time (`t_rel_s`) join (`±1.5 s`) when the Linux training host clock differs from the Windows IR capture host.

### 14.2. Step 1 — Fuse IR + Telemetry + Metrics (`1 Hz` ETL)
```powershell
.\.venv\Scripts\python.exe scripts/ingest_real_ent_data.py
```
Generates manifests in `data/profiling/` (`real_ent_full_modal_index.csv`, `real_ent_profiling_index.csv`, `real_ent_ir_index.csv`, `real_ent_master_manifest.csv`, `training_runs_manifest.csv`) and `1 Hz` synced timeseries in `data/processed/real_ent_synced_timeseries/<run_id>.csv`.

### 14.3. Step 2 — Build Leak-Free Static & RQ2 Ablation Datasets
```powershell
# 1. Build 44-feature full-modal static dataset (11 primary 20-epoch ENT runs)
.\.venv\Scripts\python.exe scripts/build_dataset.py `
  --profiling_index data/profiling/real_ent_full_modal_index.csv `
  --output_path data/processed/real_ent_full_modal_static_dataset.csv

# 2. Snapshot RQ2 ablation splits (39 Telemetry-Only vs. 44 Telemetry + IR features)
Copy-Item data/processed/ablation_telemetry_only.csv data/processed/real_ent_ablation_telemetry_only.csv -Force
Copy-Item data/processed/ablation_telemetry_plus_ir.csv data/processed/real_ent_ablation_telemetry_plus_ir.csv -Force

# 3. Build extended dataset including telemetry-only GPU runs (13 runs)
.\.venv\Scripts\python.exe scripts/build_dataset.py `
  --profiling_index data/profiling/real_ent_profiling_index.csv `
  --output_path data/processed/real_ent_static_dataset.csv
```

### 14.4. Step 3 — Train Static Surrogates (5-Fold GroupKFold)
```powershell
.\.venv\Scripts\python.exe scripts/train_static_predictors.py `
  --dataset_path data/processed/real_ent_full_modal_static_dataset.csv `
  --output_model outputs/models/real_ent_static_predictor_suite.joblib `
  --reports_dir outputs/reports/real_ent `
  --best_model rf
```

### 14.5. Step 4 — Run Constrained Static / Live / Adaptive Selection
```powershell
.\.venv\Scripts\python.exe scripts/run_tato_static.py `
  --model_path outputs/models/real_ent_static_predictor_suite.joblib `
  --mode energy `
  --output_file outputs/reports/real_ent/decision_energy.json

.\.venv\Scripts\python.exe scripts/run_tato_static.py `
  --model_path outputs/models/real_ent_static_predictor_suite.joblib `
  --mode time `
  --output_file outputs/reports/real_ent/decision_time.json
```

### 14.6. Step 5 — Evaluate Baselines, Render 8 Research Figures & Verify Tests
```powershell
.\.venv\Scripts\python.exe scripts/evaluate_results.py `
  --dataset_path data/processed/real_ent_full_modal_static_dataset.csv `
  --model_path outputs/models/real_ent_static_predictor_suite.joblib `
  --reports_dir outputs/reports/real_ent

.\.venv\Scripts\python.exe scripts/plot_paper_figures.py `
  --dataset_path data/processed/real_ent_full_modal_static_dataset.csv `
  --output_dir outputs/reports/real_ent/figures

.\.venv\Scripts\pytest -v
```

**8 Publication-Quality Figures Generated in `outputs/reports/real_ent/figures/` (300 DPI PNG + Vector PDF):**
1. `fig1_ent_energy_time_pareto`: Energy-to-Target vs. Time-to-Target Pareto frontier and 20-epoch Energy vs. Quality (`Dice` / `Macro-F1`) across all 11 ENT runs.
2. `fig2_real_thermal_power_trajectories`: Synchronized `1 Hz` silicon GPU temperature, external UTi120M IR surface max, and GPU power draw (W) across Throat, Nose, and Ear tasks.
3. `fig3_ir_thermography_rois`: Radiometric cold-start vs. peak-load thermograms with 5 portrait ROIs, $\Delta T$ heating map, and per-ROI temperature curves (`ENT_THROAT_UNET_RESNET18_20261128`).
4. `fig4_gpu_vs_ir_thermal_coupling`: Cross-sensor GPU junction vs. external IR correlation (>28k `1 Hz` samples) and silicon-to-chassis hysteresis trajectories.
5. `fig5_surrogate_cv_accuracy`: Out-of-Fold 5-Fold `GroupKFold` Predicted vs. Actual accuracy (`MAE`, `RMSE`, $R^2$) for Energy, Time, and Peak GPU Temp.
6. `fig6_feature_importance_real`: Top-10 Gini feature importances extracted from the fitted Random Forest surrogate suite.
7. `fig7_ablation_and_cv_comparison`: RQ2 ablation comparing Model A (Telemetry-Only, 39 feats) vs. Model B (Telemetry + IR, 44 feats) across `Ridge`, `RF`, and `LightGBM`.
8. `fig8_ent_architecture_summary_heatmap`: Complete 11-run energy bar comparison and column-normalized multi-metric benchmarking heatmap across Ear, Nose, and Throat workloads.
