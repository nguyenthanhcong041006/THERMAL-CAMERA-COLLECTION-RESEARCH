# TATO v2 — Thermal-Aware Training Optimizer  
## Thermal-Aware Adaptive Deep Learning Training for Energy-Efficient ENT Endoscopic Image Classification

TATO v2 là một framework lựa chọn cấu hình huấn luyện **thermal-aware** cho bài toán phân loại ảnh nội soi ENT trên máy tính resource-constrained. TATO sử dụng trạng thái nhiệt và hiệu năng phần cứng để dự báo khả năng đạt chất lượng mục tiêu, năng lượng, thời gian và rủi ro thermal throttling; sau đó lựa chọn cấu hình đạt chất lượng mục tiêu với **năng lượng hoặc thời gian thấp nhất**.

**Nguyên tắc thiết kế:** nhiệt độ không phải mục tiêu cần giảm tối đa. Nhiệt độ là tín hiệu trạng thái và ràng buộc an toàn; mục tiêu chính là đạt chất lượng mục tiêu với chi phí năng lượng hoặc thời gian thấp nhất.

---

## 1. Định nghĩa bài toán

Cho:

- \(c\): cấu hình huấn luyện.
- \(s_t\): trạng thái nhiệt/hiệu năng quan sát được tại thời điểm \(t\).
- \(h\): ngữ cảnh phần cứng.
- \(d\): ngữ cảnh dataset.
- \(Q^*\): ngưỡng chất lượng mục tiêu, ví dụ macro-F1 ≥ 0.85.
- \(\mathcal{C}\): tập cấu hình ứng viên.

### Energy-first

\[
c^*
=
\arg\min_{c \in \mathcal{C}}
\widehat{E}_{target}(c, s_t, h, d)
\]

### Time-first

\[
c^*
=
\arg\min_{c \in \mathcal{C}}
\widehat{T}_{target}(c, s_t, h, d)
\]

### Ràng buộc

\[
\widehat{Q}(c, s_t, h, d) \ge Q^*
\]

\[
\widehat{R}(c, s_t, h, d) \le R_{\max}
\]

\[
\widehat{T}_{gpu,max}(c, s_t, h, d) \le T_{safe}
\]

Trong đó:

- \(\widehat{Q}\): chất lượng dự báo.
- \(\widehat{E}_{target}\): năng lượng dự báo đến thời điểm đạt target.
- \(\widehat{T}_{target}\): thời gian dự báo đến thời điểm đạt target.
- \(\widehat{R}\): xác suất/rủi ro thermal throttling.
- \(R_{\max}\): ngưỡng rủi ro cho phép.
- \(T_{safe}\): ngưỡng nhiệt an toàn.

---

## 2. Nguyên tắc chống data leakage

Đây là nguyên tắc bắt buộc của TATO v2:

> **Feature dùng để huấn luyện hoặc dự báo tại một thời điểm quyết định phải là dữ liệu có thể quan sát thực tế tại đúng thời điểm đó khi triển khai.**

### 2.1. Hai loại predictor

| Predictor | Thời điểm sử dụng | Feature được phép | Target |
|---|---|---|---|
| Static Predictor | Trước khi bắt đầu training | Cấu hình ứng viên, phần cứng, dataset, trạng thái nhiệt/hiệu năng trước khi chạy | Xác suất đạt target, energy-to-target, time-to-target |
| Online Predictor | Trong quá trình training | Toàn bộ thông tin Static + lịch sử quan sát thực tế đến thời điểm hiện tại | Xác suất đạt target trong budget, remaining energy/time, thermal risk horizon |

### 2.2. Feature bị cấm trong Static Predictor

Các feature sau **không được dùng** làm input cho Static Predictor:

- `f1_at_epoch_1`
- `f1_at_epoch_3`
- `loss_slope_early`
- `images_per_sec_mean_full_run`
- `step_time_mean_full_run`
- `gpu_power_mean_full_run`
- `gpu_temp_mean_full_run`
- `gpu_temp_max_full_run`
- `throttle_count_full_run`
- `throttle_duration_full_run`

Lý do: tại thời điểm \(t=0\), các giá trị này chưa tồn tại. Nếu dùng chúng, mô hình sẽ gặp **future leakage**.

### 2.3. Quy ước đặt tên feature

Tên feature phải thể hiện đúng nguồn và thời điểm quan sát.

| Nhóm | Quy ước | Ví dụ |
|---|---|---|
| Trạng thái trước chạy | `pre_run_*` | `pre_run_gpu_temp_mean_60s_c` |
| Lịch sử vừa quan sát | `observed_*` | `observed_gpu_power_mean_last_60s_w` |
| Thống kê toàn run | `full_run_*` | `full_run_gpu_temp_max_c` |
| Cấu hình | `config_*` | `config_batch_size` |
| Target | `target_*` | `target_energy_to_target_wh` |

---

## 3. Input và Output của TATO

### 3.1. Input để huấn luyện TATO

Input huấn luyện TATO là **TATO Profiling Dataset**, được tạo từ nhiều lần chạy model DL trên ENT data.

Mỗi dòng tương ứng một mốc quan sát hoặc một lần chạy profiling, tùy predictor.

| Nhóm | Trường | Ví dụ |
|---|---|---|
| Định danh | `run_id`, `session_id`, `timestamp` | `R014`, `S003`, `2026-11-06T17:00:00+07:00` |
| Cấu hình | `config_backbone`, `config_batch_size`, `config_precision`, `config_workers`, `config_resolution` | `EfficientNet-B0`, `32`, `AMP`, `4`, `224` |
| Phần cứng | `machine_id`, `gpu_model`, `gpu_vram_gb`, `cpu_model`, `ram_gb`, `os`, `cuda_version` | `RTX 3050 Laptop`, `4.0`, `16.0` |
| Dataset | `dataset_id`, `num_train_images`, `num_val_images`, `num_classes` | `ENTRep_v1`, `12000`, `2000`, `20` |
| Trạng thái nhiệt trước chạy | `pre_run_gpu_temp_mean_60s_c`, `pre_run_cpu_temp_mean_60s_c`, `pre_run_surface_temp_mean_60s_c`, `pre_run_ambient_temp_c` | `65.2`, `61.8`, `39.4`, `28.6` |
| Trạng thái nhiệt trong run | `observed_gpu_temp_mean_last_60s_c`, `observed_gpu_temp_max_last_60s_c`, `observed_gpu_temp_slope_last_60s_c_per_s` | `76.2`, `81.4`, `0.09` |
| Hiệu năng trong run | `observed_gpu_util_mean_last_60s`, `observed_cpu_util_mean_last_60s`, `observed_images_per_sec_mean_last_60s` | `0.94`, `0.62`, `146.8` |
| Power trong run | `observed_gpu_power_mean_last_60s_w`, `observed_system_power_mean_last_60s_w` | `38.4`, `71.6` |
| Tiến trình hội tụ | `observed_validation_macro_f1_at_epoch_e`, `observed_train_loss_mean_last_5_epochs`, `observed_loss_slope_last_5_epochs` | `0.79`, `0.42`, `-0.06` |
| Kết quả chất lượng | `target_reached`, `final_macro_f1`, `best_epoch` | `1`, `0.872`, `21` |
| Chi phí đến target | `target_energy_to_target_wh`, `target_time_to_target_s`, `remaining_energy_to_target_wh`, `remaining_time_to_target_s` | `29.6`, `1884`, `12.4`, `742` |
| Rủi ro nhiệt | `thermal_event_next_horizon`, `throttled_current`, `throttle_duration_s`, `full_run_gpu_temp_max_c` | `1`, `0`, `42.0`, `88.1` |

### 3.2. Input khi TATO chọn cấu hình

Khi có yêu cầu train mới, TATO nhận:

```json
{
  "request_id": "REQ_20261106_001",
  "timestamp": "2026-11-06T17:09:00+07:00",

  "task": {
    "dataset_id": "ENTRep_v1",
    "num_classes": 20,
    "num_train_images": 12000,
    "num_val_images": 2000,
    "target_quality_metric": "macro_f1",
    "target_quality_value": 0.85,
    "optimization_mode": "energy",
    "max_training_time_min": 45,
    "max_energy_wh": 35
  },

  "hardware_context": {
    "machine_id": "Laptop_A",
    "cpu_model": "Intel Core i7-12700H",
    "gpu_model": "RTX 3050 Laptop",
    "gpu_vram_gb": 4.0,
    "ram_gb": 16.0,
    "os": "Windows 11",
    "cuda_version": "12.4",
    "pytorch_version": "2.5.1"
  },

  "pre_run_thermal_state": {
    "gpu_temp_current_c": 65.2,
    "cpu_temp_current_c": 61.8,
    "surface_temp_current_c": 39.4,
    "ambient_temp_current_c": 28.6,
    "gpu_temp_mean_60s_c": 64.8,
    "gpu_temp_max_60s_c": 67.1,
    "gpu_temp_slope_60s_c_per_s": 0.02
  },

  "pre_run_performance_state": {
    "gpu_util_current": 0.0,
    "cpu_util_current": 0.08,
    "gpu_power_current_w": 11.8,
    "system_power_current_w": 26.4,
    "ram_used_gb": 5.8,
    "vram_used_gb": 0.7
  },

  "thermal_constraints": {
    "safe_gpu_temp_c": 88.0,
    "safe_cpu_temp_c": 90.0,
    "safe_surface_temp_c": 48.0,
    "max_throttle_probability": 0.20
  },

  "candidate_configurations": [
    {
      "config_id": "C01",
      "backbone": "EfficientNet-B0",
      "batch_size": 16,
      "precision": "FP32",
      "workers": 4,
      "resolution": 224
    },
    {
      "config_id": "C02",
      "backbone": "EfficientNet-B0",
      "batch_size": 32,
      "precision": "AMP",
      "workers": 4,
      "resolution": 224
    },
    {
      "config_id": "C03",
      "backbone": "EfficientNet-B0",
      "batch_size": 64,
      "precision": "AMP",
      "workers": 4,
      "resolution": 224
    }
  ]
}
```

### 3.3. Output dự báo

Với mỗi cấu hình ứng viên, TATO xuất:

| Output | Ký hiệu | Ý nghĩa |
|---|---|---|
| Probability of reaching target | \(\widehat{P}(Q \ge Q^*)\) | Xác suất đạt target trong budget |
| Predicted quality | \(\widehat{Q}\) | macro-F1/accuracy/AUC dự kiến |
| Predicted energy-to-target | \(\widehat{E}_{target}\) | Wh/J dự kiến đến target |
| Predicted time-to-target | \(\widehat{T}_{target}\) | Thời gian dự kiến đến target |
| Predicted peak GPU temperature | \(\widehat{T}_{gpu,max}\) | Nhiệt độ GPU tối đa dự kiến |
| Predicted throttling probability | \(\widehat{R}\) | Xác suất throttling |
| Feasibility | feasible | Có thỏa quality và thermal constraint không |

### 3.4. Output quyết định

```json
{
  "request_id": "REQ_20261106_001",
  "timestamp": "2026-11-06T17:09:04+07:00",

  "selected_configuration": {
    "config_id": "C02",
    "backbone": "EfficientNet-B0",
    "batch_size": 32,
    "precision": "AMP",
    "workers": 4,
    "resolution": 224
  },

  "optimization_mode": "energy",
  "target_quality_metric": "macro_f1",
  "target_quality_value": 0.85,

  "predicted_probability_of_target": 0.91,
  "predicted_macro_f1": 0.868,
  "predicted_energy_to_target_wh": 29.1,
  "predicted_time_to_target_min": 28.7,
  "predicted_peak_gpu_temp_c": 85.4,
  "predicted_throttle_probability": 0.14,

  "decision": "START_TRAINING",
  "decision_reason": "C02 has the lowest predicted energy-to-target among feasible configurations satisfying macro-F1 >= 0.85 and thermal constraints.",

  "rejected_configurations": [
    {
      "config_id": "C03",
      "reason": "Predicted probability of reaching target is below threshold and predicted GPU temperature exceeds safe limit."
    }
  ]
}
```

### 3.5. Output khi không có cấu hình khả thi

TATO **không được âm thầm hạ target quality** hoặc nới ngưỡng an toàn phần cứng.

```json
{
  "request_id": "REQ_20261106_001",
  "timestamp": "2026-11-06T17:09:05+07:00",

  "selected_configuration": null,
  "decision": "NO_FEASIBLE_CONFIGURATION",
  "decision_reason": "No candidate configuration satisfies both target quality and thermal constraints under the current state.",

  "recommended_actions": [
    "PAUSE_AND_REASSESS",
    "EXPAND_CANDIDATE_CONFIGURATIONS",
    "REQUEST_USER_APPROVAL_TO_RELAX_TIME_OR_ENERGY_BUDGET"
  ],

  "quality_target_relaxed": false,
  "thermal_safety_limit_relaxed": false
}
```

---

## 4. Kiến trúc TATO v2

```text
┌──────────────────────────────────────────┐
│ ENT Deep Learning Training Runs          │
│ MobileNet / EfficientNet / ResNet        │
└───────────────────┬──────────────────────┘
                    │
                    ▼
┌──────────────────────────────────────────┐
│ Time-aligned Profiling Dataset           │
│ config + pre-run state + observed state  │
│ + quality + energy + time + thermal risk │
└───────────────────┬──────────────────────┘
                    │
                    ▼
┌──────────────────────────────────────────┐
│ Static Predictor                         │
│ Dự báo trước khi training                │
└───────────────────┬──────────────────────┘
                    │
                    ▼
┌──────────────────────────────────────────┐
│ Online Predictor                         │
│ Dự báo trong training                    │
└───────────────────┬──────────────────────┘
                    │
                    ▼
┌──────────────────────────────────────────┐
│ Constrained Selector                     │
│ min energy/time subject to Q*            │
└───────────────────┬──────────────────────┘
                    │
                    ▼
┌──────────────────────────────────────────┐
│ Training Execution and Validation        │
└──────────────────────────────────────────┘
```

---

## 5. Static Predictor

### 5.1. Mục đích

Static Predictor chọn cấu hình **trước khi training bắt đầu**, dựa trên:

- Cấu hình ứng viên.
- Phần cứng và dataset.
- Trạng thái nhiệt/hiệu năng trước khi chạy.
- Kinh nghiệm từ các run profiling trước.

### 5.2. Feature được phép

| Nhóm | Feature |
|---|---|
| Cấu hình | backbone, số tham số, FLOPs, batch size, precision, workers, resolution, learning rate |
| Phần cứng | machine ID, GPU model, VRAM, RAM, CPU model, OS, CUDA version |
| Dataset | dataset ID, số ảnh train/validation, số class, imbalance ratio |
| Trạng thái nhiệt trước chạy | GPU/CPU/surface/ambient temperature, mean/max/slope 60 giây trước chạy |
| Trạng thái hiệu năng trước chạy | GPU/CPU utilization, GPU/system power, RAM/VRAM usage |
| Ràng buộc | target quality, max time, max energy, safe temperature, max throttle probability |

### 5.3. Target

| Target | Ý nghĩa |
|---|---|
| `target_reached` | Có đạt target trong budget không |
| `target_energy_to_target_wh` | Năng lượng đến target |
| `target_time_to_target_s` | Thời gian đến target |
| `full_run_gpu_temp_max_c` | Nhiệt độ GPU tối đa dự kiến |
| `throttled` | Có xảy ra throttling không |

### 5.4. Mô hình đề xuất

Với số run profiling nhỏ, ưu tiên:

| Mô hình | Dùng khi nào |
|---|---|
| Ridge Regression | Baseline, dữ liệu rất ít |
| Gaussian Process Regressor | Ít hơn 30–50 run, cần uncertainty |
| Random Forest | Dữ liệu nhỏ–vừa, phi tuyến |
| LightGBM | Chỉ dùng khi có đủ run và kiểm soát overfitting |

Không nên dùng LightGBM với 400 trees cho 20–30 run. Nếu dùng LightGBM, cần giảm độ phức tạp:

```python
LGBMRegressor(
    n_estimators=50,
    max_depth=3,
    num_leaves=7,
    min_child_samples=5,
    learning_rate=0.05
)
```

---

## 6. Online Predictor

### 6.1. Mục đích

Online Predictor cập nhật dự báo trong lúc training, dựa trên lịch sử thực tế đã quan sát.

### 6.2. Feature được phép

Toàn bộ feature của Static Predictor cộng thêm:

- `observed_validation_macro_f1_at_epoch_e`
- `observed_train_loss_mean_last_5_epochs`
- `observed_loss_slope_last_5_epochs`
- `observed_gpu_power_mean_last_60s_w`
- `observed_gpu_util_mean_last_60s`
- `observed_images_per_sec_mean_last_60s`
- `observed_gpu_temp_mean_last_60s_c`
- `observed_gpu_temp_max_last_60s_c`
- `observed_gpu_temp_slope_last_60s_c_per_s`
- `observed_throttled_current`
- `observed_elapsed_time_s`
- `observed_cumulative_energy_wh`

### 6.3. Target

| Target | Ý nghĩa |
|---|---|
| `remaining_time_to_target_s` | Thời gian còn lại để đạt target |
| `remaining_energy_to_target_wh` | Năng lượng còn lại để đạt target |
| `target_reached_within_budget` | Có đạt target trong budget còn lại không |
| `thermal_event_next_horizon` | Có throttling trong horizon kế tiếp không |

### 6.4. Horizon

Nên định nghĩa rõ horizon:

- 30 giây.
- 60 giây.
- 5 epoch.
- 10 phút.

Không nên dùng một target mơ hồ như “thermal risk trong tương lai”.

---

## 7. Quy tắc chọn cấu hình

### 7.1. Static selection

```text
Input:
    target quality Q*
    candidate configurations C
    pre-run thermal/performance state s_0
    optimization mode

For each c in C:
    Predict probability of reaching target
    Predict energy-to-target
    Predict time-to-target
    Predict thermal risk

    Reject if probability of target is too low
    Reject if thermal risk exceeds limit
    Reject if predicted peak temperature exceeds safe limit

Among feasible configurations:
    If mode == energy:
        select minimum predicted energy-to-target
    If mode == time:
        select minimum predicted time-to-target

Output:
    selected configuration
    or NO_FEASIBLE_CONFIGURATION
```

### 7.2. Code selector

```python
def select_configuration(
    candidates,
    static_target_probability_model,
    static_energy_model,
    static_time_model,
    static_risk_model,
    pre_run_state,
    target_quality=0.85,
    min_target_probability=0.7,
    max_throttle_probability=0.2,
    mode="energy"
):
    feasible = []

    for config in candidates:
        x = build_static_feature_vector(config, pre_run_state)

        target_probability = static_target_probability_model.predict_proba([x])[0, 1]
        predicted_energy = static_energy_model.predict([x])[0]
        predicted_time = static_time_model.predict([x])[0]
        throttle_probability = static_risk_model.predict_proba([x])[0, 1]

        if target_probability < min_target_probability:
            continue

        if throttle_probability > max_throttle_probability:
            continue

        feasible.append({
            "config": config,
            "target_probability": target_probability,
            "predicted_energy_to_target_wh": predicted_energy,
            "predicted_time_to_target_min": predicted_time,
            "throttle_probability": throttle_probability
        })

    if not feasible:
        return {
            "decision": "NO_FEASIBLE_CONFIGURATION",
            "selected_configuration": None
        }

    if mode == "energy":
        key = "predicted_energy_to_target_wh"
    else:
        key = "predicted_time_to_target_min"

    best = min(feasible, key=lambda item: item[key])

    return {
        "decision": "START_TRAINING",
        "selected_configuration": best["config"],
        "prediction": best
    }
```

---

## 8. Adaptive Training

### 8.1. Nguyên tắc

Trong TATO v2, adaptive training **không được coi là phương pháp chính nếu chưa có dữ liệu profiling cho các hành động chuyển cấu hình**.

Phiên bản đầu nên ưu tiên:

```text
TATO Static Selection
→ train với một cấu hình
→ dừng khi đạt target
```

Adaptive là mở rộng và cần dataset riêng.

### 8.2. Hành động adaptive được phép

| Hành động | Điều kiện |
|---|---|
| `CONTINUE_TRAINING` | Cấu hình hiện tại vẫn khả thi và tối ưu |
| `REDUCE_LOAD` | Giảm micro-batch size hoặc bật AMP |
| `PAUSE_AND_REASSESS` | Nhiệt tăng nhanh hoặc có dấu hiệu throttling |
| `STOP_TRAINING` | Đã đạt target |
| `ABORT_TRAINING` | Vi phạm ràng buộc an toàn |

### 8.3. Hành động không được phép trong v1

- Đổi backbone giữa chừng.
- Đổi resolution giữa chừng.
- Đổi optimizer giữa chừng.
- Đổi `num_workers` giữa chừng trên Windows.
- Nới ngưỡng an toàn nhiệt.
- Âm thầm hạ target quality.

### 8.4. Batch size và gradient accumulation

Khi giảm micro-batch size, nên dùng gradient accumulation để giữ effective batch size:

```text
Trước:
    micro-batch 32 × accumulation 1 = effective batch 32

Sau:
    micro-batch 16 × accumulation 2 = effective batch 32
```

Điều này không bảo đảm quỹ đạo huấn luyện giống hệt, nhưng giúp kiểm soát tác động đến optimizer state và learning dynamics.

### 8.5. Learning rate

Không áp dụng Linear Scaling Rule như quy tắc bắt buộc. Nếu thay đổi effective batch size, cần:

- Giữ nguyên learning rate trong phiên đầu tiên, hoặc
- Áp dụng scaling rule có kiểm soát và ghi rõ trong giao thức thí nghiệm:

\[
LR_{new}
=
LR_{old}
\times
\frac{B_{new}}{B_{old}}
\]

Mọi thay đổi learning rate phải được ghi lại và phân tích riêng.

---

## 9. Telemetry Logger v2

### 9.1. Yêu cầu

- Ghi timestamp thực tế.
- Ghi current temperature, không ghi đè bằng mean.
- Ghi GPU clock và throttle reason từ NVML.
- Phân biệt thermal throttling và power capping.
- Xử lý lỗi cảm biến thành `unknown`, không mặc định là `0`.
- Ghi nguồn đo: NVML, psutil, thermal camera, power meter.
- Đo system power bằng power meter nếu muốn báo cáo system energy.

### 9.2. Code Enhanced Telemetry Logger

```python
import time
import threading
import numpy as np
import psutil
import pynvml
import pandas as pd

HW_THERMAL_SLOWDOWN = getattr(
    pynvml,
    "nvmlClocksEventReasonHwThermalSlowdown",
    0x0000000000000040
)

SW_THERMAL_SLOWDOWN = getattr(
    pynvml,
    "nvmlClocksEventReasonSwThermalSlowdown",
    0x0000000000000020
)


class EnhancedTelemetryLogger:
    def __init__(self, interval=1.0):
        self.interval = interval
        self.records = []
        self.running = False

        pynvml.nvmlInit()
        self.gpu = pynvml.nvmlDeviceGetHandleByIndex(0)

    def get_throttle_state(self):
        try:
            reasons = pynvml.nvmlDeviceGetCurrentClocksThrottleReasons(self.gpu)

            thermal_throttled = bool(
                reasons & (HW_THERMAL_SLOWDOWN | SW_THERMAL_SLOWDOWN)
            )

            return {
                "gpu_throttled": int(thermal_throttled),
                "gpu_throttle_bitmask": int(reasons),
                "gpu_throttle_measurement_valid": True,
                "gpu_throttle_error": None
            }

        except pynvml.NVMLError as exc:
            return {
                "gpu_throttled": None,
                "gpu_throttle_bitmask": None,
                "gpu_throttle_measurement_valid": False,
                "gpu_throttle_error": str(exc)
            }

    def get_cpu_temp(self):
        try:
            temps = psutil.sensors_temperatures()

            for name, entries in temps.items():
                for entry in entries:
                    if "Package id 0" in entry.label or "Tctl" in entry.label:
                        return float(entry.current)

            return None

        except (AttributeError, KeyError):
            return None

    def sample(self):
        utilization = pynvml.nvmlDeviceGetUtilizationRates(self.gpu)
        memory = pynvml.nvmlDeviceGetMemoryInfo(self.gpu)

        throttle_state = self.get_throttle_state()

        return {
            "timestamp": time.time(),
            "gpu_power_w": pynvml.nvmlDeviceGetPowerUsage(self.gpu) / 1000.0,
            "gpu_temp_current_c": pynvml.nvmlDeviceGetTemperature(
                self.gpu,
                pynvml.NVML_TEMPERATURE_GPU
            ),
            "gpu_clock_mhz": pynvml.nvmlDeviceGetClockInfo(
                self.gpu,
                pynvml.NVML_CLOCK_SM
            ),
            "gpu_util": utilization.gpu / 100.0,
            "gpu_mem_used_gb": memory.used / (1024 ** 3),
            "cpu_util": psutil.cpu_percent(interval=None) / 100.0,
            "cpu_temp_current_c": self.get_cpu_temp(),
            "ram_used_gb": psutil.virtual_memory().used / (1024 ** 3),
            **throttle_state
        }

    def start(self):
        self.running = True

        def loop():
            while self.running:
                try:
                    self.records.append(self.sample())
                except Exception as exc:
                    self.records.append({
                        "timestamp": time.time(),
                        "logger_error": str(exc)
                    })

                time.sleep(self.interval)

        threading.Thread(target=loop, daemon=True).start()

    def stop(self, path="telemetry.csv"):
        self.running = False
        pd.DataFrame(self.records).to_csv(path, index=False)
```

### 9.3. Tính slope bằng OLS

Dùng timestamp thực để đảm bảo đơn vị luôn là °C/s.

```python
import numpy as np

def temperature_slope_c_per_s(timestamps_s, temperatures_c):
    t = np.asarray(timestamps_s, dtype=float)
    y = np.asarray(temperatures_c, dtype=float)

    valid = np.isfinite(t) & np.isfinite(y)
    t = t[valid]
    y = y[valid]

    if len(t) < 2 or np.ptp(t) == 0:
        return np.nan

    return float(np.polyfit(t - t[0], y, 1)[0])
```

---

## 10. Nhiệt độ bề mặt

### 10.1. Vấn đề

UNI-T UTi120Mobile thường được dùng như thiết bị đo thủ công hoặc snapshot. Do đó, **không nên giả định có chuỗi surface temperature 1 Hz** nếu chưa xác minh khả năng stream dữ liệu tự động.

### 10.2. Ba chế độ xử lý

| Chế độ | Cách dùng |
|---|---|
| Không camera khi vận hành | Không dùng measured surface temperature làm feature bắt buộc |
| Snapshot trong profiling | Dùng các mốc chụp đã đồng bộ thời gian; không nội suy thành chuỗi 1 Hz |
| Virtual surface sensor | Dùng giá trị ước lượng từ internal telemetry; đánh giá sai số riêng |

### 10.3. Virtual Surface Thermal Sensor

Trong profiling, thu thập:

- GPU temperature history.
- CPU temperature history.
- GPU power history.
- Ambient temperature.
- Measured surface temperature.

Sau đó train một model riêng để dự đoán surface temperature.

**Điều kiện:** virtual sensor phải được đánh giá độc lập. Không được dùng measured surface temperature của run kiểm thử trong quá trình train virtual sensor.

### 10.4. Quy ước đặt tên

```text
surface_temp_measured_c
surface_temp_virtual_c
surface_temp_source = "thermal_camera" | "virtual_sensor" | "unavailable"
```

---

## 11. DataLoader trên Windows

Trên Windows, PyTorch DataLoader dùng cơ chế `spawn` khi `num_workers > 0`. Việc tạo lại DataLoader hoặc thay đổi số worker giữa chừng có thể gây chi phí khởi động tiến trình đáng kể.

### Quy tắc

- Chỉ chọn `num_workers` ở bước Static Selection.
- Không đổi `num_workers` trong adaptive training.
- Dùng `persistent_workers=True` khi `num_workers > 0`.
- Không giả định `persistent_workers=True` loại bỏ hoàn toàn chi phí khởi tạo worker.

```python
DataLoader(
    dataset,
    batch_size=config["batch_size"],
    num_workers=config["num_workers"],
    persistent_workers=config["num_workers"] > 0,
    pin_memory=True,
    prefetch_factor=2 if config["num_workers"] > 0 else None
)
```

---

## 12. Thiết kế profiling

### 12.1. Ma trận cấu hình

| Cấu hình | Backbone | Batch size | Precision | Workers | Resolution |
|---|---|---:|---|---:|---:|
| C01 | MobileNetV3-Small | 16 | FP32 | 2 | 224 |
| C02 | MobileNetV3-Small | 32 | AMP | 4 | 224 |
| C03 | EfficientNet-B0 | 16 | FP32 | 4 | 224 |
| C04 | EfficientNet-B0 | 32 | AMP | 4 | 224 |
| C05 | EfficientNet-B0 | 64 | AMP | 4 | 224 |
| C06 | ResNet-18 | 32 | FP32 | 4 | 224 |
| C07 | ResNet-50 | 16 | AMP | 4 | 224 |
| C08 | ResNet-50 | 32 | AMP | 4 | 224 |

### 12.2. Trạng thái nhiệt khởi đầu

Mỗi cấu hình nên được đo trong các trạng thái nhiệt khác nhau:

| Trạng thái | Mô tả |
|---|---|
| Cold start | Máy đã nghỉ đủ lâu, nhiệt độ gần ambient |
| Warm start | Máy đã chạy workload nhẹ hoặc training trước đó |
| Pre-stressed start | Máy vừa chạy workload nặng, nhiệt độ cao |

Các mức nhiệt cụ thể phải xác định theo thiết bị thực tế, không dùng cố định 45/65/80°C.

### 12.3. Random seed

Mỗi cấu hình nên chạy nhiều random seed, không chỉ lặp lại cùng seed.

```text
Số run = số cấu hình × số trạng thái nhiệt × số seed
```

Ví dụ:

```text
8 cấu hình × 3 trạng thái nhiệt × 2 seed = 48 runs
```

### 12.4. Quy tắc chia dữ liệu

- Mọi window của cùng một run phải nằm cùng một fold.
- Nếu đo nhiều session/ngày, cần tách theo session khi cần kiểm tra tổng quát hóa.
- Static Predictor chỉ dùng trạng thái trước chạy.
- Online Predictor dùng lịch sử đến thời điểm hiện tại.
- Test set phải được giữ riêng và không dùng để tuning.

---

## 13. Định nghĩa target quality

### 13.1. Quy tắc đạt target

Cần định nghĩa trước, ví dụ:

```text
Target reached khi validation macro-F1 >= 0.85
trong ít nhất hai lần validation liên tiếp.
```

hoặc:

```text
Target reached khi validation macro-F1 >= 0.85
và không giảm xuống dưới 0.84 trong lần validation kế tiếp.
```

### 13.2. Run không đạt target

Run không đạt target vẫn phải được giữ lại trong dataset.

Không được:

- Gán `time_to_target = thời điểm kết thúc run`.
- Gán `energy_to_target = tổng năng lượng run`.
- Loại bỏ run thất bại khỏi dataset.

### 13.3. Cách xử lý

| Outcome | Cách ghi |
|---|---|
| Đạt target | `target_reached = 1`, ghi time/energy tại mốc đạt target |
| Không đạt target | `target_reached = 0`, `time_to_target = NaN`, `energy_to_target = NaN` |
| Thất bại do thermal constraint | `target_reached = 0`, `abort_reason = "thermal_constraint_violation"` |

---

## 14. Đánh giá

### 14.1. Baseline

| Baseline | Mục đích |
|---|---|
| Default configuration | Điểm so sánh thực tế |
| Grid search | Tìm cấu hình tốt nhất bằng tìm kiếm đầy đủ |
| Random search | Đối chứng tìm kiếm ngẫu nhiên |
| Bayesian Optimization không thermal features | Kiểm chứng giá trị của thermal state |
| Temperature threshold rule | Đối chứng rule đơn giản |
| TATO Static | Phương pháp chính v1 |
| TATO Adaptive | Mở rộng, chỉ đánh giá khi có dataset adaptive |

### 14.2. Metric

\[
\text{Energy Saving} =
\frac{E_{baseline} - E_{TATO}}{E_{baseline}} \times 100\%
\]

\[
\text{Time Saving} =
\frac{T_{baseline} - T_{TATO}}{T_{baseline}} \times 100\%
\]

\[
\text{Target Success Rate} =
\frac{\#\{\text{runs with target reached}\}}
{\#\{\text{total runs}\}}
\]

### 14.3. Chi phí cần báo cáo

TATO phải báo cáo cả chi phí vận hành:

- Thời gian và năng lượng profiling.
- Thời gian và năng lượng telemetry.
- Chi phí validation.
- Chi phí chuyển cấu hình.
- Chi phí cooling pause.
- Chi phí search/optimizer.
- Chi phí offline và chi phí online tách biệt.

### 14.4. Ablation study

| Thí nghiệm | Mục đích |
|---|---|
| TATO w/o thermal features | Kiểm chứng thermal state có giá trị không |
| TATO w/o temperature slope | Kiểm chứng động học nhiệt có giá trị không |
| TATO w/o surface temperature | Kiểm chứng giá trị của thermal camera |
| TATO w/o hardware context | Kiểm chứng tính tổng quát theo máy |
| TATO Static | Phương pháp chính |
| TATO Adaptive | Chỉ đánh giá khi có dữ liệu adaptive |

---

## 15. Cấu trúc thư mục

```text
tato/
├── data/
│   ├── raw/
│   ├── manifests/
│   └── processed/
├── configs/
│   ├── model/
│   ├── training/
│   └── hardware/
├── src/
│   ├── datasets/
│   ├── models/
│   ├── training/
│   ├── telemetry/
│   ├── features/
│   ├── predictors/
│   ├── optimizer/
│   └── evaluation/
├── scripts/
│   ├── run_profiling.py
│   ├── build_dataset.py
│   ├── train_static_predictors.py
│   ├── train_online_predictors.py
│   ├── run_tato_static.py
│   ├── run_tato_adaptive.py
│   └── evaluate_results.py
├── outputs/
│   ├── telemetry/
│   ├── profiling/
│   ├── models/
│   └── reports/
└── requirements.txt
```

---

## 16. Thứ tự triển khai

1. Xây pipeline PyTorch cho ENT classification.
2. Định nghĩa target quality và quy tắc dừng.
3. Xây telemetry logger v2.
4. Chạy profiling với nhiều cấu hình, trạng thái nhiệt và seed.
5. Xây time-aligned dataset, tách Static và Online features.
6. Huấn luyện Static Predictor trước.
7. Xây Static Selector.
8. Chạy TATO Static trên test set.
9. So sánh với baseline và ablation.
10. Chỉ phát triển Online Predictor và Adaptive sau khi Static đã được xác thực.

---

## 17. Thông điệp nghiên cứu

> **TATO v2 sử dụng kết quả lịch sử của các lần huấn luyện Deep Learning trên ENT data, kết hợp với trạng thái nhiệt và hiệu năng phần cứng, để học các surrogate predictor. Tại thời điểm triển khai, TATO chỉ sử dụng thông tin có thể quan sát thực tế để dự báo khả năng đạt chất lượng mục tiêu, năng lượng, thời gian và rủi ro throttling. TATO sau đó lựa chọn cấu hình huấn luyện đạt chất lượng mục tiêu với năng lượng hoặc thời gian thấp nhất, trong khi giữ ràng buộc an toàn nhiệt.**
