# TATO v2 — Thermal-Aware Training Optimizer

> **Thermal-Aware Adaptive Deep Learning Training for Energy-Efficient ENT Endoscopic Image Classification**

TATO v2 là một framework lựa chọn cấu hình huấn luyện **Thermal-Aware** cho bài toán phân loại ảnh nội soi Tai Mũi Họng (ENT - Ear, Nose, Throat) trên các thiết bị máy tính giới hạn tài nguyên (resource-constrained devices). TATO sử dụng trạng thái nhiệt và hiệu năng phần cứng thực tế để dự báo khả năng đạt chất lượng mục tiêu, mức tiêu thụ năng lượng, thời gian huấn luyện và rủi ro điều tiết nhiệt (thermal throttling); từ đó lựa chọn cấu hình đạt ngưỡng chất lượng mong muốn với **chi phí năng lượng hoặc thời gian thấp nhất**, đồng thời luôn bảo đảm an toàn phần cứng.

---

## Mục lục

1. [Nguyên lý Cốt lõi & Định nghĩa Toán học](#1-nguyên-lý-cốt-lõi--định-nghĩa-toán-học)
2. [Kiến trúc Pipeline Toàn diện (End-to-End Pipeline)](#2-kiến-trúc-pipeline-toàn-diện-end-to-end-pipeline)
3. [Cấu trúc Thư mục Toàn bộ Dự án](#3-cấu-trúc-thư-mục-toàn-bộ-dự-án)
4. [Nguyên tắc Tuyệt đối Chống Data Leakage](#4-nguyên-tắc-tuyệt-đối-chống-data-leakage)
5. [Từ điển Đặc trưng (Feature Dictionary)](#5-từ-điển-đặc-trưng-feature-dictionary)
6. [Ma trận Cấu hình Huấn luyện Chuẩn (C01 – C08)](#6-ma-trận-cấu-hình-huấn-luyện-chuẩn-c01--c08)
7. [Tầng Giám sát Phần cứng (HAL) & Telemetry Logger v2](#7-tầng-giám-sát-phần-cứng-hal--telemetry-logger-v2)
8. [Nhiệt độ Bề mặt, Camera Nhiệt UTi120 & Cảm biến Ảo](#8-nhiệt-độ-bề-mặt-camera-nhiệt-uti120--cảm-biến-ảo)
9. [Cơ chế Điều phối Thích ứng (Adaptive Training Controller)](#9-cơ-chế-điều-phối-thích-ứng-adaptive-training-controller)
10. [Định dạng JSON Input / Output của TATO](#10-định-dạng-json-input--output-của-tato)
11. [Kết quả Thực nghiệm, Benchmark & Ablation Study](#11-kết-quả-thực-nghiệm-benchmark--ablation-study)
12. [Hướng dẫn Vận hành Chi tiết (CLI Manual)](#12-hướng-dẫn-vận-hành-chi-tiết-cli-manual)
13. [`collect_dataset/` — Ứng dụng Thu thập Dữ liệu Camera Nhiệt (Web & Desktop)](#13-collect_dataset--ứng-dụng-thu-thập-dữ-liệu-camera-nhiệt-web--desktop)

---

## 1. Nguyên lý Cốt lõi & Định nghĩa Toán học

### 1.1. Triết lý Thiết kế
> **Nhiệt độ không phải là hàm mục tiêu cần hạ tối đa về 0. Nhiệt độ là tín hiệu trạng thái và ràng buộc an toàn phần cứng.**

Mục tiêu chính của TATO là đạt chất lượng mục tiêu $Q^*$ (ví dụ validation macro-F1 $\ge 0.85$) với chi phí năng lượng hoặc thời gian thấp nhất, thay vì ép xung làm mát máy một cách thụ động gây kéo dài thời gian huấn luyện.

### 1.2. Công thức Tối ưu hóa có Ràng buộc (Constrained Optimization)

Cho:
- $c \in \mathcal{C}$: Cấu hình huấn luyện (Backbone, Batch size, Precision, Workers, Resolution).
- $s_0$: Trạng thái nhiệt và hiệu năng quan sát được trước khi chạy ($t=0$).
- $h$: Ngữ cảnh phần cứng (GPU model, VRAM, RAM, CPU model).
- $d$: Ngữ cảnh tập dữ liệu (Số ảnh train/val, số class, độ mất cân bằng).
- $Q^*$: Ngưỡng chất lượng mục tiêu (ví dụ validation macro-F1 $\ge 0.85$).

#### Chế độ Energy-first (Tối ưu Năng lượng):
$$c^* = \arg\min_{c \in \mathcal{C}} \widehat{E}_{target}(c, s_0, h, d)$$

#### Chế độ Time-first (Tối ưu Thời gian):
$$c^* = \arg\min_{c \in \mathcal{C}} \widehat{T}_{target}(c, s_0, h, d)$$

#### Hệ thống Ràng buộc An toàn & Khả thi:
$$\widehat{P}(Q \ge Q^*) \ge P_{min} \quad (\text{mặc định } 0.70)$$
$$\widehat{R}(c, s_0, h, d) \le R_{\max} \quad (\text{xác suất throttling } \le 0.20)$$
$$\widehat{T}_{gpu,max}(c, s_0, h, d) \le T_{safe} \quad (\text{nhiệt độ đỉnh } \le 88.0^\circ\text{C})$$
$$\widehat{T}_{target} \le T_{budget}, \quad \widehat{E}_{target} \le E_{budget}$$

---

## 2. Kiến trúc Pipeline Toàn diện (End-to-End Pipeline)

```mermaid
flowchart TD
    subgraph STAGE1["Giai đoạn 1: Profiling & Thu thập Dữ liệu Đa trạng thái"]
        P_RUN["Chạy Training Matrix: 8 Configs x 3 Thermal States (Cold, Warm, Pre-stressed) x Seeds"]
        TEL["EnhancedTelemetryLogger v2 (1Hz Daemon): NVML Clocks, Power, Temp, Throttling Bitmask"]
        CAM["Thu thập nhiệt độ bề mặt: UNI-T UTi120 (Snapshot/Stream) hoặc Virtual Surface Sensor"]
        P_RUN --> TEL
        P_RUN --> CAM
    end

    subgraph STAGE2["Giai đoạn 2: ETL & Anti-Leakage Feature Engineering"]
        RAW_LOGS["Raw Telemetry CSVs + Epoch Histories + Thermal Captures"]
        ALIGN["Time-aligned Aggregation: pre_run_60s, full_run metrics, targets"]
        GUARD{"Anti-Leakage Validator: Chặn toàn bộ observed_*, full_run_*, f1_epoch_*"}
        SPLIT["GroupKFold Partitioning theo run_id (tuyệt đối không chia lẫn run)"]
        RAW_LOGS --> ALIGN --> GUARD --> SPLIT
    end

    subgraph STAGE3["Giai đoạn 3: Huấn luyện Surrogate Predictors"]
        M_QUAL["1. Classifier: P(Q >= Q*) (Target Reachability)"]
        M_ENG["2. Regressor: E_target (Energy to Target - chỉ fit trên run đạt Q*)"]
        M_TIME["3. Regressor: T_target (Time to Target - chỉ fit trên run đạt Q*)"]
        M_RISK["4. Classifier: P(Throttling) (Thermal Risk)"]
        M_TEMP["5. Regressor: Peak GPU Temperature (°C)"]
        SPLIT --> M_QUAL & M_ENG & M_TIME & M_RISK & M_TEMP
    end

    subgraph STAGE4["Giai đoạn 4: Bộ chọn Cấu hình Tối ưu (Constrained Selector)"]
        REQ["JSON Request: Task (Q*, Mode), Hardware Context, Pre-run State, Candidates C01-C08"]
        FILT{"Feasibility Filter:
        • P(Q >= Q*) >= 0.70
        • P(Throttle) <= 0.20
        • T_peak <= 88°C
        • Time <= Budget"}
        OPT["Thứ hạng Tối ưu:
        min E_target (Energy-first)
        hoặc min T_target (Time-first)"]
        DEC_FEAS["START_TRAINING: Chọn C* tối ưu kèm dự báo & lý do từ chối"]
        DEC_INFEAS["NO_FEASIBLE_CONFIGURATION: Cấm hạ Q*, khuyến nghị làm mát hoặc nới budget"]
        
        REQ --> FILT
        FILT -->|Có ứng viên thỏa mãn| OPT --> DEC_FEAS
        FILT -->|Không có ứng viên nào| DEC_INFEAS
    end

    subgraph STAGE5["Giai đoạn 5: Huấn luyện & Dừng Sớm An toàn"]
        TRAIN_EXEC["PyTorch Training Loop: C*, AMP, Windows spawn DataLoader"]
        EVAL_STOP{"Target Quality Check:
        macro-F1 >= 0.85 trong 2 epoch liên tiếp?"}
        STOP_OK["Dừng Sớm Thành Công -> Ghi nhận E_target, T_target"]
        SAFETY_ABORT["Thermal Violation / Budget Exhausted -> Dừng Khẩn Cấp"]
        DEC_FEAS --> TRAIN_EXEC --> EVAL_STOP
        EVAL_STOP -->|Thỏa mãn| STOP_OK
        EVAL_STOP -->|Vượt ngưỡng nhiệt| SAFETY_ABORT
    end

    subgraph STAGE6["Giai đoạn 6: Điều phối Thích ứng Trực tuyến (Adaptive Controller)"]
        ONLINE_PRED["Online Predictor: Dự báo nguy cơ nhiệt trong horizon kế tiếp (60s / 2 epochs)"]
        ADAPT_ACT{"Đánh giá Rủi ro Trực tuyến:
        • Slope nhiệt cao (> 0.08°C/s)?
        • P(Horizon Throttle) > 0.40?"}
        REDUCE["REDUCE_LOAD: Giảm micro-batch + Tăng gradient accumulation (Bảo toàn effective batch)"]
        PAUSE["PAUSE_AND_REASSESS: Tạm nghỉ 5s làm mát phần cứng"]
        TRAIN_EXEC -.-> ONLINE_PRED -.-> ADAPT_ACT
        ADAPT_ACT -->|Tải quá cao| REDUCE
        ADAPT_ACT -->|Nhiệt tăng vọt| PAUSE
    end
```

---

## 3. Cấu trúc Thư mục Toàn bộ Dự án

```text
tato_thermal_research/
├── collect_dataset/                   # Ứng dụng thu thập dữ liệu camera nhiệt UTi120 (độc lập, xem Mục 13)
│   ├── start_web.bat                  # Nhấp đúp: tự tìm Python, tạo .venv, cài thư viện, mở giao diện web
│   ├── run_desktop.bat                # Nhấp đúp: mở ứng dụng desktop PyQt6
│   ├── scripts/setup_env.bat          # Script dùng chung: tìm Python ≥ 3.10, tạo .venv, cài requirements
│   ├── requirements.txt               # Thư viện cho bản web (FastAPI, OpenCV, pyusb, ...)
│   ├── requirements-desktop.txt       # Thư viện cho bản desktop (thêm PyQt6, pyqtgraph)
│   ├── uti120/                        # Driver USB, xử lý ảnh, hiệu chuẩn, app desktop
│   │   └── web/                       # Server web + engine thu ảnh + bộ ghi dữ liệu (recorder.py)
│   ├── docs/                          # Tài liệu kỹ thuật & reverse engineering giao thức USB
│   └── outputs/                       # (không đưa lên git) photos/ và videos/ do ứng dụng ghi ra
├── data/
│   ├── raw/
│   │   └── mock_ent/                  # Dữ liệu ảnh nội soi giả lập & manifest.csv cho dry-run
│   ├── thermal_collection/            # Dữ liệu thu thập từ camera nhiệt UNI-T UTi120
│   │   ├── captures/                  # Ảnh nhiệt màu PNG (480x360) và Radiometric TIFF (float32 °C)
│   │   ├── logs/                      # captures_manifest.csv và thermal_stream_*.csv
│   │   └── radiometric_tiffs/         # Lưu trữ tệp TIFF đo phóng xạ phục vụ ImageJ/MATLAB
│   ├── manifests/                     # Lưu trữ các file manifest train/val/test chính thức
│   ├── profiling/                     # Dữ liệu thô thu được từ các profiling run
│   │   ├── profiling_index.csv        # Chỉ mục tổng hợp tất cả các lần chạy profiling
│   │   └── runs/                      # Thư mục con từng run chứa telemetry.csv và history.csv
│   └── processed/                     # Dữ liệu đã qua tiền xử lý, trích xuất đặc trưng và chia fold
│       └── static_profiling_dataset.csv # Dataset 48 runs với 27 đặc trưng static và nhãn target
├── configs/
│   ├── candidate_matrix.json          # Ma trận 8 cấu hình ứng viên chuẩn (C01 - C08)
│   ├── hardware/                      # Cấu hình phần cứng (Laptop RTX 3050, Iris Xe, v.v.)
│   └── training/                      # Cấu hình siêu tham số mặc định (learning rate, loss, optimizer)
├── src/
│   ├── __init__.py
│   ├── thermal_cam/                   # Module tích hợp trực tiếp camera nhiệt UNI-T UTi120
│   │   ├── __init__.py                # ThermalCollector: Quản lý chụp frame, trích xuất nhiệt độ và xuất ảnh
│   │   ├── camera.py                  # Driver USB giao tiếp thiết bị (VID 0x5656, PID 0x1201) qua pyusb/libusb
│   │   ├── processor.py               # Xử lý frame thô thành bản đồ nhiệt độ (90x120 float32 °C)
│   │   ├── calibration.py             # Giải mã bảng hiệu chuẩn xuất xưởng và bù trôi nhiệt thấu kính
│   │   ├── palettes.py                # 6 bảng màu: Iron, Rainbow, White Hot, Black Hot, Jet, Inferno
│   │   ├── tiff_export.py             # Xuất tệp TIFF 32-bit float radiometric tương thích ImageJ/QGIS
│   │   └── data/nEmissCurve.npy       # Bảng đường cong độ phát xạ gốc của nhà sản xuất
│   ├── hardware/                      # Tầng trừu tượng hóa phần cứng (Hardware Abstraction Layer)
│   │   ├── __init__.py                # Factory get_hardware_monitor() tự động nhận diện thiết bị
│   │   ├── nvml_monitor.py            # Giám sát NVIDIA GPU qua NVML (Clocks, Power, Throttling bitmask)
│   │   ├── cpu_monitor.py             # Giám sát CPU/RAM qua psutil
│   │   ├── mock_monitor.py            # Giả lập động học nhiệt ODE phục vụ phát triển & CI
│   │   └── uti120_adapter.py          # Adapter kết nối camera nhiệt UTi120 / Virtual Sensor
│   ├── telemetry/                     # Thu thập dữ liệu thời gian thực
│   │   ├── __init__.py
│   │   ├── logger.py                  # EnhancedTelemetryLogger v2 (1Hz thread-safe daemon)
│   │   └── slope.py                   # Tính đạo hàm nhiệt (°C/s) bằng OLS đa thức bậc nhất
│   ├── datasets/                      # Pipeline nạp dữ liệu hình ảnh ENT
│   │   ├── __init__.py
│   │   ├── ent_dataset.py             # ENTEndoscopyDataset (hỗ trợ transform chuẩn y khoa)
│   │   ├── dataloader_factory.py      # Windows-optimized DataLoader (spawn, pin_memory, persistent_workers)
│   │   └── mock_data.py               # Trình sinh ảnh nội soi vòm họng nhân tạo cho dry-run
│   ├── models/                        # Kiến trúc mạng nơ-ron phân loại ảnh
│   │   ├── __init__.py
│   │   └── backbones.py               # MobileNetV3-Small, EfficientNet-B0, ResNet-18, ResNet-50
│   ├── training/                      # Động cơ huấn luyện & dừng sớm
│   │   ├── __init__.py
│   │   ├── trainer.py                 # ENTTrainer: Vòng lặp huấn luyện với AMP và Gradient Accumulation
│   │   ├── metrics.py                 # Macro-F1, Accuracy (tính độc lập qua scikit-learn)
│   │   └── stopping.py                # TargetReachedStopping: Dừng khi Macro-F1 >= Q* 2 lần liên tiếp
│   ├── features/                      # Trích xuất đặc trưng & Chống rò rỉ dữ liệu
│   │   ├── __init__.py
│   │   ├── validator.py               # Anti-leakage Validator: Ném DataLeakageError nếu phát hiện rò rỉ
│   │   └── static_features.py         # Trích xuất 27 đặc trưng tại thời điểm t=0 (pre_run_*, config_*, v.v.)
│   ├── predictors/                    # Các mô hình dự báo Surrogate
│   │   ├── __init__.py
│   │   ├── static_predictors.py       # StaticPredictorSuite: 5 mô hình dự báo trước khi chạy
│   │   ├── online_predictors.py       # OnlinePredictorSuite: Dự báo chi phí còn lại & rủi ro nhiệt
│   │   └── virtual_sensor.py          # VirtualSurfaceThermalSensor: Ước lượng nhiệt độ vỏ máy
│   ├── optimizer/                     # Bộ chọn cấu hình tối ưu có ràng buộc
│   │   ├── __init__.py
│   │   ├── constraints.py             # Bộ lọc tính khả thi: Ràng buộc an toàn nhiệt, xác suất, budget
│   │   └── selector.py                # Constrained Selector: Tối ưu min Energy / min Time, xuất JSON
│   └── evaluation/                    # Đánh giá so sánh & Nghiên cứu bóc tách
│       ├── __init__.py
│       ├── baselines.py               # Các chiến lược đối chứng: Default, Random, Threshold Rule
│       ├── metrics.py                 # Công thức tính % tiết kiệm năng lượng, thời gian, success rate
│       └── overhead.py                # Đo chi phí vận hành (Latency suy luận, tải CPU telemetry)
├── scripts/
│   ├── collect_thermal_data.py        # Thu thập dữ liệu ảnh nhiệt (Snapshot / Continuous stream)
│   ├── run_profiling.py               # Thực thi ma trận profiling 48 runs với điều hòa nhiệt ban đầu
│   ├── build_dataset.py               # ETL làm sạch logs, kiểm tra anti-leakage, phân chia GroupKFold
│   ├── train_static_predictors.py     # Huấn luyện & 5-fold CV các thuật toán RF, LGBM, Ridge, GPR
│   ├── train_online_predictors.py     # Huấn luyện Online Predictors trên dữ liệu snapshot từng epoch
│   ├── run_tato_static.py             # CLI thực hiện Static Selection và xuất JSON quyết định
│   ├── run_tato_adaptive.py           # Mô phỏng điều phối Adaptive Training (giảm tải micro-batch)
│   ├── run_tato_live.py               # Chạy chu trình thực thi trực tiếp từ telemetry đến hoàn tất
│   ├── evaluate_results.py            # Chạy benchmark so sánh với baseline và bộ ablation study
│   └── visualize_results.py           # Sinh Dashboard HTML trực quan hóa kết quả nghiên cứu
├── tests/                             # Bộ kiểm thử tự động (14/14 tests Passed 100%)
│   ├── test_telemetry.py              # Test logger, slope OLS, bitmask throttling NVML
│   ├── test_anti_leakage.py           # Test cơ chế chặn đứng rò rỉ dữ liệu
│   ├── test_pipeline_dry_run.py       # Test vòng lặp huấn luyện PyTorch và logic dừng sớm
│   ├── test_selector.py               # Test bộ chọn cấu hình và xử lý khi không có cấu hình khả thi
│   └── test_virtual_sensor.py         # Test cảm biến nhiệt độ bề mặt ảo và adapter camera UTi120
├── outputs/
│   ├── models/                        # Checkpoints mô hình ML (.joblib)
│   │   ├── static_predictor_suite.joblib
│   │   └── online_predictor_suite.joblib
│   └── reports/                       # Báo cáo kết quả định dạng CSV, JSON và HTML
│       ├── static_predictor_cv_metrics.csv
│       ├── baseline_comparison.csv
│       ├── ablation_study.csv
│       ├── overhead_report.json
│       └── dashboard.html
├── docs/                              # Tài liệu hướng dẫn phân chia làm việc nhóm
│   ├── TEAM_DATA_COLLECTION_GUIDE.md  # Sổ tay dành cho Team thu thập dữ liệu & train models ENT
│   └── TATO_DEVELOPER_GUIDE.md        # Sổ tay dành cho TATO Core Researcher & Optimizer Developer
├── requirements.txt                   # Danh mục thư viện tương thích
├── conftest.py                        # Thiết lập đường dẫn import sys.path cho pytest
└── README.md                          # Tài liệu hướng dẫn toàn diện
```

---

## 4. Nguyên tắc Tuyệt đối Chống Data Leakage

Theo Mục 2 của [`TATO_pipeline_v2.md`](file:///c:/Users/THANH%20CONG/Documents/tato_thermal_research/TATO_pipeline_v2.md):
> **Đặc trưng dùng để huấn luyện hoặc dự báo tại một thời điểm quyết định phải là dữ liệu có thể quan sát thực tế tại đúng thời điểm đó khi triển khai.**

### 4.1. Bảng Phân định Giữa Hai Loại Predictor

| Tiêu chí | Static Predictor | Online Predictor |
|---|---|---|
| **Thời điểm kích hoạt** | Tại $t = 0$ (Trước khi training bắt đầu) | Tại $t > 0$ (Trong từng epoch của training) |
| **Đặc trưng được phép** | Cấu hình ứng viên, phần cứng, dataset, trạng thái nhiệt/hiệu năng trước khi chạy (`pre_run_*`) | Toàn bộ thông tin Static + Lịch sử quan sát thực tế đến thời điểm hiện tại (`observed_*`) |
| **Mục tiêu dự báo** | Xác suất đạt target, năng lượng/thời gian đến target, rủi ro nhiệt cả run | Năng lượng/thời gian còn lại, xác suất throttling trong horizon ngắn kế tiếp |

### 4.2. Danh sách Đặc trưng Bị Cấm Tuyệt đối trong Static Predictor
Các đặc trưng sau **không bao giờ được phép xuất hiện** trong Static Predictor vì chúng là thông tin tương lai (Future Leakage):
- `f1_at_epoch_1`, `f1_at_epoch_3`, `best_epoch`, `best_macro_f1`, `final_macro_f1`
- `loss_slope_early`, `observed_loss_*`
- `images_per_sec_mean_full_run`, `step_time_mean_full_run`
- `gpu_power_mean_full_run`, `gpu_temp_mean_full_run`, `full_run_gpu_temp_max_c`
- `throttle_count_full_run`, `throttle_duration_full_run`, `total_time_s`, `total_energy_wh`

Module [`src/features/validator.py`](file:///c:/Users/THANH%20CONG/Documents/tato_thermal_research/src/features/validator.py) được trang bị cơ chế tự động quét biểu thức chính quy (`regex`) và danh sách đen. Nếu phát hiện bất kỳ trường nào vi phạm, hệ thống sẽ ném ngay lập tức ngoại lệ `DataLeakageError` và hủy bỏ tiến trình.

---

## 5. Từ điển Đặc trưng (Feature Dictionary)

Tại thời điểm $t=0$, vector đặc trưng đầu vào của Static Predictor gồm **27 trường số học chuẩn hóa**:

| Nhóm | Tên đặc trưng | Kiểu | Đơn vị | Mô tả |
|---|---|---|---|---|
| **Cấu hình** | `config_batch_size` | Float | Mẫu | Kích thước batch huấn luyện (16, 32, 64) |
| | `config_precision_amp` | Binary | 0 / 1 | 1 nếu sử dụng Automatic Mixed Precision, 0 nếu FP32 |
| | `config_workers` | Float | Tiến trình | Số tiến trình nạp dữ liệu PyTorch (2, 4) |
| | `config_resolution` | Float | Pixel | Kích thước cạnh ảnh đầu vào (224) |
| | `config_params_m` | Float | Triệu | Số tham số của mạng backbone (2.5M - 25.6M) |
| | `config_flops_g` | Float | GFLOPs | Khối lượng tính toán của mạng (0.06G - 4.12G) |
| | `config_backbone_*` | Binary | 0 / 1 | One-hot encoding 4 kiến trúc: EfficientNet-B0, MobileNetV3-Small, ResNet-18, ResNet-50 |
| **Phần cứng** | `hardware_gpu_vram_gb` | Float | GB | Dung lượng bộ nhớ đồ họa VRAM khả dụng |
| | `hardware_ram_gb` | Float | GB | Dung lượng bộ nhớ hệ thống RAM khả dụng |
| | `hardware_gpu_power_limit_w` | Float | W | Mức công suất tối đa cho phép của GPU |
| **Dataset** | `dataset_num_train_images` | Float | Ảnh | Số lượng mẫu ảnh trong tập huấn luyện |
| | `dataset_num_val_images` | Float | Ảnh | Số lượng mẫu ảnh trong tập validation |
| | `dataset_num_classes` | Float | Lớp | Số lượng phân loại bệnh lý tai mũi họng hoặc benchmark |
| **Nhiệt độ trước chạy** | `pre_run_gpu_temp_current_c` | Float | °C | Nhiệt độ GPU tức thời tại thời điểm $t=0$ |
| | `pre_run_gpu_temp_mean_60s_c` | Float | °C | Nhiệt độ GPU trung bình trong 60 giây nghỉ/idle trước chạy |
| | `pre_run_gpu_temp_max_60s_c` | Float | °C | Nhiệt độ GPU đỉnh điểm trong 60 giây trước chạy |
| | `pre_run_gpu_temp_slope_60s_c_per_s` | Float | °C/s | Tốc độ biến thiên nhiệt GPU trong 60s (tính bằng OLS) |
| | `pre_run_cpu_temp_current_c` | Float | °C | Nhiệt độ CPU tại thời điểm bắt đầu |
| | `pre_run_ambient_temp_c` | Float | °C | Nhiệt độ môi trường phòng thí nghiệm |
| **Ảnh nhiệt hồng ngoại (IR)** | `pre_run_surface_temp_mean_c` | Float | °C | Nhiệt độ trung bình bề mặt thiết bị (ROI/chassis) |
| *(TATO.md RQ2 / Model B)* | `pre_run_surface_temp_max_c` | Float | °C | Nhiệt độ điểm nóng nhất bề mặt quan sát |
| | `pre_run_surface_temp_variance` | Float | °C² | Phương sai phân bố nhiệt bề mặt thiết bị |
| | `pre_run_surface_hotspot_ratio` | Float | [0, 1] | Tỷ lệ diện tích điểm nóng (> 50°C) |
| | `pre_run_surface_cooling_rate` | Float | °C/s | Tốc độ làm mát bề mặt trong thời gian nghỉ |
| **Hiệu năng trước chạy** | `pre_run_gpu_power_current_w` | Float | W | Công suất GPU tiêu thụ ở trạng thái chờ |
| | `pre_run_gpu_util_current` | Float | [0, 1] | Mức sử dụng bộ xử lý đồ họa GPU lúc nghỉ |
| | `pre_run_cpu_util_current` | Float | [0, 1] | Mức sử dụng vi xử lý CPU lúc nghỉ |
| | `pre_run_ram_used_gb` | Float | GB | Dung lượng bộ nhớ RAM đang bị chiếm dụng |
| | `pre_run_vram_used_gb` | Float | GB | Dung lượng bộ nhớ VRAM đang bị chiếm dụng |
| | `pre_run_gpu_fan_speed_pct` | Float | % | Tốc độ quạt GPU ở trạng thái nghỉ |
| | `pre_run_gpu_mem_clock_mhz` | Float | MHz | Xung nhịp bộ nhớ đồ họa VRAM lúc nghỉ |

### 5.1. Phân chia Dataset Phục vụ Nghiên cứu Bóc tách (Ablation Study RQ2)
Để đánh giá tác động thực sự của camera nhiệt đối với độ chính xác dự báo (Model A vs Model B theo đặc tả `TATO.md`), pipeline ETL tự động xuất ra 2 tập dữ liệu song song:
1. `data/processed/ablation_telemetry_only.csv`: Gồm 35 đặc trưng Telemetry nội bộ (Model A).
2. `data/processed/ablation_telemetry_plus_ir.csv`: Gồm 40 đặc trưng kết hợp Telemetry + Ảnh nhiệt hồng ngoại (Model B).

---

## 6. Ma trận Cấu hình Huấn luyện Chuẩn (C01 – C08)

Theo Mục 12.1 của đặc tả, hệ thống định nghĩa sẵn ma trận 8 cấu hình đại diện cho phổ tải tính toán:

| Config ID | Backbone Architecture | Batch Size | Precision | DataLoader Workers | Resolution | Tham số | FLOPs |
|---|---|---:|---|---:|---:|---:|---:|
| **C01** | MobileNetV3-Small | 16 | FP32 | 2 | 224 | 2.5 M | 0.06 G |
| **C02** | MobileNetV3-Small | 32 | AMP | 4 | 224 | 2.5 M | 0.06 G |
| **C03** | EfficientNet-B0 | 16 | FP32 | 4 | 224 | 5.3 M | 0.39 G |
| **C04** | EfficientNet-B0 | 32 | AMP | 4 | 224 | 5.3 M | 0.39 G |
| **C05** | EfficientNet-B0 | 64 | AMP | 4 | 224 | 5.3 M | 0.39 G |
| **C06** | ResNet-18 | 32 | FP32 | 4 | 224 | 11.7 M | 1.82 G |
| **C07** | ResNet-50 | 16 | AMP | 4 | 224 | 25.6 M | 4.12 G |
| **C08** | ResNet-50 | 32 | AMP | 4 | 224 | 25.6 M | 4.12 G |

---

## 7. Tầng Giám sát Phần cứng (HAL) & Telemetry Logger v2

### 7.1. Phân biệt Rõ ràng Bitmask Throttling NVML
Hệ thống truy vấn trực tiếp NVML thông qua `nvmlDeviceGetCurrentClocksThrottleReasons` để phân biệt rõ nguyên nhân giảm xung:
- `HW_THERMAL_SLOWDOWN = 0x0000000000000040`: Throttling do nhiệt độ phần cứng vượt ngưỡng tới hạn.
- `SW_THERMAL_SLOWDOWN = 0x0000000000000020`: Throttling do phần mềm quản lý nhiệt độ can thiệp.
- `SW_POWER_CAP = 0x0000000000000004`: Giới hạn xung do chạm trần công suất tiêu thụ (Power Capping - không phải quá nhiệt).

### 7.2. Tính toán Slope Nhiệt bằng OLS Chuẩn xác
Tốc độ tăng nhiệt được tính bằng hồi quy tuyến tính bình phương tối thiểu (OLS):
$$\frac{dT}{dt} = \frac{\sum (t_i - \bar{t})(T_i - \bar{T})}{\sum (t_i - \bar{t})^2} \quad [^\circ\text{C/s}]$$
Hàm [`temperature_slope_c_per_s`](file:///c:/Users/THANH%20CONG/Documents/tato_thermal_research/src/telemetry/slope.py) chỉ tính toán trên các điểm hữu hạn ($N \ge 2$) và trả về `np.nan` nếu không đủ dữ liệu, loại bỏ hoàn toàn việc giả định bước nhảy thời gian cố định.

### 7.3. Tầng Abstraction & Khả năng Hoạt động Đa nền tảng
- **Môi trường GPU NVIDIA (RTX 3050 Laptop)**: Sử dụng [`NVMLHardwareMonitor`](file:///c:/Users/THANH%20CONG/Documents/tato_thermal_research/src/hardware/nvml_monitor.py) truy vấn cảm biến phần cứng qua driver card rời.
- **Môi trường Test / Dev (Intel Iris Xe)**: Tự động nhận diện và chuyển sang [`MockHardwareMonitor`](file:///c:/Users/THANH%20CONG/Documents/tato_thermal_research/src/hardware/mock_monitor.py) mô phỏng phương trình vi phân nhiệt động học:
$$\frac{dT}{dt} = \frac{T_{equilibrium}(Load) - T}{\tau}$$
giúp kiểm thử 100% logic phần mềm mà không lo lỗi thư viện NVML.

---

## 8. Nhiệt độ Bề mặt, Camera Nhiệt UTi120 & Cảm biến Ảo

Tuân thủ Mục 10 của đặc tả về xử lý camera nhiệt UNI-T UTi120:

### 8.1. Ba Chế độ Xử lý Nhiệt độ Bề mặt
1. **Chế độ Không Camera khi Vận hành**: Không đặt việc đo nhiệt độ bề mặt làm điều kiện bắt buộc để hệ thống ra quyết định.
2. **Chế độ Snapshot Profiling**: Sử dụng module [`UTi120CameraAdapter`](file:///c:/Users/THANH%20CONG/Documents/tato_thermal_research/src/hardware/uti120_adapter.py) lấy mẫu nhiệt độ bề mặt thực tế tại các mốc thời gian cố định khi có gắn camera qua USB.
3. **Cảm biến Ảo (Virtual Surface Thermal Sensor)**: Module [`VirtualSurfaceThermalSensor`](file:///c:/Users/THANH%20CONG/Documents/tato_thermal_research/src/predictors/virtual_sensor.py) học mối tương quan dẫn nhiệt giữa nhiệt độ GPU, CPU, công suất và nhiệt độ môi trường để ước lượng nhiệt độ vỏ máy với quy ước đặt tên:
   - `surface_temp_measured_c`: Khi đo bằng camera nhiệt vật lý.
   - `surface_temp_virtual_c`: Khi ước lượng bằng mô hình surrogate.
   - `surface_temp_source`: `"thermal_camera"` | `"virtual_sensor"` | `"unavailable"`.

### 8.2. Module Tích hợp Camera Nhiệt UNI-T UTi120 & Thư mục Thu thập Dữ liệu

Toàn bộ phần lõi điều khiển từ repository [`uni-t-thermal-uti120`](file:///c:/Users/THANH%20CONG/Documents/uni-t-thermal-uti120) đã được chuyển giao và tích hợp hoàn chỉnh vào package nội bộ [`src/thermal_cam/`](file:///c:/Users/THANH%20CONG/Documents/tato_thermal_research/src/thermal_cam), bao gồm:
- **`src/thermal_cam/camera.py`**: Giao tiếp USB thông qua `pyusb` và `libusb-package`, xử lý các lệnh ngắt và truyền nhận bulk data với camera (VID `0x5656`, PID `0x1201`).
- **`src/thermal_cam/processor.py`**: Xử lý mảng dữ liệu raw 16-bit thành ma trận nhiệt độ thực tế 90×120 (°C), tính toán `max_temp`, `min_temp`, `center_temp`, `mean_temp`.
- **`src/thermal_cam/calibration.py`**: Giải mã bảng hiệu chuẩn xuất xưởng, bù trừ độ trôi nhiệt của thấu kính và hiệu chỉnh độ phát xạ (Emissivity Correction) dựa trên bảng `data/nEmissCurve.npy`.
- **`src/thermal_cam/palettes.py`**: 6 bảng màu trực quan (Iron, Rainbow, White Hot, Black Hot, Jet, Inferno).
- **`src/thermal_cam/tiff_export.py`**: Xuất ảnh đo phóng xạ 32-bit float TIFF (mỗi pixel lưu chính xác nhiệt độ °C, mở trực tiếp trên ImageJ, QGIS, MATLAB) và gắn metadata ImageJ chuẩn.

#### Phân vùng Thư mục Thu thập Dữ liệu Nhiệt (`data/thermal_collection/`):
```text
data/thermal_collection/
├── captures/                  # Ảnh nhiệt màu PNG (480x360) và Radiometric TIFF (.tif)
├── logs/                      # captures_manifest.csv (nhật ký ảnh) và thermal_stream_*.csv (stream liên tục)
└── radiometric_tiffs/         # Thư mục lưu trữ riêng các tệp TIFF đo phóng xạ phục vụ nghiên cứu
```

> **Thu thập dataset dài (video + nhiệt độ thô từng pixel, hẹn giờ, chu kỳ ON/OFF)**: dùng ứng dụng
> [`collect_dataset/`](collect_dataset/) có giao diện web — xem [Mục 13](#13-collect_dataset--ứng-dụng-thu-thập-dữ-liệu-camera-nhiệt-web--desktop).
> `scripts/collect_thermal_data.py` phù hợp cho chụp snapshot / ghi log nhiệt độ ngắn bằng dòng lệnh.

---

## 9. Cơ chế Điều phối Thích ứng (Adaptive Training Controller)

Tuân thủ Mục 8 của đặc tả, TATO v2 quy định các nguyên tắc khắt khe trong điều phối thích ứng:
- **Bảo toàn Effective Batch Size**: Khi nhiệt độ tăng nhanh hoặc xuất hiện rủi ro throttling, hệ thống kích hoạt hành động `REDUCE_LOAD`:
  $$\text{effective\_batch} = \text{micro\_batch} \times \text{accumulation\_steps}$$
  Ví dụ: Giảm micro-batch từ 64 xuống 32, đồng thời tăng bước tích lũy gradient từ 1 lên 2. Điều này giúp giảm áp lực bộ nhớ VRAM và công suất đỉnh tức thời của GPU mà **không làm thay đổi kích thước batch hiệu dụng của optimizer**.
- **Làm mát An toàn**: Kích hoạt `PAUSE_AND_REASSESS` tạm dừng huấn luyện 5–10 giây khi nhiệt độ tiến sát ngưỡng cảnh báo.
- **Các Hành động Bị Cấm Tuyệt đối**:
  - Không thay đổi backbone giữa chừng.
  - Không thay đổi độ phân giải ảnh giữa chừng.
  - Không thay đổi optimizer giữa chừng.
  - Không thay đổi `num_workers` giữa chừng trên Windows (do cơ chế `spawn` của PyTorch).
  - Không âm thầm hạ thấp target quality $Q^*$ hoặc nới lỏng trần nhiệt an toàn $T_{safe}$.

---

## 10. Định dạng JSON Input / Output của TATO

### 10.1. Cấu trúc Request Đầu vào (TATO Inference Request)
```json
{
  "request_id": "REQ_20261106_001",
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
    "os": "Windows 11"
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
    "max_throttle_probability": 0.20
  },
  "candidate_configurations": [ ... ]
}
```

### 10.2. Output khi Có Cấu hình Khả thi (`START_TRAINING`)
```json
{
  "request_id": "REQ_20261106_001",
  "timestamp": "2026-11-06T17:43:45+07:00",
  "selected_configuration": {
    "config_id": "C05",
    "backbone": "EfficientNet-B0",
    "batch_size": 64,
    "precision": "AMP",
    "workers": 4,
    "resolution": 224
  },
  "optimization_mode": "energy",
  "target_quality_metric": "macro_f1",
  "target_quality_value": 0.85,
  "predicted_probability_of_target": 0.769,
  "predicted_macro_f1": 0.865,
  "predicted_energy_to_target_wh": 12.3,
  "predicted_time_to_target_min": 18.9,
  "predicted_peak_gpu_temp_c": 72.8,
  "predicted_throttle_probability": 0.035,
  "decision": "START_TRAINING",
  "decision_reason": "C05 has the lowest predicted energy-to-target (12.3 Wh) among feasible configurations satisfying macro_f1 >= 0.85 and thermal constraints.",
  "rejected_configurations": [
    {
      "config_id": "C01",
      "reason": "Predicted probability of reaching target (0.23) is below threshold (0.70)."
    },
    {
      "config_id": "C07",
      "reason": "Predicted throttle probability (0.39) exceeds allowed risk limit (0.20)."
    }
  ]
}
```

### 10.3. Output khi Không có Cấu hình Khả thi (`NO_FEASIBLE_CONFIGURATION`)
```json
{
  "request_id": "REQ_20261106_002",
  "timestamp": "2026-11-06T17:44:00+07:00",
  "selected_configuration": null,
  "decision": "NO_FEASIBLE_CONFIGURATION",
  "decision_reason": "No candidate configuration satisfies both target quality and thermal constraints under the current state.",
  "recommended_actions": [
    "PAUSE_AND_REASSESS",
    "EXPAND_CANDIDATE_CONFIGURATIONS",
    "REQUEST_USER_APPROVAL_TO_RELAX_TIME_OR_ENERGY_BUDGET"
  ],
  "quality_target_relaxed": false,
  "thermal_safety_limit_relaxed": false,
  "rejected_configurations": [ ... ]
}
```

---

## 11. Kết quả Thực nghiệm, Benchmark & Ablation Study

### 11.1. So sánh Cross-Validation (5-Fold CV) của các Mô hình Surrogate
Kết quả trích xuất từ [`outputs/reports/static_predictor_cv_metrics.csv`](file:///c:/Users/THANH%20CONG/Documents/tato_thermal_research/outputs/reports/static_predictor_cv_metrics.csv):

| Thuật toán | Target Reach AUC | Target Reach Acc | Energy MAE (Wh) | Time MAE (min) | Throttle AUC | Peak Temp MAE (°C) |
|---|---:|---:|---:|---:|---:|---:|
| **Ridge Regression** | **0.936** | 81.3% | 2.21 Wh | 1.69 min | **1.00** | **3.44 °C** |
| **Random Forest (RF)** | 0.877 | **83.3%** | **1.65 Wh** | **1.29 min** | **1.00** | 5.02 °C |
| **Constrained LightGBM** | 0.931 | 81.1% | 2.02 Wh | 1.50 min | 0.97 | 5.16 °C |
| **Gaussian Process (GPR)** | **0.936** | 81.3% | 8.72 Wh | 11.84 min | **1.00** | 70.16 °C |

> **Nhận xét:** Random Forest và Ridge cho độ tin cậy và khả năng chống overfit cao nhất trên tập dữ liệu profiling nhỏ, đạt sai số dự đoán năng lượng chỉ ~1.65 Wh.

### 11.2. Kết quả Nghiên cứu Bóc tách Đặc trưng (Ablation Study)
Kết quả trích xuất từ [`outputs/reports/ablation_study.csv`](file:///c:/Users/THANH%20CONG/Documents/tato_thermal_research/outputs/reports/ablation_study.csv):

| Thí nghiệm Bóc tách | Số đặc trưng | Target Reach AUC | Energy MAE (Wh) | Sai số tăng thêm |
|---|---:|---:|---:|---:|
| **TATO Full (Đầy đủ)** | **26** | **1.000** | **0.62 Wh** | **Baseline (0.00)** |
| **TATO w/o thermal features** | 15 | 0.978 | 0.58 Wh | -0.04 Wh |
| **TATO w/o temperature slope** | 25 | 1.000 | 0.60 Wh | -0.02 Wh |
| **TATO w/o hardware context** | 24 | 1.000 | 0.62 Wh | 0.00 Wh |

### 11.3. Chi phí Vận hành Hệ thống (Operational Overheads)
Báo cáo từ [`outputs/reports/overhead_report.json`](file:///c:/Users/THANH%20CONG/Documents/tato_thermal_research/outputs/reports/overhead_report.json):
- **Độ trễ suy luận của Selector (Inference Latency)**: **17.46 ms** (đáp ứng thời gian thực).
- **Tải vi xử lý của Telemetry Logger**: **0.0% CPU overhead**.
- **Tần số lấy mẫu trung bình**: **100.7 ms/sample**.

---

## 12. Hướng dẫn Vận hành Chi tiết (CLI Manual)

### Bước 0: Kích hoạt Môi trường Ảo
```powershell
.venv\Scripts\activate
```

### Bước 1: Chạy Bộ Kiểm thử Toàn diện (Unit & Integration Tests)
Kiểm tra tính toàn vẹn của toàn bộ module hệ thống (14 tests passed 100%):
```powershell
pytest -v
```

### Bước 2: Thu thập Dữ liệu bằng Camera Nhiệt UNI-T UTi120
**Cách A — Giao diện web `collect_dataset/` (khuyến nghị cho quay dataset dài):** nhấp đúp
`collect_dataset\start_web.bat`, trình duyệt tự mở `http://127.0.0.1:8120`. Chi tiết tại
[Mục 13](#13-collect_dataset--ứng-dụng-thu-thập-dữ-liệu-camera-nhiệt-web--desktop).

**Cách B — Công cụ dòng lệnh** (snapshot / log nhiệt độ ngắn):
- **Kiểm tra thông tin kết nối thiết bị:**
  ```powershell
  python scripts/collect_thermal_data.py --mode info
  ```
- **Chụp ảnh nhiệt snapshot (lưu PNG màu + Radiometric Float32 TIFF):**
  ```powershell
  python scripts/collect_thermal_data.py --mode snapshot --count 5 --interval 1.0
  ```
- **Ghi luồng nhiệt độ liên tục (Stream recording):**
  ```powershell
  python scripts/collect_thermal_data.py --mode continuous --duration 60.0 --interval 1.0
  ```
*Ảnh được lưu tại `data/thermal_collection/captures/` và nhật ký metadata ghi tại `data/thermal_collection/logs/captures_manifest.csv`.*

### Bước 3: Sinh Dataset hoặc Chạy Profiling Thực tế
- **Cách 1: Sinh nhanh profiling dataset với động học nhiệt vật lý và GroupKFold:**
  ```powershell
  python scripts/build_dataset.py --synthesize 48
  ```
- **Cách 2: Chạy profiling thực tế trên máy có card NVIDIA (RTX 3050 Laptop):**
  ```powershell
  python scripts/run_profiling.py --pre_run_duration_s 60 --max_epochs 15
  ```

### Bước 4: Huấn luyện Bộ Surrogate Predictor Suite
Huấn luyện 5 mô hình surrogate với đánh giá 5-fold CV:
```powershell
python scripts/train_static_predictors.py --best_model rf
```
*Tệp model xuất ra: `outputs/models/static_predictor_suite.joblib`*

### Bước 5: Thực thi TATO Static Selector
Ra quyết định chọn cấu hình huấn luyện tối ưu:
- **Tối ưu theo Năng lượng (Energy-first):**
  ```powershell
  python scripts/run_tato_static.py --mode energy
  ```
- **Tối ưu theo Thời gian (Time-first):**
  ```powershell
  python scripts/run_tato_static.py --mode time
  ```
- **Chạy với file JSON yêu cầu tùy chỉnh:**
  ```powershell
  python scripts/run_tato_static.py --request_file path/to/my_request.json --output_file outputs/decision.json
  ```

### Bước 6: Huấn luyện Online Predictors & Chạy Adaptive Controller
Huấn luyện mô hình quan sát trực tuyến và kiểm chứng phản ứng giảm tải micro-batch:
```powershell
python scripts/train_online_predictors.py
python scripts/run_tato_adaptive.py
```

### Bước 7: Chạy Trực tiếp Toàn trình (End-to-End Live Pipeline)
Tự động đo đạc nhiệt độ pre-run, chọn cấu hình $C^*$ và tiến hành huấn luyện thực tế:
```powershell
python scripts/run_tato_live.py --mode energy --target_macro_f1 0.85
```

### Bước 8: Đánh giá So sánh Benchmark & Sinh Dashboard Trực quan
So sánh định lượng toàn diện TATO với các chiến lược Baseline và tạo Dashboard tương tác:
```powershell
python scripts/evaluate_results.py
python scripts/visualize_results.py
```
*Xem Dashboard đồ họa tại file HTML: `outputs/reports/dashboard.html`.*

### Bước 9: Lựa chọn & Huấn luyện Mô hình trên Dataset ENT (`scripts/train_model.py`)
Module quản lý và huấn luyện các kiến trúc Deep Learning trên tập dữ liệu nội soi Tai Mũi Họng (ENT):
- **Xem danh sách các mô hình và độ phức tạp:**
  ```powershell
  python scripts/train_model.py --list_models
  ```
- **Huấn luyện một mô hình cụ thể (chỉ định thủ công):**
  ```powershell
  python scripts/train_model.py --model EfficientNet-B0 --data_dir data/raw/mock_ent --epochs 10 --batch_size 32
  ```
- **Tự động tối ưu chọn model và cấu hình qua TATO (`--auto_tato`):**
  ```powershell
  python scripts/train_model.py --auto_tato --mode energy --target_macro_f1 0.85
  ```
  *(Hệ thống đọc telemetry thời gian thực, đánh giá ma trận ứng viên qua Static Predictor Suite và chọn cấu hình tối ưu năng lượng để bắt đầu huấn luyện).*
- **Chạy benchmark so sánh đồng loạt các mô hình (`--train_all`):**
  ```powershell
  python scripts/train_model.py --train_all --epochs 5 --data_dir data/raw/mock_ent
  ```
  *(Kết quả tổng hợp được xuất ra tệp `outputs/reports/models_benchmark_summary.csv`).*

### Bước 10: Xuất Đồ thị Nghiên cứu Chất lượng Cao cho Bài báo (`scripts/plot_paper_figures.py`)
Sinh 5 hình vẽ trực quan hóa chất lượng xuất bản (300 DPI, định dạng PNG & Vector PDF) phục vụ công bố khoa học:
```powershell
python scripts/plot_paper_figures.py
```
*Các hình được lưu tại `outputs/reports/figures/`:*
- `fig1_pareto_frontier`: Đường cong Pareto Năng lượng vs Thời gian phân loại các cấu hình theo trạng thái nhiệt khởi đầu (Cold, Warm, Pre-stressed).
- `fig2_thermal_trajectory`: Diễn biến nhiệt độ GPU, CPU, công suất và các mốc throttling theo thời gian.
- `fig3_surrogate_accuracy`: Đồ thị tương quan giữa giá trị dự báo và thực tế (Predicted vs Actual) của bộ Surrogate Predictors.
- `fig4_feature_importance`: Biểu đồ xếp hạng tầm quan trọng của các đặc trưng (Feature Importance Ranking).
- `fig5_ablation_comparison`: Biểu đồ cột so sánh định lượng các kịch bản nghiên cứu bóc tách (Ablation Study).

---

## 13. `collect_dataset/` — Ứng dụng Thu thập Dữ liệu Camera Nhiệt (Web & Desktop)

`collect_dataset/` là một ứng dụng **độc lập** để thu thập dữ liệu từ camera nhiệt **UNI-T UTi120** (USB-C, cảm biến 120×90, ~24 khung/giây, dải −20 → 400 °C). Ứng dụng có giao diện web chạy trên máy tính cắm camera, cho phép xem trực tiếp, đo nhiệt độ, chụp ảnh và **quay dataset dài hàng giờ** với đầy đủ dữ liệu nhiệt độ từng pixel và ghi chú cấu hình.

| | `collect_dataset/` (Mục này) | `scripts/collect_thermal_data.py` (Bước 2 – Cách B) |
|---|---|---|
| Giao diện | Web (trình duyệt) + desktop PyQt6 | Dòng lệnh |
| Phù hợp | Quay video/dataset dài, hẹn giờ, chu kỳ ON/OFF, chụp ảnh thủ công | Snapshot nhanh, log nhiệt độ theo thời gian |
| Dữ liệu | Video, nhiệt độ thô từng pixel (`.raw`), CSV từng khung, TIFF °C, NOTE.txt | PNG + TIFF, CSV log |
| Môi trường | `.venv` riêng trong `collect_dataset/` (không cần PyTorch) | `.venv` của TATO ở thư mục gốc |

> ⚠️ **Mỗi thời điểm chỉ một chương trình được dùng camera.** Tắt server `collect_dataset` trước khi chạy `scripts/collect_thermal_data.py` / profiling có camera, và ngược lại.

### 13.1. Cài đặt (một lần)

1. **Driver WinUSB cho camera** (bắt buộc trên Windows): cắm camera → mở [Zadig](https://zadig.akeo.ie/) → *Options → List All Devices* → chọn **UNI-T UTi120Mobile** (USB ID `5656` / `1201`) → chọn **WinUSB** → *Install / Replace Driver*.
2. **Python ≥ 3.10** (đã kiểm thử với 3.10.11). Nếu máy chưa có, `start_web.bat` sẽ đề nghị cài Python 3.12 tự động qua `winget`.

Không cần cài thư viện thủ công — file `.bat` tự tạo `collect_dataset\.venv` và cài theo `requirements.txt` (chỉ cài lại khi file requirements thay đổi).

### 13.2. Khởi chạy

| Cách chạy | Lệnh |
|---|---|
| Giao diện web (khuyến nghị) | Nhấp đúp `collect_dataset\start_web.bat` → trình duyệt mở `http://127.0.0.1:8120` |
| Chạy thử không cần camera | `collect_dataset\start_web.bat --demo` (cảnh nhiệt giả lập) |
| Mở cho điện thoại / máy khác trong LAN | `collect_dataset\start_web.bat --host 0.0.0.0` |
| Đổi cổng / không tự mở trình duyệt | `--port 9000`, `--no-browser` |
| Ứng dụng desktop PyQt6 (bản gốc) | Nhấp đúp `collect_dataset\run_desktop.bat` |
| Chạy thủ công | `cd collect_dataset` → `.venv\Scripts\activate` → `python -m uti120.web` |

Server tự kết nối lại khi rút/cắm camera, nên có thể mở trang web trước rồi mới cắm camera. Dừng server bằng **Ctrl+C** hoặc đóng cửa sổ dòng lệnh (phiên ghi đang chạy sẽ được đóng file an toàn trước khi thoát).

### 13.3. Giao diện xem & đo

- Ảnh nhiệt trực tiếp với 6 bảng màu (Iron, Rainbow, White Hot, Black Hot, Jet, Inferno) và chế độ **Mosaic** xem cả 6 bảng màu cùng lúc.
- Tâm ngắm + nhiệt độ tâm, điểm **nóng nhất / lạnh nhất**, thang màu, nhiệt độ tại con trỏ.
- Tối đa **10 điểm đo** (nhấp chuột), **vùng ROI** (kéo chuột) với nhiệt độ tâm / trung bình / max / min / ΔT.
- **Đường đẳng nhiệt** (tô vùng trên/dưới ngưỡng), **cảnh báo nhiệt độ** cao/thấp có âm thanh và độ trễ.
- **Biểu đồ nhiệt độ theo thời gian** (xuất CSV), hệ số phát xạ theo vật liệu, nhiệt độ môi trường, độ sáng/tương phản, lọc nhiễu, xoay/lật, giao diện sáng/tối, dùng được trên điện thoại.
- Phím tắt: nhấn **H** trong giao diện để xem đầy đủ.

### 13.4. Panel "Lưu dữ liệu"

Mọi thao tác lưu chạy **phía server**: đóng trình duyệt không làm dừng phiên ghi.

**Thư mục lưu** — mặc định `collect_dataset/outputs/`, đổi được bằng hộp thoại chọn thư mục (hoặc gõ đường dẫn, hỗ trợ thư mục có dấu tiếng Việt). Bên trong luôn có `photos/` và `videos/`. Có thể trỏ thẳng tới `data/thermal_collection/` của TATO nếu muốn gom chung dữ liệu.

**Chụp ảnh** (nút *Chụp* hoặc phím **C**), mỗi lần lưu:
- `IMG_<thời gian>_color.png` — ảnh màu, độ phân giải chọn từ 120×90 tới 1920×1440, có thể ghi thời gian/nhiệt độ/thang màu lên ảnh;
- `IMG_<thời gian>_temp.tiff` — **float32 °C ở độ phân giải gốc 120×90** (mỗi pixel là nhiệt độ thật, mở bằng ImageJ/Fiji, QGIS, MATLAB, Python);
- `IMG_<thời gian>_temp.csv` (tuỳ chọn) — ma trận nhiệt độ mở bằng Excel;
- `IMG_<thời gian>.json` — thời điểm chụp, thiết bị, toàn bộ cài đặt, nhiệt độ cảm biến.

**Quay** — 3 chế độ:

| Chế độ | Mô tả |
|---|---|
| **Thủ công** | Bấm *Bắt đầu ghi* → bấm *Dừng*. |
| **Hẹn giờ** | Bắt đầu ngay hoặc vào một thời điểm; kết thúc sau một khoảng thời gian hoặc vào một thời điểm. |
| **Chu kỳ** | Quay **ON** x phút → nghỉ **OFF** y phút → lặp N lần hoặc đến khi dừng. Tuỳ chọn hiệu chuẩn màn trập ngay trước mỗi lượt quay. |

Mỗi chế độ ghi được **video** hoặc **ảnh định kỳ (timelapse)**. Cấu hình chất lượng:
- **13 mức độ phân giải** 120×90 → 1920×1440, mỗi mức hiển thị **dung lượng ước tính GB/giờ** và cảnh báo nếu máy không mã hoá kịp FPS đã chọn;
- **Codec**: H.264 (MP4), MPEG-4 (MP4), MJPEG (AVI, chỉnh chất lượng), **FFV1 lossless** (MKV, không mất dữ liệu);
- **FPS** 1 → 25; làm mịn khi phóng to; ghi thời gian + nhiệt độ lên video;
- **Lưu nhiệt độ thô từng pixel** (`.raw`, không mất mát) — nên luôn bật khi thu dataset;
- **Chia file** mỗi 5–60 phút; chọn cách xử lý khi ảnh tạm dừng (lặp khung cuối để giữ đúng thời gian thực, hoặc chỉ ghi khung mới);
- **Chu kỳ hiệu chuẩn tự động**: 1 / 2 / 5 / 10 phút hoặc chỉ khi cảm biến trôi nhiệt.

Dung lượng **đo thực tế** với camera UTi120 ở 25 fps (chỉ phần video; file `.raw` thêm **~1,9 GB/giờ**):

| Độ phân giải | H.264 | MJPEG (q95) | FFV1 lossless | FFV1 lossless, không làm mịn |
|---|---|---|---|---|
| 120×90 (gốc) | 0,1 GB/h | 0,25 GB/h | 1,5 GB/h | 1,5 GB/h |
| 480×360 | 2 GB/h | 1,7 GB/h | 12 GB/h | 4,2 GB/h |
| 720×540 | 4,3 GB/h | 2,9 GB/h | 22 GB/h | 5,8 GB/h |
| 960×720 | 7,9 GB/h | 4,2 GB/h | 31–35 GB/h | 7,1 GB/h |
| 1440×1080 | 16 GB/h | 7,3 GB/h | 67 GB/h *(máy chỉ đạt ~20 fps)* | 9,7 GB/h |
| 1920×1440 | 32 GB/h | 11 GB/h | 105 GB/h *(~12 fps)* | 12 GB/h *(~20 fps)* |

> Cảm biến chỉ có **120×90 điểm ảnh**; các độ phân giải lớn hơn là phóng to để xem rõ, **không thêm thông tin**. Dữ liệu đầy đủ nhất của thiết bị nằm trong file `.raw` (khi quay) và TIFF °C (khi chụp). Mặc định: **FFV1 lossless 960×720, 25 fps + `.raw`** (~33 GB/giờ).

### 13.5. Cấu trúc dữ liệu đầu ra

```text
collect_dataset/outputs/                      # hoặc thư mục bạn chọn
├── photos/
│   ├── IMG_20261107_143512_123_color.png
│   ├── IMG_20261107_143512_123_temp.tiff     # float32 °C, 120x90
│   ├── IMG_20261107_143512_123.json
│   └── TL_20261107_150929_timer/             # phiên ảnh định kỳ (timelapse)
└── videos/
    └── REC_20261107_150915_sequence/         # một thư mục cho mỗi phiên ghi
        ├── NOTE.txt                          # mô tả dễ đọc: chế độ, giờ bắt đầu/kết thúc, cấu hình, cài đặt camera, danh sách đoạn
        ├── session.json                      # nội dung tương tự, dạng máy đọc
        ├── events.csv                        # hiệu chuẩn, đổi cài đặt, mất kết nối, chia file, khung bị bỏ...
        ├── seg001_20261107_150918.mkv        # video đoạn 1
        ├── seg001_20261107_150918_frames.csv # 1 dòng = 1 khung trong video
        ├── seg001_20261107_150918_temps.raw  # nhiệt độ từng pixel của từng khung
        └── seg002_...                        # đoạn tiếp theo (chu kỳ ON kế tiếp hoặc file được chia)
```

Tên file luôn chứa thời gian cục bộ tới mili-giây (`YYYYMMDD_HHMMSS_mmm`); thời gian trong CSV/JSON theo ISO 8601 có múi giờ.

**Các cột của `*_frames.csv`**: `frame_index`, `time_iso`, `unix_time` (thời điểm ghi khung), `camera_frame_time_iso` (thời điểm camera tạo khung), `camera_seq`, `is_new_frame` (0 = lặp lại khung trước), `calibrating` (1 = camera đang hiệu chuẩn), `width`, `height`, `center_c`, `max_c`, `min_c`, `mean_c`, `fpa_c`, `shutter_c`, `lens_c`, `range`.

**Định dạng `*_temps.raw`**: int16 little-endian, `nhiệt độ °C = giá trị / 50`, mỗi khung `height × width` giá trị, cùng hướng xoay/lật với video, số khung = số dòng của `*_frames.csv`. Đọc bằng Python:

```python
import numpy as np, pandas as pd

frames = pd.read_csv("seg001_20261107_150918_frames.csv")
h, w = int(frames.height[0]), int(frames.width[0])
temps = np.fromfile("seg001_20261107_150918_temps.raw", "<i2").reshape(-1, h, w) / 50.0   # (N, 90, 120) °C

clean = temps[(frames.is_new_frame == 1) & (frames.calibrating == 0)]                    # bỏ khung lặp / đang hiệu chuẩn
```

### 13.6. Hiệu chuẩn màn trập (hiện tượng "đứng hình")

Cảm biến nhiệt cần định kỳ đóng màn trập để hiệu chuẩn (mặc định mỗi 60 giây khi camera đã ấm). Trong ~**3 giây** đó ảnh đứng yên; giao diện hiện badge *"Đang hiệu chuẩn màn trập"*. Đây là đặc tính phần cứng, không phải lỗi:
- Khi quay, các khung trong lúc này được đánh dấu `is_new_frame = 0`, `calibrating = 1` trong `*_frames.csv` và ghi sự kiện vào `events.csv`, nên dễ lọc khi xử lý dataset.
- Có thể giãn chu kỳ (2 / 5 / 10 phút) trong thẻ *Camera* để giảm số lần đứng hình, đổi lại sai số nhiệt độ có thể tăng nhẹ giữa hai lần hiệu chuẩn.
- Ở chế độ **Chu kỳ**, bật *"Hiệu chuẩn trước mỗi lượt quay"* để mỗi đoạn bắt đầu với hiệu chuẩn mới.

### 13.7. Khuyến nghị khi quay dataset dài

- Luôn bật **Lưu dữ liệu nhiệt độ thô (.raw)**; dùng video để xem/gán nhãn, dùng `.raw` để huấn luyện/phân tích.
- Bật **Chia file** (mặc định 10 phút) để một sự cố không làm hỏng cả phiên; ưu tiên MKV/AVI hơn MP4 nếu máy có thể bị tắt đột ngột.
- Kiểm tra dòng ước tính dung lượng và **số giờ ổ đĩa còn chạy được** trước khi bấm ghi. Phiên ghi tự dừng an toàn khi ổ đĩa còn dưới 1 GB.
- Chọn mức độ phân giải/codec không có cảnh báo "máy chỉ đạt ~N fps"; nếu thấy dòng *BỎ khung* hoặc hàng đợi tăng, giảm độ phân giải, FPS hoặc chuyển sang H.264. Tránh chạy song song các tác vụ nặng CPU (ví dụ huấn luyện mô hình) trên cùng máy khi quay FFV1 độ phân giải cao.
- Máy tính không vào chế độ ngủ trong khi có phiên ghi; nên cắm sạc và tắt cập nhật tự khởi động lại của Windows khi quay qua đêm.
- Cắm camera trực tiếp vào máy (không qua hub).

### 13.8. Xử lý sự cố

| Hiện tượng | Cách xử lý |
|---|---|
| Trang web báo *"Đang tìm camera"* | Kiểm tra driver WinUSB (Zadig), cắm thẳng vào máy, thử lật đầu USB-C, tắt app desktop / script khác đang dùng camera. |
| `start_web.bat` báo không tìm thấy Python | Cài Python ≥ 3.10 từ python.org (tick *Add python.exe to PATH*) hoặc đồng ý cài qua winget. |
| Cài thư viện thất bại | Kiểm tra mạng rồi chạy lại; có thể xoá `collect_dataset\.venv` để cài lại từ đầu. |
| Cổng 8120 bận | Server tự chọn cổng trống kế tiếp và in ra địa chỉ mới. |
| Dòng *BỎ khung* khi đang quay | Máy mã hoá không kịp — giảm độ phân giải/FPS, tắt làm mịn, hoặc chọn H.264. |

Tài liệu kỹ thuật của driver/giao thức USB: [`collect_dataset/docs/`](collect_dataset/docs/) và [`collect_dataset/README.md`](collect_dataset/README.md).




.