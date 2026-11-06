# Hướng Dẫn Kỹ Thuật Dành Cho TATO Core Researcher & Optimizer Developer
> **Dự án:** TATO v2 (Thermal-Aware Adaptive Training Optimizer for ENT Classification)  
> **Dành cho:** Nhà nghiên cứu / Kỹ sư phụ trách thuật toán TATO, mô hình hóa nhiệt-năng lượng, bài toán tối ưu có ràng buộc và xuất bản khoa học.

---

## 1. Vai Trò & Vị Trí Trong Dự Án

Trong mô hình làm việc nhóm, bạn là **Trung tâm Thuật toán & Tối ưu hóa (Optimization & ML Brain)**. Bạn không phải trực tiếp ngồi đo máy hay nạp từng ảnh nội soi; thay vào đó bạn tiếp nhận dữ liệu profiling đã đóng gói từ team để:
1. Xây dựng và tinh chỉnh bộ mô hình surrogate dự báo năng lượng, thời gian, rủi ro nhiệt.
2. Giải bài toán quy hoạch tối ưu hóa có ràng buộc:
   $$\min_{c \in \mathcal{C}} \widehat{E}_{target}(c, s_0, h, d) \quad \text{s.t.} \quad \widehat{P}(Q \ge Q^*) \ge P_{\min}, \; \widehat{R} \le R_{\max}, \; \widehat{T}_{\max} \le T_{\text{safe}}$$
3. Phát triển cơ chế điều phối thích ứng (Adaptive controller) bảo toàn effective batch size.
4. Đánh giá đối chứng với các Baselines, tiến hành Ablation Study và xuất đồ thị nghiên cứu phục vụ viết bài báo.

---

## 2. Bản Đồ Thư Mục & Mã Nguồn TATO

```text
tato_thermal_research/
│
├── 📂 data/processed/                # Điểm tiếp nhận dữ liệu từ Team
│   └── static_profiling_dataset.csv  # File dataset profiling 48 runs chia GroupKFold
│
├── 📂 configs/
│   └── candidate_matrix.json         # Định nghĩa không gian tìm kiếm cấu hình (C01 - C08)
│
├── 📂 src/
│   ├── 🧠 predictors/
│   │   ├── static_predictors.py      # StaticPredictorSuite: 5 mô hình surrogate (RF, LGBM, Ridge, GPR)
│   │   ├── online_predictors.py      # OnlinePredictorSuite: Dự báo chi phí còn lại & rủi ro nhiệt từng epoch
│   │   └── virtual_sensor.py         # VirtualSurfaceThermalSensor: Ước lượng nhiệt độ vỏ máy
│   ├── 🎯 optimizer/
│   │   ├── constraints.py            # Feasibility Filter: Kiểm tra ràng buộc an toàn & chất lượng
│   │   └── selector.py               # Constrained Selector: Tối ưu min E / min T, xuất JSON START_TRAINING
│   ├── 🛡️ features/
│   │   ├── validator.py              # Anti-Leakage Guard: Chặn rò rỉ biến runtime vào thời điểm t=0
│   │   └── static_features.py        # Trích xuất 27 đặc trưng chuẩn hóa tại t=0
│   └── 📊 evaluation/
│       ├── baselines.py              # Các chiến lược đối chứng: Default C04, Random Search, Threshold Rule
│       ├── metrics.py                # Công thức tính % tiết kiệm năng lượng, thời gian, success rate
│       └── overhead.py               # Đo lường chi phí suy luận (Latency) và CPU overhead
│
├── 📂 scripts/
│   ├── train_static_predictors.py    # Huấn luyện 5-fold CV các mô hình surrogate
│   ├── train_online_predictors.py    # Huấn luyện mô hình quan sát trực tuyến
│   ├── run_tato_static.py            # CLI chạy bộ chọn tĩnh TATO và xuất JSON quyết định
│   ├── run_tato_adaptive.py          # Mô phỏng điều phối thích ứng (giảm micro-batch)
│   ├── evaluate_results.py           # So sánh TATO vs Baselines & Ablation Study
│   ├── visualize_results.py          # Sinh Dashboard tương tác HTML
│   └── plot_paper_figures.py         # Xuất 5 hình vẽ 300 DPI PNG & PDF cho bài báo
│
└── 📂 outputs/
    ├── 📦 models/                    # Checkpoint mô hình TATO (.joblib)
    └── 📑 reports/                   # Kết quả số liệu, báo cáo chi phí và đồ thị
        ├── figures/                  # 5 hình vẽ chuẩn IEEE/ACM (PNG & PDF)
        ├── static_predictor_cv_metrics.csv
        ├── baseline_comparison.csv
        ├── ablation_study.csv
        └── dashboard.html
```

---

## 3. Quy Trình Vận Hành Dành Riêng Cho Bạn

### Bước 1: Huấn luyện Bộ Dự Báo Surrogate TATO
```powershell
python scripts/train_static_predictors.py --best_model rf
```
- Tự động chạy 5-Fold Cross Validation theo `run_id` trên file `data/processed/static_profiling_dataset.csv`.
- So sánh hiệu năng giữa Random Forest, Constrained LightGBM, Ridge Regression và Gaussian Process.
- Báo cáo kết quả lưu tại: `outputs/reports/static_predictor_cv_metrics.csv`.
- Mô hình tối ưu được xuất ra tại: `outputs/models/static_predictor_suite.joblib`.

### Bước 2: Chạy Thử Nghiệm Bộ Ra Quyết Định Cấu Hình (Selector)
```powershell
# Chế độ ưu tiên tiết kiệm năng lượng:
python scripts/run_tato_static.py --mode energy

# Chế độ ưu tiên tiết kiệm thời gian:
python scripts/run_tato_static.py --mode time

# Chạy với file yêu cầu tùy biến:
python scripts/run_tato_static.py --request_file path/to/my_request.json --output_file outputs/decision.json
```
- Định dạng JSON trả về tuân thủ nghiêm ngặt Mục 3.2 của đặc tả TATO v2:
  - Có cấu hình hợp lệ: `decision: "START_TRAINING"` kèm `selected_configuration` và lý do `decision_reason`.
  - Không có cấu hình hợp lệ: `decision: "NO_FEASIBLE_CONFIGURATION"` kèm danh sách từ chối chi tiết và khuyến nghị an toàn (không âm thầm hạ $Q^*$ hay $T_{\text{safe}}$).

### Bước 3: Huấn Luyện Bộ Điều Phối Thích Ứng (Adaptive Controller)
```powershell
python scripts/train_online_predictors.py
python scripts/run_tato_adaptive.py
```
- Kiểm chứng phản ứng an toàn nhiệt trong run: Khi phát hiện nguy cơ quá nhiệt hoặc throttling, kích hoạt hành động `REDUCE_LOAD`:
  $$\text{effective\_batch} = \text{micro\_batch} \times \text{accumulation\_steps}$$
  (Ví dụ: giảm micro-batch từ 64 xuống 32, đồng thời tăng accumulation steps từ 1 lên 2 để giảm nhiệt đỉnh mà không làm đổi optimizer batch size).

### Bước 4: Đánh Giá Đối Chuẩn Toàn Diện (Benchmark & Ablation Study)
```powershell
python scripts/evaluate_results.py
```
- So sánh định lượng TATO với các chiến lược đối chứng:
  1. *Default Configuration*: Cố định C04 (EfficientNet-B0, Batch 32, AMP).
  2. *Random Search*: Chọn ngẫu nhiên trong không gian tìm kiếm.
  3. *Temperature Threshold Rule*: Rule cứng hạ batch khi nhiệt vượt 75°C.
- Xuất số liệu vào `outputs/reports/baseline_comparison.csv` và `outputs/reports/ablation_study.csv`.

### Bước 5: Tạo Dashboard & Xuất Đồ Thị Chuẩn Xuất Bản Bài Báo
```powershell
python scripts/visualize_results.py
python scripts/plot_paper_figures.py
```
- **Dashboard HTML:** Mở file `outputs/reports/dashboard.html` trong trình duyệt để trình bày tương tác.
- **5 Đồ thị Nghiên cứu Chất lượng Cao (300 DPI PNG & Vector PDF):**
  - `fig1_pareto_frontier`: Đường cong Pareto Năng lượng vs Thời gian.
  - `fig2_thermal_trajectory`: Diễn biến nhiệt độ GPU/CPU, công suất và throttling.
  - `fig3_surrogate_accuracy`: Tương quan Dự báo vs Thực tế (Predicted vs Actual).
  - `fig4_feature_importance`: Biểu đồ xếp hạng tầm quan trọng đặc trưng (Feature Importance).
  - `fig5_ablation_comparison`: Định lượng tác động của các nhóm đặc trưng nhiệt.

---

## 4. Bộ Kiểm Thử Tự Động (TATO Test Suite)

Trước khi nghiệm thu bất kỳ thay đổi nào trong thuật toán, chạy bộ kiểm thử toàn diện:
```powershell
pytest -v
```
Toàn bộ 17 tests bao gồm:
- `test_anti_leakage.py`: Đảm bảo 100% không rò rỉ dữ liệu in-run vào $t=0$.
- `test_selector.py`: Kiểm tra tính chính xác của thuật toán lọc và tối ưu hóa có ràng buộc.
- `test_virtual_sensor.py`: Kiểm tra mô hình cảm biến ảo nhiệt độ bề mặt.
- `test_dataset_paths.py`: Kiểm tra tính toàn vẹn của relative paths trong toàn bộ pipeline.

