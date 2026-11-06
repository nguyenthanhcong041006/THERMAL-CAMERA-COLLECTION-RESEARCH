# Hướng Dẫn Thu Thập Dữ Liệu Dành Cho Team Huấn Luyện & Profiling ENT
> **Dự án:** TATO v2 (Thermal-Aware Adaptive Training Optimizer for ENT Classification)  
> **Dành cho:** Thành viên phụ trách huấn luyện các mô hình ENT, ghi nhận Telemetry và Thu thập dữ liệu Profiling.

---

## 1. Bản Đồ Thư Mục Làm Việc (Workspace Layout)

| Phân vùng | Thư mục | Mô tả & Trách nhiệm của Team |
|---|---|---|
| **Dữ liệu đầu vào** | `data/raw/` | Chứa toàn bộ ảnh nội soi Tai Mũi Họng gốc (ảnh thực tế). |
| **Manifests** | `data/manifests/` | Lưu file CSV phân chia tập dữ liệu (`train`, `val`). **Bắt buộc dùng relative path**. |
| **Dữ liệu Camera nhiệt** | `data/thermal_collection/` | Ảnh nhiệt PNG, TIFF và file log stream nhiệt độ bề mặt vỏ máy. |
| **Log Profiling thô** | `outputs/profiling/runs/` | Chứa `telemetry.csv` (1Hz) và `history.csv` từng epoch của mỗi run. |
| **Chỉ mục Profiling** | `outputs/profiling/profiling_index.csv` | Bảng tổng hợp siêu dữ liệu của toàn bộ các lần chạy profiling. |
| **Lịch sử Train Models** | `outputs/reports/training_histories/` | File CSV lịch sử huấn luyện (`<Model>_history.csv`) khi train độc lập. |
| **Trọng số Checkpoints** | `outputs/checkpoints/` | Tệp trọng số mô hình tốt nhất (`<Model>_best.pth`). |
| **Dataset hoàn thiện** | `data/processed/static_profiling_dataset.csv` | **Sản phẩm bàn giao cốt lõi** để team thuật toán huấn luyện TATO. |

---

## 2. Quy Chuẩn Đặt Ảnh & Chuẩn Bị Dataset ENT

### Cách 1: Phân loại theo thư mục nhãn bệnh (Khuyên dùng)
Tạo thư mục con trong `data/raw/` tương ứng với từng mặt bệnh:
```text
data/raw/ent_clinical_data/
├── viem_tai_giua/
│   ├── img_001.jpg
│   └── img_002.jpg
├── polyp_thanh_quan/
│   ├── img_003.jpg
│   └── img_004.jpg
└── viem_amidan/
    ├── img_005.jpg
    └── img_006.jpg
```
*Hệ thống sẽ tự động quét, gán nhãn và chia tập Train/Val (80/20) chuẩn xác.*

### Cách 2: Dùng file Manifest CSV
Đặt file CSV vào `data/manifests/ent_manifest_v1.csv` với các cột **bắt buộc dùng Relative Path**:
```csv
image_path,label,class_name,split
data/raw/ent_clinical_data/viem_tai_giua/img_001.jpg,0,viem_tai_giua,train
data/raw/ent_clinical_data/viem_tai_giua/img_002.jpg,0,viem_tai_giua,val
```
> [!IMPORTANT]
> **Tuyệt đối không lưu Absolute Path** (như `C:\Users\...`). Tất cả đường dẫn ảnh phải tương đối so với thư mục gốc của repository.

---

## 3. Các Lệnh Thực Thi Thu Thập Dữ Liệu (CLI Cheat Sheet)

### 3.1. Chạy Profiling Đầy Đủ (Ma trận C01 - C08 x 3 Trạng thái nhiệt)
Đây là nhiệm vụ chính để thu thập dữ liệu huấn luyện bộ surrogate cho TATO:
```powershell
python scripts/run_profiling.py --data_dir data/raw/ent_clinical_data --pre_run_duration_s 60 --max_epochs 15
```
- Tùy chọn `--pre_run_duration_s 60`: Ghi nhận 60 giây nhiệt độ ban đầu trước khi bắt đầu tính toán.
- Kết quả từng lần chạy tự động lưu vào `outputs/profiling/runs/RUN_xxxx/`.

### 3.2. Huấn luyện So sánh Benchmark Các Kiến trúc Mô hình
Huấn luyện tuần tự 4 backbone đại diện (`MobileNetV3-Small`, `EfficientNet-B0`, `ResNet-18`, `ResNet-50`):
```powershell
python scripts/train_model.py --train_all --data_dir data/raw/ent_clinical_data --epochs 10 --batch_size 32
```
- Bảng tổng kết chi phí năng lượng và chất lượng mô hình sẽ xuất tại:
  `outputs/reports/models_benchmark_summary.csv`

### 3.3. Huấn luyện 1 Mô hình Đơn lẻ
```powershell
# Xem danh sách 9 models hỗ trợ
python scripts/train_model.py --list_models

# Huấn luyện mô hình mong muốn
python scripts/train_model.py --model EfficientNet-B0 --data_dir data/raw/ent_clinical_data --epochs 10 --batch_size 32
```

### 3.4. Thu thập Dữ liệu Nhiệt bằng Camera UNI-T UTi120 (Nếu có thiết bị)
Mở một cửa sổ terminal riêng để ghi luồng nhiệt vỏ máy trong lúc train:
```powershell
python scripts/collect_thermal_data.py --mode continuous --duration 600.0 --interval 1.0
```
- Nhật ký nhiệt độ lưu tại `data/thermal_collection/logs/thermal_stream_*.csv`.

---

## 4. Bàn Giao Dữ Liệu Cho Team Thuật Toán (ETL Step)

Sau khi hoàn thành việc chạy profiling, team chỉ cần chạy script đóng gói:
```powershell
python scripts/build_dataset.py --input_dir outputs/profiling --output_path data/processed/static_profiling_dataset.csv
```
Script này tự động:
1. Tổng hợp toàn bộ `telemetry.csv` và `history.csv` từ tất cả các runs.
2. Kiểm tra chặn 100% rò rỉ dữ liệu (Anti-Leakage Validator).
3. Chia 5-fold cross-validation theo `run_id` (`GroupKFold`).
4. Xuất file `data/processed/static_profiling_dataset.csv`.

---

## 5. Xử Lý Các Sự Cố Thường Gặp (Troubleshooting)

1. **Card đồ họa bị tràn bộ nhớ (CUDA Out of Memory):**
   - Giảm `--batch_size` xuống (ví dụ: từ 64 xuống 32 hoặc 16) hoặc bật Mixed Precision `--precision AMP`.
2. **PyTorch DataLoader trên Windows bị chậm / đứng:**
   - Đặt `--workers 0` hoặc `--workers 2`. Hệ thống đã tự động kích hoạt `persistent_workers=True`.
3. **Camera nhiệt UTi120 báo "Device Status: NOT DETECTED":**
   - Kiểm tra driver WinUSB đã được gắn vào VID `5656` / PID `1201` qua Zadig.
   - Nếu chưa cắm camera, hệ thống tự động bật chế độ giả lập (Mock Thermal Synthesizer) để không làm gián đoạn thử nghiệm.

