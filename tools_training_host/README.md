# TATO Utilities for Linux Training Hosts

This directory contains all standalone files needed on a Linux deep learning training node. Copy this folder directly to your training machine.

---

### 1. Files Included
1. `train_linux_host.sh`: Main launcher script showing an interactive menu for the 4 ENT classification backbones (`ResNet-50`, `Swin-T`, `MobileNetV2`, `DenseNet-121`).
2. `run_train_with_telemetry.py`: Starts the background 1Hz telemetry logger when training begins and shuts it down cleanly as soon as training finishes.
3. `telemetry_logger_standalone.py`: Records GPU power (W), core temperature (°C), SM/memory clocks (MHz), GPU/VRAM utilization (%), and throttling flags at 1Hz.
4. `requirements.txt`: Lightweight Python dependencies (`nvidia-ml-py`, `psutil`).

---

### 2. One-Time Setup on Linux
Open a terminal on your training host and run:
```bash
pip install -r requirements.txt
chmod +x train_linux_host.sh
```

---

### 3. Usage
Copy these files into the **same directory as your training script** (e.g. `train.py`), then run:
```bash
./train_linux_host.sh
```
An interactive menu will appear:
- Enter `1`: Run **ResNet-50**
- Enter `2`: Run **Swin-T**
- Enter `3`: Run **MobileNetV2**
- Enter `4`: Run **DenseNet-121**

*(Or launch directly: `./train_linux_host.sh 1`)*

---

### 4. Output Files
Once training completes, the wrapper automatically saves two files:
- `telemetry_<YYYYMMDD_HHMMSS>.csv`: 1Hz GPU/CPU temperature, power draw (W), clocks, and throttling log.
- `telemetry_<YYYYMMDD_HHMMSS>_info.json`: Metadata recording the model backbone, batch size, and precision (can optionally be annotated with final F1/time metrics).
