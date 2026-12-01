"""
TATO Standalone Telemetry Logger for Remote / Dedicated Training Machines.
Self-contained single-file script: works on Windows and Linux (Ubuntu / Debian).
Captures 1Hz GPU power (W), core temp, SM clocks, utilization, and throttling flags.
Zero project dependencies: requires only python and nvidia-ml-py (or pynvml).
"""
import os
import sys
import time
import csv
from datetime import datetime, timezone

# Check NVML availability
HAS_NVML = False
try:
    import pynvml
    pynvml.nvmlInit()
    HAS_NVML = True
except Exception:
    try:
        import nvidia_ml_py as pynvml
        pynvml.nvmlInit()
        HAS_NVML = True
    except Exception:
        pass

# Check psutil availability
try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False


def get_gpu_sample(handle):
    """Samples instantaneous metrics from NVIDIA GPU."""
    if not HAS_NVML or handle is None:
        return {}

    now = time.time()
    data = {
        "timestamp": now,
        "time_iso": datetime.now(timezone.utc).isoformat()
    }

    # GPU Temp
    try:
        data["gpu_temp_current_c"] = float(pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU))
    except Exception:
        data["gpu_temp_current_c"] = None

    # GPU Power
    try:
        data["gpu_power_w"] = float(pynvml.nvmlDeviceGetPowerUsage(handle)) / 1000.0
    except Exception:
        data["gpu_power_w"] = None

    # GPU Clocks
    try:
        data["gpu_clock_mhz"] = float(pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM))
    except Exception:
        data["gpu_clock_mhz"] = None

    try:
        data["gpu_mem_clock_mhz"] = float(pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_MEM))
    except Exception:
        data["gpu_mem_clock_mhz"] = None

    # GPU Util
    try:
        rates = pynvml.nvmlDeviceGetUtilizationRates(handle)
        data["gpu_util"] = rates.gpu / 100.0
        data["gpu_mem_util"] = rates.memory / 100.0
    except Exception:
        data["gpu_util"] = None
        data["gpu_mem_util"] = None

    # Memory
    try:
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        data["gpu_mem_used_gb"] = round(mem.used / (1024 ** 3), 3)
        data["gpu_mem_total_gb"] = round(mem.total / (1024 ** 3), 3)
    except Exception:
        data["gpu_mem_used_gb"] = None
        data["gpu_mem_total_gb"] = None

    # Throttle reasons
    try:
        reasons = pynvml.nvmlDeviceGetCurrentClocksThrottleReasons(handle)
        # HW slowdown bitmask: 0x40, SW slowdown: 0x20
        data["gpu_throttled"] = int(bool(reasons & (0x40 | 0x20)))
        data["gpu_throttle_bitmask"] = int(reasons)
    except Exception:
        data["gpu_throttled"] = 0
        data["gpu_throttle_bitmask"] = 0

    return data


def main():
    import argparse
    import json

    parser = argparse.ArgumentParser(description="TATO Standalone Telemetry Logger (1Hz)")
    parser.add_argument("--model", type=str, default="ResNet-18", help="AI model architecture (e.g. ResNet-18, MobileNetV3-Small)")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size (e.g. 16, 32, 64)")
    parser.add_argument("--precision", type=str, default="AMP", help="Precision mode: FP32 or AMP")
    parser.add_argument("--tag", type=str, default="", help="Run tag (e.g. RUN_001)")
    args = parser.parse_args()

    print("=" * 65)
    print("   TATO Standalone Hardware Telemetry Logger (1Hz)")
    print("=" * 65)
    if args.model:
        print(f"[*] Model config: {args.model} | Batch: {args.batch_size} | Precision: {args.precision}")

    handle = None
    if HAS_NVML:
        try:
            device_count = pynvml.nvmlDeviceGetCount()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8")
            print(f"[+] GPU detected: {name} ({device_count} device(s))")
        except Exception as e:
            print(f"[!] Failed to acquire GPU handle: {e}")
    else:
        print("[!] Warning: NVML/pynvml library not found.")
        print("    Install it with: pip install nvidia-ml-py psutil")

    tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_file = f"telemetry_{tag}.csv"
    print(f"[*] Output CSV path: {os.path.abspath(out_file)}")
    print("-" * 65)
    print(" RECORDING TELEMETRY... (Press Ctrl+C in this window to STOP)")
    print("-" * 65)

    fieldnames = [
        "timestamp", "time_iso", "gpu_temp_current_c", "gpu_power_w",
        "gpu_clock_mhz", "gpu_mem_clock_mhz", "gpu_util", "gpu_mem_util",
        "gpu_mem_used_gb", "gpu_mem_total_gb", "gpu_throttled", "gpu_throttle_bitmask",
        "cpu_temp_current_c", "cpu_util", "ram_used_gb"
    ]

    with open(out_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        try:
            while True:
                loop_t0 = time.time()
                sample = get_gpu_sample(handle)

                # CPU / RAM
                if HAS_PSUTIL:
                    sample["cpu_util"] = round(psutil.cpu_percent(interval=None) / 100.0, 3)
                    sample["ram_used_gb"] = round(psutil.virtual_memory().used / (1024 ** 3), 2)
                    sample["cpu_temp_current_c"] = None
                else:
                    sample["cpu_util"] = None
                    sample["ram_used_gb"] = None
                    sample["cpu_temp_current_c"] = None

                writer.writerow(sample)
                f.flush()

                # Live terminal update
                gpu_t = sample.get("gpu_temp_current_c") or "--"
                pwr = sample.get("gpu_power_w") or "--"
                clk = sample.get("gpu_clock_mhz") or "--"
                util = f"{sample.get('gpu_util', 0) * 100:.0f}%" if sample.get("gpu_util") is not None else "--"
                thr = " [THROTTLED!]" if sample.get("gpu_throttled") else ""

                print(f"\r  [Live] GPU: {gpu_t}C | {pwr}W | {clk}MHz | Util: {util}{thr}   ", end="", flush=True)

                elapsed = time.time() - loop_t0
                time.sleep(max(0.01, 1.0 - elapsed))

        except (KeyboardInterrupt, SystemExit):
            pass

    print(f"\n\n[+] Telemetry saved to: {out_file}")

    # Save companion model info JSON
    info_file = f"telemetry_{tag}_info.json"
    run_meta = {
        "run_tag": args.tag or f"RUN_{tag}",
        "telemetry_file": out_file,
        "backbone": args.model,
        "batch_size": args.batch_size,
        "precision": args.precision,
        "target_reached": None,
        "best_macro_f1": None,
        "time_to_target_s": None,
        "notes": "Optionally fill in final F1/Target metrics after training"
    }
    with open(info_file, "w", encoding="utf-8") as f:
        json.dump(run_meta, f, indent=2, ensure_ascii=False)
    print(f"[+] Run metadata JSON saved to: {info_file}")


if __name__ == "__main__":
    main()
