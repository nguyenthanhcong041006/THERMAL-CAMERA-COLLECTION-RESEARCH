"""
Standalone Hardware Telemetry Recorder for Training Machines.
Can run independently on any training machine (local or remote GPU server)
to record 1Hz on-chip metrics (GPU temp, power, clocks, CPU, throttling).
Compliant with TATO v2 Section 9.
"""
import os
import sys
import time
from datetime import datetime

# Ensure repository root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.telemetry.logger import EnhancedTelemetryLogger


def main():
    print("=" * 65)
    print("   TATO Hardware Telemetry Recorder v2 (1Hz Standalone Daemon)")
    print("=" * 65)

    timestamp_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join("outputs", "telemetry")
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, f"telemetry_{timestamp_tag}.csv")

    logger = EnhancedTelemetryLogger(interval=1.0)
    logger.start()

    print(f"[*] Telemetry Daemon active (1Hz sampling).")
    print(f"[*] Target file: {out_file}")
    print(f"[*] Nguon GPU: {logger.gpu_source} | CPU: {logger.cpu_source}")
    print("-" * 65)
    print(" Dang ghi telemetry... (Nhan Enter hoac Ctrl+C de DUNG va LUU)")
    print("-" * 65)

    try:
        while True:
            # Show live stats in 1-line update
            time.sleep(2.0)
            window = logger.get_recent_window(seconds=2.0)
            if window:
                latest = window[-1]
                gpu_t = latest.get("gpu_temp_current_c", "N/A")
                pwr = latest.get("gpu_power_w", "N/A")
                clk = latest.get("gpu_clock_mhz", "N/A")
                util = latest.get("gpu_util", 0.0)
                cpu_t = latest.get("cpu_temp_current_c", "N/A")
                thr = latest.get("gpu_throttled", 0)

                status_thr = " [THROTTLED!]" if thr else ""
                print(f"\r  [Live] GPU: {gpu_t}°C | {pwr}W | {clk}MHz | Util: {util*100:.1f}% | CPU: {cpu_t}°C{status_thr}   ", end="", flush=True)

    except (KeyboardInterrupt, SystemExit):
        pass

    print("\n\n[*] Dang dung va dong goi file...")
    df = logger.stop(path=out_file)
    print(f"[+] Da luu thanh cong {len(df)} ban ghi vao: {out_file}")


if __name__ == "__main__":
    main()
