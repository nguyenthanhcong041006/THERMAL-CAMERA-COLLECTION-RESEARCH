"""
Thermal Data Collection Script for UNI-T UTi120 Camera.
Captures snapshots, radiometric float32 TIFFs, visual thermal PNGs,
and continuous thermal stream logs for TATO v2 profiling.
"""
import os
import sys

# Ensure repository root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import time
import argparse
import pandas as pd
from datetime import datetime

from src.thermal_cam import ThermalCollector, UTi120Camera


def run_info():
    """Scans USB bus for UTi120 thermal cameras."""
    print("=" * 60)
    print("       UNI-T UTi120 USB Camera Diagnostic Info")
    print("=" * 60)
    cam = UTi120Camera()
    connected = cam.find_and_connect()
    if connected:
        print("[+] Device Status: CONNECTED")
        info = cam.get_device_info()
        for k, v in info.items():
            print(f"    - {k}: {v}")
    else:
        print("[-] Device Status: NOT DETECTED")
        print("    Tips:")
        print("    1. Plug in the UTi120 USB-C camera directly.")
        print("    2. On Windows, ensure WinUSB driver is bound to VID 5656 / PID 1201 via Zadig.")
        print("    3. If running headless/mock, ThermalCollector will generate synthetic frames.")


def run_snapshot(collector: ThermalCollector, output_dir: str, count: int, interval_s: float):
    """Captures N snapshots with metadata logging."""
    manifest_log_path = "data/thermal_collection/logs/captures_manifest.csv"
    os.makedirs(os.path.dirname(manifest_log_path), exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    records = []
    print(f"\n[*] Starting snapshot capture: {count} frames (interval: {interval_s:.1f}s)...")
    print(f"[*] Target Directory: {output_dir}")

    for i in range(1, count + 1):
        res = collector.save_capture(
            output_dir=output_dir,
            filename_prefix=f"uti120_frame_{i:04d}",
            save_tiff=True,
            save_png=True
        )
        records.append(res)
        source = "HARDWARE CAMERA" if not res.get("is_mock") else "MOCK SYNTHESIZER"
        print(f"  [{i}/{count}] Max: {res['max_temp']}°C | Min: {res['min_temp']}°C | "
              f"Center: {res['center_temp']}°C | Source: {source} | PNG: {os.path.basename(res.get('png_path', ''))}")

        if i < count:
            time.sleep(interval_s)

    # Append to master manifest
    new_df = pd.DataFrame(records)
    if os.path.exists(manifest_log_path):
        old_df = pd.read_csv(manifest_log_path)
        combined_df = pd.concat([old_df, new_df], ignore_index=True)
    else:
        combined_df = new_df

    combined_df.to_csv(manifest_log_path, index=False)
    print(f"\n[+] Snapshots completed. Metadata appended to: {manifest_log_path}")


def run_continuous(collector: ThermalCollector, output_dir: str, duration_s: float, interval_s: float):
    """Logs continuous thermal stream over time."""
    timestamp_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = f"data/thermal_collection/logs/thermal_stream_{timestamp_tag}.csv"
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n[*] Starting continuous thermal stream logging for {duration_s:.1f}s (interval: {interval_s:.1f}s)...")
    print(f"[*] Stream log CSV: {log_file}")

    records = []
    start_t = time.time()
    idx = 1

    try:
        while (time.time() - start_t) < duration_s:
            loop_t0 = time.time()
            res = collector.save_capture(
                output_dir=output_dir,
                filename_prefix=f"stream_f{idx:05d}",
                save_tiff=True,
                save_png=True
            )
            records.append(res)
            print(f"  [Time: {time.time() - start_t:5.1f}s | Frame {idx:04d}] "
                  f"Max: {res['max_temp']}°C | Center: {res['center_temp']}°C | Min: {res['min_temp']}°C")

            pd.DataFrame(records).to_csv(log_file, index=False)
            idx += 1

            elapsed = time.time() - loop_t0
            sleep_time = max(0.01, interval_s - elapsed)
            time.sleep(sleep_time)

    except KeyboardInterrupt:
        print("\n[!] Stream logging stopped by user.")

    print(f"\n[+] Stream recording finished. Total frames saved: {len(records)}")
    print(f"[+] Output CSV: {log_file}")


def main():
    parser = argparse.ArgumentParser(description="UNI-T UTi120 Thermal Data Collector")
    parser.add_argument("--mode", type=str, default="snapshot", choices=["snapshot", "continuous", "info"], help="Capture mode")
    parser.add_argument("--output_dir", type=str, default="data/thermal_collection/captures", help="Directory to save PNG/TIFF frames")
    parser.add_argument("--count", type=int, default=3, help="Number of snapshots to take in snapshot mode")
    parser.add_argument("--interval", type=float, default=1.0, help="Interval in seconds between frames")
    parser.add_argument("--duration", type=float, default=30.0, help="Total seconds for continuous stream mode")
    parser.add_argument("--palette", type=int, default=0, choices=[0, 1, 2, 3, 4, 5], help="Color palette: 0=Iron, 1=Rainbow, 2=WhiteHot, 3=BlackHot, 4=Jet, 5=Inferno")
    parser.add_argument("--emissivity", type=float, default=0.95, help="Surface emissivity (0.01 - 1.00)")
    args = parser.parse_args()

    if args.mode == "info":
        run_info()
        return

    collector = ThermalCollector(
        auto_connect=True,
        palette_idx=args.palette,
        emissivity=args.emissivity
    )

    if args.mode == "snapshot":
        run_snapshot(collector, args.output_dir, args.count, args.interval)
    elif args.mode == "continuous":
        run_continuous(collector, args.output_dir, args.duration, args.interval)


if __name__ == "__main__":
    main()

