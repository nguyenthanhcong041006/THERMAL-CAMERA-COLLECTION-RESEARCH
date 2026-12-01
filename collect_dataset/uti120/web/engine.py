"""Qt-free camera acquisition engine used by the web server.

Mirrors the acquisition loop of ``uti120.camera_thread.CameraThread`` but runs
on a plain ``threading.Thread`` and hands frames to registered listeners
instead of emitting Qt signals. It also keeps retrying when the camera is not
plugged in, so the web page can be opened before the camera is connected.
"""

from __future__ import annotations

import json
import logging
import queue
import struct
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from ..constants import (
    STATUS_IDLE, STATUS_IMAGE_UPLOAD, RECONNECT_FAIL_THRESHOLD,
    DEFAULT_EMISSIVITY, DEFAULT_AMBIENT_TEMP, DEFAULT_PALETTE_IDX,
    DEFAULT_CONTRAST, DEFAULT_TFF_STD, TEMP_MARGIN, default_save_dir,
    FRAME_SIZE, FRAME_WIDTH, FRAME_HEIGHT, FRAME_PIXELS, PIXEL_OFFSET,
)
from ..palettes import PALETTES
from ..processor import FrameProcessor
from ..shutter_handler import ShutterHandler

__all__ = ["CameraEngine", "Snapshot", "TEMP_SCALE"]

logger = logging.getLogger(__name__)

# Temperatures are sent to the browser as int16 = round(°C * TEMP_SCALE)
TEMP_SCALE = 50.0
RETRY_DELAY_S = 3.0
DEMO_FPS = 25.0

DEFAULT_SETTINGS: dict[str, Any] = {
    "emissivity": DEFAULT_EMISSIVITY,
    "ambient_temp": DEFAULT_AMBIENT_TEMP,
    "brightness": 0,
    "contrast": DEFAULT_CONTRAST,
    "flip": False,
    "rotation": 0,
    "lock_range": False,
    "tff_std": DEFAULT_TFF_STD,
    "palette": DEFAULT_PALETTE_IDX,
    # Periodic shutter recalibration once the camera is warm (seconds).
    # 0 = only when the sensor temperature drifts. Each calibration freezes
    # the image for ~3 s, so longer intervals mean fewer freezes but slightly
    # more drift between calibrations.
    "cal_interval": 60,
}
CAL_INTERVALS = (0, 60, 120, 300, 600)


@dataclass
class Snapshot:
    """Latest processed frame, in display orientation."""
    seq: int
    t_wall: float          # time.time() when the frame was published
    t_mono: float          # time.monotonic() when the frame was published
    norm: np.ndarray       # uint8 HxW normalised image (brightness/contrast applied)
    temps: np.ndarray      # float32 HxW temperatures in °C
    meta: dict


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def sanitize_setting(key: str, value: Any) -> Any:
    """Validate and coerce a setting coming from the browser."""
    if key == "emissivity":
        return round(_clamp(float(value), 0.01, 1.0), 2)
    if key == "ambient_temp":
        return round(_clamp(float(value), -40.0, 100.0), 1)
    if key == "brightness":
        return int(_clamp(int(value), -20, 20))
    if key == "contrast":
        return int(_clamp(int(value), 64, 255))
    if key in ("flip", "lock_range"):
        return bool(value)
    if key == "rotation":
        v = int(value) % 360
        if v not in (0, 90, 180, 270):
            raise ValueError("rotation must be 0/90/180/270")
        return v
    if key == "tff_std":
        return int(_clamp(int(value), 1, 200))
    if key == "palette":
        return int(value) % len(PALETTES)
    if key == "cal_interval":
        v = int(value)
        if v not in CAL_INTERVALS:
            raise ValueError(f"cal_interval must be one of {CAL_INTERVALS}")
        return v
    raise KeyError(key)


def orient(arr: np.ndarray, flip: bool, rotation: int) -> np.ndarray:
    """Apply the same flip/rotation the processor applies to the display image."""
    if flip:
        arr = arr[:, ::-1]
    if rotation == 90:
        arr = np.rot90(arr, -1)
    elif rotation == 180:
        arr = np.rot90(arr, 2)
    elif rotation == 270:
        arr = np.rot90(arr, 1)
    return np.ascontiguousarray(arr)


class CameraEngine:
    """Background acquisition loop with listener callbacks."""

    def __init__(self, demo: bool = False, initial_settings: dict | None = None) -> None:
        self.demo = demo
        self.settings: dict[str, Any] = dict(DEFAULT_SETTINGS)
        for k, v in (initial_settings or {}).items():
            try:
                self.settings[k] = sanitize_setting(k, v)
            except (KeyError, ValueError, TypeError):
                pass
        self.latest: Snapshot | None = None
        self.save_dir = default_save_dir()
        self.processor: FrameProcessor | None = None
        self.shutter_handler: ShutterHandler | None = None
        self.camera = None
        self.device_info: dict[str, str] = {}
        self.state = "starting"       # starting|searching|initializing|streaming|calibrating|error
        self.message = "Starting up..."
        self.fps = 0.0
        self._commands: queue.SimpleQueue = queue.SimpleQueue()
        self._frame_listeners: list[Callable[[bytes], None]] = []
        self._status_listeners: list[Callable[[dict], None]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="camera-engine", daemon=True)
        self._seq = 0
        self._fps_t = time.time()
        self._fps_n = 0

    # ------------------------------------------------------------------ API
    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)

    def add_frame_listener(self, fn: Callable[[bytes], None]) -> None:
        self._frame_listeners.append(fn)

    def add_status_listener(self, fn: Callable[[dict], None]) -> None:
        self._status_listeners.append(fn)

    def set_setting(self, key: str, value: Any) -> Any:
        """Queue a setting change; returns the sanitized value."""
        value = sanitize_setting(key, value)
        self.settings[key] = value
        self._commands.put(("settings",))
        self._emit_status()
        return value

    def request_shutter(self) -> None:
        self._commands.put(("shutter",))

    def request_nuc(self) -> None:
        self._commands.put(("nuc",))

    def status(self) -> dict:
        return {
            "type": "status",
            "state": self.state,
            "message": self.message,
            "demo": self.demo,
            "device": self.device_info,
            "settings": self.settings,
        }

    # ------------------------------------------------------------ internals
    def _set_state(self, state: str, message: str) -> None:
        self.state = state
        self.message = message
        logger.info("[%s] %s", state, message)
        self._emit_status()

    def _emit_status(self) -> None:
        st = self.status()
        for fn in list(self._status_listeners):
            try:
                fn(st)
            except Exception:  # listener errors must not kill the loop
                logger.exception("status listener failed")

    def _apply_settings(self, p: FrameProcessor) -> None:
        s = self.settings
        p.emissivity = float(s["emissivity"])
        p.ambient_temp = float(s["ambient_temp"])
        p.brightness = int(s["brightness"])
        p.contrast = int(s["contrast"])
        p.flip = bool(s["flip"])
        p.rotation = int(s["rotation"])
        if s["lock_range"]:
            if p.auto_range:
                p.auto_range = False  # current range captured on next frame
        elif not p.auto_range:
            p.unlock_range()
        p.set_tff_param(int(s["tff_std"]))
        p.palette_idx = int(s["palette"])
        self._apply_cal_interval()

    def _apply_cal_interval(self) -> None:
        h = self.shutter_handler
        if h is not None:
            v = int(self.settings["cal_interval"])
            h.PERIODIC_INTERVAL = float(v) if v > 0 else 1e12  # instance override

    def _drain_commands(self) -> tuple[bool, bool]:
        """Apply pending settings; return (shutter_requested, nuc_requested)."""
        shutter = nuc = False
        while True:
            try:
                cmd = self._commands.get_nowait()
            except queue.Empty:
                break
            if cmd[0] == "settings" and self.processor is not None:
                self._apply_settings(self.processor)
            elif cmd[0] == "shutter":
                shutter = True
            elif cmd[0] == "nuc":
                nuc = True
        return shutter, nuc

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                if self.demo:
                    self._demo_session()
                else:
                    self._camera_session()
            except Exception as e:  # keep the server alive whatever happens
                logger.exception("Camera session crashed")
                self._set_state("error", f"Error: {e}")
            finally:
                if self.camera is not None:
                    try:
                        self.camera.close()
                    except Exception:
                        pass
                    self.camera = None
            if self._stop.is_set():
                break
            self._stop.wait(RETRY_DELAY_S)

    # ---------------------------------------------------------------- demo
    def _demo_session(self) -> None:
        from .demo import DemoSource
        src = DemoSource()
        self.processor = FrameProcessor()
        self.shutter_handler = ShutterHandler()
        self._apply_settings(self.processor)
        self.device_info = {"model": "DEMO (simulated)", "vendor": "-", "serial": "demo"}
        self._set_state("streaming", "DEMO mode — simulated frames, no camera needed")
        period = 1.0 / DEMO_FPS
        while not self._stop.is_set():
            t0 = time.time()
            shutter, nuc = self._drain_commands()
            if shutter or nuc:
                # mimic the ~2.5 s freeze of a real shutter calibration
                self._set_state("calibrating", "Calibrating (simulated)...")
                time.sleep(2.5)
                self.processor._tff_prev = None
                self._set_state("streaming", "DEMO mode — simulated frames, no camera needed")
            if self.processor.process(src.next_frame()) is not None:
                self._publish_frame()
            self._stop.wait(max(0.0, period - (time.time() - t0)))

    # -------------------------------------------------------------- camera
    def _camera_session(self) -> None:
        import usb.core
        from ..camera import UTi120Camera
        from ..calibration import (
            load_calibration_cache, save_calibration_cache, CalibrationPackage,
        )

        self._set_state("searching", "Searching for UTi120 camera...")
        cam = UTi120Camera()
        self.camera = cam
        if not cam.find_and_connect():
            self._set_state(
                "searching",
                "Camera not found. Plug in camera (WinUSB driver). Retrying automatically...")
            return

        self._set_state("initializing", "Connected, reading device information...")
        info = cam.get_device_info()
        self.device_info = info
        logger.info("Device info: %s", info)

        proc = FrameProcessor()
        self.processor = proc
        self.shutter_handler = ShutterHandler()
        self._apply_settings(proc)

        cal_points = cam.read_calibration_points()
        if not cal_points:
            self._set_state("error", "Failed to read calibration points from camera.")
            return
        proc.set_calibration(cal_points)

        serial = info.get("serial", "")
        calib_pkgs = load_calibration_cache(serial)
        if calib_pkgs:
            self._set_state("initializing", "Loaded calibration data from cache")
        else:
            self._set_state("initializing",
                            "Downloading calibration data from camera (first time, may take ~1 min)...")
            calib_pkgs = {}
            raw_data: dict[int, bytes] = {}
            for range_id, label in [(0, "low range"), (1, "high range")]:
                pkg_data = cam.download_calibration_package(range_id)
                if pkg_data:
                    try:
                        calib_pkgs[range_id] = CalibrationPackage(data=pkg_data)
                        raw_data[range_id] = pkg_data
                        self._set_state("initializing", f"Downloaded {label} calibration")
                    except (struct.error, ValueError, AssertionError) as e:
                        logger.warning("%s calibration parse failed: %s", label, e)
            if raw_data:
                save_calibration_cache(serial, raw_data.get(0), raw_data.get(1))

        low_pkg = calib_pkgs.get(0)
        high_pkg = calib_pkgs.get(1)
        if low_pkg:
            proc.set_calibration_packages(low_pkg, high_pkg)

        cam.set_run_status(STATUS_IDLE)
        time.sleep(0.2)
        cam._drain_bulk()
        cam.set_run_status(STATUS_IMAGE_UPLOAD)
        time.sleep(0.3)

        self._set_state("calibrating", "Initial NUC...")
        cam.trigger_shutter()
        time.sleep(0.5)
        cam._drain_bulk()
        for _ in range(10):
            cam.request_frame()
            time.sleep(0.02)
        self._shutter_calibration()
        for _ in range(5):
            cam.request_frame()

        self._set_state("streaming", "Streaming thermal frames")
        fail_count = 0

        while not self._stop.is_set():
            shutter, nuc = self._drain_commands()
            if nuc:
                self._set_state("calibrating", "Running NUC calibration...")
                cam.trigger_shutter()
                time.sleep(0.5)
                self._shutter_calibration()
                self.shutter_handler.did_nuc(proc.fpa_temp)
                self._set_state("streaming", "Streaming thermal frames")
                continue
            if shutter:
                self._set_state("calibrating", "Running shutter calibration...")
                self._shutter_calibration()
                self.shutter_handler.did_shutter(proc.fpa_temp)
                self._set_state("streaming", "Streaming thermal frames")
                continue

            try:
                raw = cam.request_frame()
            except usb.core.USBError:
                self._set_state("searching", "Connection lost, reconnecting...")
                if not cam.reconnect():
                    self._set_state("searching", "Camera disconnected")
                    return
                self._set_state("streaming", "Streaming thermal frames")
                fail_count = 0
                continue

            if raw is None:
                fail_count += 1
                if fail_count > RECONNECT_FAIL_THRESHOLD:
                    self._set_state("searching", "No frames received, reconnecting...")
                    if not cam.reconnect():
                        self._set_state("searching", "Camera disconnected")
                        return
                    self._set_state("streaming", "Streaming thermal frames")
                    fail_count = 0
                continue
            fail_count = 0

            if proc.process(raw) is None:
                continue

            action = self.shutter_handler.check(proc.fpa_temp, proc.frame_counter)
            if action == "nuc":
                self._set_state("calibrating", f"Auto NUC (FPA={proc.fpa_temp:.2f}°C)")
                cam.trigger_shutter()
                time.sleep(0.5)
                self._shutter_calibration()
                self.shutter_handler.did_nuc(proc.fpa_temp)
                self._set_state("streaming", "Streaming thermal frames")
                continue
            if action == "shutter":
                self._set_state("calibrating", f"Auto shutter calibration (FPA={proc.fpa_temp:.2f}°C)")
                self._shutter_calibration()
                self.shutter_handler.did_shutter(proc.fpa_temp)
                self._set_state("streaming", "Streaming thermal frames")
                continue

            new_range = proc.check_range_switch()
            if new_range is not None:
                label = "HIGH (120–400°C)" if new_range == 1 else "LOW (−20–150°C)"
                self._set_state("calibrating", f"Switching to {label} range...")
                pkg = proc.switch_range(new_range)
                cam.set_measure_range(pkg.sensor_gain, pkg.sensor_int, pkg.sensor_res)
                time.sleep(0.3)
                self._shutter_calibration()
                self._set_state("streaming", "Streaming thermal frames")
                continue

            self._publish_frame()

    def _dark_capture(self, n_frames: int = 5):
        """Faster equivalent of ``UTi120Camera.trigger_shutter_with_dark_capture``.

        The original first reads 10 extra live frames (~0.6 s, image frozen)
        just to obtain the shutter/lens/FPA header temperatures. The processor
        already parsed those from the most recent frame, so we reuse them and
        only fall back to the original routine when they look implausible.
        Shutter timings and the dark-frame averaging are unchanged.
        """
        cam, proc = self.camera, self.processor
        st, lt, ft = proc.shutter_temp, proc.lens_temp, proc.fpa_temp
        if not (5.0 < st < 50.0 and 5.0 < lt < 80.0 and 5.0 < ft < 80.0):
            return cam.trigger_shutter_with_dark_capture(n_frames)
        cam.set_run_status(STATUS_IDLE)
        time.sleep(0.1)
        cam.shutter_close()
        time.sleep(0.5)
        cam.set_run_status(STATUS_IMAGE_UPLOAD)
        time.sleep(0.3)
        for _ in range(8):                      # sensor settling after shutter close
            cam.request_frame()
            time.sleep(0.02)
        dark_frames = []
        for _ in range(n_frames * 3):
            raw = cam.request_frame()
            if raw and len(raw) == FRAME_SIZE:
                px = np.frombuffer(raw, dtype="<u2")[PIXEL_OFFSET:PIXEL_OFFSET + FRAME_PIXELS]
                if len(px) == FRAME_PIXELS:
                    dark_frames.append(px.reshape(FRAME_HEIGHT, FRAME_WIDTH).astype(np.float32))
            if len(dark_frames) >= n_frames:
                break
            time.sleep(0.02)
        dark = np.mean(dark_frames, axis=0) if dark_frames else None
        cam.set_run_status(STATUS_IDLE)
        time.sleep(0.1)
        cam.shutter_open()
        time.sleep(0.5)
        cam.set_run_status(STATUS_IMAGE_UPLOAD)
        time.sleep(0.2)
        return dark, st, lt, ft

    def _shutter_calibration(self) -> None:
        cam, proc = self.camera, self.processor
        dark, shutter_temp, lens_temp, fpa_temp = self._dark_capture()
        if dark is not None:
            proc.set_dark_frame(dark, shutter_temp, lens_temp, fpa_temp)
        else:
            cam.trigger_shutter()
        time.sleep(0.3)
        for _ in range(3):
            cam.request_frame()

    # ------------------------------------------------------------ publish
    @staticmethod
    def _extremes(temps: np.ndarray) -> tuple[float, list[int], float, list[int]]:
        """Per-frame min/max (excluding noisy edge pixels) in display coords."""
        m = TEMP_MARGIN
        inner = temps[m:-m, m:-m] if m > 0 else temps
        imin = np.unravel_index(int(np.argmin(inner)), inner.shape)
        imax = np.unravel_index(int(np.argmax(inner)), inner.shape)
        return (float(inner[imin]), [int(imin[1]) + m, int(imin[0]) + m],
                float(inner[imax]), [int(imax[1]) + m, int(imax[0]) + m])

    def _publish_frame(self) -> None:
        p = self.processor
        norm = p._last_normalized
        temps = p._temp_map
        if norm is None or temps is None:
            return
        flip, rot = bool(p.flip), int(p.rotation)
        temps_o = orient(np.asarray(temps, dtype=np.float32), flip, rot)
        if temps_o.shape != norm.shape:  # settings changed mid-frame
            return

        self._fps_n += 1
        now = time.time()
        if now - self._fps_t >= 1.0:
            self.fps = self._fps_n / (now - self._fps_t)
            self._fps_t, self._fps_n = now, 0
        self._seq += 1

        cal = None
        if self.shutter_handler is not None:
            try:
                cal = self.shutter_handler.time_until_next(p.fpa_temp)
            except Exception:
                cal = None

        tmin, min_pos, tmax, max_pos = self._extremes(temps_o)
        h, w = temps_o.shape
        meta = {
            "type": "frame",
            "seq": self._seq,
            "time": round(now, 3),
            "w": int(w),
            "h": int(h),
            "scale": TEMP_SCALE,
            "center": round(float(temps_o[h // 2, w // 2]), 2),
            "min": round(tmin, 2),
            "max": round(tmax, 2),
            "min_pos": min_pos,
            "max_pos": max_pos,
            "fpa": round(float(p.fpa_temp), 2),
            "shutter": round(float(p.shutter_temp), 2),
            "lens": round(float(p.lens_temp), 2),
            "range": "high" if p.active_range == 1 else "low",
            "calibrated": bool(p.has_calibration),
            "fps": round(self.fps, 1),
            "cal": cal,
        }
        self.latest = Snapshot(self._seq, now, time.monotonic(), norm, temps_o, meta)
        header = json.dumps(meta, separators=(",", ":")).encode("utf-8")
        t16 = np.clip(np.round(temps_o * TEMP_SCALE), -32768, 32767).astype("<i2")
        packet = (struct.pack("<I", len(header)) + header
                  + np.ascontiguousarray(norm, dtype=np.uint8).tobytes() + t16.tobytes())
        for fn in list(self._frame_listeners):
            try:
                fn(packet)
            except Exception:
                logger.exception("frame listener failed")
