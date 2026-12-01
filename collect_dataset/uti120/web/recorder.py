"""Server-side photo capture and long-running dataset recording.

Everything here runs inside the web server process, independent of any
browser tab, so a recording keeps going when the page is closed.

Output layout (``<root>`` defaults to ``<project>/outputs``)::

    <root>/photos/IMG_20261107_143512_123_color.png   colourised, upscaled
    <root>/photos/IMG_20261107_143512_123_temp.tiff   float32 °C, native 120x90
    <root>/photos/IMG_20261107_143512_123.json        metadata
    <root>/videos/REC_20261107_143600_sequence/
        NOTE.txt            human readable: configuration, times, settings, segments
        session.json        the same, machine readable
        events.csv          calibration / settings changes / gaps / segments
        seg001_20261107_143600.mp4          video
        seg001_20261107_143600_frames.csv   one row per video frame (timestamps, flags, stats)
        seg001_20261107_143600_temps.raw    int16 °C*50 per pixel, one block per video frame
"""

from __future__ import annotations

import csv
import ctypes
import datetime as dt
import json
import logging
import os
import queue
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import cv2
import numpy as np

from .. import __version__
from ..calibration import _calibration_cache_dir
from ..palettes import PALETTES, apply_palette

try:
    _repo_root = Path(__file__).resolve().parents[3]
    if str(_repo_root) not in sys.path:
        sys.path.insert(0, str(_repo_root))
    from src.telemetry.logger import EnhancedTelemetryLogger
    HAS_TELEMETRY = True
except Exception:
    HAS_TELEMETRY = False
    EnhancedTelemetryLogger = None

if TYPE_CHECKING:
    from .engine import CameraEngine, Snapshot

__all__ = ["Storage", "PhotoService", "Recorder", "probe_codecs", "CODECS"]

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_SCALE = 50.0              # temps.raw stores int16 = round(°C * RAW_SCALE)
GAP_LIMIT_S = 10.0            # stop repeating the last frame after this long without data
LOW_DISK_BYTES = 1 * 1024 ** 3
STATUS_PERIOD_S = 1.0

CODECS: dict[str, dict[str, Any]] = {
    "h264": {"label": "MP4 · H.264 — compact, universal playback", "fourcc": "avc1", "ext": ".mp4"},
    "mp4v": {"label": "MP4 · MPEG-4 — broad compatibility", "fourcc": "mp4v", "ext": ".mp4"},
    "mjpg": {"label": "AVI · MJPEG — adjustable quality", "fourcc": "MJPG", "ext": ".avi", "quality": True},
    "ffv1": {"label": "MKV · FFV1 lossless — zero loss, larger files", "fourcc": "FFV1", "ext": ".mkv"},
}

DEFAULT_PHOTO_CFG: dict[str, Any] = {
    "scale": 8,            # colour PNG upscale factor (1 = native 120x90)
    "smooth": True,        # bicubic instead of nearest-neighbour upscale
    "overlay": True,       # burn timestamp / markers / colour bar into the PNG
    "png": True,
    "tiff": True,          # radiometric float32 °C at native resolution
    "csv": False,          # temperature matrix as CSV (Excel friendly)
}

DEFAULT_RECORD_CFG: dict[str, Any] = {
    "mode": "manual",          # manual | timer | sequence
    "kind": "video",           # video | timelapse
    "fps": 25,
    "timelapse_interval_s": 10,
    "codec": "ffv1",           # lossless by default: full quality from the device
    "quality": 95,             # MJPEG only
    "scale": 8,
    "smooth": True,
    "overlay": True,
    "save_raw": True,
    "frame_policy": "realtime",  # realtime (repeat last frame during pauses) | unique (only new frames)
    "split_minutes": 10,         # 0 = never split files
    # timer
    "start_at": None,            # ISO local datetime string or None (= immediately)
    "end_type": "duration",      # duration | at
    "duration_s": 3600,
    "end_at": None,
    # sequence
    "on_s": 900,
    "off_s": 600,
    "cycles": 0,                 # 0 = until stopped
    "calibrate_before": True,
}


# ---------------------------------------------------------------- helpers
def _now() -> dt.datetime:
    return dt.datetime.now().astimezone()


def stamp(t: float | dt.datetime | None = None) -> str:
    """Filename timestamp: 20261107_143512_123 (local time, milliseconds)."""
    if t is None:
        d = _now()
    elif isinstance(t, dt.datetime):
        d = t
    else:
        d = dt.datetime.fromtimestamp(t).astimezone()
    return d.strftime("%Y%m%d_%H%M%S_") + f"{d.microsecond // 1000:03d}"


def iso(t: float | dt.datetime | None) -> str | None:
    if t is None:
        return None
    d = t if isinstance(t, dt.datetime) else dt.datetime.fromtimestamp(t).astimezone()
    return d.isoformat(timespec="milliseconds")


def human_dt(t: float | dt.datetime | None) -> str:
    if t is None:
        return "—"
    d = t if isinstance(t, dt.datetime) else dt.datetime.fromtimestamp(t).astimezone()
    return d.strftime("%d/%m/%Y %H:%M:%S")


def human_dur(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h else f"{m}m{s:02d}s"


def parse_local(s: str | None) -> float | None:
    """Parse an HTML datetime-local value (local time) to a unix timestamp."""
    if not s:
        return None
    d = dt.datetime.fromisoformat(s)
    if d.tzinfo is None:
        d = d.astimezone()
    return d.timestamp()


def imwrite(path: Path, img: np.ndarray) -> None:
    """cv2.imwrite that works with non-ASCII paths on Windows."""
    ok, buf = cv2.imencode(path.suffix, img, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise IOError(f"encode failed: {path}")
    path.write_bytes(buf.tobytes())


def scale_range(norm: np.ndarray, temps: np.ndarray) -> tuple[float, float]:
    """Temperatures matching normalised value 0 and 255 (same fit as the browser)."""
    x = norm.ravel().astype(np.float64)
    y = temps.ravel().astype(np.float64)
    m = (x >= 3) & (x <= 252)
    if m.sum() >= 50 and np.ptp(x[m]) > 0:
        a, b = np.polyfit(x[m], y[m], 1)
        return float(b), float(a * 255 + b)
    return float(y.min()), float(y.max())


def _text(img, s, org, fs, color=(255, 255, 255), thick=1):
    x, y = org
    cv2.putText(img, s, (x + 1, y + 1), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, fs, color, thick, cv2.LINE_AA)


def render_color(snap: "Snapshot", palette: int, scale: int, smooth: bool, overlay: bool,
                 calibrating: bool = False, emissivity: float | None = None) -> np.ndarray:
    """Colourise + upscale a snapshot; optionally burn in timestamp and markers."""
    img = apply_palette(snap.norm, palette)
    h, w = snap.norm.shape
    W, H = w * scale, h * scale
    if scale != 1:
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_CUBIC if smooth else cv2.INTER_NEAREST)
    if not overlay or scale < 3:
        return np.ascontiguousarray(img)
    fs = max(0.35, W / 1500)
    th = 1 if W < 900 else 2
    pad = int(8 * W / 960)
    meta = snap.meta
    to_px = lambda p: (int((p[0] + 0.5) * scale), int((p[1] + 0.5) * scale))  # noqa: E731
    # centre crosshair
    cx, cy = to_px((w // 2, h // 2))
    r = int(10 * W / 960)
    for c, t in (((0, 0, 0), th + 2), ((255, 255, 255), th)):
        cv2.line(img, (cx - r, cy), (cx + r, cy), c, t, cv2.LINE_AA)
        cv2.line(img, (cx, cy - r), (cx, cy + r), c, t, cv2.LINE_AA)
    _text(img, f"{float(snap.temps[h // 2, w // 2]):.1f}C", (cx + r + 4, cy - 4), fs * 0.9, thick=th)
    # min / max markers
    for key, pos_key, color in (("max", "max_pos", (60, 60, 255)), ("min", "min_pos", (255, 140, 40))):
        px, py = to_px(meta[pos_key])
        s = int(7 * W / 960)
        cv2.drawMarker(img, (px, py), (255, 255, 255), cv2.MARKER_TRIANGLE_UP if key == "max" else cv2.MARKER_TRIANGLE_DOWN, s * 2 + 2, th + 1)
        cv2.drawMarker(img, (px, py), color, cv2.MARKER_TRIANGLE_UP if key == "max" else cv2.MARKER_TRIANGLE_DOWN, s * 2, th)
        _text(img, f"{meta[key]:.1f}C", (px + s + 3, py + 4), fs * 0.85, color=(255, 255, 255), thick=th)
    # colour bar
    lo, hi = scale_range(snap.norm, snap.temps)
    bw, bh = max(8, int(W * 0.02)), int(H * 0.5)
    bx, by = W - bw - pad, (H - bh) // 2
    ramp = np.linspace(255, 0, bh).astype(np.uint8).reshape(bh, 1)
    bar = apply_palette(np.repeat(ramp, bw, axis=1), palette)
    img[by:by + bh, bx:bx + bw] = bar
    cv2.rectangle(img, (bx, by), (bx + bw, by + bh), (255, 255, 255), 1)
    for val, yy in ((hi, by + 4), (lo, by + bh + 4)):
        label = f"{val:.1f}C"
        (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs * 0.8, th)
        _text(img, label, (bx - tw - 6, yy + int(6 * fs)), fs * 0.8, thick=th)
    # header: timestamp, footer: stats
    ts = dt.datetime.fromtimestamp(snap.t_wall).strftime("%Y-%m-%d %H:%M:%S.") + f"{int(snap.t_wall * 1000) % 1000:03d}"
    _text(img, ts, (pad, pad + int(22 * fs)), fs, thick=th)
    if calibrating:
        _text(img, "CALIBRATING", (W // 2 - int(90 * fs), pad + int(22 * fs)), fs, color=(0, 200, 255), thick=th)
    eps = f"  e={emissivity:.2f}" if emissivity is not None else ""
    _text(img, f"Center {meta['center']:.1f}C  Max {meta['max']:.1f}C  Min {meta['min']:.1f}C{eps}",
          (pad, H - pad), fs * 0.9, thick=th)
    return np.ascontiguousarray(img)


def _short_path(p: Path) -> str | None:
    """Windows 8.3 short path of an existing directory (ASCII-safe), if available."""
    if sys.platform != "win32":
        return None
    try:
        buf = ctypes.create_unicode_buffer(32768)
        n = ctypes.windll.kernel32.GetShortPathNameW(str(p), buf, len(buf))
        if n and buf.value.isascii():
            return buf.value
    except Exception:
        pass
    return None


def open_video_writer(path: Path, fourcc: str, fps: float, size: tuple[int, int]) -> tuple[cv2.VideoWriter, Path]:
    """Open a VideoWriter, working around encoders that reject non-ASCII paths.

    Returns (writer, actual_path). When actual_path != path the caller must move
    the file to ``path`` after releasing the writer.
    """
    cc = cv2.VideoWriter_fourcc(*fourcc)

    def make(p: str) -> cv2.VideoWriter:
        # H.264 on Windows: use Media Foundation directly. OpenCV's bundled
        # FFmpeg would first try OpenH264 (usually not installed) and print
        # errors before falling back.
        if fourcc == "avc1" and sys.platform == "win32":
            # Media Foundation ships with Windows 10/11; the FFmpeg fallback
            # would only try OpenH264 (not installed) and spam the console.
            return cv2.VideoWriter(p, cv2.CAP_MSMF, cc, fps, size)
        return cv2.VideoWriter(p, cc, fps, size)

    w = make(str(path))
    if w.isOpened():
        return w, path
    if not str(path).isascii():
        short_dir = _short_path(path.parent)
        if short_dir:
            w = make(str(Path(short_dir) / path.name))
            if w.isOpened():
                return w, path   # same file, just addressed by its short name
        for staging_root in (Path(path.anchor) / "uti120_staging", Path(tempfile.gettempdir()) / "uti120_staging"):
            if not str(staging_root).isascii():
                continue
            try:
                staging_root.mkdir(parents=True, exist_ok=True)
            except OSError:
                continue
            tmp = staging_root / f"{stamp()}_{os.getpid()}{path.suffix}"
            w = make(str(tmp))
            if w.isOpened():
                logger.info("Writing %s via ASCII staging path %s", path.name, tmp)
                return w, tmp
    raise IOError(f"Unable to open video writer {fourcc} for {path}")


def probe_codecs() -> dict[str, bool]:
    """Check which codecs this OpenCV build can actually write and read back."""
    out: dict[str, bool] = {}
    tmp = Path(tempfile.mkdtemp(prefix="uti120_codec_"))
    frame = np.zeros((180, 240, 3), np.uint8)
    try:
        for key, c in CODECS.items():
            p = tmp / f"probe_{key}{c['ext']}"
            ok = False
            try:
                w, _ = open_video_writer(p, c["fourcc"], 10, (240, 180))
                if w.isOpened():
                    for i in range(6):
                        frame[:] = i * 30
                        w.write(frame)
                    w.release()
                    r = cv2.VideoCapture(str(p))
                    n = 0
                    while n < 10:
                        good, _ = r.read()
                        if not good:
                            break
                        n += 1
                    r.release()
                    ok = n >= 4
            except Exception:
                ok = False
            out[key] = ok
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    logger.info("Video codecs available: %s", ", ".join(k for k, v in out.items() if v) or "none")
    return out


# ---------------------------------------------------------------- storage
class Storage:
    """Output folder + persisted photo/record configuration."""

    def __init__(self) -> None:
        base = PROJECT_ROOT if (PROJECT_ROOT / "pyproject.toml").exists() else Path.cwd()
        self.default_root = base / "outputs"
        self._file = _calibration_cache_dir() / "web_settings.json"
        self._lock = threading.Lock()
        data = self._load()
        self.custom_root: str | None = data.get("output_dir")
        self.photo_cfg = {**DEFAULT_PHOTO_CFG, **data.get("photo", {})}
        self.record_cfg = {**DEFAULT_RECORD_CFG, **data.get("record", {})}
        self.engine_settings: dict = data.get("engine", {})
        if self.custom_root and not Path(self.custom_root).is_dir():
            logger.warning("Saved output folder %s no longer exists, using default", self.custom_root)
            self.custom_root = None

    def _load(self) -> dict:
        try:
            return json.loads(self._file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def save(self) -> None:
        with self._lock:
            try:
                self._file.parent.mkdir(parents=True, exist_ok=True)
                self._file.write_text(json.dumps({
                    "output_dir": self.custom_root, "photo": self.photo_cfg,
                    "record": self.record_cfg, "engine": self.engine_settings,
                }, ensure_ascii=False, indent=2), encoding="utf-8")
            except OSError as e:
                logger.warning("Could not save web settings: %s", e)

    @property
    def root(self) -> Path:
        return Path(self.custom_root) if self.custom_root else self.default_root

    @property
    def photos(self) -> Path:
        return self.root / "photos"

    @property
    def videos(self) -> Path:
        return self.root / "videos"

    def ensure(self) -> None:
        self.photos.mkdir(parents=True, exist_ok=True)
        self.videos.mkdir(parents=True, exist_ok=True)

    def set_root(self, path: str | None) -> None:
        if not path:
            self.custom_root = None
        else:
            p = Path(path).expanduser()
            if not p.is_absolute():
                raise ValueError("Absolute path required, e.g. D:\\ThermalData")
            p.mkdir(parents=True, exist_ok=True)
            probe = p / ".uti120_write_test"
            try:
                probe.write_text("ok")
                probe.unlink()
            except OSError as e:
                raise ValueError(f"Cannot write to this folder: {e}") from e
            self.custom_root = str(p.resolve())
        self.ensure()
        self.save()

    def info(self) -> dict:
        self.ensure()
        try:
            du = shutil.disk_usage(self.root)
            free, total = du.free, du.total
        except OSError:
            free = total = None
        return {
            "output_dir": str(self.root), "default_dir": str(self.default_root),
            "is_default": self.custom_root is None,
            "photos_dir": str(self.photos), "videos_dir": str(self.videos),
            "free_bytes": free, "total_bytes": total,
        }


def _metadata(engine: "CameraEngine", snap: "Snapshot") -> dict:
    s = dict(engine.settings)
    return {
        "software": f"uti120-web v{__version__}",
        "device": engine.device_info,
        "frame_time": iso(snap.t_wall),
        "camera_frame_seq": snap.seq,
        "resolution_native": [int(snap.norm.shape[1]), int(snap.norm.shape[0])],
        "orientation": {"rotation_deg": s.get("rotation", 0), "flip_horizontal": s.get("flip", False),
                        "note": "temperature data is stored in the same orientation as the image"},
        "palette": PALETTES[int(s.get("palette", 5)) % len(PALETTES)][0],
        "settings": s,
        "stats_c": {"center": snap.meta["center"], "max": snap.meta["max"], "min": snap.meta["min"],
                    "max_pos_xy": snap.meta["max_pos"], "min_pos_xy": snap.meta["min_pos"],
                    "mean": round(float(snap.temps.mean()), 3)},
        "sensor_c": {"fpa": snap.meta["fpa"], "shutter": snap.meta["shutter"], "lens": snap.meta["lens"]},
        "measure_range": snap.meta["range"],
        "factory_calibrated": snap.meta["calibrated"],
    }


# ---------------------------------------------------------------- photos
class PhotoService:
    def __init__(self, engine: "CameraEngine", storage: Storage) -> None:
        self.engine = engine
        self.storage = storage

    def save(self, snap: "Snapshot", directory: Path, cfg: dict, prefix: str = "IMG") -> dict:
        directory.mkdir(parents=True, exist_ok=True)
        base = f"{prefix}_{stamp(snap.t_wall)}"
        files: list[str] = []
        s = self.engine.settings
        if cfg.get("png", True):
            img = render_color(snap, int(s.get("palette", 5)), int(cfg["scale"]), bool(cfg["smooth"]),
                               bool(cfg["overlay"]), emissivity=float(s.get("emissivity", 0.95)))
            p = directory / f"{base}_color.png"
            imwrite(p, img)
            files.append(p.name)
        if cfg.get("tiff", True):
            import tifffile
            p = directory / f"{base}_temp.tiff"
            meta = _metadata(self.engine, snap)
            desc = "\n".join([
                "ImageJ=1.53k", "unit=C",
                f"min={float(snap.temps.min())}", f"max={float(snap.temps.max())}",
                f"emissivity={s.get('emissivity')}", f"timestamp={iso(snap.t_wall)}",
                "device=UNI-T UTi120",
            ])
            tifffile.imwrite(str(p), snap.temps.astype(np.float32), photometric="minisblack",
                             description=desc, software=f"uti120-web v{__version__}", metadata=None,
                             extratags=[(65000, "s", 0, json.dumps(meta, ensure_ascii=True), True)],
                             compression="zlib")
            files.append(p.name)
        if cfg.get("csv"):
            p = directory / f"{base}_temp.csv"
            np.savetxt(p, snap.temps, fmt="%.2f", delimiter=",")
            files.append(p.name)
        meta = _metadata(self.engine, snap)
        meta["files"] = files
        meta["photo_config"] = cfg
        (directory / f"{base}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        files.append(f"{base}.json")
        return {"name": base, "dir": str(directory), "files": files, "time": iso(snap.t_wall)}

    def capture(self, cfg: dict | None = None) -> dict:
        snap = self.engine.latest
        if snap is None or time.monotonic() - snap.t_mono > 5:
            raise RuntimeError("No new thermal frame received from camera yet")
        self.storage.ensure()
        return self.save(snap, self.storage.photos, {**self.storage.photo_cfg, **(cfg or {})})


# ---------------------------------------------------------------- recorder
class _Segment:
    """One output file set (video + frames.csv + temps.raw, or a timelapse folder)."""

    def __init__(self, rec: "Recorder", index: int, start: float) -> None:
        self.rec = rec
        self.index = index
        self.start = start
        self.end: float | None = None
        self.name = f"seg{index:03d}_{stamp(start)[:15]}"
        self.frames = self.new_frames = self.dup_frames = 0
        self.files: list[str] = []
        self.writer: cv2.VideoWriter | None = None
        self.video_path: Path | None = None
        self.video_actual: Path | None = None
        self.size: tuple[int, int] | None = None
        self.raw = None
        self.csv_f = None
        self.csv_w = None
        self.photo_dir: Path | None = None

    # video -------------------------------------------------------------
    def open_video(self, size: tuple[int, int]) -> None:
        cfg = self.rec.cfg
        c = CODECS[cfg["codec"]]
        path = self.rec.session_dir / f"{self.name}{c['ext']}"
        w, actual = open_video_writer(path, c["fourcc"], float(cfg["fps"]), size)
        if c.get("quality"):
            w.set(cv2.VIDEOWRITER_PROP_QUALITY, float(cfg["quality"]))
        self.writer, self.size = w, size
        self.video_path, self.video_actual = path, actual
        self.files.append(path.name)
        if cfg["save_raw"]:
            rp = self.rec.session_dir / f"{self.name}_temps.raw"
            self.raw = open(rp, "ab")
            self.files.append(rp.name)
        self._open_csv()

    def _open_csv(self) -> None:
        cp = self.rec.session_dir / f"{self.name}_frames.csv"
        self.csv_f = open(cp, "a", newline="", encoding="utf-8")
        self.csv_w = csv.writer(self.csv_f)
        self.csv_w.writerow(["frame_index", "time_iso", "unix_time", "camera_frame_time_iso", "camera_seq",
                             "is_new_frame", "calibrating", "width", "height", "center_c", "max_c", "min_c",
                             "mean_c", "fpa_c", "shutter_c", "lens_c", "range"])
        self.files.append(cp.name)

    def prepare(self, snap: "Snapshot | None") -> None:
        """Open the video writer up front (H.264 init can take ~1 s) so the
        first frames are not written in a catch-up burst."""
        if snap is None or self.rec.cfg["kind"] != "video" or self.writer is not None:
            return
        sc = int(self.rec.cfg["scale"])
        h, w = snap.norm.shape
        self.open_video((w * sc, h * sc))

    def write(self, snap: "Snapshot", is_new: bool, calibrating: bool, t: float) -> None:
        cfg, s = self.rec.cfg, self.rec.engine.settings
        if cfg["kind"] == "timelapse":
            if self.photo_dir is None:
                self.photo_dir = self.rec.session_dir / self.name
                self.files.append(self.name + "/")
                self._open_csv()
            pc = {"scale": cfg["scale"], "smooth": cfg["smooth"], "overlay": cfg["overlay"],
                  "png": True, "tiff": cfg["save_raw"], "csv": False}
            self.rec.photos.save(snap, self.photo_dir, pc, prefix="TL")
        else:
            img = render_color(snap, int(s.get("palette", 5)), int(cfg["scale"]), bool(cfg["smooth"]),
                               bool(cfg["overlay"]), calibrating, float(s.get("emissivity", 0.95)))
            size = (img.shape[1], img.shape[0])
            if self.writer is not None and size != self.size:
                # rotation changed mid-recording: continue in a new file
                self.rec.log_event("file_split", f"frame size changed {self.size} -> {size}")
                self.close()
                self.rec._rotate_segment()
                return self.rec.segment.write(snap, is_new, calibrating, t)
            if self.writer is None:
                self.open_video(size)
            self.writer.write(img)
            if self.raw is not None:
                self.raw.write(np.clip(np.round(snap.temps * RAW_SCALE), -32768, 32767).astype("<i2").tobytes())
        m = snap.meta
        self.csv_w.writerow([self.frames, iso(t), f"{t:.3f}", iso(snap.t_wall), snap.seq, int(is_new), int(calibrating),
                             snap.norm.shape[1], snap.norm.shape[0], m["center"], m["max"], m["min"],
                             round(float(snap.temps.mean()), 2), m["fpa"], m["shutter"], m["lens"], m["range"]])
        self.frames += 1
        if is_new:
            self.new_frames += 1
        else:
            self.dup_frames += 1
        if self.frames % 50 == 0:
            self.flush()

    def flush(self) -> None:
        for f in (self.csv_f, self.raw):
            if f is not None:
                try:
                    f.flush()
                except (OSError, ValueError):
                    pass

    def close(self) -> None:
        if self.end is None:
            self.end = time.time()
        if self.writer is not None:
            self.writer.release()
            self.writer = None
            if self.video_actual != self.video_path:
                try:
                    shutil.move(str(self.video_actual), str(self.video_path))
                except OSError as e:
                    logger.error("Could not move staged video %s -> %s: %s", self.video_actual, self.video_path, e)
                    self.rec.log_event("staging_move_failed", f"{self.video_actual}: {e}")
        for f in (self.csv_f, self.raw):
            if f is not None:
                try:
                    f.close()
                except OSError:
                    pass
        self.csv_f = self.raw = None

    def summary(self) -> dict:
        return {"index": self.index, "name": self.name, "start": iso(self.start), "end": iso(self.end),
                "duration_s": round((self.end or time.time()) - self.start, 2),
                "frames": self.frames, "new_frames": self.new_frames, "repeated_frames": self.dup_frames,
                "size": list(self.size) if self.size else None, "files": self.files}


class _WriterThread(threading.Thread):
    """Renders + encodes queued frames for the current recording segment."""

    QUEUE_MAX = 750  # ~30 s at 25 fps; items are small snapshots (~55 KB each)

    def __init__(self, rec: "Recorder") -> None:
        super().__init__(name="recorder-writer", daemon=True)
        self.rec = rec
        self.q: "queue.Queue[Any]" = queue.Queue(maxsize=self.QUEUE_MAX)
        self.error: Exception | None = None
        self.encode_ms = 0.0

    def offer(self, item: Any, block: bool = False) -> bool:
        try:
            self.q.put(item, block=block, timeout=None if block else 0)
            return True
        except queue.Full:
            return False

    def run(self) -> None:
        while True:
            item = self.q.get()
            if item is None:
                return
            if self.error is not None:
                continue  # drain without writing after a failure
            try:
                if item == "rotate":
                    self.rec._rotate_segment()
                    continue
                snap, is_new, calibrating, t = item
                t0 = time.perf_counter()
                self.rec.segment.write(snap, is_new, calibrating, t)
                dt_ms = (time.perf_counter() - t0) * 1000
                self.encode_ms = dt_ms if self.encode_ms == 0 else self.encode_ms * 0.95 + dt_ms * 0.05
            except Exception as e:
                logger.exception("Recording write failed")
                self.rec.log_event("write_error", str(e))
                self.error = e


class Recorder:
    """Runs manual / timer / sequence recording sessions on a background thread."""

    def __init__(self, engine: "CameraEngine", storage: Storage, photos: PhotoService) -> None:
        self.engine = engine
        self.storage = storage
        self.photos = photos
        self.codecs: dict[str, bool] = {}
        self.cfg: dict = dict(storage.record_cfg)
        self.state = "idle"     # idle | waiting | recording | off | stopping
        self.message = ""
        self.session_dir: Path | None = None
        self.session_name: str | None = None
        self.session_start: float | None = None
        self.session_end: float | None = None
        self.planned: dict = {}
        self.segments: list[_Segment] = []
        self.segment: _Segment | None = None
        self.cycle = 0
        self.next_change: float | None = None
        self.stop_reason: str | None = None
        self.skipped_ticks = 0
        self.dropped_frames = 0
        self.queue_len = 0
        self.encode_ms = 0.0
        self.last_error: str | None = None
        self.settings_at_start: dict = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._listeners: list[Callable[[dict], None]] = []
        self._events_f = None
        self._events_w = None
        self._lock = threading.Lock()
        self._prev_engine: dict | None = None
        self._telemetry_logger = None
        engine.add_status_listener(self._on_engine_status)

    # ------------------------------------------------------------- API
    @property
    def active(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def add_listener(self, fn: Callable[[dict], None]) -> None:
        self._listeners.append(fn)

    def validate(self, cfg: dict) -> dict:
        c = {**DEFAULT_RECORD_CFG, **{k: v for k, v in cfg.items() if k in DEFAULT_RECORD_CFG}}
        if c["mode"] not in ("manual", "timer", "sequence"):
            raise ValueError("Invalid recording mode")
        if c["kind"] not in ("video", "timelapse"):
            raise ValueError("Invalid capture kind")
        if c["codec"] not in CODECS:
            raise ValueError("Invalid codec")
        if self.codecs and not self.codecs.get(c["codec"]):
            raise ValueError(f"Codec {c['codec']} is not supported on this machine")
        c["fps"] = float(min(25.0, max(0.2, float(c["fps"]))))
        c["timelapse_interval_s"] = float(min(86400, max(1, float(c["timelapse_interval_s"]))))
        c["quality"] = int(min(100, max(10, int(c["quality"]))))
        c["scale"] = int(min(16, max(1, int(c["scale"]))))
        c["split_minutes"] = int(min(1440, max(0, int(c["split_minutes"]))))
        for k in ("smooth", "overlay", "save_raw", "calibrate_before"):
            c[k] = bool(c[k])
        if c["frame_policy"] not in ("realtime", "unique"):
            raise ValueError("Invalid frame policy")
        c["duration_s"] = int(max(1, int(c["duration_s"])))
        c["on_s"] = int(max(1, int(c["on_s"])))
        c["off_s"] = int(max(0, int(c["off_s"])))
        c["cycles"] = int(max(0, int(c["cycles"])))
        if c["end_type"] not in ("duration", "at"):
            raise ValueError("Invalid end type")
        start = parse_local(c["start_at"]) if c["start_at"] else None
        if c["mode"] == "timer" and c["end_type"] == "at":
            end = parse_local(c["end_at"])
            if end is None:
                raise ValueError("Please choose an end time")
            if end <= (start or time.time()) + 1:
                raise ValueError("End time must be after start time")
        return c

    def save_config(self, cfg: dict) -> dict:
        if self.active:
            raise RuntimeError("Cannot modify config while recording is active")
        c = self.validate(cfg)
        self.cfg = c
        self.storage.record_cfg = c
        self.storage.save()
        self.emit()
        return c

    def start(self, cfg: dict | None = None) -> dict:
        with self._lock:
            if self.active:
                raise RuntimeError("A recording session is already active")
            c = self.validate(cfg if cfg is not None else self.cfg)
            self.cfg = c
            self.storage.record_cfg = c
            self.storage.save()
            self.storage.ensure()
            free = shutil.disk_usage(self.storage.root).free
            if free < LOW_DISK_BYTES:
                raise RuntimeError("Disk has less than 1 GB free space")
            now = time.time()
            self.session_start = now
            self.session_end = None
            kind_dir = self.storage.photos if c["kind"] == "timelapse" else self.storage.videos
            prefix = "TL" if c["kind"] == "timelapse" else "REC"
            self.session_name = f"{prefix}_{stamp(now)[:15]}_{c['mode']}"
            self.session_dir = kind_dir / self.session_name
            self.session_dir.mkdir(parents=True, exist_ok=True)
            self.segments, self.segment, self.cycle = [], None, 0
            self.stop_reason, self.last_error, self.skipped_ticks = None, None, 0
            self.dropped_frames, self.queue_len, self.encode_ms = 0, 0, 0.0
            self.settings_at_start = dict(self.engine.settings)
            self._prev_engine = {"state": self.engine.state, "settings": dict(self.engine.settings)}
            self.planned = self._plan(c, now)
            if HAS_TELEMETRY and EnhancedTelemetryLogger is not None:
                try:
                    self._telemetry_logger = EnhancedTelemetryLogger(interval=1.0)
                    self._telemetry_logger.start()
                    logger.info("TATO Hardware Telemetry Logger started (1Hz daemon).")
                except Exception as exc:
                    logger.warning("Could not start hardware telemetry logger: %s", exc)
                    self._telemetry_logger = None
            self._events_f = open(self.session_dir / "events.csv", "a", newline="", encoding="utf-8")
            self._events_w = csv.writer(self._events_f)
            self._events_w.writerow(["time_iso", "event", "detail"])
            self._stop.clear()
            self.state = "waiting"
            self.log_event("session_created", json.dumps(self.planned, ensure_ascii=False))
            self._write_note()
            self._thread = threading.Thread(target=self._run, name="recorder", daemon=True)
            self._thread.start()
        self.emit()
        return self.status()

    def stop(self, reason: str = "user", wait: float = 0.0) -> None:
        if not self.active:
            return
        if self.stop_reason is None:
            self.stop_reason = reason
        self.state = "stopping"
        self._stop.set()
        self.emit()
        if wait and self._thread is not None:
            self._thread.join(timeout=wait)

    def status(self) -> dict:
        seg = self.segment
        now = time.time()
        frames = sum(s.frames for s in self.segments)
        size = 0
        if self.session_dir is not None and self.active:
            try:
                size = sum(f.stat().st_size for f in self.session_dir.rglob("*") if f.is_file())
            except OSError:
                pass
        return {
            "type": "record",
            "state": self.state,
            "active": self.active,
            "message": self.message,
            "cfg": self.cfg,
            "codecs": [{"key": k, "label": v["label"], "ok": self.codecs.get(k, False), "quality": bool(v.get("quality"))}
                       for k, v in CODECS.items()],
            "session": self.session_name,
            "session_dir": str(self.session_dir) if self.session_dir else None,
            "session_start": iso(self.session_start),
            "elapsed_s": round(now - self.session_start, 1) if self.session_start and self.active else None,
            "cycle": self.cycle,
            "segment": seg.index if seg else None,
            "segment_elapsed_s": round(now - seg.start, 1) if seg and self.state == "recording" else None,
            "next_change": iso(self.next_change),
            "next_change_in_s": round(self.next_change - now, 1) if self.next_change else None,
            "frames": frames,
            "repeated_frames": sum(s.dup_frames for s in self.segments),
            "skipped_ticks": self.skipped_ticks,
            "dropped_frames": self.dropped_frames,
            "queue": self.queue_len,
            "encode_ms": round(self.encode_ms, 1),
            "bytes": size,
            "last_error": self.last_error,
            "stop_reason": self.stop_reason,
        }

    def emit(self) -> None:
        st = self.status()
        for fn in list(self._listeners):
            try:
                fn(st)
            except Exception:
                logger.exception("record listener failed")

    # --------------------------------------------------------- internals
    @staticmethod
    def _plan(c: dict, now: float) -> dict:
        start = parse_local(c["start_at"]) if c["mode"] != "manual" and c["start_at"] else None
        p: dict[str, Any] = {"mode": c["mode"], "start_at": iso(start) if start else "immediately on click"}
        if c["mode"] == "timer":
            if c["end_type"] == "at":
                p["end_at"] = iso(parse_local(c["end_at"]))
            else:
                p["duration_s"] = c["duration_s"]
        if c["mode"] == "sequence":
            p.update(on_s=c["on_s"], off_s=c["off_s"], cycles=c["cycles"] or "unlimited",
                     calibrate_before=c["calibrate_before"])
        return p

    def log_event(self, event: str, detail: str = "") -> None:
        logger.info("[rec] %s %s", event, detail)
        w = self._events_w
        if w is not None:
            try:
                w.writerow([iso(time.time()), event, detail])
                self._events_f.flush()
            except (OSError, ValueError):
                pass

    def _on_engine_status(self, st: dict) -> None:
        if not self.active or self._prev_engine is None:
            return
        prev = self._prev_engine
        if st["state"] != prev["state"]:
            self.log_event(f"camera_{st['state']}", st.get("message", ""))
        for k, v in st["settings"].items():
            if prev["settings"].get(k) != v:
                self.log_event("setting_changed", f"{k}: {prev['settings'].get(k)} -> {v}")
        self._prev_engine = {"state": st["state"], "settings": dict(st["settings"])}

    def _wait_until(self, t: float, state: str, msg: str) -> bool:
        """Sleep until wall time t; returns False if stopped."""
        self.state, self.message, self.next_change = state, msg, t
        self.emit()
        last = 0.0
        while not self._stop.is_set():
            now = time.time()
            if now >= t:
                return True
            if now - last >= STATUS_PERIOD_S:
                last = now
                self.emit()
            self._stop.wait(min(0.5, t - now))
        return False

    def _calibrate(self) -> None:
        self.message = "Calibrating before recording..."
        self.emit()
        self.log_event("calibrate_before_segment")
        self.engine.request_shutter()
        t0 = time.time()
        while time.time() - t0 < 3 and self.engine.state != "calibrating" and not self._stop.is_set():
            time.sleep(0.05)
        while time.time() - t0 < 20 and self.engine.state == "calibrating" and not self._stop.is_set():
            time.sleep(0.05)
        time.sleep(0.3)

    def _new_segment(self, start: float) -> None:
        self.segment = _Segment(self, len(self.segments) + 1, start)
        self.segments.append(self.segment)
        self.log_event("segment_start", self.segment.name)

    def _rotate_segment(self) -> None:
        old = self.segment
        if old is not None:
            old.close()
            self.log_event("segment_end", f"{old.name} frames={old.frames}")
        self._new_segment(time.time())
        self.segment.prepare(self.engine.latest)
        self._write_note()

    def _record_until(self, end: float | None = None, duration: float | None = None) -> None:
        c = self.cfg
        timelapse = c["kind"] == "timelapse"
        period = c["timelapse_interval_s"] if timelapse else 1.0 / c["fps"]
        split = c["split_minutes"] * 60
        self.state, self.message = "recording", "Opening output file..."
        self.emit()
        self._new_segment(time.time())
        # Opening the encoder can take ~1 s (Windows Media Foundation H.264);
        # the segment officially starts once the writer is ready, and a
        # duration is counted from that moment so no recording time is lost.
        self.segment.prepare(self.engine.latest)
        self.segment.start = time.time()
        if duration is not None:
            end = self.segment.start + duration
        self.message = "Recording"
        self.next_change = end
        self._write_note()
        self.emit()

        # The tick loop below only samples frames on a steady clock; rendering
        # and encoding happen on a separate writer thread behind a queue, so a
        # slow encoder (e.g. lossless FFV1 at 1920x1440) never disturbs the
        # sampling clock. If the encoder is slower than the frame rate for a
        # long time the queue fills up and frames are dropped (and counted).
        writer = _WriterThread(self)
        writer.start()
        last_seq = None
        gap_logged = False
        drop_logged = False
        seg_start = time.time()
        next_tick = time.monotonic()
        last_status = last_disk = 0.0
        while not self._stop.is_set():
            now = time.time()
            if end is not None and now >= end:
                break
            if writer.error is not None:
                self.last_error = str(writer.error)
                self.stop_reason = f"write error: {writer.error}"
                break
            mono = time.monotonic()
            if mono < next_tick:
                self._stop.wait(min(next_tick - mono, 0.2))
                continue
            next_tick += period
            behind = time.monotonic() - next_tick
            if behind > max(1.0, period):
                skipped = int(behind / period)
                self.skipped_ticks += skipped
                next_tick += skipped * period
                self.log_event("ticks_skipped", f"{skipped} (host CPU overloaded)")
            snap = self.engine.latest
            calibrating = self.engine.state == "calibrating"
            age = (time.monotonic() - snap.t_mono) if snap is not None else None
            if snap is None or (age > GAP_LIMIT_S and not (calibrating and age < 30)):
                if not gap_logged:
                    self.log_event("gap_start", "no frames from camera")
                    gap_logged = True
            else:
                if gap_logged:
                    self.log_event("gap_end")
                    gap_logged = False
                is_new = snap.seq != last_seq
                if is_new or (c["frame_policy"] == "realtime" and not timelapse):
                    if writer.offer((snap, is_new, calibrating or age > 0.5, now)):
                        drop_logged = False
                    else:
                        self.dropped_frames += 1
                        if not drop_logged:
                            self.log_event("frames_dropped", "encoder falling behind — lower resolution/FPS or change codec")
                            drop_logged = True
                    last_seq = snap.seq
            if split and not timelapse and now - seg_start >= split:
                writer.offer("rotate", block=True)
                seg_start = now
            if now - last_status >= STATUS_PERIOD_S:
                last_status = now
                self.queue_len = writer.q.qsize()
                self.encode_ms = writer.encode_ms
                self.emit()
            if now - last_disk >= 10:
                last_disk = now
                if shutil.disk_usage(self.session_dir).free < LOW_DISK_BYTES:
                    self.stop_reason = "low disk space (< 1 GB)"
                    self.log_event("low_disk")
                    self._stop.set()
        # flush everything still queued, then close the files
        loop_end = time.time()
        pending = writer.q.qsize()
        if pending:
            self.message = f"Flushing {pending} queued frame(s)..."
            self.emit()
        writer.offer(None, block=True)
        writer.join()
        if writer.error is not None and self.last_error is None:
            self.last_error = str(writer.error)
            self.stop_reason = f"write error: {writer.error}"
        self.queue_len = 0
        seg = self.segment
        if seg is not None:
            if seg.end is None:
                # the segment covers the sampled time, not the time spent
                # flushing a backlog to disk afterwards
                seg.end = max(seg.start, loop_end)
            seg.close()
            self.log_event("segment_end", f"{seg.name} frames={seg.frames} new={seg.new_frames}")
        self._write_note()

    def _run(self) -> None:
        _keep_awake(True)
        c = self.cfg
        try:
            start = parse_local(c["start_at"]) if c["mode"] != "manual" and c["start_at"] else None
            if start and start > time.time():
                if not self._wait_until(start, "waiting", "Waiting for scheduled start"):
                    return
            self.log_event("session_start")
            if c["mode"] == "manual":
                self._record_until(None)
            elif c["mode"] == "timer":
                if c["end_type"] == "at":
                    self._record_until(end=parse_local(c["end_at"]))
                else:
                    self._record_until(duration=c["duration_s"])
                if not self._stop.is_set():
                    self.stop_reason = "timer duration elapsed"
            else:
                while not self._stop.is_set():
                    self.cycle += 1
                    if c["calibrate_before"]:
                        self._calibrate()
                        if self._stop.is_set():
                            break
                    self._record_until(duration=c["on_s"])
                    if self._stop.is_set():
                        break
                    if c["cycles"] and self.cycle >= c["cycles"]:
                        self.stop_reason = f"completed {c['cycles']} cycle(s)"
                        break
                    if c["off_s"] > 0:
                        self.log_event("off_start", f"pausing {c['off_s']} s")
                        if not self._wait_until(time.time() + c["off_s"], "off", "Resting between sequence cycles"):
                            break
        except Exception as e:
            logger.exception("Recorder crashed")
            self.last_error = str(e)
            self.stop_reason = f"error: {e}"
        finally:
            if self.segment is not None:
                self.segment.close()
            self.session_end = time.time()
            if self._telemetry_logger is not None:
                try:
                    tel_path = self.session_dir / "telemetry.csv"
                    df_tel = self._telemetry_logger.stop(path=str(tel_path))
                    self.log_event("telemetry_saved", f"Da luu {len(df_tel)} ban ghi telemetry vao telemetry.csv")
                except Exception as exc:
                    logger.warning("Error saving hardware telemetry: %s", exc)
                self._telemetry_logger = None
            if self.stop_reason is None:
                self.stop_reason = "stopped by user"
            self.log_event("session_end", self.stop_reason)
            self._write_note()
            if self._events_f is not None:
                try:
                    self._events_f.close()
                except OSError:
                    pass
            self._events_f = self._events_w = None
            self.state, self.message, self.next_change = "idle", f"Stopped: {self.stop_reason}", None
            _keep_awake(False)
            self._thread = None
            self.emit()

    # ------------------------------------------------------------ notes
    def _describe_mode(self) -> str:
        c = self.cfg
        if c["mode"] == "manual":
            return "Manual — record from Start until Stop"
        if c["mode"] == "timer":
            end = (f"until {human_dt(parse_local(c['end_at']))}" if c["end_type"] == "at"
                   else f"trong {human_dur(c['duration_s'])}")
            return f"Timer — record {end}"
        cyc = f"{c['cycles']} cycle(s)" if c["cycles"] else "repeat until stopped"
        return f"Sequence — ON {human_dur(c['on_s'])}, OFF {human_dur(c['off_s'])}, {cyc}"

    def _write_note(self) -> None:
        if self.session_dir is None:
            return
        c, s, dev = self.cfg, self.settings_at_start, self.engine.device_info
        segs = [seg.summary() for seg in self.segments]
        h = w = None
        if self.segments and self.segments[0].size:
            w, h = self.segments[0].size
        session = {
            "session": self.session_name,
            "software": f"uti120-web v{__version__}",
            "created": iso(self.session_start),
            "ended": iso(self.session_end),
            "stop_reason": self.stop_reason,
            "plan": self.planned,
            "record_config": c,
            "camera_settings_at_start": s,
            "device": dev,
            "segments": segs,
            "dropped_frames": self.dropped_frames,
            "skipped_ticks": self.skipped_ticks,
            "raw_format": {
                "file": "*_temps.raw", "dtype": "int16 little-endian", "scale": RAW_SCALE,
                "decode": "temp_c = value / 50", "frame_shape": "height x width (see frames.csv)",
                "rows": "one block per row of *_frames.csv",
            },
        }
        try:
            (self.session_dir / "session.json").write_text(
                json.dumps(session, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError as e:
            logger.warning("Could not write session.json: %s", e)
            return
        codec = CODECS[c["codec"]]
        res = f"{w}x{h}" if w else f"{120 * c['scale']}x{90 * c['scale']} (or rotated 90°)"
        lines = [
            "UTi120 — THERMAL CAMERA RECORDING",
            "=" * 60,
            f"Session          : {self.session_name}",
            f"Mode             : {self._describe_mode()}",
            f"Planned start    : {self.planned.get('start_at')}",
            f"Session created  : {human_dt(self.session_start)}",
            f"Ended at         : {human_dt(self.session_end)}" + (f"  ({self.stop_reason})" if self.session_end else "  (recording)"),
            f"Session duration : {human_dur((self.session_end or time.time()) - (self.session_start or time.time()))}",
            "",
            "RECORDING SETTINGS",
            "-" * 60,
        ]
        if c["kind"] == "timelapse":
            lines += [f"Type             : Timelapse images, every {c['timelapse_interval_s']:g} s",
                      f"Color image      : ×{c['scale']} ({120 * c['scale']}x{90 * c['scale']}), interpolation {'bicubic' if c['smooth'] else 'none'}",
                      f"Radiometric TIFF : {'yes' if c['save_raw'] else 'no'}"]
        else:
            lines += [f"Type             : Video",
                      f"Resolution       : {res} (native 120x90, scale ×{c['scale']}, interpolation {'bicubic' if c['smooth'] else 'none'})",
                      f"FPS              : {c['fps']:g}",
                      f"Codec            : {codec['label']}" + (f", quality {c['quality']}" if codec.get("quality") else ""),
                      f"Frame policy     : {'real-time (repeat last frame during pause)' if c['frame_policy'] == 'realtime' else 'unique frames only'}",
                      f"File splitting   : {('every ' + str(c['split_minutes']) + ' min') if c['split_minutes'] else 'disabled'}",
                      f"Raw thermal data : {'yes (*_temps.raw)' if c['save_raw'] else 'no'}"]
        lines += [f"Burnt-in overlay : {'yes (timestamp, center/max/min, colorbar)' if c['overlay'] else 'no'}"]
        if c["mode"] == "sequence":
            lines += [f"Calibrate pre-cycle: {'yes' if c['calibrate_before'] else 'no'}"]
        pal = PALETTES[int(s.get("palette", 5)) % len(PALETTES)][0]
        cal = s.get("cal_interval", 60)
        lines += [
            "",
            "CAMERA SETTINGS AT START",
            "-" * 60,
            f"Device           : {dev.get('vendor', '')} {dev.get('model', '')}  serial {dev.get('serial', '-')}  FW {dev.get('sw_version', '-')}",
            f"Palette          : {pal}",
            f"Emissivity       : {s.get('emissivity')}",
            f"Ambient temp     : {s.get('ambient_temp')} °C",
            f"Brightness / Contrast: {s.get('brightness')} / {s.get('contrast')}",
            f"Noise filter (TFF): {s.get('tff_std')}",
            f"Lock range       : {'yes' if s.get('lock_range') else 'no'}",
            f"Rotation / Flip  : {s.get('rotation')}° / {'yes' if s.get('flip') else 'no'}",
            f"Auto-calibration : {('every ' + str(cal) + ' s') if cal else 'drift-triggered only'}",
            "(Any setting changes during recording are logged in events.csv)",
            "",
            f"RECORDED SEGMENTS ({len(segs)})",
            "-" * 60,
        ]
        for sg in segs:
            lines.append(f"#{sg['index']:03d}  {human_dt(parse_iso(sg['start']))} → {human_dt(parse_iso(sg['end'])) if sg['end'] else '(recording)'}"
                         f"  {human_dur(sg['duration_s'])}  frames={sg['frames']} (new {sg['new_frames']}, repeated {sg['repeated_frames']})")
            for f in sg["files"]:
                lines.append(f"       {f}")
        if self.dropped_frames or self.skipped_ticks:
            lines += ["", f"WARNING: {self.dropped_frames} frames dropped because encoder fell behind, "
                          f"{self.skipped_ticks} ticks skipped due to slow host CPU. See *_frames.csv for exact timestamps."]
        else:
            lines += ["", "No frames dropped (host kept up with target FPS)."]
        lines += [
            "",
            "DATA FORMAT NOTES",
            "-" * 60,
            "* *_frames.csv: 1 row per video frame; is_new_frame=0 indicates a repeated frame",
            "  (during ~2-3s shutter calibration), calibrating=1 flags those frames.",
            "* *_temps.raw: int16 little-endian, temp °C = value / 50, each frame = width*height values,",
            "  matching video rotation/flip orientation. Read in Python via:",
            "    import numpy as np, pandas as pd",
            "    f = pd.read_csv('segXXX_frames.csv'); h, w = f.height[0], f.width[0]",
            "    temps = np.fromfile('segXXX_temps.raw', '<i2').reshape(-1, h, w) / 50.0",
            "* events.csv: calibrations, disconnects, setting changes, file splits, segment start/end.",
        ]
        try:
            (self.session_dir / "NOTE.txt").write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
        except OSError as e:
            logger.warning("Could not write NOTE.txt: %s", e)


def parse_iso(s: str | None) -> float | None:
    return dt.datetime.fromisoformat(s).timestamp() if s else None


def _keep_awake(on: bool) -> None:
    """Prevent Windows from sleeping while a session is active."""
    if sys.platform != "win32":
        return
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(
            ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))
    except Exception:
        pass


def list_dir(path: str | None) -> dict:
    """Directory listing for the in-page folder picker (folders only)."""
    drives: list[str] = []
    if sys.platform == "win32":
        import string
        drives = [f"{d}:\\" for d in string.ascii_uppercase if os.path.exists(f"{d}:\\")]
    if not path:
        p = Path.home()
    else:
        p = Path(path).expanduser()
    p = p.resolve()
    if not p.is_dir():
        raise ValueError("Folder does not exist")
    dirs = []
    try:
        for e in sorted(os.scandir(p), key=lambda e: e.name.lower()):
            try:
                if e.is_dir() and not e.name.startswith(("$", ".")):
                    dirs.append(e.name)
            except OSError:
                continue
    except PermissionError as e:
        raise ValueError("Permission denied to read this folder") from e
    parent = str(p.parent) if p.parent != p else None
    return {"path": str(p), "parent": parent, "dirs": dirs, "drives": drives,
            "home": str(Path.home()), "sep": os.sep}
