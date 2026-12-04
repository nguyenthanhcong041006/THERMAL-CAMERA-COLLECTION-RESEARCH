"""
Interactive Radiometric Thermal Viewer for UNI-T UTi120M *_temps.raw files.
Streams multi-GB int16 raw thermal matrices (temp_c = raw / 50.0) via np.memmap
with frame scrubbing slider, play/pause, peak jump, ROI overlay, and live mouse
hover temperature readout (°C).
"""
import os
import json
import argparse
from pathlib import Path
from typing import Optional, Dict, Any

import numpy as np
import pandas as pd


def resolve_raw_path(input_path: Optional[str], default_dir: str = "collect_dataset/outputs/videos") -> Path:
    """Resolves a *_temps.raw path from CLI argument, directory, or file dialog."""
    if input_path:
        p = Path(input_path)
        if p.is_dir():
            raws = sorted(p.glob("*_temps.raw"))
            if not raws:
                raise FileNotFoundError(f"No *_temps.raw files found inside folder: {p}")
            return raws[0]
        if p.is_file():
            return p
        raise FileNotFoundError(f"Path not found: {p}")

    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    init_dir = str(Path(default_dir).resolve()) if Path(default_dir).exists() else os.getcwd()
    chosen = filedialog.askopenfilename(
        title="Select UTi120M *_temps.raw file",
        initialdir=init_dir,
        filetypes=[("UTi120 Raw Thermal", "*_temps.raw"), ("All RAW files", "*.raw"), ("All files", "*.*")],
    )
    root.destroy()
    if not chosen:
        raise SystemExit("No file selected.")
    return Path(chosen)


def load_raw_session(
    raw_path: Path, width_override: Optional[int] = None, height_override: Optional[int] = None
) -> Dict[str, Any]:
    """Loads companion *_frames.csv metadata (if present) and opens np.memmap."""
    csv_path = raw_path.with_name(raw_path.name.replace("_temps.raw", "_frames.csv"))
    frames_df: Optional[pd.DataFrame] = None
    h, w = height_override, width_override

    if csv_path.exists():
        use_cols = ["frame_index", "time_iso", "height", "width", "is_new_frame", "calibrating", "max_c", "min_c", "center_c"]
        avail = pd.read_csv(csv_path, nrows=1).columns.tolist()
        frames_df = pd.read_csv(csv_path, usecols=[c for c in use_cols if c in avail])
        if h is None and "height" in frames_df.columns:
            h = int(frames_df["height"].iloc[0])
        if w is None and "width" in frames_df.columns:
            w = int(frames_df["width"].iloc[0])

    if h is None or w is None:
        h, w = 120, 90

    file_bytes = raw_path.stat().st_size
    frame_bytes = h * w * 2
    if file_bytes % frame_bytes != 0:
        raise ValueError(
            f"Raw file size ({file_bytes} B) is not divisible by frame size {h}x{w}x2 ({frame_bytes} B). "
            f"Try specifying --width and --height explicitly."
        )
    n_frames = file_bytes // frame_bytes
    if frames_df is not None and len(frames_df) != n_frames:
        n_frames = min(n_frames, len(frames_df))
        frames_df = frames_df.iloc[:n_frames].reset_index(drop=True)

    mm = np.memmap(raw_path, dtype="<i2", mode="r", shape=(n_frames, h, w))

    peak_idx = 0
    if frames_df is not None and "max_c" in frames_df.columns:
        valid = pd.Series(True, index=frames_df.index)
        if "is_new_frame" in frames_df.columns:
            valid &= frames_df["is_new_frame"] == 1
        if "calibrating" in frames_df.columns:
            valid &= frames_df["calibrating"] == 0
        sub = frames_df[valid] if valid.any() else frames_df
        peak_idx = int(sub["max_c"].idxmax())
    else:
        step = max(1, n_frames // 500)
        sample_max = [float(mm[i].max()) for i in range(0, n_frames, step)]
        peak_idx = int(np.argmax(sample_max) * step)

    return {
        "raw_path": raw_path,
        "csv_path": csv_path if csv_path.exists() else None,
        "mm": mm,
        "n_frames": n_frames,
        "height": h,
        "width": w,
        "frames_df": frames_df,
        "peak_idx": peak_idx,
    }


def load_matching_rois(h: int, w: int) -> Dict[str, Dict[str, int]]:
    """Loads matching portrait or landscape ROIs from configs/thermal_rois.json if present."""
    rois_file = Path(__file__).resolve().parents[1] / "configs" / "thermal_rois.json"
    if not rois_file.exists():
        return {}
    cfg = json.loads(rois_file.read_text(encoding="utf-8"))
    key = "rois_portrait" if h > w else "rois"
    return cfg.get(key, {})


def launch_viewer(session: Dict[str, Any], start_frame: int = 0, cmap_name: str = "inferno") -> None:
    """Opens interactive Matplotlib TkAgg thermal viewer with slider and live hover readout."""
    import matplotlib
    matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    from matplotlib.widgets import Slider, Button

    mm = session["mm"]
    n_frames = session["n_frames"]
    h, w = session["height"], session["width"]
    frames_df = session["frames_df"]
    peak_idx = session["peak_idx"]
    rois = load_matching_rois(h, w)

    state: Dict[str, Any] = {
        "idx": max(0, min(int(start_frame), n_frames - 1)),
        "playing": False,
        "lock_scale": False,
        "show_rois": False,
        "cmaps": ["inferno", "hot", "jet", "viridis", "gray"],
        "cmap_idx": 0,
        "current_map": None,
        "updating_slider": False,
    }
    if cmap_name in state["cmaps"]:
        state["cmap_idx"] = state["cmaps"].index(cmap_name)

    fig, ax = plt.subplots(figsize=(8.6, 7.6))
    plt.subplots_adjust(left=0.10, right=0.86, top=0.89, bottom=0.20)
    try:
        fig.canvas.manager.set_window_title(f"UTi120M Raw Viewer - {session['raw_path'].name}")
    except Exception:
        pass

    init_map = mm[state["idx"]].astype(np.float32) / 50.0
    state["current_map"] = init_map
    im = ax.imshow(init_map, cmap=state["cmaps"][state["cmap_idx"]], interpolation="nearest")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Temperature (°C)", fontsize=10)
    ax.set_xlabel(f"Pixel X ({w} px)")
    ax.set_ylabel(f"Pixel Y ({h} px)")

    roi_patches = []
    roi_texts = []
    roi_colors = {
        "gpu_backplate": "#38bdf8",
        "gpu_heatsink": "#22c55e",
        "gpu_exhaust": "#facc15",
        "cpu_heatsink": "#e879f9",
        "enclosure": "#ffffff",
    }
    for rname, c in rois.items():
        rect = patches.Rectangle(
            (c["x1"], c["y1"]), c["x2"] - c["x1"], c["y2"] - c["y1"],
            linewidth=1.3, edgecolor=roi_colors.get(rname, "cyan"),
            facecolor="none", linestyle="--", visible=False,
        )
        txt = ax.text(
            c["x1"] + 1, c["y1"] + 3, rname, va="top",
            color=roi_colors.get(rname, "cyan"), fontsize=6.5, fontweight="bold", visible=False,
            bbox=dict(facecolor="black", alpha=0.55, edgecolor="none", pad=0.5),
        )
        ax.add_patch(rect)
        roi_patches.append(rect)
        roi_texts.append(txt)

    hover_text = fig.text(
        0.50, 0.145, "Hover cursor over thermal image to inspect pixel temperature (°C)",
        ha="center", va="center", fontsize=10, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#f1f5f9", edgecolor="#94a3b8"),
    )

    def _frame_meta_str(idx: int, tmap: np.ndarray) -> str:
        t_min, t_mean, t_max = float(tmap.min()), float(tmap.mean()), float(tmap.max())
        extra = ""
        if frames_df is not None and idx < len(frames_df):
            r = frames_df.iloc[idx]
            ts = str(r.get("time_iso", ""))[:19].replace("T", " ")
            flags = []
            if "calibrating" in r and int(r["calibrating"]) == 1:
                flags.append("CALIBRATING")
            if "is_new_frame" in r and int(r["is_new_frame"]) == 0:
                flags.append("REPEATED")
            flag_str = f" | [{' / '.join(flags)}]" if flags else ""
            extra = f" | {ts}{flag_str}"
        return f"Frame {idx:,} / {n_frames - 1:,}{extra}\nMin={t_min:.1f}°C | Mean={t_mean:.1f}°C | Max={t_max:.1f}°C"

    def _coord_fmt(x: float, y: float) -> str:
        tmap = state["current_map"]
        ix, iy = int(round(x)), int(round(y))
        if tmap is not None and 0 <= ix < w and 0 <= iy < h:
            return f"x={ix}, y={iy}  |  Temp = {float(tmap[iy, ix]):.2f} °C"
        return f"x={x:.1f}, y={y:.1f}"

    ax.format_coord = _coord_fmt

    def render_frame(idx: int, sync_slider: bool = True) -> None:
        idx = max(0, min(int(idx), n_frames - 1))
        state["idx"] = idx
        tmap = mm[idx].astype(np.float32) / 50.0
        state["current_map"] = tmap
        im.set_data(tmap)
        if not state["lock_scale"]:
            vmin, vmax = float(tmap.min()), float(tmap.max())
            if vmax <= vmin:
                vmax = vmin + 0.5
            im.set_clim(vmin, vmax)
        ax.set_title(_frame_meta_str(idx, tmap), fontsize=10, fontweight="bold")
        if sync_slider and int(round(slider.val)) != idx:
            state["updating_slider"] = True
            slider.set_val(idx)
            state["updating_slider"] = False
        fig.canvas.draw_idle()

    ax_slider = fig.add_axes([0.12, 0.085, 0.72, 0.032])
    slider = Slider(ax_slider, "Frame", 0, max(1, n_frames - 1), valinit=state["idx"], valstep=1, valfmt="%d")

    ax_prev = fig.add_axes([0.08, 0.02, 0.09, 0.042])
    ax_play = fig.add_axes([0.18, 0.02, 0.11, 0.042])
    ax_next = fig.add_axes([0.30, 0.02, 0.09, 0.042])
    ax_peak = fig.add_axes([0.41, 0.02, 0.12, 0.042])
    ax_lock = fig.add_axes([0.55, 0.02, 0.13, 0.042])
    ax_rois = fig.add_axes([0.70, 0.02, 0.10, 0.042])
    ax_cmap = fig.add_axes([0.82, 0.02, 0.11, 0.042])

    btn_prev = Button(ax_prev, "< Prev")
    btn_play = Button(ax_play, "Play")
    btn_next = Button(ax_next, "Next >")
    btn_peak = Button(ax_peak, f"Peak ({peak_idx})")
    btn_lock = Button(ax_lock, "Lock: OFF")
    btn_rois = Button(ax_rois, "ROIs: OFF")
    btn_cmap = Button(ax_cmap, state["cmaps"][state["cmap_idx"]])

    timer = fig.canvas.new_timer(interval=80)

    def _on_tick() -> None:
        if state["playing"]:
            render_frame((state["idx"] + 1) % n_frames, sync_slider=True)

    timer.add_callback(_on_tick)
    timer.start()

    def _on_slider(val: float) -> None:
        if not state["updating_slider"]:
            render_frame(int(round(val)), sync_slider=False)

    def _toggle_play(_event=None) -> None:
        state["playing"] = not state["playing"]
        btn_play.label.set_text("Pause" if state["playing"] else "Play")
        fig.canvas.draw_idle()

    def _toggle_lock(_event=None) -> None:
        state["lock_scale"] = not state["lock_scale"]
        btn_lock.label.set_text("Lock: ON" if state["lock_scale"] else "Lock: OFF")
        render_frame(state["idx"], sync_slider=False)

    def _toggle_rois(_event=None) -> None:
        state["show_rois"] = not state["show_rois"]
        for r in roi_patches:
            r.set_visible(state["show_rois"])
        for t in roi_texts:
            t.set_visible(state["show_rois"])
        btn_rois.label.set_text("ROIs: ON" if state["show_rois"] else "ROIs: OFF")
        fig.canvas.draw_idle()

    def _cycle_cmap(_event=None) -> None:
        state["cmap_idx"] = (state["cmap_idx"] + 1) % len(state["cmaps"])
        cm = state["cmaps"][state["cmap_idx"]]
        im.set_cmap(cm)
        btn_cmap.label.set_text(cm)
        fig.canvas.draw_idle()

    def _on_hover(event) -> None:
        if event.inaxes == ax and event.xdata is not None and event.ydata is not None:
            ix, iy = int(round(event.xdata)), int(round(event.ydata))
            tmap = state["current_map"]
            if tmap is not None and 0 <= ix < w and 0 <= iy < h:
                temp_val = float(tmap[iy, ix])
                hover_text.set_text(f"Cursor: x={ix}, y={iy}   |   Temperature = {temp_val:.2f} °C")
                fig.canvas.draw_idle()

    def _on_key(event) -> None:
        k = event.key or ""
        if k == "right":
            render_frame(state["idx"] + 1)
        elif k == "left":
            render_frame(state["idx"] - 1)
        elif k == "shift+right":
            render_frame(state["idx"] + 100)
        elif k == "shift+left":
            render_frame(state["idx"] - 100)
        elif k == " ":
            _toggle_play()
        elif k == "p":
            render_frame(peak_idx)
        elif k == "l":
            _toggle_lock()
        elif k == "r":
            _toggle_rois()

    slider.on_changed(_on_slider)
    btn_prev.on_clicked(lambda _e: render_frame(state["idx"] - 1))
    btn_next.on_clicked(lambda _e: render_frame(state["idx"] + 1))
    btn_play.on_clicked(_toggle_play)
    btn_peak.on_clicked(lambda _e: render_frame(peak_idx))
    btn_lock.on_clicked(_toggle_lock)
    btn_rois.on_clicked(_toggle_rois)
    btn_cmap.on_clicked(_cycle_cmap)
    fig.canvas.mpl_connect("motion_notify_event", _on_hover)
    fig.canvas.mpl_connect("key_press_event", _on_key)

    render_frame(state["idx"], sync_slider=True)
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive UTi120M *_temps.raw Thermal Viewer")
    parser.add_argument(
        "--path", type=str, default=None,
        help="Path to *_temps.raw file or REC_* folder (opens file dialog if omitted)"
    )
    parser.add_argument("--frame", type=int, default=0, help="Initial frame index to display")
    parser.add_argument("--cmap", type=str, default="inferno", help="Initial Matplotlib colormap")
    parser.add_argument("--width", type=int, default=None, help="Override frame width if no CSV is present")
    parser.add_argument("--height", type=int, default=None, help="Override frame height if no CSV is present")
    parser.add_argument("--check_only", action="store_true", help="Verify raw stream metadata without opening GUI")
    args = parser.parse_args()

    raw_path = resolve_raw_path(args.path)
    session = load_raw_session(raw_path, width_override=args.width, height_override=args.height)
    f0 = session["mm"][0].astype(np.float32) / 50.0
    fp = session["mm"][session["peak_idx"]].astype(np.float32) / 50.0

    print(f"[+] Raw file : {session['raw_path']}")
    print(f"[+] Frames   : {session['n_frames']} ({session['height']}x{session['width']} int16 / 50.0)")
    print(f"[+] Frame 0  : Min={f0.min():.2f} C, Max={f0.max():.2f} C")
    print(f"[+] Peak idx : {session['peak_idx']} (Max={fp.max():.2f} C)")

    if args.check_only:
        return
    launch_viewer(session, start_frame=args.frame, cmap_name=args.cmap)


if __name__ == "__main__":
    main()
