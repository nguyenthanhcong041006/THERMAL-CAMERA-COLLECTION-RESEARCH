"""
Publication-Quality Research Figures Generator for TATO v2 (Real ENT + Baseline).
Generates 8 camera-ready figures (300 DPI PNG & vector PDF) directly from real
11-run ENT full-modal measurements, 1Hz synchronized IR + AMD RX 570 timeseries,
memmapped UTi120M thermograms, real 5-Fold OOF predictions, real RF importances,
and real RQ2 Ablation outputs.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import json
import argparse
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

from src.predictors.static_predictors import StaticPredictorSuite

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 10.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.titlesize": 13,
    "figure.titleweight": "bold",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

ORGAN_COLORS = {"Throat": "#dc2626", "Nose": "#2563eb", "Ear": "#059669"}
ORGAN_LABELS = {"Throat": "Throat (BAGLS Seg, FP32)", "Nose": "Nose (Cls, AMP)", "Ear": "Ear (Cls, AMP)"}
MODEL_PALETTE = ["#2563eb", "#dc2626", "#059669", "#d97706"]


def _save_fig(fig: plt.Figure, output_dir: str, stem: str):
    fig.savefig(os.path.join(output_dir, f"{stem}.png"))
    fig.savefig(os.path.join(output_dir, f"{stem}.pdf"))
    plt.close(fig)


def plot_fig1_pareto(df_fm: pd.DataFrame, output_dir: str):
    """Figure 1: Energy-Time & Energy-Quality Pareto Frontiers (11 Real ENT Runs)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4))
    valid = df_fm[df_fm["target_reached"] == 1].copy()
    valid["time_min"] = valid["target_time_to_target_s"] / 60.0

    # Custom non-overlapping offsets keyed by (organ, backbone)
    offsets_a = {
        ("Throat", "U-Net lite"): (-100, 10),
        ("Throat", "U-Net ResNet-18"): (-125, -14),
        ("Throat", "LR-ASPP MobileNetV3"): (-135, -14),
        ("Ear", "ResNet-50"): (-65, 16),
        ("Ear", "Swin-T"): (-24, 24),
        ("Ear", "MobileNetV2"): (14, 10),
        ("Ear", "DenseNet-121"): (14, 22),
        ("Nose", "ResNet-50"): (-45, -20),
        ("Nose", "Swin-T"): (14, -14),
        ("Nose", "MobileNetV2"): (12, 4),
        ("Nose", "DenseNet-121"): (14, -24),
    }
    offsets_b = {
        ("Throat", "U-Net lite"): (-32, 14),
        ("Throat", "U-Net ResNet-18"): (-60, -18),
        ("Throat", "LR-ASPP MobileNetV3"): (-45, 12),
        ("Ear", "ResNet-50"): (32, -2),
        ("Ear", "Swin-T"): (40, -14),
        ("Ear", "MobileNetV2"): (14, 2),
        ("Ear", "DenseNet-121"): (32, -36),
        ("Nose", "ResNet-50"): (50, -2),
        ("Nose", "Swin-T"): (42, 10),
        ("Nose", "MobileNetV2"): (-4, 16),
        ("Nose", "DenseNet-121"): (18, 22),
    }

    for organ, grp in valid.groupby("organ"):
        ax1.scatter(
            grp["time_min"], grp["target_energy_to_target_wh"],
            color=ORGAN_COLORS.get(organ, "#4b5563"), s=90, edgecolors="k", linewidth=0.8,
            label=ORGAN_LABELS.get(organ, organ), zorder=4
        )
    for _, r in valid.iterrows():
        ox, oy = offsets_a.get((r["organ"], r["backbone"]), (6, 6))
        ax1.annotate(
            f"{r['backbone']} ({r['organ']})",
            (r["time_min"], r["target_energy_to_target_wh"]),
            textcoords="offset points", xytext=(ox, oy), fontsize=7.3,
            arrowprops=dict(arrowstyle="-", color="gray", lw=0.6, alpha=0.7), zorder=5
        )
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(0.3, 45.0)
    ax1.set_ylim(0.28, 55.0)
    ax1.set_xlabel("Time to Target $Q^*$ (minutes, log scale)")
    ax1.set_ylabel("Energy to Target $\widehat{E}_{target}$ (Wh, log scale)")
    ax1.set_title("(a) Time vs. Energy-to-Target Trade-off")
    ax1.grid(True, which="both", linestyle="--", alpha=0.4)
    ax1.legend(loc="upper left", frameon=True, fontsize=8.0)

    for organ, grp in valid.groupby("organ"):
        ax2.scatter(
            grp["full_run_energy_wh"], grp["best_quality_score"],
            color=ORGAN_COLORS.get(organ, "#4b5563"), s=90, edgecolors="k", linewidth=0.8,
            label=ORGAN_LABELS.get(organ, organ), zorder=4
        )
        srt = grp.sort_values("full_run_energy_wh")
        ax2.plot(srt["full_run_energy_wh"], srt["best_quality_score"],
                 color=ORGAN_COLORS.get(organ, "#4b5563"), linestyle=":", alpha=0.6, linewidth=1.2)
    for _, r in valid.iterrows():
        ox, oy = offsets_b.get((r["organ"], r["backbone"]), (6, 6))
        ax2.annotate(
            f"{r['backbone']} ({r['organ']})",
            (r["full_run_energy_wh"], r["best_quality_score"]),
            textcoords="offset points", xytext=(ox, oy), fontsize=7.3,
            arrowprops=dict(arrowstyle="-", color="gray", lw=0.6, alpha=0.7), zorder=5
        )
    ax2.set_xlabel("Total 20-Epoch GPU Energy (Wh)")
    ax2.set_ylabel("Best Validation Quality (Dice / Macro-F1)")
    ax2.set_title("(b) 20-Epoch Energy Cost vs. Quality Achieved")
    ax2.set_xlim(-12, 260)
    ax2.set_ylim(0.865, 1.035)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="upper right", frameon=True, fontsize=8.0)

    fig.suptitle("Figure 1: Real-World ENT Energy-Time-Quality Pareto Trade-offs (AMD RX 570)", y=1.01)
    fig.tight_layout()
    _save_fig(fig, output_dir, "fig1_ent_energy_time_pareto")


def plot_fig2_trajectories(df_fm: pd.DataFrame, synced_dir: str, output_dir: str):
    """Figure 2: Real 1Hz GPU Temp, Surface IR Temp & Power Trajectories by Organ."""
    organs = [("Throat", "Throat (BAGLS Seg, FP32)"), ("Nose", "Nose (Cls, AMP)"), ("Ear", "Ear (Cls, AMP)")]
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.0))

    for col_idx, (organ, title) in enumerate(organs):
        ax_t = axes[0, col_idx]
        ax_p = axes[1, col_idx]
        sub = df_fm[df_fm["organ"] == organ]

        for m_idx, (_, r) in enumerate(sub.iterrows()):
            ts_path = os.path.join(synced_dir, f"{r['run_id']}.csv")
            if not os.path.exists(ts_path):
                continue
            ts = pd.read_csv(ts_path)
            if "t_rel_s" not in ts.columns:
                ts["t_rel_s"] = ts["timestamp"] - ts["timestamp"].iloc[0]
            ts["t_min"] = ts["t_rel_s"] / 60.0
            c = MODEL_PALETTE[m_idx % len(MODEL_PALETTE)]

            g_df = ts.dropna(subset=["gpu_temp_current_c"])
            ax_t.plot(g_df["t_min"], g_df["gpu_temp_current_c"], color=c, linewidth=1.6,
                      label=f"{r['backbone']} (GPU)")
            ir_df = ts.dropna(subset=["surface_temp_max_c"])
            ax_t.plot(ir_df["t_min"], ir_df["surface_temp_max_c"], color=c, linewidth=1.1,
                      linestyle="--", alpha=0.75, label=f"{r['backbone']} (IR max)")

            p_df = ts.dropna(subset=["gpu_power_w"]).copy()
            p_df["pwr_smooth"] = p_df["gpu_power_w"].rolling(10, min_periods=1).mean()
            ax_p.plot(p_df["t_min"], p_df["pwr_smooth"], color=c, linewidth=1.5, label=r["backbone"])

        ax_t.axhline(88.0, color="#991b1b", linestyle=":", linewidth=1.3, label="$T_{safe}=88^\\circ$C")
        ax_t.set_title(title)
        ax_t.set_ylabel("Temperature ($^\\circ$C)" if col_idx == 0 else "")
        ax_t.set_ylim(20, 92)
        ax_t.grid(True, linestyle="--", alpha=0.4)
        ax_t.legend(loc="center right", fontsize=7.0, ncol=1, framealpha=0.88)

        ax_p.set_xlabel("Elapsed Time (minutes)")
        ax_p.set_ylabel("GPU Power 10s-Avg (W)" if col_idx == 0 else "")
        ax_p.set_ylim(0, 115)
        ax_p.grid(True, linestyle="--", alpha=0.4)
        ax_p.legend(loc="lower right", fontsize=7.5, framealpha=0.88)

    fig.suptitle("Figure 2: Synchronized 1Hz Silicon Thermal, External IR Surface, and Power Dynamics", y=1.01)
    fig.tight_layout()
    _save_fig(fig, output_dir, "fig2_real_thermal_power_trajectories")


def plot_fig3_ir_thermography_rois(videos_dir: str, synced_dir: str, output_dir: str):
    """Figure 3: Real UTi120M Thermograms, Portrait ROIs, Heating Delta Map & ROI Curves."""
    vdir = os.path.join(videos_dir, "REC_20261128_105728_manual")
    ts_path = os.path.join(synced_dir, "ENT_THROAT_UNET_RESNET18_20261128.csv")
    rois_path = os.path.join("configs", "thermal_rois.json")
    if not (os.path.exists(vdir) and os.path.exists(ts_path) and os.path.exists(rois_path)):
        print("[!] Skipping Figure 3: REC_20261128_105728_manual or synced CSV missing.")
        return

    fcsvs = sorted([f for f in os.listdir(vdir) if f.endswith("_frames.csv")])
    if not fcsvs:
        return
    fc_path = os.path.join(vdir, fcsvs[0])
    raw_path = fc_path.replace("_frames.csv", "_temps.raw")
    frames_df = pd.read_csv(fc_path, usecols=["height", "width", "is_new_frame", "calibrating", "max_c"])
    h, w = int(frames_df["height"].iloc[0]), int(frames_df["width"].iloc[0])
    if not os.path.exists(raw_path):
        return

    mm = np.memmap(raw_path, dtype="<i2", mode="r", shape=(len(frames_df), h, w))
    valid_mask = (frames_df["is_new_frame"] == 1) & (frames_df["calibrating"] == 0)
    valid_idx = np.where(valid_mask.values)[0]
    i_start = int(valid_idx[0])
    i_peak = int(valid_idx[int(np.argmax(frames_df.iloc[valid_idx]["max_c"].values))])
    t_start_map = mm[i_start].astype(np.float32) / 50.0
    t_peak_map = mm[i_peak].astype(np.float32) / 50.0
    del mm

    delta_map = t_peak_map - t_start_map
    rois_portrait = json.loads(open(rois_path, "r", encoding="utf-8").read()).get("rois_portrait", {})

    fig, axes = plt.subplots(1, 4, figsize=(16.0, 4.4))
    vmin = float(min(t_start_map.min(), t_peak_map.min()))
    vmax = float(t_peak_map.max())

    im0 = axes[0].imshow(t_start_map, cmap="inferno", vmin=vmin, vmax=vmax)
    axes[0].set_title(f"(a) Cold Start ($t=0$)\nMax={t_start_map.max():.1f}°C")
    axes[0].set_xlabel("Pixel X (90 px)")
    axes[0].set_ylabel("Pixel Y (120 px)")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04, label="°C")

    im1 = axes[1].imshow(t_peak_map, cmap="inferno", vmin=vmin, vmax=vmax)
    roi_colors = {"gpu_backplate": "#38bdf8", "gpu_heatsink": "#22c55e", "gpu_exhaust": "#facc15",
                  "cpu_heatsink": "#e879f9", "enclosure": "#ffffff"}
    for rname, coords in rois_portrait.items():
        x1, y1, x2, y2 = coords["x1"], coords["y1"], coords["x2"], coords["y2"]
        rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=1.3,
                                 edgecolor=roi_colors.get(rname, "cyan"), facecolor="none", linestyle="--")
        axes[1].add_patch(rect)
        if rname != "enclosure":
            short_lbl = {"gpu_heatsink": "heatsink", "gpu_backplate": "backplate",
                         "gpu_exhaust": "exhaust", "cpu_heatsink": "cpu"}.get(rname, rname)
            axes[1].text(
                x1 + 1, y1 + 4, short_lbl,
                color=roi_colors.get(rname, "cyan"), fontsize=6.0, fontweight="bold", va="top",
                bbox=dict(facecolor="black", alpha=0.58, edgecolor="none", pad=0.5),
            )
    axes[1].set_title(f"(b) Peak Heating + Portrait ROIs\nMax={t_peak_map.max():.1f}°C")
    axes[1].set_xlabel("Pixel X (90 px)")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04, label="°C")

    im2 = axes[2].imshow(delta_map, cmap="coolwarm", vmin=-2.0, vmax=float(np.percentile(delta_map, 99.8)))
    axes[2].set_title(f"(c) Thermal Delta $\\Delta T$\nMax Gain=+{delta_map.max():.1f}°C")
    axes[2].set_xlabel("Pixel X (90 px)")
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04, label="$\\Delta$°C")

    ts = pd.read_csv(ts_path)
    ts["t_min"] = ts["t_rel_s"] / 60.0
    for rname in ["gpu_exhaust", "gpu_heatsink", "gpu_backplate", "cpu_heatsink", "enclosure"]:
        col = f"roi_{rname}_mean_c"
        if col in ts.columns:
            axes[3].plot(ts["t_min"], ts[col], linewidth=1.4, label=rname, color=roi_colors.get(rname) if rname != "enclosure" else "#475569")
    axes[3].set_title("(d) Mean Temp per ROI (U-Net ResNet-18)")
    axes[3].set_xlabel("Elapsed Time (minutes)")
    axes[3].set_ylabel("Mean ROI Temp (°C)")
    axes[3].grid(True, linestyle="--", alpha=0.4)
    axes[3].legend(loc="lower right", fontsize=7.5)

    fig.suptitle("Figure 3: Spatial-Temporal Infrared Thermography & Portrait ROI Analysis (UTi120M)", y=1.03)
    fig.tight_layout()
    _save_fig(fig, output_dir, "fig3_ir_thermography_rois")


def plot_fig4_gpu_vs_ir_coupling(df_fm: pd.DataFrame, synced_dir: str, output_dir: str):
    """Figure 4: On-Chip GPU Junction vs External IR Surface Thermal Coupling."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.0))
    all_gpu, all_ir = [], []

    for _, r in df_fm.iterrows():
        ts_path = os.path.join(synced_dir, f"{r['run_id']}.csv")
        if not os.path.exists(ts_path):
            continue
        ts = pd.read_csv(ts_path).dropna(subset=["gpu_temp_current_c", "surface_temp_max_c"])
        # Stride lightly for crisp plotting without overwhelming PDF points
        sub = ts.iloc[::5] if len(ts) > 500 else ts
        ax1.scatter(sub["surface_temp_max_c"], sub["gpu_temp_current_c"],
                    color=ORGAN_COLORS.get(r["organ"], "#4b5563"), s=10, alpha=0.30, edgecolors="none")
        all_gpu.extend(ts["gpu_temp_current_c"].tolist())
        all_ir.extend(ts["surface_temp_max_c"].tolist())

    all_gpu_arr = np.asarray(all_gpu, dtype=float)
    all_ir_arr = np.asarray(all_ir, dtype=float)
    if len(all_gpu_arr) > 2:
        corr = float(np.corrcoef(all_ir_arr, all_gpu_arr)[0, 1])
        m, b = np.polyfit(all_ir_arr, all_gpu_arr, 1)
        xs = np.linspace(all_ir_arr.min(), all_ir_arr.max(), 100)
        ax1.plot(xs, m * xs + b, "k--", linewidth=1.8, label=f"OLS Fit: $T_{{gpu}} = {m:.2f}T_{{ir}} {b:+.1f}$ ($r={corr:.2f}$)")

    for organ, label in ORGAN_LABELS.items():
        ax1.scatter([], [], color=ORGAN_COLORS[organ], s=50, label=label)
    ax1.set_xlabel("External Chassis Max IR Temp (°C)")
    ax1.set_ylabel("On-Chip GPU Junction Temp (°C)")
    ax1.set_title("(a) Cross-Sensor Correlation Across All 11 Runs (N = 28k+ samples)")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="lower right", frameon=True, fontsize=8.0)

    # Panel (b): Silicon-to-Chassis Thermal Lag on 3 Throat Runs (smoothed trajectories)
    throat_runs = df_fm[df_fm["organ"] == "Throat"]
    for idx, (_, r) in enumerate(throat_runs.iterrows()):
        ts = pd.read_csv(os.path.join(synced_dir, f"{r['run_id']}.csv")).dropna(
            subset=["gpu_temp_current_c", "surface_temp_max_c"]
        )
        ir_s = ts["surface_temp_max_c"].rolling(30, min_periods=1).mean()
        gpu_s = ts["gpu_temp_current_c"].rolling(30, min_periods=1).mean()
        c = MODEL_PALETTE[idx % len(MODEL_PALETTE)]
        ax2.plot(ir_s, gpu_s, color=c, linewidth=1.8, label=r["backbone"])
        ax2.scatter([ir_s.iloc[0]], [gpu_s.iloc[0]], color=c, marker="o", s=55, edgecolors="k", zorder=5)
        ax2.scatter([ir_s.iloc[-1]], [gpu_s.iloc[-1]], color=c, marker="^", s=65, edgecolors="k", zorder=5)

    ax2.scatter([], [], color="gray", marker="o", label="Start ($t=0$)")
    ax2.scatter([], [], color="gray", marker="^", label="End ($t=T_{20}$)")
    ax2.set_xlabel("Smoothed External IR Max Temp (30s rolling, °C)")
    ax2.set_ylabel("Smoothed Internal GPU Temp (30s rolling, °C)")
    ax2.set_title("(b) Silicon-to-Chassis Hysteresis & Thermal Lag (Throat Runs)")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="lower right", frameon=True, fontsize=8.0)

    fig.suptitle("Figure 4: Coupling Between Internal GPU Telemetry & External Infrared Surface Measurements", y=1.02)
    fig.tight_layout()
    _save_fig(fig, output_dir, "fig4_gpu_vs_ir_thermal_coupling")


def plot_fig5_surrogate_cv_accuracy(df_static: pd.DataFrame, output_dir: str):
    """Figure 5: True 5-Fold Out-of-Fold (OOF) Predicted vs Actual Accuracy (RF)."""
    folds = sorted(df_static["fold"].unique())
    oof_rows = []
    for fold in folds:
        tr = df_static[df_static["fold"] != fold].reset_index(drop=True)
        va = df_static[df_static["fold"] == fold].reset_index(drop=True)
        suite = StaticPredictorSuite(model_type="rf")
        suite.fit(tr)
        preds = suite.predict(va)
        preds["actual_energy"] = va["target_energy_to_target_wh"].values
        preds["actual_time_min"] = va["target_time_to_target_s"].values / 60.0
        preds["actual_peak_temp"] = va["full_run_gpu_temp_max_c"].values
        preds["target_reached"] = va["target_reached"].values
        preds["run_id"] = va["run_id"].values
        oof_rows.append(preds)

    oof = pd.concat(oof_rows, ignore_index=True)
    valid = oof[(oof["target_reached"] == 1) & oof["actual_energy"].notna()].copy()

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    specs = [
        (axes[0], valid["actual_energy"].values, valid["predicted_energy_to_target_wh"].values,
         "Actual Energy to Target (Wh)", "OOF Predicted Energy (Wh)", "(a) Energy-to-Target $E_{target}$", "#2563eb", "Wh"),
        (axes[1], valid["actual_time_min"].values, valid["predicted_time_to_target_min"].values,
         "Actual Time to Target (min)", "OOF Predicted Time (min)", "(b) Time-to-Target $T_{target}$", "#059669", "min"),
        (axes[2], oof["actual_peak_temp"].values, oof["predicted_peak_gpu_temp_c"].values,
         "Actual Peak GPU Temp (°C)", "OOF Predicted Peak Temp (°C)", "(c) Peak GPU Temp $T_{max}$", "#dc2626", "°C"),
    ]
    for ax, y_true, y_pred, xl, yl, title, col, unit in specs:
        mae = mean_absolute_error(y_true, y_pred)
        rmse = root_mean_squared_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred) if len(np.unique(y_true)) > 1 else 0.0
        ax.scatter(y_true, y_pred, color=col, edgecolors="k", alpha=0.85, s=70, zorder=4)
        lo = min(float(np.min(y_true)), float(np.min(y_pred))) * 0.92
        hi = max(float(np.max(y_true)), float(np.max(y_pred))) * 1.05
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.3, alpha=0.75, label="Ideal $y=x$")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(f"{title}\nMAE={mae:.2f} {unit} | RMSE={rmse:.2f} {unit} | $R^2$={r2:.2f}")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="upper left", fontsize=8.0)

    fig.suptitle("Figure 5: Out-of-Fold 5-Fold GroupKFold Surrogate Prediction Accuracy (Random Forest)", y=1.03)
    fig.tight_layout()
    _save_fig(fig, output_dir, "fig5_surrogate_cv_accuracy")


def plot_fig6_feature_importance_real(model_path: str, output_dir: str):
    """Figure 6: Real Fitted Random Forest Feature Importances Across Targets."""
    if not os.path.exists(model_path):
        print(f"[!] Skipping Figure 6: model not found at {model_path}")
        return
    suite = StaticPredictorSuite.load(model_path)
    feat_names = suite.feature_cols

    targets = [
        (suite.model_energy, "(a) Energy-to-Target Regressor"),
        (suite.model_time, "(b) Time-to-Target Regressor"),
        (suite.model_peak_temp, "(c) Peak GPU Temp Regressor"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8))
    from matplotlib.patches import Patch

    def _color_for(f: str) -> str:
        if "surface_" in f or "ambient" in f:
            return "#f59e0b"
        if "gpu_" in f or "cpu_" in f or "ram_" in f or "vram_" in f:
            return "#dc2626"
        if f.startswith("dataset_"):
            return "#059669"
        return "#2563eb"

    for ax, (mdl, title) in zip(axes, targets):
        imp = getattr(mdl, "feature_importances_", None)
        if imp is None:
            continue
        order = np.argsort(imp)[::-1][:10]
        top_f = [feat_names[i].replace("pre_run_", "pre:").replace("config_", "cfg:") for i in order]
        top_v = [float(imp[i]) for i in order]
        cols = [_color_for(feat_names[i]) for i in order]

        y = np.arange(len(top_f))
        ax.barh(y, top_v, color=cols, edgecolor="k", linewidth=0.5)
        ax.set_yticks(y)
        ax.set_yticklabels(top_f, fontsize=8.0)
        ax.invert_yaxis()
        ax.set_xlabel("Gini Importance")
        ax.set_title(title)
        ax.grid(True, axis="x", linestyle="--", alpha=0.4)

    legend_elements = [
        Patch(facecolor="#2563eb", label="Config / Architecture"),
        Patch(facecolor="#059669", label="Dataset / Task"),
        Patch(facecolor="#dc2626", label="Pre-run GPU/CPU Telemetry"),
        Patch(facecolor="#f59e0b", label="Pre-run IR Thermography"),
    ]
    fig.legend(handles=legend_elements, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.04), frameon=True)
    fig.suptitle("Figure 6: Real Fitted Surrogate Feature Importance Rankings (TATO v2)", y=1.02)
    fig.tight_layout()
    _save_fig(fig, output_dir, "fig6_feature_importance_real")


def plot_fig7_ablation_and_cv(ablation_csv: str, output_dir: str):
    """Figure 7: Real RQ2 Ablation Study & Surrogate Model Benchmark."""
    if not os.path.exists(ablation_csv):
        print(f"[!] Skipping Figure 7: ablation CSV not found at {ablation_csv}")
        return
    ab = pd.read_csv(ablation_csv)
    models = ["ridge", "rf", "lgbm"]
    labels = ["Ridge", "Random Forest", "LightGBM"]

    a_sub = ab[ab["ablation_variant"] == "Model_A_Telemetry_Only"].set_index("model_type")
    b_sub = ab[ab["ablation_variant"] == "Model_B_Telemetry_Plus_IR"].set_index("model_type")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))
    x = np.arange(len(models))
    w = 0.34

    vals_a_temp = [float(a_sub.loc[m, "peak_temp_mae_c"]) for m in models]
    vals_b_temp = [float(b_sub.loc[m, "peak_temp_mae_c"]) for m in models]
    r1 = ax1.bar(x - w / 2, vals_a_temp, w, label="Model A: Telemetry-Only (39 feats)", color="#64748b", edgecolor="k")
    r2 = ax1.bar(x + w / 2, vals_b_temp, w, label="Model B: Telemetry + IR (44 feats)", color="#f59e0b", edgecolor="k")
    for bar in list(r1) + list(r2):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.25, f"{h:.2f}", ha="center", va="bottom", fontsize=8.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Peak GPU Temp MAE (°C)")
    ax1.set_title("(a) RQ2 Ablation: Impact of Adding UTi120M IR Features")
    ax1.set_ylim(0, max(vals_a_temp + vals_b_temp) * 1.18)
    ax1.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax1.legend(loc="upper right", fontsize=8.0)

    vals_e = [float(b_sub.loc[m, "energy_mae_wh"]) for m in models]
    vals_t = [float(b_sub.loc[m, "time_mae_min"]) for m in models]
    r3 = ax2.bar(x - w / 2, vals_e, w, label="Energy-to-Target MAE (Wh)", color="#2563eb", edgecolor="k")
    r4 = ax2.bar(x + w / 2, vals_t, w, label="Time-to-Target MAE (min)", color="#059669", edgecolor="k")
    for bar in list(r3) + list(r4):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.25, f"{h:.2f}", ha="center", va="bottom", fontsize=8.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Cross-Validation Error (MAE)")
    ax2.set_title("(b) Surrogate Model Benchmark (Full Modal, 5-Fold CV)")
    ax2.set_ylim(0, max(vals_e + vals_t) * 1.18)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax2.legend(loc="upper left", fontsize=8.0)

    fig.suptitle("Figure 7: RQ2 Ablation Study & Surrogate Comparison on 11 Real ENT Runs", y=1.02)
    fig.tight_layout()
    _save_fig(fig, output_dir, "fig7_ablation_and_cv_comparison")


def plot_fig8_summary_heatmap(df_fm: pd.DataFrame, output_dir: str):
    """Figure 8: Architecture Energy/Power Bar Comparison & Multi-Metric Heatmap."""
    df_s = df_fm.sort_values(["organ", "full_run_energy_wh"], ascending=[True, False]).reset_index(drop=True)
    y_labels = [f"{r['backbone']} ({r['organ']}, {r['precision']})" for _, r in df_s.iterrows()]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8), gridspec_kw={"width_ratios": [1.0, 1.35]})
    y = np.arange(len(df_s))

    cols = [ORGAN_COLORS.get(r["organ"], "#4b5563") for _, r in df_s.iterrows()]
    bars = ax1.barh(y, df_s["full_run_energy_wh"], color=cols, edgecolor="k", linewidth=0.6, alpha=0.88)
    for bar, (_, r) in zip(bars, df_s.iterrows()):
        w = bar.get_width()
        ax1.text(w + 3.0, bar.get_y() + bar.get_height() / 2,
                 f"{w:.1f} Wh ({r['full_run_gpu_power_mean_w']:.0f}W)", va="center", fontsize=7.8)
    ax1.set_yticks(y)
    ax1.set_yticklabels(y_labels, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Total 20-Epoch Energy (Wh) & Mean GPU Power")
    ax1.set_title("(a) 20-Epoch Energy Consumption per ENT Model")
    ax1.set_xlim(0, float(df_s["full_run_energy_wh"].max()) * 1.28)
    ax1.grid(True, axis="x", linestyle="--", alpha=0.4)

    metric_cols = [
        ("best_quality_score", "Val Score", "{:.3f}"),
        ("full_run_gpu_power_mean_w", "Pwr Avg (W)", "{:.1f}"),
        ("full_run_gpu_temp_max_c", "GPU Max (°C)", "{:.0f}"),
        ("full_run_surface_temp_max_c", "IR Max (°C)", "{:.1f}"),
        ("target_energy_to_target_wh", "E_tgt (Wh)", "{:.2f}"),
        ("target_time_to_target_s", "T_tgt (s)", "{:.0f}"),
        ("full_run_energy_wh", "Total (Wh)", "{:.1f}"),
    ]
    raw_mat = df_s[[c[0] for c in metric_cols]].values.astype(float)
    # Column-wise min-max normalization for visual shading
    cmin = raw_mat.min(axis=0, keepdims=True)
    cmax = raw_mat.max(axis=0, keepdims=True)
    norm_mat = (raw_mat - cmin) / np.maximum(1e-9, cmax - cmin)

    ax2.imshow(norm_mat, cmap="YlOrRd", aspect="auto", vmin=0.0, vmax=1.0)
    ax2.set_xticks(np.arange(len(metric_cols)))
    ax2.set_xticklabels([c[1] for c in metric_cols], fontsize=8.5, rotation=20, ha="right")
    ax2.set_yticks(y)
    ax2.set_yticklabels(["" for _ in y_labels])
    ax2.set_title("(b) Normalized Multi-Metric Profile (Exact Values Annotated)")

    for i in range(raw_mat.shape[0]):
        for j, (_, _, fmt) in enumerate(metric_cols):
            val = raw_mat[i, j]
            nv = norm_mat[i, j]
            txt_col = "white" if nv > 0.62 else "black"
            ax2.text(j, i, fmt.format(val), ha="center", va="center", color=txt_col, fontsize=7.8, fontweight="bold")

    fig.suptitle("Figure 8: Complete 11-Run Experimental Benchmarking Across Ear, Nose, and Throat Tasks", y=1.01)
    fig.tight_layout()
    _save_fig(fig, output_dir, "fig8_ent_architecture_summary_heatmap")


def main():
    parser = argparse.ArgumentParser(description="TATO v2 Paper Figures Generator (8 Real-Data Figures)")
    parser.add_argument("--dataset_path", type=str, default="data/processed/real_ent_full_modal_static_dataset.csv")
    parser.add_argument("--full_modal_index", type=str, default="data/profiling/real_ent_full_modal_index.csv")
    parser.add_argument("--synced_dir", type=str, default="data/processed/real_ent_synced_timeseries")
    parser.add_argument("--model_path", type=str, default="outputs/models/real_ent_static_predictor_suite.joblib")
    parser.add_argument("--ablation_csv", type=str, default="outputs/reports/real_ent/ablation_comparison.csv")
    parser.add_argument("--videos_dir", type=str, default="collect_dataset/outputs/videos")
    parser.add_argument("--output_dir", type=str, default="outputs/reports/real_ent/figures")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    df_static = pd.read_csv(args.dataset_path)
    df_fm = pd.read_csv(args.full_modal_index) if os.path.exists(args.full_modal_index) else df_static

    print(f"[*] Generating 8 publication-quality figures (300 DPI PNG + PDF) in: {args.output_dir}")
    plot_fig1_pareto(df_fm, args.output_dir)
    plot_fig2_trajectories(df_fm, args.synced_dir, args.output_dir)
    plot_fig3_ir_thermography_rois(args.videos_dir, args.synced_dir, args.output_dir)
    plot_fig4_gpu_vs_ir_coupling(df_fm, args.synced_dir, args.output_dir)
    plot_fig5_surrogate_cv_accuracy(df_static, args.output_dir)
    plot_fig6_feature_importance_real(args.model_path, args.output_dir)
    plot_fig7_ablation_and_cv(args.ablation_csv, args.output_dir)
    plot_fig8_summary_heatmap(df_fm, args.output_dir)

    files = sorted([f for f in os.listdir(args.output_dir) if f.endswith((".png", ".pdf"))])
    print(f"[+] Successfully generated {len(files)} figure files:")
    for f in files:
        print(f"    - {f}")


if __name__ == "__main__":
    main()
