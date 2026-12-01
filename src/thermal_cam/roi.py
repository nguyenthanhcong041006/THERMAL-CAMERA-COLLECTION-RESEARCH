"""
Thermal Region of Interest (ROI) & Spatial-Temporal Feature Extractor.
Compliant with TATO research specification Section 5.1 (Infrared Thermography Features).
"""
import json
import os
from typing import Dict, Any, List, Optional, Tuple
import numpy as np


def load_default_rois(config_path: Optional[str] = None) -> Dict[str, Dict[str, int]]:
    """Loads default ROI definitions from JSON config."""
    if config_path is None:
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        config_path = os.path.join(base_dir, "configs", "thermal_rois.json")

    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data.get("rois", {})

    # Fallback default ROIs for 120x90 frames
    return {
        "gpu_backplate": {"x1": 30, "y1": 25, "x2": 65, "y2": 60},
        "gpu_heatsink": {"x1": 65, "y1": 20, "x2": 95, "y2": 55},
        "gpu_exhaust": {"x1": 95, "y1": 15, "x2": 118, "y2": 45},
        "cpu_heatsink": {"x1": 10, "y1": 20, "x2": 35, "y2": 55},
        "enclosure": {"x1": 5, "y1": 5, "x2": 115, "y2": 85}
    }


def load_portrait_rois(config_path: Optional[str] = None) -> Dict[str, Dict[str, int]]:
    """Loads portrait ROI definitions (width=90, height=120) from JSON config."""
    if config_path is None:
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        config_path = os.path.join(base_dir, "configs", "thermal_rois.json")

    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            if "rois_portrait" in data:
                return data["rois_portrait"]

    return {
        "gpu_backplate": {"x1": 25, "y1": 30, "x2": 65, "y2": 65},
        "gpu_heatsink": {"x1": 50, "y1": 25, "x2": 85, "y2": 65},
        "gpu_exhaust": {"x1": 55, "y1": 65, "x2": 88, "y2": 105},
        "cpu_heatsink": {"x1": 10, "y1": 20, "x2": 45, "y2": 55},
        "enclosure": {"x1": 5, "y1": 5, "x2": 85, "y2": 115},
    }


class ThermalROIExtractor:
    """
    Extracts spatial and temporal infrared thermal features from calibrated
    temperature matrices (e.g. 90x120 or 120x90 float32 arrays in °C from UNI-T UTi120).
    """

    def __init__(
        self,
        rois: Optional[Dict[str, Dict[str, int]]] = None,
        hotspot_threshold_c: float = 50.0
    ):
        self._custom_rois = rois is not None
        self.rois = rois or load_default_rois()
        self.portrait_rois = load_portrait_rois()
        self.hotspot_threshold_c = hotspot_threshold_c
        self.history_timestamps: List[float] = []
        self.history_temps: Dict[str, List[float]] = {name: [] for name in self.rois}

    def extract_spatial_features(
        self,
        temp_map: np.ndarray,
        threshold_c: Optional[float] = None
    ) -> Dict[str, float]:
        """
        Extracts spatial features for each defined ROI on a 2D temperature array.

        Returns:
            Dictionary containing:
            - {roi}_mean_c
            - {roi}_max_c
            - {roi}_variance
            - {roi}_hotspot_ratio (proportion of pixels > threshold)
        """
        th = threshold_c if threshold_c is not None else self.hotspot_threshold_c
        h, w = temp_map.shape[:2]
        active_rois = self.portrait_rois if (not self._custom_rois and h > w) else self.rois
        features: Dict[str, float] = {}

        for roi_name, coords in active_rois.items():
            x1 = max(0, min(w - 1, int(coords.get("x1", 0))))
            x2 = max(x1 + 1, min(w, int(coords.get("x2", w))))
            y1 = max(0, min(h - 1, int(coords.get("y1", 0))))
            y2 = max(y1 + 1, min(h, int(coords.get("y2", h))))

            patch = temp_map[y1:y2, x1:x2]
            if patch.size == 0:
                features[f"{roi_name}_mean_c"] = 0.0
                features[f"{roi_name}_max_c"] = 0.0
                features[f"{roi_name}_variance"] = 0.0
                features[f"{roi_name}_hotspot_ratio"] = 0.0
                continue

            mean_val = float(np.mean(patch))
            max_val = float(np.max(patch))
            var_val = float(np.var(patch))
            hotspot_ratio = float(np.mean(patch >= th))

            features[f"{roi_name}_mean_c"] = round(mean_val, 2)
            features[f"{roi_name}_max_c"] = round(max_val, 2)
            features[f"{roi_name}_variance"] = round(var_val, 3)
            features[f"{roi_name}_hotspot_ratio"] = round(hotspot_ratio, 4)

        return features

    def compute_temporal_dynamics(
        self,
        timestamps: List[float],
        temperatures: List[float]
    ) -> Tuple[float, float]:
        """
        Computes temperature rise rate and cooling recovery rate using linear regression (OLS).

        Returns:
            (rise_rate_c_per_s, cooling_rate_c_per_s)
        """
        if len(timestamps) < 2 or len(temperatures) < 2:
            return 0.0, 0.0

        t = np.asarray(timestamps, dtype=float)
        y = np.asarray(temperatures, dtype=float)
        dt = t - t[0]

        # Calculate overall slope using standard least-squares
        slope, _ = np.polyfit(dt, y, 1)

        rise_rate = max(0.0, float(slope))
        cooling_rate = max(0.0, float(-slope))

        return round(rise_rate, 4), round(cooling_rate, 4)
