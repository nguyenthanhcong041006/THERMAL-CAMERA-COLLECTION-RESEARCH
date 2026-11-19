"""
UNI-T UTi120 Mobile Thermal Camera Integration Module.
Provides USB driver, radiometric calibration, image processing,
palette rendering, and dataset collection pipelines.
"""
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
import datetime
import os
import cv2
import numpy as np

__version__ = "1.0.0"

from .constants import FRAME_WIDTH, FRAME_HEIGHT, USB_VID, USB_PID
from .camera import UTi120Camera
from .processor import FrameProcessor
from .palettes import apply_palette
from .tiff_export import write_radiometric_tiff
from .roi import ThermalROIExtractor, load_default_rois


class ThermalCollector:
    """
    High-level data collection manager for the UNI-T UTi120 thermal camera.
    Supports capturing real USB frames or generating mock thermal frames for test environments.
    """

    def __init__(
        self,
        auto_connect: bool = True,
        palette_idx: int = 0,  # 0: Iron, 1: Rainbow, 2: White Hot, etc.
        emissivity: float = 0.95,
        ambient_temp_c: float = 28.0
    ):
        self.camera: Optional[UTi120Camera] = None
        self.processor = FrameProcessor()
        self.processor.palette_idx = palette_idx
        self.processor.emissivity = emissivity
        self.processor.ambient_temp = ambient_temp_c
        self.roi_extractor = ThermalROIExtractor()
        self.is_connected = False

        if auto_connect:
            self.connect()

    def connect(self) -> bool:
        """Tries to find and connect to physical UTi120 camera."""
        try:
            self.camera = UTi120Camera()
            self.is_connected = self.camera.find_and_connect()
            if self.is_connected:
                # Initialize device and read calibration
                self.camera.set_run_status(0x01)
                self.processor.load_calibration(self.camera)
            return self.is_connected
        except Exception:
            self.is_connected = False
            return False

    def capture_frame(self, force_mock: bool = False) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Captures a single thermal frame and returns (temp_map, stats_dict).
        temp_map: 90x120 float32 array in °C.
        Includes full-frame stats and spatial ROI metrics.
        """
        if self.is_connected and not force_mock and self.camera is not None:
            raw = self.camera.request_frame()
            if raw is not None:
                self.processor.process_frame(raw)
                temp_map = np.asarray(self.processor._temp_map, dtype=np.float32)
                roi_stats = self.roi_extractor.extract_spatial_features(temp_map)
                return temp_map, {
                    "min_temp": float(self.processor.min_temp),
                    "max_temp": float(self.processor.max_temp),
                    "center_temp": float(self.processor.center_temp),
                    "mean_temp": float(np.mean(temp_map)),
                    "temp_variance": float(np.var(temp_map)),
                    "is_mock": False,
                    "rois": roi_stats
                }

        # Mock frame generation for testing / dev without physical camera attached
        h, w = FRAME_HEIGHT, FRAME_WIDTH  # 90, 120
        y, x = np.ogrid[:h, :w]
        # Simulate hotspot (e.g. laptop cooling vent / CPU area)
        center_y, center_x = h / 2, w / 2
        dist = np.sqrt((x - center_x)**2 + (y - center_y)**2)
        base_temp = self.processor.ambient_temp
        hotspot = 24.0 * np.exp(-(dist**2) / (2 * (25.0**2)))
        noise = np.random.normal(0, 0.3, (h, w))

        mock_temp_map = np.asarray(base_temp + hotspot + noise, dtype=np.float32)
        self.processor._temp_map = mock_temp_map
        self.processor.min_temp = float(mock_temp_map.min())
        self.processor.max_temp = float(mock_temp_map.max())
        self.processor.center_temp = float(mock_temp_map[int(center_y), int(center_x)])

        roi_stats = self.roi_extractor.extract_spatial_features(mock_temp_map)
        return mock_temp_map, {
            "min_temp": round(float(mock_temp_map.min()), 1),
            "max_temp": round(float(mock_temp_map.max()), 1),
            "center_temp": round(float(mock_temp_map[int(center_y), int(center_x)]), 1),
            "mean_temp": round(float(np.mean(mock_temp_map)), 1),
            "temp_variance": round(float(np.var(mock_temp_map)), 2),
            "is_mock": True,
            "rois": roi_stats
        }

    def save_capture(
        self,
        output_dir: str = "data/thermal_collection/captures",
        filename_prefix: str = "thermal_snap",
        save_tiff: bool = True,
        save_png: bool = True
    ) -> Dict[str, Any]:
        """
        Captures frame, renders palette PNG and radiometric 32-bit TIFF.
        Returns metadata dict with paths and temperature stats.
        """
        os.makedirs(output_dir, exist_ok=True)
        timestamp_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
        base_filename = f"{filename_prefix}_{timestamp_str}"
        base_path = Path(output_dir) / base_filename

        temp_map, stats = self.capture_frame()

        results = {
            "timestamp": datetime.datetime.now().astimezone().isoformat(),
            "base_name": base_filename,
            **stats,
            "ambient_temp_c": self.processor.ambient_temp,
            "emissivity": self.processor.emissivity
        }

        # Helper to convert to relative POSIX path
        def _to_rel(p: Path) -> str:
            try:
                return p.relative_to(Path.cwd()).as_posix()
            except ValueError:
                return os.path.relpath(p, os.getcwd()).replace("\\", "/")

        # 1. Save Radiometric TIFF (32-bit float in °C)
        if save_tiff:
            tiff_path = write_radiometric_tiff(self.processor, base_path)
            results["tiff_path"] = _to_rel(Path(tiff_path))

        # 2. Save Colored Visual Thermal PNG
        if save_png:
            vmin = stats["min_temp"]
            vmax = stats["max_temp"]
            rng = max(0.1, vmax - vmin)
            normalized = np.clip((temp_map - vmin) / rng * 255.0, 0, 255).astype(np.uint8)
            colored = apply_palette(normalized, self.processor.palette_idx)

            # Resize 4x for clear visibility (from 120x90 to 480x360)
            display_img = cv2.resize(colored, (480, 360), interpolation=cv2.INTER_NEAREST)

            # Draw crosshair and text annotations
            cv2.putText(
                display_img,
                f"MAX: {stats['max_temp']:.1f}C  MIN: {stats['min_temp']:.1f}C  CTR: {stats['center_temp']:.1f}C",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA
            )
            png_path = base_path.with_suffix(".png")
            cv2.imwrite(str(png_path), display_img)
            results["png_path"] = _to_rel(Path(png_path))

        return results


__all__ = [
    "__version__",
    "UTi120Camera",
    "FrameProcessor",
    "apply_palette",
    "write_radiometric_tiff",
    "ThermalCollector"
]

