"""Synthetic thermal scene for running the web UI without a camera.

Produces raw 25600-byte frames in the same layout the real device sends, so
the demo goes through the real ``FrameProcessor`` pipeline (TFF, normalisation,
brightness/contrast, flip/rotation). Without factory calibration the processor
uses its fallback conversion ``T = raw/100 - 33.15``, which we invert here.
"""

from __future__ import annotations

import math
import time

import numpy as np

from ..constants import (
    FRAME_SIZE, FRAME_WIDTH, FRAME_HEIGHT, PIXEL_OFFSET,
    HDR_FRAME_COUNTER, HDR_SHUTTER_TEMP_START, HDR_SHUTTER_TEMP_RT,
    HDR_LENS_TEMP, HDR_FP_TEMP,
)

__all__ = ["DemoSource"]


class DemoSource:
    """Generates a moving synthetic thermal scene."""

    def __init__(self) -> None:
        self._t0 = time.time()
        self._counter = 0
        self._rng = np.random.default_rng(1234)
        yy, xx = np.mgrid[0:FRAME_HEIGHT, 0:FRAME_WIDTH].astype(np.float32)
        self._xx = xx
        self._yy = yy

    @staticmethod
    def _blob(xx, yy, cx, cy, rx, ry, amp):
        return amp * np.exp(-(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2))

    def scene(self) -> np.ndarray:
        """Return a 90x120 temperature map in °C."""
        t = time.time() - self._t0
        xx, yy = self._xx, self._yy
        # Room background with a gentle vertical gradient
        temp = 23.0 + (yy / FRAME_HEIGHT) * 2.0 + (xx / FRAME_WIDTH) * 0.8
        # "Person" — head and body slowly drifting left/right
        px = 45 + 18 * math.sin(t * 0.35)
        temp += self._blob(xx, yy, px, 30, 11, 14, 11.5)
        temp += self._blob(xx, yy, px, 78, 22, 20, 7.0)
        # Hot coffee cup with a pulsing rim
        temp += self._blob(xx, yy, 95, 62, 6, 5, 38.0 + 4.0 * math.sin(t * 1.3))
        # Cold drink
        temp -= self._blob(xx, yy, 18, 66, 5, 7, 14.0)
        # Small hot spot orbiting (e.g. soldering iron tip)
        sx = 90 + 12 * math.cos(t * 0.9)
        sy = 22 + 8 * math.sin(t * 0.9)
        temp += self._blob(xx, yy, sx, sy, 1.8, 1.8, 120.0)
        temp += self._rng.normal(0.0, 0.08, temp.shape)
        return temp.astype(np.float32)

    def next_frame(self) -> bytes:
        """Return a raw frame (bytes) in the device's wire format."""
        self._counter = (self._counter + 1) & 0xFFFF
        temp = self.scene()
        raw = np.clip(np.round((temp + 33.15) * 100.0), 0, 65535).astype('<u2')
        shorts = np.zeros(FRAME_SIZE // 2, dtype='<u2')
        shorts[HDR_FRAME_COUNTER] = self._counter
        shorts[HDR_SHUTTER_TEMP_START] = 2950
        shorts[HDR_SHUTTER_TEMP_RT] = 2960
        shorts[HDR_LENS_TEMP] = 2890
        shorts[HDR_FP_TEMP] = 3105
        shorts[PIXEL_OFFSET:PIXEL_OFFSET + raw.size] = raw.ravel()
        return shorts.tobytes()
