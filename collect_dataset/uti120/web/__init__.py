"""Web interface for the UNI-T UTi120 thermal camera.

Run with ``python -m uti120.web`` (see ``--help`` for options).
"""

from __future__ import annotations

import os

# Silence OpenCV/FFmpeg console noise (e.g. "libopenh264: Unable to create
# encoder" while probing codecs). Must be set before cv2 is imported.
os.environ.setdefault("OPENCV_LOG_LEVEL", "OFF")
os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")

__all__ = ["main"]


def main() -> None:
    from .server import main as _main
    _main()
