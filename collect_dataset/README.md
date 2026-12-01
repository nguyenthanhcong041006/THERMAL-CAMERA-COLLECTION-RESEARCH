# UNI-T UTi120 USB-C Thermal Camera Multi-Platform Desktop Application

> This was a one-off weekend project. I'm sharing it as-is in case it's useful to someone, but I don't intend to maintain it. Nevertheless, it provides a solid and future-proof alternative in case UNI-T stops maintaining the Android application, and being made in Python, it provides a very good base to improve and adapt for future use cases.

Python application to connect to the UNI-T UTi120Mobile thermal camera via USB-C,
display live thermal imagery, and read temperatures.

Product link: https://thermal.uni-trend.com/product/uti120m/

## Screenshots

<figure>
  <img src="docs/images/Multi-point%20measures.png" alt="Multi-point measures">
  <figcaption>Multi-point temperature probes with live readout, center crosshair, and min/max markers</figcaption>
</figure>

<figure>
  <img src="docs/images/Palette%20mosaic%20mode.png" alt="Palette mosaic mode">
  <figcaption>Mosaic view showing all 6 color palettes simultaneously for side-by-side comparison</figcaption>
</figure>

<figure>
  <img src="docs/images/Temp%20graph%20and%20region%20statistics.png" alt="Temperature graph and region statistics">
  <figcaption>Temperature-over-time graph with ROI selection showing region statistics (center, min, max, avg, ΔT)</figcaption>
</figure>

<figure>
  <img src="docs/images/3d%20visualization.png" alt="3D visualization">
  <figcaption>Interactive 3D surface plot where pixel height represents temperature</figcaption>
</figure>

## UNI-T Thermal Camera Model `UTi120M` Technical Specifications:

- Resolution: 120×90
- Temperature range: -20°C to 400°C
- FOV: 50°×38°
- Frame rate: 25 Hz
- Measurement accuracy: ±2% or ±2°C, whichever is greater
- Measurement resolution: 0.1°C
- Emissivity settings: 0.10-1.00
- Response band: 8-14 µm

## Reverse engineer approach and other possible compatible models

The USB protocol was reverse-engineered by decompiling the official Android APK
(`UT-Mobile_v1.1.18.apk`, version 1.1.18) using JADX, and by analyzing the native
library (`libImageProc.so`) with Ghidra. Results were validated and corrected
through empirical testing with actual hardware. Full reverse engineering details
are in [REVERSE_ENGINEERING.md](docs/REVERSE_ENGINEERING.md).

The Ghidra analysis of the native binary revealed that the image processing logic
is model-agnostic, so this application should work with other thermal camera models
that share the same Android application. The manufacturer APK supports the following
models, all using the same processing pipeline and calibration system — only
branding and firmware update eligibility differ:

| Product ID | Model | Vendor |
|------------|-------|--------|
| 0 | UTi120M | UNI-T |
| 1 | TI220 | Klein Tools (KT) |
| 2 | Thermal | OEM |
| 3 | LUTi120M | OEM |

The device model and vendor are logged at startup by reading hardware registers.

## AI disclaimer

The project was written mostly by an AI agent (Claude Code Opus 4.6) under my direction. 
I guided key decisions, provided the source materials (decompiled APK, Ghidra disassembly
output), and conducted live hardware testing, but almost all code, including the reverse
engineering analysis, protocol implementation, image processing pipeline, calibration system, 
and GUI, was written by the AI. I have not reviewed the code in detail for correctness or 
side effects. Review it carefully before using it for anything important.

## Features

### Temperature Measurement
- **Factory-calibrated temperature conversion** matching the manufacturer's native algorithm. Calibration data is downloaded from the device on first connection and cached locally
- **Multi-curve bilinear interpolation** with per-frame shutter temperature bias
- **Emissivity correction** (0.01–1.00) with material presets (human skin, water, concrete, metals, etc.)
- **Lens drift compensation** between shutter calibrations
- **Automatic low/high range switching** (−20–150°C / 120–400°C)

### Live Display
- **Real-time thermal overlay** with center crosshair, min/max markers, color scale bar, and emissivity value
- **Mouse cursor temperature**: hover anywhere to read the temperature at that point
- **Pinnable probe points**: left-click to place up to 10 persistent temperature probes with live readout
- **6 color palettes**: Iron, Rainbow, White Hot, Black Hot, Jet, and Inferno
- **Mosaic view**: 3×2 grid showing all palettes simultaneously (`M`)
- **3D surface plot**: interactive OpenGL 3D view where pixel height = temperature (`3`)
- **Auto-range lock**: lock color scale to a fixed range (`L`)
- **Isotherm overlay**: highlight pixels above/below a configurable temperature threshold
- **Audio alarm**: configurable high/low thresholds with hysteresis deadband, visual and audible alerts, selectable temperature source
- **Adjustable brightness, contrast, flip, and rotation**

### Region of Interest (ROI)
- **Drag-to-select** any rectangular region on the thermal image
- **Live ROI statistics**: center, min, max, average, and delta (ΔT) temperatures updated every frame
- Clear selection with right-click or Escape

### Recording and Export
- **Configurable save directory**: defaults to `~/Pictures/UTi120/` (Linux/macOS) or `~/Documents/UTi120/` (Windows)
- **Radiometric screenshots**: PNG + 32-bit float °C single-band TIFF — pixel values are temperatures in °C, opens directly in ImageJ/Fiji, QGIS, MATLAB, Metashape, Pix4D and any other tool that reads standard TIFF rasters ([format details](docs/TECHNICAL.md#radiometric-tiff-file-format))
- **Video recording** (MP4, 720×540) with all overlays baked in, records any active view
- **Temperature-over-time graph** with CSV export

### Image Processing
Dark frame NUC, per-pixel gain correction, bad pixel replacement, stripe removal, temporal noise filter, and automatic shutter calibration with countdown timer. See [docs/TECHNICAL.md](docs/TECHNICAL.md) for details.

### Sidebar Controls
Palette selector, emissivity presets + slider, lock range toggle, and live stats (center/max/min/FPA temperatures, calibration countdown). Collapsible sections for image adjustments, isotherm, alarm, camera, and capture controls.

## Web Interface (Windows one-click)

The project also ships a browser-based UI (`uti120/web/`) with the same
measurement pipeline as the desktop app: live view, 6 palettes + mosaic,
center / min / max markers, up to 10 probe points, ROI statistics, isotherm,
temperature alarm with sound, temperature-over-time graph with CSV export,
PNG screenshot, video recording, radiometric TIFF export, emissivity presets,
brightness / contrast / noise filter, flip / rotate, light & dark theme.
It works on desktop and phone screens.

**Windows — just double-click:**

| File | What it does |
|------|--------------|
| `start_web.bat` | Finds Python ≥ 3.10 (offers to install 3.12 via winget if none), creates `.venv`, installs `requirements.txt`, starts the server and opens http://127.0.0.1:8120 |
| `run_desktop.bat` | Same environment setup with `requirements-desktop.txt`, then runs the original PyQt6 app (`python -m uti120`) |

Options for `start_web.bat` (can be combined):

```bat
start_web.bat --demo            :: synthetic scene, no camera needed
start_web.bat --host 0.0.0.0    :: allow other devices on the LAN (phone/tablet)
start_web.bat --port 9000       :: change port (default 8120, auto-picks next free port)
start_web.bat --no-browser      :: don't open the browser automatically
```

Manual start (any OS): `pip install -r requirements.txt` then `python -m uti120.web`.

Notes:
- The camera can only be used by one program at a time — close the desktop app before starting the web server (and vice versa).
- The web server keeps retrying if the camera is unplugged, so you can open the page first and plug the camera in later.
- Dependencies are reinstalled automatically whenever `requirements*.txt` changes.

### Data recording (photos / video datasets)

The **Save data** panel records on the server side, so a session keeps going
when the browser tab is closed. Output goes to `<project>/outputs` by default
(changeable in the *Save folder* tab), split into `photos/` and `videos/`.

- **Photo**: colour PNG (120×90 up to 1920×1440), radiometric float32 °C TIFF at
  the native 120×90, optional CSV matrix, plus a JSON with time and settings.
- **Recording modes**: manual; timer (start now / at a time, stop after a duration
  or at a time); sequence (ON x min → OFF y min, repeated N times or until stopped,
  optional shutter calibration before each ON period); video or timelapse photos.
- **Quality**: 13 resolutions (120×90 … 1920×1440) each labelled with estimated
  GB/hour and the max fps this PC can encode; codecs H.264, MPEG‑4, MJPEG
  (quality slider) and lossless FFV1; 1–25 fps; optional burnt-in timestamp/stats.
- **Every session folder** contains `NOTE.txt` (human readable: mode, planned and
  actual start/end, all camera settings, segment list), `session.json`,
  `events.csv` (calibrations, setting changes, gaps, dropped frames) and per
  segment a video, `*_frames.csv` (one row per video frame: timestamp,
  new/repeated flag, calibration flag, centre/min/max) and `*_temps.raw`
  (lossless int16 °C×50 per pixel, read with
  `np.fromfile(f, '<i2').reshape(-1, h, w) / 50`).
- Long-run safety: files split every N minutes, encoder on its own thread with a
  backlog queue, Windows sleep is blocked during a session, recording stops
  cleanly when the disk has < 1 GB left or the console window is closed.

The image freezes for ~3 s whenever the camera recalibrates its shutter (every
60 s by default once warm). This is inherent to the sensor; the interval can be
lengthened in the Camera card, and recorded frames during a freeze are flagged
`calibrating=1` in `*_frames.csv`.

### Windows One-Click Quick Start

1. Install the **WinUSB** driver for the camera using [Zadig](https://zadig.akeo.ie/) (VID `5656` / PID `1201`) — only required once.
2. Double-click `start_web.bat` -> your browser opens the web UI automatically (first run installs dependencies).
3. To use the legacy desktop UI instead: double-click `run_desktop.bat`.
4. Test without hardware connected: `start_web.bat --demo`.
5. Record datasets: use the **Save data** panel (snapshots, manual video, timer, or ON-OFF sequence).
   Sessions are written to `<project>/outputs/` by default, with a `NOTE.txt` summary in each session folder.

## Quick Start

### Linux (Working under Ubuntu 24.04.4)

```bash
# Install libusb (if not already present)
sudo apt install libusb-1.0-0-dev   # Debian/Ubuntu
# or: sudo dnf install libusb1-devel  # Fedora

# Set up and run
python3 -m venv .venv
source .venv/bin/activate
pip install .

# Plug in the camera, then:
python3 -m uti120
```

Or use the all-in-one launcher script which creates the venv, installs
dependencies, and runs the application automatically:

```bash
./uti120M.sh
```

```bash
# Install the udev rule for permanent non-root access:
sudo cp 99-uti120.rules /etc/udev/rules.d/
sudo udevadm control --reload-rules
sudo udevadm trigger
# Then unplug and replug the camera
```

### Windows (tested on Windows 11 with Python 3.10 — or simply use the `.bat` files above)

1. Install [Python 3.10+](https://www.python.org/downloads/) (check "Add to PATH" during install).
2. Install a USB driver for the camera using [Zadig](https://zadig.akeo.ie/):
   - Plug in the camera
   - Open Zadig, select the device with VID `5656` / PID `1201`
   - Replace the driver with **WinUSB**   
3. Open a terminal (PowerShell or Command Prompt):

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install .

# Plug in the camera, then:
python -m uti120
```

### macOS (NOT TESTED)

1. Install [Homebrew](https://brew.sh/) if not already installed.
2. Install libusb and Python:

```bash
brew install libusb python

python3 -m venv .venv
source .venv/bin/activate
pip install .

# Plug in the camera, then:
python3 -m uti120
```

See [docs/SHORTCUTS.md](docs/SHORTCUTS.md) for all keyboard shortcuts and mouse actions. Press `H` in the viewer for a quick reference.

## Troubleshooting

### Camera not detected
1. Check `lsusb` for VID:PID `5656:1201`
2. Try flipping the USB-C plug
3. Use a direct connection (not through a hub)

### Permission denied
```bash
sudo .venv/bin/python3 -m uti120
# Or install the udev rule (see Quick Start)
```

## License

This project is licensed under the [MIT License](LICENSE).

This software was developed through clean-room reverse engineering of the USB
protocol for interoperability purposes. It contains no code from the original
manufacturer. The protocol was determined by decompiling the official Android
APK and disassembling the native shared library using Ghidra, then validated
through empirical testing with actual hardware.
