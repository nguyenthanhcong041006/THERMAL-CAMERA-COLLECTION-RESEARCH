@echo off
rem ==========================================================================
rem  TATO v2 -- Thermal-Aware Training Optimizer and Data Collection Suite
rem  Automatically:
rem    1. Switches to the repository root directory
rem    2. Checks and activates the Python virtual environment
rem    3. Starts the TATO Web Server (UTi120 Thermal Camera + Telemetry Logger)
rem    4. Opens the browser UI at http://127.0.0.1:8120
rem ==========================================================================
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"
title TATO v2 - Thermal-Aware Training Optimizer

cls
echo ==========================================================================
echo       TATO v2 - THERMAL AND TELEMETRY DATA COLLECTION SYSTEM
echo ==========================================================================
echo  [*] Working directory: %~dp0
echo.

rem Check Python environment (prefer collect_dataset\.venv, fallback to root .venv)
set "PYEXE="
if exist "%~dp0collect_dataset\.venv\Scripts\python.exe" (
    set "PYEXE=%~dp0collect_dataset\.venv\Scripts\python.exe"
) else if exist "%~dp0.venv\Scripts\python.exe" (
    set "PYEXE=%~dp0.venv\Scripts\python.exe"
)

if "!PYEXE!"=="" (
    echo [!] No .venv virtual environment found!
    echo [*] Setting up environment via scripts\setup_env.bat...
    call "%~dp0collect_dataset\scripts\setup_env.bat" "%~dp0collect_dataset\requirements.txt"
    if exist "%~dp0collect_dataset\.venv\Scripts\python.exe" (
        set "PYEXE=%~dp0collect_dataset\.venv\Scripts\python.exe"
    ) else (
        echo [x] Error: Unable to initialize Python .venv. Please inspect the setup log.
        pause
        exit /b 1
    )
)

echo [*] Using Python: !PYEXE!
set "PYTHONPATH=%~dp0;%~dp0collect_dataset;!PYTHONPATH!"

echo.
echo ==========================================================================
echo  TATO SYNCHRONIZED RECORDING FEATURES:
echo  1. When you click "Start recording" in the web UI:
echo     - Camera captures thermal video/images (90x120 radiometric temps).
echo     - System automatically launches the 1Hz GPU/CPU Telemetry Logger!
echo  2. When you click "Stop":
echo     - The session folder contains: video (.mkv), frames (.png/.tiff),
echo       thermal matrix (.raw) AND chip telemetry log: telemetry.csv!
echo ==========================================================================
echo.
echo [*] Starting Web Server at http://127.0.0.1:8120 ...
echo     (Close this window or press Ctrl+C to stop)
echo.

"!PYEXE!" -m uti120.web %*
if errorlevel 1 (
    echo.
    echo [x] Server exited with error code %errorlevel%.
    pause
)
exit /b 0
