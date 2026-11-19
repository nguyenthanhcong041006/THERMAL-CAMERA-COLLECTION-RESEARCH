@echo off
rem ==========================================================================
rem  TATO — GHI TELEMETRY TREN MAY TRAIN (Khi may train khac may quay)
rem  Chi can nhap dup khi bat dau train mo hinh!
rem ==========================================================================
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"
title TATO - Ghi Telemetry Phan Cung Tren May Train

echo ==========================================================================
echo        TATO - GHI TELEMETRY PHAN CUNG (GPU / CPU / POWER / TEMP)
echo ==========================================================================
echo.

rem Kiem tra Python
set "PYEXE=python"
if exist "%~dp0.venv\Scripts\python.exe" (
    set "PYEXE=%~dp0.venv\Scripts\python.exe"
) else if exist "%~dp0collect_dataset\.venv\Scripts\python.exe" (
    set "PYEXE=%~dp0collect_dataset\.venv\Scripts\python.exe"
)

"!PYEXE!" scripts\record_telemetry.py
pause
