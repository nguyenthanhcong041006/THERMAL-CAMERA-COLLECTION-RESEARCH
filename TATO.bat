@echo off
rem ==========================================================================
rem  TATO v2 -- Thermal-Aware Training Optimizer and Data Collection Suite
rem  Tu dong:
rem    1. Chuyen huong ve thu muc goc du an
rem    2. Kiem tra va kich hoat moi truong Python
rem    3. Khoi dong Web Server TATO (tich hop Camera UTi120 + Telemetry Logger)
rem    4. Mo trinh duyet tai http://127.0.0.1:8120
rem ==========================================================================
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"
title TATO v2 - Thermal-Aware Training Optimizer

cls
echo ==========================================================================
echo       TATO v2 - HE THONG THU THAP DU LIEU NHIET VA TELEMETRY
echo ==========================================================================
echo  [*] Thu muc lam viec: %~dp0
echo.

rem Kiem tra moi truong Python (uu tien venv trong collect_dataset)
set "PYEXE="
if exist "%~dp0collect_dataset\.venv\Scripts\python.exe" (
    set "PYEXE=%~dp0collect_dataset\.venv\Scripts\python.exe"
) else if exist "%~dp0.venv\Scripts\python.exe" (
    set "PYEXE=%~dp0.venv\Scripts\python.exe"
)

if "!PYEXE!"=="" (
    echo [!] Chua tim thay moi truong ao .venv!
    echo [*] Dang khoi tao moi truong qua scripts\setup_env.bat...
    call "%~dp0collect_dataset\scripts\setup_env.bat" "%~dp0collect_dataset\requirements.txt"
    if exist "%~dp0collect_dataset\.venv\Scripts\python.exe" (
        set "PYEXE=%~dp0collect_dataset\.venv\Scripts\python.exe"
    ) else (
        echo [x] Loi: Khong the khoi tao Python .venv. Vui long kiem tra lai.
        pause
        exit /b 1
    )
)

echo [*] Python duoc su dung: !PYEXE!
set "PYTHONPATH=%~dp0;%~dp0collect_dataset;!PYTHONPATH!"

echo.
echo ==========================================================================
echo  TINH NANG GHI DU LIEU DONG BO CUA TATO:
echo  1. Khi ban bam "BAT DAU GHI" tren giao dien web:
echo     - Camera se quay video/chup anh nhiet do be mat (90x120 raw temps).
echo     - He thong tu dong bat Telemetry Logger ghi 1Hz thong so chip GPU/CPU!
echo  2. Khi bam "DUNG GHI":
echo     - Thu muc phien ghi se chua day du: video (.mkv), anh (.png/.tiff),
echo       ma tran nhiet (.raw) VA file log chip: telemetry.csv!
echo ==========================================================================
echo.
echo [*] Dang khoi dong Web Server tai http://127.0.0.1:8120 ...
echo     (Dong cua so nay hoac nhan Ctrl+C de dung he thong)
echo.

"!PYEXE!" -m uti120.web %*
if errorlevel 1 (
    echo.
    echo [x] Server dung voi ma loi %errorlevel%.
    pause
)
exit /b 0
