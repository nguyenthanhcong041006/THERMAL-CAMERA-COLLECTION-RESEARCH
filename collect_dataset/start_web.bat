@echo off
rem ==========================================================================
rem  UTi120 Thermal - WEB interface
rem  Auto-runs: locate Python -> create .venv -> install deps -> start server
rem             -> open browser at http://127.0.0.1:8120
rem
rem  Options (combinable):
rem    start_web.bat --demo              run with synthetic scene (no camera)
rem    start_web.bat --host 0.0.0.0      expose web UI to devices on the LAN
rem    start_web.bat --port 9000         use custom HTTP port
rem    start_web.bat --no-browser        do not open browser automatically
rem ==========================================================================
setlocal EnableExtensions
cd /d "%~dp0"
title UTi120 Thermal Web

echo ============================================================
echo   UTi120 Thermal Web - preparing environment...
echo ============================================================

call "%~dp0scripts\setup_env.bat" requirements.txt
if errorlevel 1 goto :error

echo.
echo [*] Starting web server... (close this window or press Ctrl+C to stop)
echo.
"%PYEXE%" -m uti120.web %*
if errorlevel 1 goto :error
exit /b 0

:error
echo.
echo Press any key to close this window...
pause >nul
exit /b 1
