@echo off
rem ==========================================================================
rem  UTi120 Thermal - DESKTOP application (PyQt6), equivalent to: python -m uti120
rem  Automatically creates .venv and installs dependencies if missing.
rem ==========================================================================
setlocal EnableExtensions
cd /d "%~dp0"
title UTi120 Thermal Desktop

call "%~dp0scripts\setup_env.bat" requirements-desktop.txt
if errorlevel 1 goto :error

echo.
echo [*] Launching desktop application...
"%PYEXE%" -m uti120 %*
if errorlevel 1 goto :error
exit /b 0

:error
echo.
echo Press any key to close this window...
pause >nul
exit /b 1
