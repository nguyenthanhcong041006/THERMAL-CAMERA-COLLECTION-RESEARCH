@echo off
rem ==========================================================================
rem  UTi120 Thermal - ung dung DESKTOP (PyQt6), giong lenh: python -m uti120
rem  Tu dong tao .venv va cai thu vien neu chua co.
rem ==========================================================================
setlocal EnableExtensions
cd /d "%~dp0"
title UTi120 Thermal Desktop

call "%~dp0scripts\setup_env.bat" requirements-desktop.txt
if errorlevel 1 goto :error

echo.
echo [*] Dang mo ung dung desktop...
"%PYEXE%" -m uti120 %*
if errorlevel 1 goto :error
exit /b 0

:error
echo.
echo Nhan phim bat ky de dong cua so...
pause >nul
exit /b 1
