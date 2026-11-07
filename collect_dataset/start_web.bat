@echo off
rem ==========================================================================
rem  UTi120 Thermal - giao dien WEB
rem  Tu dong: tim Python -> tao .venv -> cai thu vien -> chay web server
rem           -> mo trinh duyet tai http://127.0.0.1:8120
rem
rem  Tuy chon (co the ket hop):
rem    start_web.bat --demo              chay voi du lieu gia lap (khong can camera)
rem    start_web.bat --host 0.0.0.0      cho phep may khac trong mang LAN truy cap
rem    start_web.bat --port 9000         doi cong
rem    start_web.bat --no-browser        khong tu mo trinh duyet
rem ==========================================================================
setlocal EnableExtensions
cd /d "%~dp0"
title UTi120 Thermal Web

echo ============================================================
echo   UTi120 Thermal Web - dang chuan bi moi truong...
echo ============================================================

call "%~dp0scripts\setup_env.bat" requirements.txt
if errorlevel 1 goto :error

echo.
echo [*] Dang khoi dong web server... (dong cua so nay hoac Ctrl+C de dung)
echo.
"%PYEXE%" -m uti120.web %*
if errorlevel 1 goto :error
exit /b 0

:error
echo.
echo Nhan phim bat ky de dong cua so...
pause >nul
exit /b 1
