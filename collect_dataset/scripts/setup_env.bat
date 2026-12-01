@echo off
rem ==========================================================================
rem  Shared setup helper: find Python >= 3.10, create .venv, install packages.
rem  Usage:  call scripts\setup_env.bat <requirements-file>
rem  On success sets PYEXE to the venv python and returns errorlevel 0.
rem ==========================================================================
setlocal EnableExtensions EnableDelayedExpansion

set "ROOT=%~dp0.."
pushd "%ROOT%" >nul
set "REQ=%~1"
if "%REQ%"=="" set "REQ=requirements.txt"
set "VENV=.venv"
set "VPY=%VENV%\Scripts\python.exe"
set "STAMP=%VENV%\.installed-%~n1.txt"
set "VERCHECK=import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)"

rem ---- 1. Existing venv still usable? -------------------------------------
if exist "%VPY%" (
    "%VPY%" -c "%VERCHECK%" >nul 2>&1
    if errorlevel 1 (
        echo [!] Virtual environment .venv is broken or Python is too old - recreating...
        rmdir /s /q "%VENV%"
    )
)

rem ---- 2. Create venv if missing -------------------------------------------
if not exist "%VPY%" (
    call :find_python
    if errorlevel 1 (
        call :offer_install
        call :find_python
        if errorlevel 1 goto :no_python
    )
    echo [*] Using Python: !PY!
    !PY! -c "import sys; print('    Version:', sys.version.split()[0])"
    echo [*] Creating virtual environment .venv ...
    !PY! -m venv "%VENV%"
    if errorlevel 1 goto :fail
    if exist "%STAMP%" del "%STAMP%"
)

rem ---- 3. Install / update dependencies when requirements changed ----------
set "NEED_INSTALL=0"
if not exist "%STAMP%" set "NEED_INSTALL=1"
if "%NEED_INSTALL%"=="0" (
    fc /b "%REQ%" "%STAMP%" >nul 2>&1
    if errorlevel 1 set "NEED_INSTALL=1"
)
if "%NEED_INSTALL%"=="1" (
    echo [*] Installing dependencies from %REQ% ^(first run may take a few minutes^)...
    "%VPY%" -m pip install --disable-pip-version-check --upgrade pip >nul 2>&1
    "%VPY%" -m pip install --disable-pip-version-check -r "%REQ%"
    if errorlevel 1 goto :fail
    copy /y "%REQ%" "%STAMP%" >nul
    echo [OK] Dependencies installed.
) else (
    echo [OK] Dependencies already installed.
)

popd >nul
endlocal & set "PYEXE=%ROOT%\.venv\Scripts\python.exe" & exit /b 0

rem ==========================================================================
:find_python
set "PY="
where py >nul 2>&1
if not errorlevel 1 (
    for %%V in (3.12 3.13 3.11 3.10 3.14) do (
        if not defined PY (
            py -%%V -c "%VERCHECK%" >nul 2>&1 && set "PY=py -%%V"
        )
    )
    if not defined PY (
        py -3 -c "%VERCHECK%" >nul 2>&1 && set "PY=py -3"
    )
)
if defined PY exit /b 0
for %%C in (python python3) do (
    if not defined PY (
        %%C -c "%VERCHECK%" >nul 2>&1 && set "PY=%%C"
    )
)
if defined PY exit /b 0
for /d %%D in ("%LocalAppData%\Programs\Python\Python3*" "%ProgramFiles%\Python3*" "%SystemDrive%\Python3*") do (
    if not defined PY if exist "%%~D\python.exe" (
        "%%~D\python.exe" -c "%VERCHECK%" >nul 2>&1 && set PY="%%~D\python.exe"
    )
)
if defined PY exit /b 0
exit /b 1

rem ==========================================================================
:offer_install
echo.
echo [!] Python 3.10 or newer was not found on this machine.
where winget >nul 2>&1
if errorlevel 1 exit /b 1
choice /c YN /m "    Automatically install Python 3.12 via winget"
if errorlevel 2 exit /b 1
winget install -e --id Python.Python.3.12 --scope user --accept-package-agreements --accept-source-agreements
exit /b 0

:no_python
echo.
echo [X] Python ^>= 3.10 not found.
echo     Please download and install Python from: https://www.python.org/downloads/
echo     ^(check "Add python.exe to PATH"^), then run this script again.
popd >nul
endlocal & exit /b 1

:fail
echo.
echo [X] Installation failed. Check the error messages above
echo     and verify your Internet connection before retrying.
popd >nul
endlocal & exit /b 1
