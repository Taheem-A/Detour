@echo off
setlocal
cd /d "%~dp0"

set "VENV_PY=%~dp0.venv\Scripts\python.exe"
if not exist "%VENV_PY%" (
    echo [Detour] Virtual environment not found at "%VENV_PY%".
    echo Please create it first:
    echo   python -m venv .venv
    echo   .venv\Scripts\python.exe -m pip install -r requirements.txt
    pause
    exit /b 1
)

if "%~1"=="" (
    "%VENV_PY%" -m detour gui
) else (
    "%VENV_PY%" -m detour %*
)
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" (
    echo [Detour] Exited with code %EXIT_CODE%.
    pause
)
exit /b %EXIT_CODE%
