@echo off
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\activate.bat" call ".venv\Scripts\activate.bat"
if not defined VIRTUAL_ENV if exist "venv\Scripts\activate.bat" call "venv\Scripts\activate.bat"

if not defined VIRTUAL_ENV (
    echo No project virtual environment is active.
    echo Create and install it using the PowerShell commands in README.md.
    exit /b 1
)

streamlit run dashboard/app.py
endlocal
