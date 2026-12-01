@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment .venv...
    python -m venv .venv
)

echo Installing dependencies from requirements.txt...
".venv\Scripts\python.exe" -m pip install -r requirements.txt

echo Initializing warehouse, running 30-day KPI replay, and launching dashboard...
".venv\Scripts\python.exe" scripts\setup_and_run.py --seed 42 --launch-ui
