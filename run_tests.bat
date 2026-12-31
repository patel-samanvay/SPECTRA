@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" call setup.bat
if not exist ".venv\Scripts\python.exe" exit /b 1
call ".venv\Scripts\activate.bat"
if not exist "results\audit.json" call process_dataset.bat
if not exist "results\audit.json" exit /b 1
if not exist "results\runs\*.json" call train_quick.bat
python -m pytest -q tests || exit /b 1
call npm --prefix frontend test || exit /b 1
call npm --prefix frontend run build || exit /b 1
python -m scripts.browser_test
