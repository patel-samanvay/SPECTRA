@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" call setup.bat
if not exist ".venv\Scripts\python.exe" exit /b 1
call ".venv\Scripts\activate.bat"
if not exist "results\audit.json" call process_dataset.bat
if not exist "results\audit.json" exit /b 1
python -m src.train quick || exit /b 1
python -m src.train standard || exit /b 1
python -m src.train full || exit /b 1
python -m src.analysis || exit /b 1
python -m src.report || exit /b 1
echo Training complete.
