@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" call setup.bat
if not exist ".venv\Scripts\python.exe" exit /b 1
call ".venv\Scripts\activate.bat"
python -m src.records || exit /b 1
python -m src.signals 2 0.5 1 5 10 || exit /b 1
python -m src.dictionary
