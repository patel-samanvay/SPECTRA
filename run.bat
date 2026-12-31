@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" call setup.bat
if not exist ".venv\Scripts\python.exe" exit /b 1
call ".venv\Scripts\activate.bat"
if not exist "frontend\dist\index.html" call setup.bat
python -m scripts.serve
exit /b %errorlevel%
