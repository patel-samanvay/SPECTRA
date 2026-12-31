@echo off
setlocal
cd /d "%~dp0"
where python >nul || (echo Python 3.13 x64 required & exit /b 1)
where npm >nul || (echo Node.js and npm required & exit /b 1)
python -c "import sys; assert sys.version_info[:2]==(3,13), 'Use Python 3.13 for the tested locks'" || exit /b 1
if not exist ".venv\Scripts\python.exe" python -m venv ".venv"
call ".venv\Scripts\activate.bat" || exit /b 1
set "LOCK=requirements.txt"
set "BACKEND=cpu"
where nvidia-smi >nul 2>&1 && set "BACKEND=cu128"
if defined SPECTRA_CPU set "BACKEND=cpu"
if "%BACKEND%"=="cu128" set "LOCK=requirements-cuda.txt"
where uv >nul 2>&1
if errorlevel 1 (
 python -m ensurepip --upgrade || exit /b 1
 python -m pip install --extra-index-url "https://download.pytorch.org/whl/%BACKEND%" -r "%LOCK%" || exit /b 1
) else (
 uv pip install --cache-dir .uv --python ".venv\Scripts\python.exe" --torch-backend %BACKEND% -r "%LOCK%" || exit /b 1
)
for %%D in (data models experiments results releases) do if not exist "%%D" mkdir "%%D"
call npm --prefix frontend ci --no-fund --no-audit || exit /b 1
call npm --prefix frontend run build || exit /b 1
echo Setup finished. Run run.bat to start SPECTRA.
