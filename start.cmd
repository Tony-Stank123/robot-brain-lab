@echo off
rem Starts Robot Brain Lab. The Python environment lives at a short path because Windows
rem cannot load PyTorch from very long folder names.
cd /d "%~dp0"
if not defined UV_PROJECT_ENVIRONMENT set "UV_PROJECT_ENVIRONMENT=%USERPROFILE%\.robotlab\venv"
where uv >nul 2>nul
if errorlevel 1 (
  echo Robot Brain Lab needs uv, a free Python tool. Install it from https://docs.astral.sh/uv/ and try again.
  pause
  exit /b 1
)
echo The first start downloads several GB and can take a few minutes.
uv run --frozen robotlab serve %*
if errorlevel 1 pause
