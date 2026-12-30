@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Create the Python environment first. See README.md for setup.
  pause
  exit /b 1
)
if not exist "frontend\dist\index.html" (
  echo Build the frontend first with npm ci and npm run build in frontend.
  pause
  exit /b 1
)
start "" "http://127.0.0.1:8000"
".venv\Scripts\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
if errorlevel 1 pause
