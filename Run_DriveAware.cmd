@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Create the Python environment first. See README.md for setup.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -c "import urllib.request as u,pathlib,sys; sys.exit(u.urlopen('http://127.0.0.1:8501/app/static/mark.svg',timeout=2).read()!=pathlib.Path('static/mark.svg').read_bytes())" 2>nul
if not errorlevel 1 (
  start "" "http://127.0.0.1:8501"
  exit /b 0
)
".venv\Scripts\python.exe" -m streamlit run app.py --server.headless false --browser.serverAddress 127.0.0.1
if errorlevel 1 pause
