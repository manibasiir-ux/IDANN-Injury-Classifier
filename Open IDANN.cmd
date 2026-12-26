@echo off
setlocal
cd /d "%~dp0"
title IDANN local server
set "NO_PROXY=localhost,127.0.0.1"
set "GRADIO_ANALYTICS_ENABLED=False"
set "PYTHONUTF8=1"
if not exist ".venv\Scripts\python.exe" (
  echo Missing .venv. Follow the setup instructions in README.md.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -c "import http.client,sys; c=http.client.HTTPConnection('127.0.0.1',7860,timeout=2); c.request('GET','/'); sys.exit(0 if b'IDANN' in c.getresponse().read() else 1)" 2>nul
if not errorlevel 1 (
  start "" "http://127.0.0.1:7860/"
  exit /b 0
)
echo Loading IDANN. Keep this window open while using the app.
set "IDANN_OPEN_BROWSER=1"
".venv\Scripts\python.exe" -u app\app.py
if errorlevel 1 pause
