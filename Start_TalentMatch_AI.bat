@echo off
setlocal
cd /d "%~dp0"
title TalentMatch AI - Resume Screening & Job Recommendation

echo ==================================================
echo   TalentMatch AI - Starting Application...
echo ==================================================
echo.

if not exist "venv\Scripts\python.exe" (
    echo Creating Python virtual environment...
    python -m venv venv
    if errorlevel 1 (
        echo Failed to create virtual environment. Ensure Python 3.10+ is installed.
        pause
        exit /b 1
    )
    echo Installing dependencies...
    venv\Scripts\python.exe -m pip install -r requirements.txt
    if errorlevel 1 (
        echo Failed to install dependencies.
        pause
        exit /b 1
    )
)

powershell -NoProfile -Command "try { $r = Invoke-WebRequest -Uri 'http://127.0.0.1:5000/health' -UseBasicParsing -TimeoutSec 2; if ($r.StatusCode -eq 200) { exit 0 } else { exit 1 } } catch { exit 1 }"
if %errorlevel%==0 (
    echo Server is already running on http://127.0.0.1:5000
    start "" "http://127.0.0.1:5000"
    exit /b 0
)

echo Launching Flask server at http://127.0.0.1:5000 ...
echo Your browser will open automatically once the server is ready.
echo Keep this window open while using the app (Ctrl+C to stop).
echo.

start "" /min powershell -NoProfile -WindowStyle Hidden -Command "for ($i=0; $i -lt 45; $i++) { try { $r = Invoke-WebRequest -Uri 'http://127.0.0.1:5000/health' -UseBasicParsing -TimeoutSec 2; if ($r.StatusCode -eq 200) { Start-Process 'http://127.0.0.1:5000'; break } } catch {}; Start-Sleep -Seconds 1 }"

venv\Scripts\python.exe app.py
if errorlevel 1 (
    echo.
    echo Server stopped with an error.
    pause
)
