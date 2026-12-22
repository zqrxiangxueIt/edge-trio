@echo off
rem edge_trio - full system stop: PC pipeline + B's bridge (X3) + A's stream (Raspberry Pi) + dashboard
chcp 65001 >nul
cd /d "%~dp0.."
rem 1) ask a running dashboard to power off (stops the pipeline AND both boards)
curl -s -X POST http://127.0.0.1:8000/api/power/off
echo.
timeout /t 1 /nobreak >nul
rem 2) fallback: stop both boards even if the dashboard was not running
rem    (the addresses, users and keys come from config.local.json / PI_* X3_* variables)
.venv\Scripts\python.exe -m pc.power off
rem 3) close the dashboard
for /f "tokens=5" %%p in ('netstat -ano ^| findstr :8000 ^| findstr LISTENING') do taskkill /F /PID %%p >nul 2>&1
echo System stopped: boards stopped, dashboard closed, cameras released.
