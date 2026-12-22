@echo off
rem edge_trio - ONE-CLICK full start: dashboard + power on + browser
rem Power on (pc/power.py, over SSH): A's stream on the Raspberry Pi, B's bridge on the
rem RDK X3, then the PC pipeline.  Processes an earlier run left on the boards are
rem stopped first, by the power-on itself.
chcp 65001 >nul
cd /d "%~dp0.."
rem a dashboard left over from an earlier start goes first
for /f "tokens=5" %%p in ('netstat -ano ^| findstr :8000 ^| findstr LISTENING') do taskkill /F /PID %%p >nul 2>&1
start "edge_trio Dashboard" /min .venv\Scripts\python.exe -m pc.app
echo Starting dashboard...
timeout /t 4 /nobreak >nul
echo Powering on: A's stream (Raspberry Pi) + B's bridge (X3) + the PC pipeline...
curl -s -X POST http://127.0.0.1:8000/api/power/on
echo.
timeout /t 1 /nobreak >nul
start http://127.0.0.1:8000/
echo System ready. To stop later, run scripts\stop_system.bat.
