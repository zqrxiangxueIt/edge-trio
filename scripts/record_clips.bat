@echo off
rem Record one clip from both room cameras at once (docs/design.md section 7).
rem   record_clips.bat                4 minutes
rem   record_clips.bat 300            5 minutes
rem   record_clips.bat 240 desk_sit   4 minutes, clips named desk_sit
rem   record_clips.bat --collect desk_sit   fetch a take that finished without this window
setlocal
set "BASH="
if exist "C:\Program Files\Git\bin\bash.exe" set "BASH=C:\Program Files\Git\bin\bash.exe"
if not defined BASH (
  for /f "delims=" %%i in ('where bash.exe 2^>nul') do if not defined BASH call :check %%i
)
if not defined BASH (
  echo Git Bash was not found. Run scripts\record_clips.sh from Git Bash instead.
  pause
  exit /b 1
)
"%BASH%" "%~dp0record_clips.sh" %*
echo.
pause
exit /b %ERRORLEVEL%

:check
rem %1 is a bash.exe candidate; keep it only if it is Git for Windows
echo "%~1" | findstr /i /c:"\\Git\\" >nul && set "BASH=%~1"
exit /b
