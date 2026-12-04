@echo off
setlocal
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Python 3.11+ was not found on PATH.
  echo Install it from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo [setup] Creating virtual environment...
  python -m venv .venv || goto :fail
  echo [setup] Installing base requirements (small, CPU friendly)...
  ".venv\Scripts\python.exe" -m pip install --upgrade pip >nul
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto :fail
)

if not exist ".env" (
  copy ".env.example" ".env" >nul
  echo [setup] Created .env - add your free Gemini key there when you have one.
)

if not exist "music" mkdir music
if not exist "data" mkdir data
if not exist "projects" mkdir projects

if not exist "bin\ffmpeg.exe" (
  where ffmpeg >nul 2>nul
  if errorlevel 1 (
    echo.
    echo [WARN] FFmpeg was not found. Rendering needs it:
    echo        winget install Gyan.FFmpeg      ^(then reopen this window^)
    echo        or put ffmpeg.exe + ffprobe.exe in the bin\ folder
    echo.
  )
)

".venv\Scripts\python.exe" run.py
exit /b 0

:fail
echo.
echo [ERROR] Setup failed. See the messages above.
pause
exit /b 1
