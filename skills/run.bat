@echo off
setlocal

set "VIDEO_NAME=%~1"

if "%VIDEO_NAME%"=="" (
  echo ERROR: missing video_name. Example: run.bat test_1min
  exit /b 1
)

if /I "%VIDEO_NAME:~-4%"==".mp4" (
  set "VIDEO_NAME=%VIDEO_NAME:~0,-4%"
)

set "PROJECT_DIR=C:\classroom_behavior_analysis"
set "VIDEO_FILE=%PROJECT_DIR%\videos\%VIDEO_NAME%.mp4"

echo [Skill] video_name=%VIDEO_NAME%
echo [Skill] video_file=%VIDEO_FILE%

if not exist "%VIDEO_FILE%" (
  echo ERROR: video file not found: %VIDEO_FILE%
  exit /b 2
)

cd /d "%PROJECT_DIR%" || exit /b 3

if exist ".venv\Scripts\activate.bat" (
  call ".venv\Scripts\activate.bat"
)

set "PYTHONUNBUFFERED=1"

python -u "analyze_classroom_yolo_known_total.py" --video "%VIDEO_FILE%" --open-report

rmdir "%PROJECT_DIR%\outputs\default_analysis_result" 2>nul

exit /b %ERRORLEVEL%
