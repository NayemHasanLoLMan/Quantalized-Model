@echo off
echo.
echo ===============================================
echo    🚀 Starting Llama Hasan's Version
echo ===============================================
echo.

REM Change to the script directory
cd /d "C:\Users\hasan\.llama\checkpoints"

REM Check if Python is available
python --version >nul 2>&1
if errorlevel 1 (
    echo ❌ Error: Python is not installed or not in PATH
    echo Please install Python or add it to your PATH
    pause
    exit /b 1
)

REM Check if the script exists
if not exist "chat_cli.py" (
    echo ❌ Error: chat_cli.py not found in current directory
    echo Current directory: %CD%
    echo Please ensure the script is in the correct location
    pause
    exit /b 1
)

REM Run the Python script with any passed arguments
python chat_cli.py %*

REM If there was an error, pause so user can see it
if errorlevel 1 (
    echo.
    echo ❌ An error occurred. Press any key to close...
    pause >nul
)

echo.
echo ✅ Session completed.
timeout /t 2 >nul