@echo off
title FraudGuard AI - Web Server
color 0B

echo ============================================
echo   FraudGuard AI - Fraud Detection System
echo   Based on RUSBoost (JAR 2020)
echo ============================================
echo.

cd /d "%~dp0"

:: Check Python
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found. Please install Python 3.9+
    pause
    exit /b 1
)

:: Install dependencies if needed
echo [INFO] Checking dependencies...
pip install -q -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Failed to install dependencies.
    pause
    exit /b 1
)

echo.
echo [INFO] Starting server...
echo [INFO] First run will train the model (1-2 minutes). Please wait.
echo.
echo ============================================
echo   Open your browser at: http://localhost:8080
echo   Press Ctrl+C to stop the server
echo ============================================
echo.

python -m uvicorn app:app --host 0.0.0.0 --port 8080 --reload

pause
