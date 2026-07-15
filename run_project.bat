@echo off
echo ===================================
echo 1. Generating Data
echo ===================================
python generate_data.py
if %errorlevel% neq 0 (
    echo Error generating data.
    exit /b %errorlevel%
)

echo.
echo ===================================
echo 2. Training Models
echo ===================================
python train.py
if %errorlevel% neq 0 (
    echo Error training models.
    exit /b %errorlevel%
)

echo.
echo ===================================
echo 3. Starting Flask Application
echo ===================================
echo Starting Flask server... (Press Ctrl+C to stop)
python app.py
