@echo off

REM --- Step 1: Clean House ---
if exist venv (
    echo Cleaning up old virtual environment...
    rmdir /s /q venv
)

REM --- Step 2: Create Venv ---
echo Creating fresh virtual environment (using PyPI dependencies ONLY)...
python -m venv venv

REM --- Step 3: Activate ---
echo Activating...
call venv\Scripts\activate

REM --- Step 4: Upgrade Build Tools ---
echo Upgrading pip...
python -m pip install --upgrade pip

REM --- Step 5: Install Requirements ---
echo Installing dependencies from PyPI...
pip install -r requirements.txt

echo.
echo ==================================================
echo Setup COMPLETE! To run the evaluation:
echo   .\run_eval.bat --mesh_path "your_model.obj" --prompt "text"
echo ==================================================
pause
