@echo off
echo ========================================
echo  Dashboard Setup Script
echo ========================================
echo.
echo This script will install all required dependencies for the dashboard.
echo.
pause

echo.
echo [1/3] Upgrading pip...
python -m pip install --upgrade pip

echo.
echo [2/3] Installing core dependencies...
pip install -r requirements.txt

echo.
echo [3/3] Installing dashboard dependencies...
pip install -r requirements_dashboard.txt

echo.
echo ========================================
echo  Setup Complete!
echo ========================================
echo.
echo You can now run the dashboard using:
echo   - Double-click: run_dashboard.bat
echo   - Or command: streamlit run app.py
echo.
pause
