@echo off
setlocal
cd /d "%~dp0"
rem Use a fresh dedicated environment; copied virtual environments are not portable.
if exist ".dashboard-venv\Scripts\python.exe" goto ready
py -3.12 -m venv .dashboard-venv
if errorlevel 1 python -m venv .dashboard-venv
if errorlevel 1 goto failed
:ready
".dashboard-venv\Scripts\python.exe" -m pip install -r requirements-core.txt
if errorlevel 1 goto failed
".dashboard-venv\Scripts\python.exe" -m streamlit run dashboard/app.py --server.address 127.0.0.1
exit /b %errorlevel%
:failed
echo Setup failed. Install Python 3.12 and check internet access, then run this launcher again.
pause
exit /b 1
