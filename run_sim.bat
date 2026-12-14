@echo off
cd /d "%~dp0"
echo Running RobotPy tests...
.\.venv\Scripts\python.exe -m robotpy test
if errorlevel 1 (
    echo Tests failed. Check output above.
    pause
    exit /b 1
)
echo Starting local sim server on http://127.0.0.1:8765/
.\.venv\Scripts\python.exe sim_server.py
pause
