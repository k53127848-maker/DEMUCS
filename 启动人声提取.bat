@echo off
cd /d "c:\DEMUCS"
if not exist "c:\DEMUCS\.venv\Scripts\pythonw.exe" (
    echo [Error] Python virtual environment not found in c:\DEMUCS\.venv
    pause
    exit /b 1
)
start "" "c:\DEMUCS\.venv\Scripts\pythonw.exe" "c:\DEMUCS\app.py"
