@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" simulate.py --experiment
pause
