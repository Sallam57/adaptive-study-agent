@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set "VENV=%LOCALAPPDATA%\study-agent-venv"
set "STUDY_STORAGE=%LOCALAPPDATA%\study-agent-data"
"%VENV%\Scripts\python.exe" -m study_agent.gui
pause
