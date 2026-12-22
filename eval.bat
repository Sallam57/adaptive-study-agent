@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set "VENV=%LOCALAPPDATA%\study-agent-venv"
set "STUDY_STORAGE=%LOCALAPPDATA%\study-agent-data"
echo Running evaluation, please wait...
"%VENV%\Scripts\python.exe" evaluate.py > eval_log.txt 2>&1
type eval_log.txt
pause
