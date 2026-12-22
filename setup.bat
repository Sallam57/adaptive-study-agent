@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set "VENV=%LOCALAPPDATA%\study-agent-venv"
set "STUDY_STORAGE=%LOCALAPPDATA%\study-agent-data"
set "LOG=%~dp0setup_log.txt"
set "PY=python"
where py >nul 2>nul && set "PY=py -3"
echo Setup started > "%LOG%"
%PY% --version >> "%LOG%" 2>&1 || goto fail
%PY% -c "import sys; assert sys.version_info >= (3, 11), 'Python 3.11 or newer is required'" >> "%LOG%" 2>&1 || goto fail
echo [1/3] Creating environment...
%PY% -m venv "%VENV%" >> "%LOG%" 2>&1 || goto fail
echo [2/3] Installing libraries, this takes a few minutes...
"%VENV%\Scripts\python.exe" -m pip install -r requirements.txt >> "%LOG%" 2>&1 || goto fail
if not exist .env copy .env.example .env >nul
echo [3/3] Reading lectures and images, this can take 30 minutes the first time...
"%VENV%\Scripts\python.exe" -u -m study_agent.rag >> "%LOG%" 2>&1 || goto fail
echo SETUP DONE >> "%LOG%"
echo Done.
pause
exit /b 0
:fail
echo SETUP FAILED >> "%LOG%"
echo Failed. Tell Claude, the details are in setup_log.txt
pause
exit /b 1
