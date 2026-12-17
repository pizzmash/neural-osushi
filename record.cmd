@echo off
setlocal
set "sushiPython=%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
if exist "%sushiPython%" (
    "%sushiPython%" -u "%~dp0.agents\skills\sushi-seed-video\scripts\record.py" %*
) else (
    py -3 -u "%~dp0.agents\skills\sushi-seed-video\scripts\record.py" %*
)
exit /b %errorlevel%
