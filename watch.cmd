@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "sushiPython=%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
if exist "%sushiPython%" (
    "%sushiPython%" worker\watch.py %*
) else (
    py -3 worker\watch.py %*
)
set "sushiStatus=%errorlevel%"
popd
exit /b %sushiStatus%
