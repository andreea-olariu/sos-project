@echo off
setlocal

for %%I in ("%~dp0..") do set "PROJECT_DIR=%%~fI"
set "PYTHON=%PROJECT_DIR%\..\.venv\Scripts\python.exe"

if not exist "%PYTHON%" (
    echo Python virtual environment not found: "%PYTHON%" 1>&2
    exit /b 1
)

set "PYTHONPATH=%PROJECT_DIR%\src;%PROJECT_DIR%;%PYTHONPATH%"
pushd "%PROJECT_DIR%" || exit /b 1
"%PYTHON%" -m src.baseline %*
set "EXIT_CODE=%ERRORLEVEL%"
popd
exit /b %EXIT_CODE%
