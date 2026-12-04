@echo off
setlocal
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0clean_reinstall_msi.ps1"
if %errorlevel% neq 0 (
    echo.
    echo [ERROR] Clean reinstall exited with code %errorlevel%.
    pause
    exit /b %errorlevel%
)
echo.
echo Clean reinstall finished successfully!
timeout /t 3
