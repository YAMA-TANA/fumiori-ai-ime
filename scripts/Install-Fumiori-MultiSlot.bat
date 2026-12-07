@echo off
setlocal
echo Fumiori AI IME 2.4.5 beta setup
set "CHECK_ONLY="
if /i "%~1"=="-CheckOnly" set "CHECK_ONLY=-CheckOnly"
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -ExecutionPolicy Bypass -File "%~dp0install-multislot.ps1" %CHECK_ONLY%
set "INSTALL_EXIT=%ERRORLEVEL%"
if defined CHECK_ONLY exit /b %INSTALL_EXIT%
echo.
if "%INSTALL_EXIT%"=="0" echo Done. Sign out and back in, then choose Fumiori AI IME with Win + Space.
if "%INSTALL_EXIT%"=="3010" echo Done. Restart Windows, then choose Fumiori AI IME with Win + Space.
if not "%INSTALL_EXIT%"=="0" if not "%INSTALL_EXIT%"=="3010" echo Setup failed. Exit code: %INSTALL_EXIT%
pause
exit /b %INSTALL_EXIT%
