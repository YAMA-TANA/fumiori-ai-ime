@echo off
chcp 65001 >nul
setlocal EnableExtensions

rem ============================================================================
rem Fumiori AI IME v2.6.0
rem Clean Uninstall of Existing Version + Fresh MSI Install Script
rem ============================================================================

set "MSI_NAME=Yamatana-AI-IME-MOZC-Ver-2.6.0-x64.msi"
set "SCRIPT_DIR=%~dp0"
set "MSI_PATH=%SCRIPT_DIR%%MSI_NAME%"

if exist "%MSI_PATH%" goto :found_msi
if exist "%SCRIPT_DIR%release\%MSI_NAME%" (
    set "MSI_PATH=%SCRIPT_DIR%release\%MSI_NAME%"
    goto :found_msi
)
if exist "%SCRIPT_DIR%..\..\release\%MSI_NAME%" (
    for %%I in ("%SCRIPT_DIR%..\..\release\%MSI_NAME%") do set "MSI_PATH=%%~fI"
    goto :found_msi
)

echo [ERROR] MSI file not found: %MSI_NAME%
echo Place this .bat in the same folder as %MSI_NAME% or in workspace root.
echo.
pause
exit /b 1

:found_msi
if /I "%~1"=="--dry-run" (
    echo [DRY-RUN OK] MSI_PATH=%MSI_PATH%
    exit /b 0
)

rem 1. Self-elevate to Administrator if needed
net session >nul 2>&1
if "%ERRORLEVEL%"=="0" goto :elevated

echo [INFO] Requesting Administrator privileges...
set "SELF_BAT=%~f0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "Start-Process -FilePath $env:SELF_BAT -Verb RunAs"
if not "%ERRORLEVEL%"=="0" (
    echo [ERROR] Administrator elevation was cancelled or failed.
    pause
)
exit /b %ERRORLEVEL%

:elevated
set "LOG_DIR=%TEMP%\Fumiori-IME-2.6.0-Install"
if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"
set "UNINSTALL_LOG=%LOG_DIR%\uninstall.log"
set "INSTALL_LOG=%LOG_DIR%\install.log"

echo ============================================================================
echo  Fumiori AI IME v2.6.0 Upgrade Installer
echo ============================================================================
echo  MSI : %MSI_PATH%
echo  Logs: %LOG_DIR%
echo.

rem 2. Stop running Fumiori / Yamatana / Mozc processes and service
echo [1/4] Stopping running Fumiori / Mozc processes...
sc stop MozcCacheService >nul 2>&1
for %%P in (YamatanaAIIME.exe mozc_server.exe mozc_renderer.exe mozc_broker.exe mozc_cache_service.exe mozc_tool.exe) do taskkill /F /IM %%P >nul 2>&1
timeout /t 2 /nobreak >nul

rem 3. Uninstall any currently installed Fumiori AI IME / Yamatana AI IME
echo [2/4] Checking and uninstalling existing Fumiori / Yamatana AI IME...
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; $paths=@('HKLM:\Software\Microsoft\Windows\CurrentVersion\Uninstall\*','HKLM:\Software\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\*'); $items=@(Get-ItemProperty $paths -ErrorAction SilentlyContinue | Where-Object { ($_.DisplayName -like '*Fumiori*' -or $_.DisplayName -like '*Yamatana*') -and ($_.PSChildName -match '^\{[0-9A-Fa-f-]+\}$') }); if ($items.Count -eq 0) { Write-Host '  No previous installation found.'; exit 0 }; foreach ($p in $items) { Write-Host ('  Uninstalling ' + $p.DisplayName + ' [' + $p.DisplayVersion + '] ' + $p.PSChildName + '...'); $logArg = [char]34 + $env:UNINSTALL_LOG + [char]34; $proc = Start-Process msiexec.exe -Wait -PassThru -ArgumentList @('/x', $p.PSChildName, '/passive', '/norestart', '/L*v', $logArg); if ($proc.ExitCode -notin @(0, 1605, 3010)) { Write-Error ('Uninstall failed with exit code ' + $proc.ExitCode); exit $proc.ExitCode } }"
if not "%ERRORLEVEL%"=="0" goto :uninstall_failed

for %%P in (YamatanaAIIME.exe mozc_server.exe mozc_renderer.exe mozc_broker.exe mozc_cache_service.exe) do taskkill /F /IM %%P >nul 2>&1
timeout /t 2 /nobreak >nul

rem 4. Install new v2.6.0 IME MSI
echo [3/4] Installing Fumiori AI IME v2.6.0...
msiexec.exe /i "%MSI_PATH%" /passive /norestart /L*v "%INSTALL_LOG%"
set "INST_CODE=%ERRORLEVEL%"
if "%INST_CODE%"=="0" goto :install_ok
if "%INST_CODE%"=="3010" goto :install_ok

echo [ERROR] MSI installation failed with exit code %INST_CODE%.
echo Check log: %INSTALL_LOG%
pause
exit /b %INST_CODE%

:uninstall_failed
echo [ERROR] Uninstall failed. Check log: %UNINSTALL_LOG%
pause
exit /b 1

:install_ok
rem 5. Verify installed runtime self-test
echo [4/4] Verifying installed AI runtime...
set "RUNTIME_EXE=%ProgramFiles(x86)%\Yamatana AI IME\ai_runtime\YamatanaAIIME.exe"
if not exist "%RUNTIME_EXE%" set "RUNTIME_EXE=C:\Program Files (x86)\Yamatana AI IME\ai_runtime\YamatanaAIIME.exe"
if exist "%RUNTIME_EXE%" (
    "%RUNTIME_EXE%" --check
    if not "%ERRORLEVEL%"=="0" echo [WARN] Runtime self-test returned exit code %ERRORLEVEL%.
    if "%ERRORLEVEL%"=="0" echo   Runtime self-test PASSED!
)

echo.
echo ============================================================================
if "%INST_CODE%"=="3010" echo  [SUCCESS] Completed! Please REBOOT your PC to activate Fumiori v2.6.0.
if not "%INST_CODE%"=="3010" echo  [SUCCESS] Completed! Sign out or Reboot, then select Fumiori with Win+Space.
echo ============================================================================
echo.
pause
exit /b %INST_CODE%
