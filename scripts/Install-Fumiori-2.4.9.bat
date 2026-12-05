@echo off
setlocal
set "FUMIORI_ASSET=Yamatana-AI-IME-MOZC-Ver-2.4.9-beta-x64.msi"
set "FUMIORI_URL=https://github.com/YAMA-TANA/fumiori-ai-ime/releases/download/v2.4.9-beta"
set "FUMIORI_DIR=%~dp0"
set "FUMIORI_MSI=%FUMIORI_DIR%%FUMIORI_ASSET%"
set "FUMIORI_SUMS=%FUMIORI_DIR%SHA256SUMS.txt"
set "FUMIORI_LOG=%FUMIORI_DIR%Fumiori-2.4.9-install.log"

if not exist "%FUMIORI_SUMS%" (
  call :download "SHA256SUMS.txt" "%FUMIORI_SUMS%"
  if errorlevel 1 goto :failed
)
if not exist "%FUMIORI_MSI%" (
  call :download "%FUMIORI_ASSET%" "%FUMIORI_MSI%"
  if errorlevel 1 goto :failed
)

powershell.exe -NoProfile -Command "$ErrorActionPreference='Stop'; $entry = @([IO.File]::ReadAllLines($env:FUMIORI_SUMS) | Where-Object { ($_ -split '\s+',2)[1] -eq $env:FUMIORI_ASSET }); if ($entry.Count -ne 1) { throw 'MSI checksum entry is missing or duplicated.' }; $expected = ($entry[0] -split '\s+',2)[0]; $file = [IO.File]::OpenRead($env:FUMIORI_MSI); $sha = [Security.Cryptography.SHA256]::Create(); try { $actual = [BitConverter]::ToString($sha.ComputeHash($file)).Replace('-','') } finally { $file.Dispose(); $sha.Dispose() }; if ($actual -ne $expected) { throw 'MSI checksum mismatch.' }"
if errorlevel 1 goto :failed
echo Fumiori AI IME 2.4.9 package checksum verified.
if /I "%~1"=="--verify-only" exit /b 0

powershell.exe -NoProfile -Command "$ErrorActionPreference='Stop'; $q = [char]34; $msiArguments = @('/i', ($q + $env:FUMIORI_MSI + $q), '/passive', '/norestart', '/L*v', ($q + $env:FUMIORI_LOG + $q)); $install=Start-Process -FilePath (Join-Path $env:WINDIR 'System32\msiexec.exe') -Verb RunAs -ArgumentList $msiArguments -Wait -PassThru; exit $install.ExitCode"
set "FUMIORI_EXIT=%ERRORLEVEL%"
if "%FUMIORI_EXIT%"=="0" (
  echo Installation completed. Sign out and back in if Fumiori does not appear.
) else if "%FUMIORI_EXIT%"=="3010" (
  echo Installation completed. Restart Windows to finish.
) else if "%FUMIORI_EXIT%"=="1641" (
  echo Installation completed. Windows requires a restart.
) else (
  echo Installation failed with exit code %FUMIORI_EXIT%. Log: "%FUMIORI_LOG%"
)
pause
exit /b %FUMIORI_EXIT%

:download
echo Downloading %~1 ...
curl.exe --fail --location --retry 3 --output "%~2.part" "%FUMIORI_URL%/%~1"
if errorlevel 1 exit /b 1
move /y "%~2.part" "%~2" >nul
exit /b %ERRORLEVEL%

:failed
echo Setup stopped before installation. Check the files, network and available disk space.
if /I not "%~1"=="--verify-only" pause
exit /b 1
