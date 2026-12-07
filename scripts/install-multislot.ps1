[CmdletBinding()]
param(
    [switch]$CheckOnly,
    [string]$LogDirectory
)

$ErrorActionPreference = 'Stop'
$MsiName = 'Yamatana-AI-IME-MOZC-Ver-2.4.5-beta-multislot-tuned-x64.msi'
$Msi = Join-Path $PSScriptRoot $MsiName
$Checksums = Join-Path $PSScriptRoot 'SHA256SUMS.txt'
if (-not (Test-Path -LiteralPath $Msi -PathType Leaf)) {
    $ReleaseDir = Join-Path $PSScriptRoot '..\release'
    $Msi = Join-Path $ReleaseDir $MsiName
    $Checksums = Join-Path $ReleaseDir 'SHA256SUMS-v2.4.5-beta.txt'
}
$ProductVersion = '2.4.5.0'
$ProductNames = @('Fumiori AI IME', 'Yamatana AI IME')
$RegistryPaths = @(
    'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\*',
    'HKLM:\SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\*'
)

function Get-FumioriProduct {
    Get-ItemProperty -Path $RegistryPaths -ErrorAction SilentlyContinue |
        Where-Object {
            $_.WindowsInstaller -eq 1 -and $_.DisplayName -in $ProductNames -and
                $_.PSChildName -match '^\{[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}\}$'
        } | Sort-Object -Property PSChildName -Unique
}

function Invoke-Installer {
    param([string]$Operation, [string]$Target, [string]$LogName)

    $log = Join-Path $LogDirectory $LogName
    $result = Start-Process -FilePath (Join-Path $env:WINDIR 'System32\msiexec.exe') -ArgumentList @(
        $Operation, ('"{0}"' -f $Target), '/passive', '/norestart', '/L*v', ('"{0}"' -f $log)
    ) -Wait -PassThru
    return $result.ExitCode
}

try {
    Import-Module -Name (Join-Path $PSHOME 'Modules\Microsoft.PowerShell.Utility\Microsoft.PowerShell.Utility.psd1')
    $Msi = (Resolve-Path -LiteralPath $Msi).Path
    $expectedHash = ((Get-Content -Raw -LiteralPath $Checksums).Trim() -split '\s+', 2)[0]
    if ($expectedHash -notmatch '^[0-9a-f]{64}$' -or
            (Get-FileHash -LiteralPath $Msi -Algorithm SHA256).Hash -ne $expectedHash) {
        throw 'The Multi-Slot MSI failed checksum verification.'
    }

    if ($CheckOnly) {
        Write-Host "Verified MSI: $Msi"
        Get-FumioriProduct | Format-Table DisplayName, DisplayVersion, PSChildName -AutoSize
        exit 0
    }

    $isAdmin = ([Security.Principal.WindowsPrincipal]::new(
        [Security.Principal.WindowsIdentity]::GetCurrent()
    )).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
    if (-not $LogDirectory) {
        $LogDirectory = Join-Path $env:TEMP ('Fumiori-MultiSlot-' + [guid]::NewGuid().ToString('N'))
        New-Item -ItemType Directory -Path $LogDirectory | Out-Null
        Write-Host "Setup logs: $LogDirectory"
    }
    if (-not $isAdmin) {
        $setup = Start-Process -FilePath (Join-Path $PSHOME 'powershell.exe') -ArgumentList @(
            '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', ('"{0}"' -f $PSCommandPath),
            '-LogDirectory', ('"{0}"' -f $LogDirectory)
        ) -Verb RunAs -WindowStyle Hidden -Wait -PassThru
        $errorLog = Join-Path $LogDirectory 'setup-error.txt'
        if (Test-Path -LiteralPath $errorLog) { Get-Content -LiteralPath $errorLog }
        exit $setup.ExitCode
    }

    $products = @(Get-FumioriProduct)
    foreach ($product in $products) {
        $installedVersion = $null
        if ([version]::TryParse($product.DisplayVersion, [ref]$installedVersion) -and
            $installedVersion -gt [version]$ProductVersion) {
            throw "Fumiori $installedVersion is newer than this installer ($ProductVersion)."
        }
    }
    if ($products.Count -gt 0) {
        $installPrefix = (Join-Path ${env:ProgramFiles(x86)} 'Yamatana AI IME') + '\'
        Get-Process -Name YamatanaAIIME, mozc_broker, mozc_server, mozc_renderer -ErrorAction SilentlyContinue |
            Where-Object { $_.Path -and $_.Path.StartsWith($installPrefix, [StringComparison]::OrdinalIgnoreCase) } |
            Stop-Process -Force
    }
    $needsRestart = $false
    foreach ($product in $products) {
        $exitCode = Invoke-Installer '/x' $product.PSChildName "uninstall-$($product.PSChildName).log"
        if ($exitCode -notin 0, 1605, 3010) { throw "Uninstall failed with MSI exit code $exitCode." }
        $needsRestart = $needsRestart -or ($exitCode -eq 3010)
    }
    if (@(Get-FumioriProduct).Count -gt 0) {
        throw 'An earlier Fumiori installation is still registered.'
    }

    $exitCode = Invoke-Installer '/i' $Msi 'install.log'
    if ($exitCode -notin 0, 3010) { throw "Install failed with MSI exit code $exitCode." }
    if (-not (Get-FumioriProduct | Where-Object { $_.DisplayVersion -eq $ProductVersion })) {
        throw 'The Windows Installer registration for the new package was not found.'
    }
    if ($needsRestart -or ($exitCode -eq 3010)) { exit 3010 }
    exit 0
} catch {
    Write-Host $_.Exception.Message -ForegroundColor Red
    if ($LogDirectory -and (Test-Path -LiteralPath $LogDirectory -PathType Container)) {
        Set-Content -LiteralPath (Join-Path $LogDirectory 'setup-error.txt') -Value $_.Exception.Message -Encoding UTF8
    }
    exit 1
}
