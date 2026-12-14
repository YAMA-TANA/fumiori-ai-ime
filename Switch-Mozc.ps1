# Local, reversible switch for the exact existing installation on this PC.
[CmdletBinding(SupportsShouldProcess)]
param([Parameter(Mandatory)][ValidateSet('Install','Restore')][string]$Action)
$ErrorActionPreference = "Stop"
$target = Join-Path ${env:ProgramFiles(x86)} 'Yamatana AI IME\mozc_server.exe'
$backup = "$target.before-fumiori275.bak"
$payload = Join-Path $PSScriptRoot 'mozc\mozc_server.exe'
$previous = '62529D23B084ACBDD0730821A49375006BD9DADA8EAB985A6F3F90B0623AA4C2'
$current = '733D4F97FFF11ED9322E7ABF947344323B5D369B8C351CF4C7F3711968E04B39'
$expected = $previous
$desired = $current
if ($Action -eq 'Restore') {
    $payload = $backup
    $expected = $current
    $desired = $previous
}
$actual = (Get-FileHash -LiteralPath $target).Hash
if ($actual -eq $desired) { Write-Output 'Already selected.'; return }
if ($actual -ne $expected -or (Get-FileHash -LiteralPath $payload).Hash -ne $desired) {
    throw 'Unexpected server build. No files changed.'
}
if (!$PSCmdlet.ShouldProcess($target, $Action)) { return }
if (!([Security.Principal.WindowsPrincipal]::new([Security.Principal.WindowsIdentity]::GetCurrent())).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw 'Run this command from an administrator PowerShell.'
}
if (Get-Process -Name mozc_server -ErrorAction SilentlyContinue) {
    throw 'Finish composition and close mozc_server before switching. No files changed.'
}
if ($Action -eq 'Install') {
    if (!(Test-Path -LiteralPath $backup)) { [IO.File]::Copy($target,$backup,$false) }
    if ((Get-FileHash -LiteralPath $backup).Hash -ne $previous) {throw 'Backup mismatch.'}
}
$stage = "$target.$([guid]::NewGuid()).tmp"
[IO.File]::Copy($payload,$stage,$false)
if ((Get-FileHash -LiteralPath $stage).Hash -ne $desired) {throw 'Staged file mismatch.'}
if ((Get-FileHash -LiteralPath $target).Hash -ne $expected) {throw 'Target changed.'}
[IO.File]::Replace($stage,$target,"$stage.previous")
if ((Get-FileHash -LiteralPath $target).Hash -ne $desired) {throw 'Verify installation.'}
Remove-Item -LiteralPath "$stage.previous"
Write-Output "Server switch completed. $Action"
