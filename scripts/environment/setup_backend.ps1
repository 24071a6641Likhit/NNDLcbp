<#
.SYNOPSIS
    Idempotently creates and syncs the .venv-desktop Python 3.11 backend environment using uv.
.DESCRIPTION
    Compatible with Windows PowerShell 5.1 and PowerShell 7+.
    Never modifies .venv-app or .venv-research.
#>
[CmdletBinding()]
param(
    [switch]$Recompile
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$VenvPath = Join-Path $ProjectRoot '.venv-desktop'
$ReqDir = Join-Path $ProjectRoot 'backend\requirements'
$DesktopIn = Join-Path $ReqDir 'desktop.in'
$DesktopDevIn = Join-Path $ReqDir 'desktop-dev.in'
$DesktopLock = Join-Path $ReqDir 'desktop.lock.txt'
$DesktopDevLock = Join-Path $ReqDir 'desktop-dev.lock.txt'

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Error "uv is not installed or not on PATH."
    exit 1
}

if (-not (Test-Path (Join-Path $VenvPath 'Scripts\python.exe'))) {
    Write-Host "Creating .venv-desktop (Python 3.11)..." -ForegroundColor Cyan
    uv venv --python 3.11 $VenvPath
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else {
    Write-Host ".venv-desktop already exists at $VenvPath" -ForegroundColor Green
}

$PyExe = Join-Path $VenvPath 'Scripts\python.exe'

if ($Recompile -or -not (Test-Path $DesktopLock)) {
    Write-Host "Compiling desktop.lock.txt..." -ForegroundColor Cyan
    uv pip compile $DesktopIn --python $PyExe -o $DesktopLock
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

if ($Recompile -or -not (Test-Path $DesktopDevLock)) {
    Write-Host "Compiling desktop-dev.lock.txt..." -ForegroundColor Cyan
    uv pip compile $DesktopDevIn --python $PyExe -o $DesktopDevLock
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host "Syncing .venv-desktop with desktop-dev.lock.txt..." -ForegroundColor Cyan
uv pip sync --python $PyExe $DesktopDevLock
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Verifying dependency consistency..." -ForegroundColor Cyan
uv pip check --python $PyExe
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Backend environment setup complete." -ForegroundColor Green
exit 0
