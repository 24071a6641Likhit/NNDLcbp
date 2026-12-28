<#
.SYNOPSIS
    Idempotently installs frontend dependencies in apps/desktop using npm ci / npm install.
.DESCRIPTION
    Compatible with Windows PowerShell 5.1 and PowerShell 7+.
    Strips stray quotes from the session PATH (without modifying system PATH) so cmd.exe shims resolve node.exe.
#>
[CmdletBinding()]
param(
    [switch]$InstallPlaywrightChromium
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$DesktopDir = Join-Path $ProjectRoot 'apps\desktop'

if (-not (Test-Path (Join-Path $DesktopDir 'package.json'))) {
    Write-Error "apps/desktop/package.json not found."
    exit 1
}

# Work around stray quotes in Machine PATH breaking cmd.exe npm/npx shims
$env:Path = ($env:Path -replace '"', '')
$nodeCmd = Get-Command node -ErrorAction SilentlyContinue
if (-not $nodeCmd) {
    Write-Error "node is not installed or not on PATH."
    exit 1
}
$nodeDir = Split-Path -Parent $nodeCmd.Source
if (-not ($env:Path.StartsWith($nodeDir, [System.StringComparison]::OrdinalIgnoreCase))) {
    $env:Path = "$nodeDir;$env:Path"
}

Push-Location $DesktopDir
try {
    if (Test-Path (Join-Path $DesktopDir 'package-lock.json')) {
        Write-Host "Installing locked npm dependencies (npm ci)..." -ForegroundColor Cyan
        npm ci --no-audit --no-fund
    } else {
        Write-Host "Installing npm dependencies (npm install)..." -ForegroundColor Cyan
        npm install --no-audit --no-fund
    }
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    if ($InstallPlaywrightChromium) {
        Write-Host "Installing Playwright Chromium browser..." -ForegroundColor Cyan
        npx playwright install chromium
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
} finally {
    Pop-Location
}

Write-Host "Frontend setup complete." -ForegroundColor Green
exit 0
