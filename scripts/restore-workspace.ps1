[CmdletBinding()]
param(
    [switch]$DesktopOnly,
    [switch]$AssetsOnly,
    [switch]$OpenVinoCache,
    [string]$Source,
    [string]$DriveFolder
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot

function Invoke-Checked {
    param([string]$Program, [string[]]$Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Program failed with exit code $LASTEXITCODE" }
}

if ($Source -and $DriveFolder) { throw 'Specify either -DriveFolder or -Source.' }
$action = if ($DriveFolder) { 'restore-folder' } else { 'restore' }
$assetArgs = @((Join-Path $PSScriptRoot 'workspace_assets.py'), $action)
if ($DesktopOnly) { $assetArgs += '--desktop-only' }
if ($OpenVinoCache) { $assetArgs += '--openvino' }
if ($Source) { $assetArgs += @('--source', (Resolve-Path -LiteralPath $Source).Path) }
if ($DriveFolder) { $assetArgs += @('--source', (Resolve-Path -LiteralPath $DriveFolder).Path) }

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw 'Install uv first, then run this command again. See README.md for prerequisites.'
}

Push-Location $root
try {
    Invoke-Checked uv (@('run', '--no-project', '--python', '3.13') + $assetArgs)
    if ($AssetsOnly) { return }

    $engine = (Get-Process -Id $PID).Path
    Invoke-Checked $engine @('-NoProfile', '-File', "$PSScriptRoot/environment/setup_backend.ps1")
    Invoke-Checked $engine @('-NoProfile', '-File', "$PSScriptRoot/environment/setup_frontend.ps1")
    if ($DesktopOnly) { return }

    Invoke-Checked uv @('venv', '--allow-existing', '--python', '3.11.15', '.venv-app')
    Invoke-Checked uv @('pip', 'install', '--python', '.venv-app/Scripts/python.exe', '-r', 'backend/requirements/venv-app-freeze.txt')
    foreach ($entry in Get-Content -LiteralPath "$PSScriptRoot/workspace-repos.txt") {
        $name, $url, $revision = $entry -split ' '
        $destination = Join-Path 'repos' $name
        if (-not (Test-Path -LiteralPath $destination)) {
            Invoke-Checked git @('clone', '--no-checkout', $url, $destination)
            Invoke-Checked git @('-C', $destination, 'checkout', '--detach', $revision)
            continue
        }
        $current = git -C $destination rev-parse HEAD
        if ($LASTEXITCODE -ne 0 -or $current -ne $revision) {
            throw "Existing checkout at $destination differs from the workspace revision $revision."
        }
    }
} finally {
    Pop-Location
}
