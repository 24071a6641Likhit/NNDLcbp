<#
.SYNOPSIS
    Runs all non-destructive environment, backend, model, frontend, and Rust checks for InspectAI.
.DESCRIPTION
    Compatible with Windows PowerShell 5.1 and PowerShell 7+.
    Returns exit code 0 only if all checks pass.
#>
[CmdletBinding()]
param(
    [switch]$SkipCargoCheck
)

$ErrorActionPreference = 'Continue'
$ProjectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$DesktopDir = Join-Path $ProjectRoot 'apps\desktop'
$PyDir = Join-Path $ProjectRoot '.venv-desktop\Scripts'
$cargoBin = Join-Path $env:USERPROFILE '.cargo\bin'

# Sanitize session PATH for cmd.exe shims and include cargo bin if present
$env:Path = ($env:Path -replace '"', '')
if ((Test-Path $cargoBin) -and -not ($env:Path -split ';' | Where-Object { $_.TrimEnd('\') -ieq $cargoBin.TrimEnd('\') })) {
    $env:Path = "$cargoBin;$env:Path"
}

$failed = @()

function Run-Step {
    param([string]$Label, [scriptblock]$Action)
    Write-Host "`n--- $Label ---" -ForegroundColor Cyan
    & $Action
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[FAIL] $Label (exit $LASTEXITCODE)" -ForegroundColor Red
        $script:failed += $Label
    } else {
        Write-Host "[PASS] $Label" -ForegroundColor Green
    }
}

Run-Step "Prerequisites check" { & (Join-Path $PSScriptRoot 'check_environment.ps1') }
Run-Step "OpenVINO model check" { & (Join-Path $PSScriptRoot 'verify_models.ps1') }
Run-Step "Python dependency check" { uv pip check --python (Join-Path $PyDir 'python.exe') }
Run-Step "Backend pytest" { & (Join-Path $PyDir 'pytest.exe') (Join-Path $ProjectRoot 'backend\tests') -q }
Run-Step "Backend ruff" { & (Join-Path $PyDir 'ruff.exe') check (Join-Path $ProjectRoot 'backend\tests') }
Run-Step "Backend mypy" { & (Join-Path $PyDir 'mypy.exe') --ignore-missing-imports (Join-Path $ProjectRoot 'backend\tests') }

if (Test-Path (Join-Path $DesktopDir 'package.json')) {
    Push-Location $DesktopDir
    try {
        Run-Step "TypeScript check" { npx tsc --noEmit }
        Run-Step "ESLint" { npx eslint . }
        Run-Step "Vitest" { npx vitest run }
        Run-Step "Vite build" { npm run build }
        if (-not $SkipCargoCheck -and (Test-Path (Join-Path $DesktopDir 'src-tauri\Cargo.toml'))) {
            Run-Step "Cargo check" {
                Push-Location (Join-Path $DesktopDir 'src-tauri')
                try { cargo check } finally { Pop-Location }
            }
        }
    } finally {
        Pop-Location
    }
} else {
    Write-Host "[WARN] apps/desktop/package.json not found; skipping frontend checks." -ForegroundColor Yellow
}

Write-Host ""
if ($failed.Count -gt 0) {
    Write-Host "FAILED STEPS: $($failed -join ', ')" -ForegroundColor Red
    exit 1
}
Write-Host "ALL VERIFICATION CHECKS PASSED." -ForegroundColor Green
exit 0
