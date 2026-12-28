<#
.SYNOPSIS
    Non-destructive check of all InspectAI desktop development prerequisites.
.DESCRIPTION
    Compatible with Windows PowerShell 5.1 and PowerShell 7+.
    Detects installed versions and reports missing dependencies without modifying the system.
    Exit code 0 if all critical tools are present; 1 if any critical tool is missing.
#>
[CmdletBinding()]
param()

$ErrorActionPreference = 'Continue'
$ProjectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$failures = 0

function Report-Check {
    param(
        [string]$Name,
        [bool]$Ok,
        [string]$Detail,
        [bool]$Critical = $true
    )
    if ($Ok) {
        Write-Host ("[PASS] {0,-28} {1}" -f $Name, $Detail) -ForegroundColor Green
    } elseif ($Critical) {
        Write-Host ("[FAIL] {0,-28} {1}" -f $Name, $Detail) -ForegroundColor Red
        $script:failures++
    } else {
        Write-Host ("[WARN] {0,-28} {1}" -f $Name, $Detail) -ForegroundColor Yellow
    }
}

Write-Host "=== InspectAI Environment Check ===" -ForegroundColor Cyan
Write-Host "Project root: $ProjectRoot"

# OS & Storage
$drive = Get-PSDrive -Name C -ErrorAction SilentlyContinue
if ($drive) {
    $freeGB = [math]::Round($drive.Free / 1GB, 2)
    Report-Check "Disk Space (C:)" ($freeGB -ge 10) "$freeGB GB free"
}

# Git
$git = Get-Command git -ErrorAction SilentlyContinue
if ($git) {
    Report-Check "Git" $true (& git --version)
} else {
    Report-Check "Git" $false "Not found on PATH"
}

# Node & npm
$node = Get-Command node -ErrorAction SilentlyContinue
if ($node) {
    Report-Check "Node.js" $true (& node --version)
} else {
    Report-Check "Node.js" $false "Not found on PATH"
}

$npm = Get-Command npm -ErrorAction SilentlyContinue
if ($npm) {
    Report-Check "npm" $true (& npm --version)
} else {
    Report-Check "npm" $false "Not found on PATH"
}

# uv
$uv = Get-Command uv -ErrorAction SilentlyContinue
if ($uv) {
    Report-Check "uv" $true (& uv --version)
} else {
    Report-Check "uv" $false "Not found on PATH"
}

# Python .venv-desktop
$desktopPy = Join-Path $ProjectRoot '.venv-desktop\Scripts\python.exe'
if (Test-Path $desktopPy) {
    $pyVer = (& $desktopPy --version) 2>&1
    Report-Check "Python (.venv-desktop)" $true "$pyVer ($desktopPy)"
} else {
    Report-Check "Python (.venv-desktop)" $false "Missing at $desktopPy"
}

# Existing .venv-app (preserved)
$appPy = Join-Path $ProjectRoot '.venv-app\Scripts\python.exe'
Report-Check "Python (.venv-app)" (Test-Path $appPy) ($(if (Test-Path $appPy) { "Present" } else { "Not found" })) $false

# Rust
$cargoBin = Join-Path $env:USERPROFILE '.cargo\bin'
if ((Test-Path $cargoBin) -and -not ($env:Path -split ';' | Where-Object { $_.TrimEnd('\') -ieq $cargoBin.TrimEnd('\') })) {
    $env:Path = "$cargoBin;$env:Path"
}
$rustc = Get-Command rustc -ErrorAction SilentlyContinue
$cargo = Get-Command cargo -ErrorAction SilentlyContinue
$rustup = Get-Command rustup -ErrorAction SilentlyContinue
if ($rustc -and $cargo -and $rustup) {
    Report-Check "Rust (rustc)" $true (& rustc --version)
    Report-Check "Cargo" $true (& cargo --version)
    $fmt = (& rustfmt --version) 2>&1
    Report-Check "rustfmt" ($LASTEXITCODE -eq 0) "$fmt" $false
    $clippy = (& cargo clippy --version) 2>&1
    Report-Check "clippy" ($LASTEXITCODE -eq 0) "$clippy" $false
} else {
    Report-Check "Rust Toolchain" $false "rustup/rustc/cargo not found"
}

# VS Build Tools / vswhere
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (Test-Path $vswhere) {
    $installPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if ($installPath) {
        $ver = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationVersion
        Report-Check "MSVC Build Tools" $true "v$ver ($installPath)"
    } else {
        Report-Check "MSVC Build Tools" $false "vswhere found, but VC.Tools.x86.x64 component missing"
    }
} else {
    Report-Check "MSVC Build Tools" $false "vswhere.exe not found"
}

# Windows SDK
$sdkInc = "${env:ProgramFiles(x86)}\Windows Kits\10\Include"
if (Test-Path $sdkInc) {
    $sdks = Get-ChildItem $sdkInc -Directory | Sort-Object Name -Descending | Select-Object -ExpandProperty Name
    if ($sdks) {
        Report-Check "Windows SDK" $true ($sdks -join ', ')
    } else {
        Report-Check "Windows SDK" $false "No SDK versions under $sdkInc"
    }
} else {
    Report-Check "Windows SDK" $false "$sdkInc not found"
}

# WebView2 Runtime
$wv2 = $null
foreach ($k in @(
    'HKLM:\SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}',
    'HKLM:\SOFTWARE\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}',
    'HKCU:\Software\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}'
)) {
    if (Test-Path $k) {
        $wv2 = (Get-ItemProperty $k).pv
        if ($wv2) { break }
    }
}
Report-Check "WebView2 Runtime" ([bool]$wv2) ($(if ($wv2) { "v$wv2" } else { "Not detected" }))

# Optional bundler tools
$makensis = Get-Command makensis -ErrorAction SilentlyContinue
$wix = Get-Command wix -ErrorAction SilentlyContinue
Report-Check "NSIS / WiX (optional)" ([bool]($makensis -or $wix)) "NSIS=$([bool]$makensis), WiX=$([bool]$wix) (Tauri downloads NSIS/WiX automatically when bundling)" $false

Write-Host ""
if ($failures -gt 0) {
    Write-Host "Result: $failures critical check(s) FAILED." -ForegroundColor Red
    exit 1
}
Write-Host "Result: All critical checks PASSED." -ForegroundColor Green
exit 0
