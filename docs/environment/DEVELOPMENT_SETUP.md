# Development Setup & Command Reference

**Project root:** `C:\Users\admin\nndl\InspectAI`

This guide provides the exact commands the next developer or AI agent needs to work on InspectAI.

> [!IMPORTANT]
> This machine has a pre-existing stray double quote in the **Machine PATH** (`C:\Program Files\PowerShell\7"`). That breaks `cmd.exe` shims (`npm`/`npx` finding `node.exe` and `vcvars64.bat`). The helper scripts in `scripts/environment/` strip stray quotes in the session automatically. For manual PowerShell commands, run:
> ```powershell
> $env:Path = "$env:USERPROFILE\.cargo\bin;C:\Users\admin\AppData\Local\Programs\nodejs;" + ($env:Path -replace '"', '')
> ```
> See [TROUBLESHOOTING.md](file:///C:/Users/admin/nndl/InspectAI/docs/environment/TROUBLESHOOTING.md) to fix it permanently as Administrator.

## 1. Directory Layout

```text
InspectAI/
├── apps/
│   └── desktop/
│       ├── src/                  # Minimal React + TS + Tailwind v4 + shadcn/ui shell
│       ├── src-tauri/            # Tauri 2 Rust host, minimal capabilities, Cargo.lock
│       ├── components.json       # shadcn/ui configuration (style: base-nova)
│       ├── package.json
│       └── package-lock.json
├── backend/
│   ├── requirements/
│   │   ├── desktop.in            # Runtime dependency manifest
│   │   ├── desktop.lock.txt      # Locked runtime deps (41 pkgs)
│   │   ├── desktop-dev.in        # Full dev/test/packaging manifest
│   │   ├── desktop-dev.lock.txt  # Locked full deps (62 pkgs)
│   │   └── venv-app-freeze.txt   # Exported snapshot of preserved .venv-app
│   └── tests/
│       └── test_environment.py   # Non-destructive verification tests
├── scripts/
│   └── environment/
│       ├── check_environment.ps1
│       ├── setup_backend.ps1
│       ├── setup_frontend.ps1
│       ├── verify_models.ps1
│       └── verify_all.ps1
├── docs/
│   └── environment/
│       ├── BEFORE_SETUP.md
│       ├── SETUP_PROGRESS.md
│       ├── INSTALLED_DEPENDENCIES.md
│       ├── DEVELOPMENT_SETUP.md
│       ├── VERIFICATION_REPORT.md
│       └── TROUBLESHOOTING.md
├── .venv-desktop/                # Desktop Python 3.11.15 venv (OpenVINO runtime, no PyTorch)
├── .venv-app/                    # Preserved (untouched)
└── .venv-research/               # Preserved (untouched)
```

## 2. Python Backend Commands

Activate `.venv-desktop`:
```powershell
C:\Users\admin\nndl\InspectAI\.venv-desktop\Scripts\Activate.ps1
```

Or invoke directly without activation:
```powershell
$py = "C:\Users\admin\nndl\InspectAI\.venv-desktop\Scripts"
& "$py\pytest.exe" backend\tests -v
& "$py\ruff.exe" check backend\tests
& "$py\mypy.exe" --ignore-missing-imports backend\tests
```

Reproduce `.venv-desktop` from lockfiles:
```powershell
.\scripts\environment\setup_backend.ps1
```

## 3. Frontend & Tauri Commands

```powershell
cd C:\Users\admin\nndl\InspectAI\apps\desktop
$env:Path = "$env:USERPROFILE\.cargo\bin;C:\Users\admin\AppData\Local\Programs\nodejs;" + ($env:Path -replace '"', '')

# Frontend dev server (Vite on port 1420)
npm run dev

# Type-check, lint, unit test, production build
npx tsc --noEmit
npx eslint .
npx vitest run
npm run build

# Tauri 2 environment & desktop commands
npx tauri info
npx tauri dev
npx tauri build --no-bundle

# Rust check (inside src-tauri)
cd src-tauri
cargo check
```

Reproduce `node_modules` from `package-lock.json`:
```powershell
.\scripts\environment\setup_frontend.ps1 -InstallPlaywrightChromium
```

## 4. Automated Verification Scripts

All scripts are non-destructive, idempotent, and compatible with both Windows PowerShell 5.1 and PowerShell 7+:

```powershell
# Check installed system prerequisites
.\scripts\environment\check_environment.ps1

# Verify OpenVINO FP32 models on CPU & Intel Iris Xe GPU (synthetic tensors only)
.\scripts\environment\verify_models.ps1

# Run full verification suite
.\scripts\environment\verify_all.ps1
```

## 5. Adding shadcn/ui Components

```powershell
cd C:\Users\admin\nndl\InspectAI\apps\desktop
npx shadcn@latest add card dialog table badge
```

## 6. Router Note (Important for App Implementation)

`work/v1/local/router/router.pt` contains metadata plus two small float32 tensors: `centers (19, 384)` and `vectors (190, 384)`. However, computing a query image's routing embedding requires the **full 12-block DINOv2 ViT-S/14-reg4 CLS encoder** (`encoder(x)`), whereas the existing `encoder_ov.xml` models stop at block 9 (`[3, 1, 329, 384]` intermediate layers). To run product routing in `.venv-desktop` without PyTorch, export the 12-block CLS encoder to OpenVINO IR and save `centers`/`vectors` as NumPy `.npz`/JSON during application development (preserving the original files in `work/`).

## 7. Tauri Security Capabilities

`apps/desktop/src-tauri/capabilities/default.json` intentionally grants **minimal** permissions only:
- `core:default`
- `dialog:allow-open`
- `dialog:allow-save`
- `opener:allow-reveal-item-in-dir`

`tauri-plugin-fs` and `tauri-plugin-shell` are initialized in `src-tauri/src/lib.rs`, but no unrestricted filesystem or shell permissions are granted yet. Add scoped allowlists when implementing the packaged Python sidecar and app data storage.
