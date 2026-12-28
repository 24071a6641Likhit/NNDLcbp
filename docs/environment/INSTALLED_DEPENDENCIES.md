# Installed Dependencies

**Recorded:** 2026-12-27
**Project root:** `C:\Users\admin\nndl\InspectAI`

This document lists all system tools, Python packages, Rust toolchains, and npm packages installed or verified for InspectAI desktop development.

## 1. System Tools & Compilers

| Tool | Version | Source | Location | Status |
|---|---|---|---|---|
| Git | `2.53.0.windows.1` | Pre-installed | `C:\Program Files\Git\cmd\git.exe` | Preserved |
| Node.js | `v24.22.1` | Pre-installed | `C:\Users\admin\AppData\Local\Programs\nodejs\node.exe` | Preserved |
| npm | `11.19.1` | Pre-installed | `C:\Users\admin\AppData\Local\Programs\nodejs\npm.ps1` | Preserved |
| uv | `0.11.14` | Pre-installed | `C:\Users\admin\.local\bin\uv.exe` | Preserved |
| Microsoft Edge WebView2 Runtime | `159.0.4402.78` | Pre-installed | System EdgeUpdate runtime | Preserved |
| Visual Studio Build Tools 2022 | `17.14.47` (`isComplete: 1`, `isRebootRequired: 0`) | `winget` (`Microsoft.VisualStudio.2022.BuildTools`) | `C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools` | **Newly Installed** |
| MSVC x64/x86 Compiler (`cl.exe`) | `19.44.35230` (`14.44.35207`) | VS Build Tools `VCTools` workload | `...\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64\cl.exe` | **Newly Installed** |
| MSBuild | `17.14.60.43110` | VS Build Tools | `...\MSBuild\Current\Bin\amd64\MSBuild.exe` | **Newly Installed** |
| Windows 11 SDK | `10.0.26100.0` | VS Build Tools (`Microsoft.VisualStudio.Component.Windows11SDK.26100`) | `C:\Program Files (x86)\Windows Kits\10\{Include,Lib}\10.0.26100.0` | **Newly Installed** |
| Rustup | `1.29.4` (installed `1.29.3`, self-updated) | `winget` (`Rustlang.Rustup`) | `C:\Users\admin\.cargo\bin\rustup.exe` | **Newly Installed** |
| Rust (`rustc`) | `1.101.0 (4fe83d837 2026-12-22)` | `rustup` (`stable-x86_64-pc-windows-msvc`) | `C:\Users\admin\.cargo\bin\rustc.exe` | **Newly Installed** |
| Cargo | `1.101.0 (6b5fa4792 2026-12-16)` | `rustup` | `C:\Users\admin\.cargo\bin\cargo.exe` | **Newly Installed** |
| rustfmt | `1.12.0-stable` | `rustup` component | `C:\Users\admin\.cargo\bin\rustfmt.exe` | **Newly Installed** |
| clippy | `0.1.101` | `rustup` component | `C:\Users\admin\.cargo\bin\clippy-driver.exe` | **Newly Installed** |
| Playwright Chromium | `161.0.8219.4` (v1260 + headless shell) | `npx playwright install chromium` | `C:\Users\admin\AppData\Local\ms-playwright\` | **Newly Installed** |

**Global npm packages:** Unchanged (`corepack@0.36.0`, `npm@11.19.1`). No extra global npm packages were installed.
**Rust targets:** Only `x86_64-pc-windows-msvc` (no extra cross-targets).
**CUDA / NVIDIA:** None installed.

## 2. Python Desktop Environment (`.venv-desktop`)

- **Python:** CPython `3.11.15` (Astral/uv)
- **Total packages:** `62` (`uv pip check` — all compatible)
- **Manifests:** [desktop.in](file:///C:/Users/admin/nndl/InspectAI/backend/requirements/desktop.in), [desktop-dev.in](file:///C:/Users/admin/nndl/InspectAI/backend/requirements/desktop-dev.in)
- **Lockfiles:** [desktop.lock.txt](file:///C:/Users/admin/nndl/InspectAI/backend/requirements/desktop.lock.txt) (41 runtime), [desktop-dev.lock.txt](file:///C:/Users/admin/nndl/InspectAI/backend/requirements/desktop-dev.lock.txt) (62 dev/full)
- **Preserved environments:** `.venv-app` (159 packages exported to [venv-app-freeze.txt](file:///C:/Users/admin/nndl/InspectAI/backend/requirements/venv-app-freeze.txt)) and `.venv-research` (Python `3.10.20`) were **not modified**.

### Key Packages in `.venv-desktop`

| Category | Package | Version | Notes |
|---|---|---|---|
| Backend | `fastapi` | `0.168.4` | Matches `.venv-app` |
| Backend | `uvicorn` | `0.58.0` | Installed with `[standard]` extras |
| Backend | `pydantic` | `2.14.4` | Matches `.venv-app` |
| Backend | `pydantic-settings` | `2.16.4` | New |
| Backend | `python-multipart` | `0.0.37` | Matches `.venv-app` |
| Backend | `httpx` | `0.29.0` | Matches `.venv-app` |
| Database | `sqlalchemy` | `2.1.10` | Matches `.venv-app` |
| Database | `alembic` | `1.20.1` | Matches `.venv-app` |
| Database | `aiosqlite` | `0.22.1` | New |
| Inference | `openvino` | `2026.5.1` | Matches `.venv-app` (CPU + Iris Xe GPU) |
| Inference | `numpy` | `2.4.6` | Matches `.venv-app` |
| Image | `opencv-python-headless` | `5.1.0.95` | **Single** OpenCV distribution (`GUI: NONE`) |
| Image | `pillow` | `13.0.0` | Matches `.venv-app` |
| Scientific | `scipy` | `1.17.1` | Matches `.venv-app` |
| Reporting | `reportlab` | `5.2.0` | Matches `.venv-app` |
| Reporting | `openpyxl` | `3.1.5` | New |
| Utilities | `psutil` | `7.2.2` | Matches `.venv-app` |
| Utilities | `platformdirs` | `4.16.0` | Matches `.venv-app` |
| Testing | `pytest` / `pytest-asyncio` / `pytest-cov` | `9.2.0` / `1.5.0` / `7.1.0` | New |
| Quality | `ruff` / `mypy` | `0.17.8` / `2.5.0` | New |
| Packaging | `pyinstaller` | `6.22.3` | New |

*PyTorch is intentionally excluded from `.venv-desktop` to keep the deployment runtime lightweight.*

## 3. Frontend & Tauri Desktop Dependencies (`apps/desktop/`)

Locked in `apps/desktop/package-lock.json` and `apps/desktop/src-tauri/Cargo.lock`.

### Runtime npm Packages
- `react` `^19.3.1`, `react-dom` `^19.3.1`
- `@tauri-apps/api` `^2.13.0`
- `@tauri-apps/plugin-dialog` `^2.9.0`, `@tauri-apps/plugin-fs` `^2.8.0`, `@tauri-apps/plugin-opener` `^2.7.3`, `@tauri-apps/plugin-shell` `^2.6.0`
- `tailwindcss` `^4.3.5`, `@tailwindcss/vite` `^4.3.5`
- `lucide-react` `^1.96.0`, `clsx` `^2.1.1`, `tailwind-merge` `^3.7.3`, `class-variance-authority` `^0.7.1`
- `react-router-dom` `^7.18.8`, `zustand` `^5.1.1`, `@tanstack/react-query` `^5.108.10`
- `recharts` `^3.11.3`, `zod` `^4.6.7`, `react-hook-form` `^7.94.0`, `@hookform/resolvers` `^7.0.29`, `date-fns` `^4.4.0`
- `shadcn/ui` initialized with style `base-nova` (`components.json`, `src/components/ui/button.tsx`)

### Development npm Packages
- `typescript` `~5.9.0` *(pinned below `6.1.0` for `typescript-eslint` compatibility)*
- `vite` `^8.4.5`, `@vitejs/plugin-react` `^6.3.1`
- `@tauri-apps/cli` `^2.13.1`
- `vitest` `^5.1.2`, `@testing-library/react` `^16.3.3`, `@testing-library/jest-dom` `^8.0.0`, `jsdom` `^31.3.0`
- `@playwright/test` `^1.66.1`
- `eslint` `^10.17.0`, `@eslint/js` `^10.0.1`, `typescript-eslint` `^8.77.0`, `eslint-plugin-react-hooks` `^7.1.1`, `eslint-plugin-react-refresh` `^0.5.8`, `globals` `^17.15.1`
- `prettier` `^3.10.3`

### Tauri 2 Rust Crates (`apps/desktop/src-tauri/Cargo.toml`)
- `tauri` `2.13.1` (`tauri-build` `2.8.1`, `edition = "2024"`)
- `tauri-plugin-log` `2` (debug builds only)
- `tauri-plugin-dialog` `2` (`2.9.0`)
- `tauri-plugin-fs` `2` (`2.8.0`)
- `tauri-plugin-opener` `2` (`2.7.3`)
- `tauri-plugin-shell` `2` (`2.6.0`)
- Locked in `apps/desktop/src-tauri/Cargo.lock` (444 crates).
