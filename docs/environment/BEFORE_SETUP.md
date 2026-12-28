# Environment Audit — Before Setup

**Recorded:** 2026-12-27 (local time)
**Project root:** `C:\Users\admin\nndl\InspectAI`

This document records the exact state of the Windows machine and InspectAI workspace **before** any setup installations or changes were performed.

## 1. Operating System & Hardware

| Component | Detected Value |
|---|---|
| OS | Microsoft Windows 11 Home Single Language |
| OS Version / Build | 10.0.26300 (Build 26300) |
| Architecture | 64-bit |
| CPU | 13th Gen Intel(R) Core(TM) i5-1334U (10 cores, 12 logical processors) |
| RAM | ~15.65 GiB total visible (`16,412,352` KB), ~8.06 GiB free (`8,456,412` KB) at audit time |
| GPU | Intel(R) Iris(R) Xe Graphics (Driver `32.0.101.7095`, Status: `OK`) |
| Drive `C:` | 223.34 GB used / 252.33 GB free |
| Shell privilege | Non-elevated (`IsAdmin: False`) |

## 2. Installed System Tools

| Tool | Status | Version | Location |
|---|---|---|---|
| Git | Installed | `2.53.0.windows.1` | `C:\Program Files\Git\cmd\git.exe` |
| Node.js | Installed | `v24.22.1` | `C:\Users\admin\AppData\Local\Programs\nodejs\node.exe` |
| npm | Installed | `11.19.1` | `C:\Users\admin\AppData\Local\Programs\nodejs\npm.ps1` |
| npx | Installed | bundled with npm | `C:\Users\admin\AppData\Local\Programs\nodejs\npx.ps1` |
| Python launcher (`py`) | Installed | 3.13*, 3.11.15 (uv), 3.10.20 (uv) | `C:\Windows\py.exe` |
| `python` on PATH | Store alias only | — | `C:\Users\admin\AppData\Local\Microsoft\WindowsApps\python.exe` |
| `uv` | Installed | `0.11.14` | `C:\Users\admin\.local\bin\uv.exe` |
| `winget` | Installed | `v1.30.320` | `C:\Users\admin\AppData\Local\Microsoft\WindowsApps\winget.exe` |
| `choco` | Installed | present | `C:\ProgramData\chocolatey\bin\choco.exe` |
| `pwsh` (PowerShell 7) | Installed | present | `C:\Program Files\PowerShell\7\pwsh.exe` |
| Microsoft Edge WebView2 Runtime | Installed | `159.0.4402.78` | HKLM WOW6432Node EdgeUpdate client `{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}` |
| Rust (`rustup`, `rustc`, `cargo`) | **Missing** | — | Not found |
| VS Build Tools (`vswhere`, `cl`, `link`, `msbuild`) | **Missing** | — | Not found (`C:\Program Files (x86)\Microsoft Visual Studio\{18,2022,Shared}` exist as empty directories) |
| Windows 10/11 SDK | **Missing** | — | `C:\Program Files (x86)\Windows Kits\10\Include` not found |
| CMake / Ninja | Missing on PATH | — | Not found (`ninja` exists only inside `.venv-app`) |
| NSIS (`makensis`) / WiX (`candle`, `wix`) | **Missing** | — | Not found |

### Global npm Packages
- `corepack@0.36.0`
- `npm@11.19.1`

### Python Installations (`py -0p`)
- `3.13` (default `*`): `C:\Users\admin\AppData\Local\Programs\Python\Python313\python.exe`
- `Astral/CPython3.11.15`: `C:\Users\admin\AppData\Roaming\uv\python\cpython-3.11.15-windows-x86_64-none\python.exe`
- `Astral/CPython3.10.20`: `C:\Users\admin\AppData\Roaming\uv\python\cpython-3.10.20-windows-x86_64-none\python.exe`

## 3. Existing Virtual Environments

| Environment | Python Version | Notes |
|---|---|---|
| `.venv-app` | `3.11.15` | 159 packages (no `pip` module; managed via `uv`). Full inventory exported to `backend/requirements/venv-app-freeze.txt`. Contains both `opencv-python==5.1.0.95` and `opencv-python-headless==5.1.0.95`. |
| `.venv-research` | `3.10.20` | Preserved untouched. |

### Key Verified Package Versions in `.venv-app`
- `fastapi==0.168.4`
- `uvicorn==0.58.0`
- `pydantic==2.14.4` / `pydantic-core==2.50.5`
- `python-multipart==0.0.37`
- `httpx==0.29.0`
- `sqlalchemy==2.1.10`
- `alembic==1.20.1`
- `openvino==2026.5.1`
- `numpy==2.4.6`
- `opencv-python==5.1.0.95` & `opencv-python-headless==5.1.0.95`
- `pillow==13.0.0`
- `scipy==1.17.1`
- `reportlab==5.2.0`
- `psutil==7.2.2`
- `platformdirs==4.16.0`
- `torch==2.16.0` / `torchvision==0.29.2`

## 4. Existing Workspace Structure

Top-level entries under `C:\Users\admin\nndl\InspectAI`:
- Directories: `.ruff_cache`, `.venv-app`, `.venv-research`, `datasets_raw`, `ov_cache`, `pipeline`, `repos`, `weights`, `work`
- Files: `.gitignore`, `INSPECTAI_EXPERIMENT_PROMPT.md`, `INSPECTAI_PROMPT_1_VERIFY.md`, `INSPECTAI_PROMPT_2_EXPERIMENTS.md`, `INSPECTAI_V1_AUDIT.md`, `LOCAL_BENCHMARKS.md`, `LOCAL_TRAINING.md`, `PROJECT_PROGRESS.md`, `PROJECT_SPECIFICATION.md`
- Absent (to be created): `apps/desktop/`, `backend/`, `scripts/environment/`, `docs/environment/`, `.venv-desktop/`

### Existing `.gitignore`
```gitignore
.venv*/
datasets_raw/
repos/
weights/
work/
ov_cache/
__pycache__/
*.pyc
```

## 5. Existing AI Assets Verified Present

- `work/v1_exp/results/exports/full_E_2x128_s43/`: `encoder_ov.xml` / `encoder_ov.bin` (72.4 MB), `decoder_ov.xml` / `decoder_ov.bin` (1.98 MB), `parity.json`
- `work/v1_exp/results/exports/full_E_2x128_s42/`: `encoder_ov.xml` / `encoder_ov.bin` (72.4 MB), `decoder_ov.xml` / `decoder_ov.bin` (1.98 MB), `parity.json`
- `work/v1_exp/results/exports/full_A_s42/`: `encoder_ov.xml` / `encoder_ov.bin` (72.4 MB), `decoder_ov.xml` / `decoder_ov.bin` (1.27 MB), `decoder.onnx`, `decoder.xml`, `decoder.bin`, `parity.json`
- `work/v1/local/router/router.pt`: 329,245 bytes (`centers`: `(19, 384)` float32, `vectors`: `(190, 384)` float32, plus metadata)
- `work/v1/local/router/validation.json`: 9,950 bytes

OpenVINO `2026.5.1` in `.venv-app` detected both `CPU` (`13th Gen Intel(R) Core(TM) i5-1334U`) and `GPU` (`Intel(R) Iris(R) Xe Graphics (iGPU)`).

## 6. Relevant Environment Variables / PATH Notes

- `CARGO_HOME`: unset (defaults to `%USERPROFILE%\.cargo`)
- `RUSTUP_HOME`: unset (defaults to `%USERPROFILE%\.rustup`)
- User PATH contains `C:\Users\admin\AppData\Local\Programs\nodejs`, `C:\Users\admin\.local\bin`, `C:\Program Files\Git\cmd`, `C:\Program Files\PowerShell\7`, and `C:\Users\admin\AppData\Local\Programs\Python\Python313` (note: WindowsApps stub `python.exe` precedes Python313 on PATH).
- Notice minor pre-existing anomalies in PATH (not altered during baseline audit): a truncated entry `C:\Pr` in User PATH and a stray trailing quote in `C:\Program Files\PowerShell\7"` in Machine PATH.
