# Verification Report

**Verified:** 2026-12-27
**Project root:** `C:\Users\admin\nndl\InspectAI`

Every status below is backed by direct command execution and observed output.

## 1. Disk Space Impact

| Measurement | Used (GB) | Free (GB) |
|---|---:|---:|
| Before setup | `223.34` | `252.33` |
| After setup | `236.66` | `239.00` |
| **Net delta** | **`+13.32`** | **`-13.33`** |

Key directory footprints:
- `apps/desktop/src-tauri/target`: `2,214.2 MB` (debug + release build artifacts; gitignored)
- `.venv-desktop`: `670.9 MB` (62 Python 3.11 packages, no PyTorch/CUDA)
- `C:\Users\admin\.rustup`: `629.5 MB`
- `C:\Users\admin\.cargo`: `371.6 MB`
- `apps/desktop/node_modules`: `357.0 MB`
- VS Build Tools 2022 + Windows 11 SDK + Playwright Chromium + npm/uv caches: remainder (~9.1 GB)

## 2. Verified Components & Measured Evidence

### C++ Build Tools & Windows 11 SDK
- `vswhere`: Visual Studio Build Tools 2022 `17.14.47` (`isComplete: 1`, `isLaunchable: 1`, `isRebootRequired: 0`)
- `cl.exe`: `19.44.35230` for x64 (`MSVC\14.44.35207`)
- `link.exe`: verified via `vcvars64.bat`
- `MSBuild.exe`: `17.14.60.43110`
- Windows 11 SDK: `10.0.26100.0` (`Include` and `Lib` directories present)
- Compiled and executed minimal C++ program (`hello.cpp`): `INSPECTAI_MSVC_CPP_OK win_build_test=1`

### Rust Toolchain
- `rustup 1.29.4`, `rustc 1.101.0`, `cargo 1.101.0`, `rustfmt 1.12.0-stable`, `clippy 0.1.101`
- Default host & active toolchain: `stable-x86_64-pc-windows-msvc`
- Minimal `cargo new --bin` compiled, natively linked with MSVC, and executed: `Hello, world!` (`RUST_MSVC_TEST_OK`)

### Python Desktop Environment (`.venv-desktop`)
- Python `3.11.15`, `62` packages locked in `backend/requirements/desktop-dev.lock.txt`
- `uv pip check`: `All installed packages are compatible`
- OpenCV distribution check: ONLY `opencv-python-headless==5.1.0.95` (`GUI: NONE`)
- No PyTorch / CUDA / NVIDIA packages installed
- `.venv-app` (159 packages exported to `backend/requirements/venv-app-freeze.txt`) and `.venv-research` (`3.10.20`) untouched

### Backend Stack & Packaging
- Pydantic v2 validation: **PASS**
- FastAPI + Uvicorn localhost server (`127.0.0.1:51677`) + `python-multipart` upload + clean shutdown: **PASS**
- SQLite + SQLAlchemy 2.1 CRUD (insert, query, update, delete): **PASS**
- Alembic `init` in temp directory: **PASS**
- ReportLab PDF generation (`%PDF` header verified): **PASS**
- `openpyxl` Excel write & read-back: **PASS**
- CSV write & parse round-trip: **PASS**
- `pytest`: `5 passed` (`backend/tests/test_environment.py`)
- `ruff check`: `All checks passed!`
- `mypy`: `Success: no issues found in 1 source file`
- PyInstaller `6.22.3` `--onefile` build & run: `INSPECTAI_PYINSTALLER_OK` (**PASS**)

### OpenVINO FP32 AI Model Verification (Synthetic Dummy Tensors Only)
- OpenVINO `2026.5.1-23908-ab249a03430-releases/2026/5.1`
- Detected devices: `['CPU', 'GPU']` (`13th Gen Intel(R) Core(TM) i5-1334U`, `Intel(R) Iris(R) Xe Graphics (iGPU)`)
- Dummy input: `(1, 3, 252, 252)` `float32`, `INFERENCE_PRECISION_HINT='f32'`

| Model | Device | Encoder Shape | Encoder Compile / Infer | Decoder Shapes | Decoder Compile / Infer | Finite |
|---|---|---|---:|---|---:|---|
| `full_E_2x128_s43` (primary) | CPU | `(3, 1, 329, 384)` | `482 ms` / `75.7 ms` | `2 × (1, 384, 18, 18)` | `126 ms` / `10.3 ms` | Yes |
| `full_E_2x128_s43` (primary) | GPU | `(3, 1, 329, 384)` | `1174 ms` / `37.6 ms` | `2 × (1, 384, 18, 18)` | `164 ms` / `10.0 ms` | Yes |
| `full_E_2x128_s42` | CPU | `(3, 1, 329, 384)` | `456 ms` / `77.9 ms` | `2 × (1, 384, 18, 18)` | `127 ms` / `6.4 ms` | Yes |
| `full_E_2x128_s42` | GPU | `(3, 1, 329, 384)` | `697 ms` / `34.2 ms` | `2 × (1, 384, 18, 18)` | `166 ms` / `6.4 ms` | Yes |
| `full_A_s42` (fallback) | CPU | `(3, 1, 329, 384)` | `489 ms` / `77.6 ms` | `2 × (1, 384, 18, 18)` | `111 ms` / `7.3 ms` | Yes |
| `full_A_s42` (fallback) | GPU | `(3, 1, 329, 384)` | `687 ms` / `33.8 ms` | `2 × (1, 384, 18, 18)` | `226 ms` / `8.5 ms` | Yes |

- **Router (`work/v1/local/router/router.pt`):** Exists (`329,245` bytes). Stores metadata + `centers (19, 384)` and `vectors (190, 384)` float32 tensors. Query embedding in `pipeline/router.py` uses the **12-block DINOv2 ViT-S/14-reg4 CLS encoder**, which is not identical to `encoder_ov.xml` (stops at block 9). Running the router in `.venv-desktop` without PyTorch requires exporting the 12-block CLS encoder to OpenVINO IR + saving `centers`/`vectors` as NumPy `.npz`/JSON during app implementation.

### OpenCV & Camera Support (No Frames Captured)
- `cv2` `5.1.0` headless (`GUI: NONE`)
- Encode/decode round-trips: `.png`, `.jpg`, `.bmp`, `.tif`, `.webp` — all **PASS**
- Resize & color conversions (`BGR→RGB`, `BGR→GRAY`): **PASS**
- Registered camera backends: `['GSTREAMER', 'MSMF', 'DSHOW', 'FFMPEG', 'UEYE']` (`CAP_DSHOW=700`, `CAP_MSMF=1400`)
- Windows PnP camera detected: `HP True Vision FHD Camera` (`Status: OK`, `PNPClass: Camera`)
- **Deferred (requires permission):** Live frame capture, focus/exposure, and industrial USB camera tests.

### Frontend, Testing & Tauri 2 Desktop
- `npx tsc --noEmit`: **PASS** (0 errors)
- `npx eslint .`: **PASS** (0 errors, 1 standard `shadcn` `button.tsx` `react-refresh` warning)
- `npx vitest run`: **PASS** (`1/1` test passed)
- `npm run build` (`tsc -b && vite build`): **PASS** (`1.29s` / `655ms` inside `tauri build`, zero warnings)
- Playwright Chromium `161.0.8219.4` launch smoke test: `PLAYWRIGHT_CHROMIUM_OK` (**PASS**)
- `npx tauri info`: WebView2 `159.0.4402.78`, MSVC Build Tools 2022, Rust `1.101.0`, Cargo `1.101.0`, Rustup `1.29.4` — all green
- `cargo check` (`apps/desktop/src-tauri`): **PASS** (`Finished dev profile in 5.21s` cached)
- `npx tauri build --no-bundle`: **PASS** (`release/app.exe`, `12.61 MB`, built in `5m 10s`)
- Release binary launch smoke test: **PASS** (window title `'InspectAI'` alive for 4s, cleanly stopped)
- **`npx tauri dev` live dev-server mode:** Not separately launched in background during this run (frontend Vite dev server config + `cargo check` + compiled release WebView2 launch were verified).
- **Installer tools (NSIS/WiX):** Not pre-installed globally (`makensis`/`wix` absent); Tauri 2 CLI downloads and caches them automatically when bundling is invoked.

## 3. Protected Paths & Cleanup

- Protected directories (`pipeline/`, `pipeline/exp/`, `datasets_raw/`, `weights/`, `work/v1/`, `work/v1_exp/`, `.venv-app/`, `.venv-research/`): **Not modified**.
- Reserved evaluation images: **Not accessed**.
- No models retrained, replaced, or overwritten.
- No stray temporary processes (`app.exe`, `hello_pyi.exe`, Uvicorn) left running.
- Windows restart required: **No** (`isRebootRequired: 0`).
