# InspectAI desktop 0.1.0

Launch `apps/desktop/src-tauri/target/release/app.exe` from this checkout. The local build locates the project using the directory recorded by Cargo. Keep the checkout, Python environment, research exports and validation images in place. Rebuild after relocating. No separate server command is needed.

## Inspect and review

1. The app reopens a pending inspection first, then the most recent record if all are complete. A new installation opens the sample library. Use Browse samples to explore eight MVTec AD validation images. Samples run through the model and stay outside history. Keep these images and screenshots local and check dataset licensing before distribution.
2. Choose Import images or drop files into the window. Select one supported product for the entire batch. Use images up to 20 MiB and 20 megapixels each. Choose Run inspection.
3. Use Original, Heatmap or Split. Drag the split divider to compare. The overlay scales from the minimum to maximum valid response within the image. Even clean images have bright regions. Compare scores using the product-specific σ value. Hover over the 18 × 18 patch map to locate each response on the original image. Coordinates use column then row, starting at 1 on the padded model grid. Use the up and down arrows to switch images and 1, 2 or 3 to switch views. Inference time covers the encoder and decoder only.
4. Select Record review, enter the operator ID, decision and reason. Reopen with View review to append corrections. After saving, Next pending opens another unresolved inspection, prioritizing the current batch. History can export the filtered records and their review events as CSV.

The desktop starts a session-authenticated loopback FastAPI service. It compiles the frozen E_2x128 seed 43 FP32 model on GPU with CPU fallback on compilation failure. Normalization reads only the fit statistics in FINAL_TEST_RESULTS.json. The service does not train, rerun the reserved test set or automate decisions.

Decoded images, relative overlays, patch grids and reviews are kept in %LOCALAPPDATA%\InspectAI\v1\station.sqlite3. The database is unencrypted. Operator IDs are self-entered. Use non-sensitive data for evaluation. There is no automatic retention or deletion. History loads all record summaries and thumbnails. Large-scale use needs pagination, access controls and a storage policy.

## Development and verification

From the repository root in PowerShell with the desktop environment installed, run the following commands. Close the executable before rebuilding. Playwright starts Vite on port 1420, uses a temporary database and supplies the native connection handshake to Chromium.

```powershell
$env:Path = "$env:USERPROFILE\.cargo\bin;" + $env:Path.Replace('"','')
.\.venv-desktop\Scripts\python.exe -m pytest backend/tests
Set-Location apps/desktop
npm.cmd test
npm.cmd run lint
npx.cmd playwright test
npx.cmd tauri build --no-bundle
# For interactive development
npx.cmd tauri dev
```

## Remaining work

The first build uses manual product selection. Automatic routing, camera acquisition, paired clean references, model comparisons, drift monitoring, PDF reports and a standalone installer remain open. Validate on fresh production data before changing review policy.

