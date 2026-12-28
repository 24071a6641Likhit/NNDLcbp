# InspectAI

Windows desktop inspection app and anomaly detection research workspace. Source lives in Git. Saved datasets, prepared inputs, features, trained models, and experiment state live in a separate Google Drive snapshot folder.

## Restore on Windows

Install Git, [uv](https://docs.astral.sh/uv/getting-started/installation/), Node.js 24, Rust, and the Windows build prerequisites in the [development setup guide](docs/environment/DEVELOPMENT_SETUP.md). Make the snapshot accessible through Drive for desktop or copy it to a local disk. The snapshot holds about 33 GiB. Allow room for both copies if you keep the Drive folder offline, plus dependencies and build output.

```powershell
git clone https://github.com/24071a6641Likhit/NNDLcbp.git
cd NNDLcbp
$snapshot = 'G:\My Drive\InspectAI-workspace-v1'
git checkout (Get-Content "$snapshot\drive-manifest.json" -Raw | ConvertFrom-Json).commit
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\restore-workspace.ps1 -DriveFolder $snapshot
```

Use `-DesktopOnly` for the exported model and MVTec AD data used by the desktop sample picker, or `-AssetsOnly` to skip installing dependencies. `-OpenVinoCache` also copies the compiled runtime cache for compatible hardware. The legacy `-Source` option accepts a complete local archive set if you already have one.

The restore never runs preparation, feature extraction, training, or final evaluation. It restores files at their existing paths and stops if an existing file differs from the snapshot. Cache hits still require the expected model, inputs, batch, backend, and runtime versions. A different device can require OpenVINO compilation. The station database is local to each user's PC.

To start the desktop app after restoring, run `npm run tauri -- dev` from `apps/desktop`. See [local training](LOCAL_TRAINING.md) for experiment commands and [dataset notices](docs/workspace-data.md) for upstream terms.

## Prepare a new Drive snapshot

Pause jobs that write to the workspace and commit any matching code changes first. Run `uv run --python 3.13 scripts/workspace_assets.py prepare-folder --source .workspace-restore/InspectAI-workspace-v1` using a new destination name for each snapshot. Upload the resulting folder as-is once `drive-manifest.json` appears. It contains `work`, `weights`, `datasets_raw`, `ov_cache`, and the dataset notices. Routine logs, temporary files, virtual environments, and the local station database stay outside the snapshot.
