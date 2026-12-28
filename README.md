# InspectAI

Windows desktop inspection app and anomaly detection research workspace. Source lives in Git. Saved datasets, prepared inputs, features, trained models, and experiment state are packaged separately on the [workspace release](https://github.com/24071a6641Likhit/NNDLcbp/releases/tag/workspace-v1).

## Restore on Windows

Install Git, [uv](https://docs.astral.sh/uv/getting-started/installation/), Node.js 24, Rust, and the Windows build prerequisites in the [development setup guide](docs/environment/DEVELOPMENT_SETUP.md). Allow roughly 65 GiB of free storage for the full workspace and cached downloads, plus room for dependencies and desktop builds.

```powershell
git clone https://github.com/24071a6641Likhit/NNDLcbp.git
cd NNDLcbp
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\restore-workspace.ps1
```

Use `-DesktopOnly` for the exported model and MVTec AD data used by the desktop sample picker, or `-AssetsOnly` to skip installing dependencies. Use `-Source C:\path\to\release-assets` to restore from matching archives copied from another PC. `-OpenVinoCache` also copies the compiled runtime cache for compatible hardware. Verified archives are kept under `.workspace-restore` for reuse and can be removed after restoration.

The restore never runs preparation, feature extraction, training, or final evaluation. It restores files at their existing paths and stops if an existing file differs from the snapshot. Cache hits still require the expected model, inputs, batch, backend, and runtime versions. A different device can require OpenVINO compilation. The station database is local to each user's PC.

To start the desktop app after restoring, run `npm run tauri -- dev` from `apps/desktop`. See [local training](LOCAL_TRAINING.md) for experiment commands and [dataset notices](docs/workspace-data.md) for upstream terms.
