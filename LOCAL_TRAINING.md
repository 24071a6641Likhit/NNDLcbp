# InspectAI local training

Run from the InspectAI project root in PowerShell. The runner uses the existing Windows environment, verified PNG cache, manifests and pinned DINOv2 assets. It does not contact Kaggle or Colab.

## 252 px compact experiment

~~~powershell
.venv-app/Scripts/python.exe -m pipeline.local plan --compact --cache
~~~

Use this same command to resume compact runs. It runs the lightweight Conv-VAE and Dinomaly variant at 252 × 252, with the same full split and epoch counts as the reference plan. The router and all active Dinomaly jobs use 252 px. The historical larger pilot remains on disk only.

Compact runs have separate directories named vae-compact2 and dino252-compact. The optional --cache flag works for either Dinomaly profile. It stores FP32 frozen features on disk, approximately 7.86 GiB for one full split per cache key. The key includes the input manifest, encoder assets, device, batch size, transforms and library versions. Each cached feature is checksummed on read. Misses are recomputed from verified inputs. The loader skips new writes when free space falls below 5 GiB. Use --compact alone to avoid the disk cache.

The compact models are experimental. Their validation losses were higher on the short comparison. Keep the reference checkpoints until a controlled evaluation shows whether small defects are still detected. The original VAE export script targets the original architecture. A compact checkpoint needs its matching model definition.

## Reference plan

~~~powershell
.venv-app/Scripts/python.exe -m pipeline.local plan
~~~

This starts or resumes Conv-VAE at 256 px for 12 epochs and then Dinomaly at 252 px for four epochs. It skips completed jobs with matching manifests and saved best and last weights. Each epoch uses 4,868 clean training examples and 696 validation examples. The plan excludes calibration, unseen categories, KSDD2 and test images. Budget several hours on AC power. The actual ETA appears after the first epoch of each job. Keep the terminal open and the PC awake during training.

| During a run | PowerShell command from a second terminal |
|---|---|
| Read the most recent progress snapshot | `.venv-app/Scripts/python.exe -m pipeline.local status` |
| Request a checkpoint and pause | `.venv-app/Scripts/python.exe -m pipeline.local pause` |
| Resume after the runner exits | `.venv-app/Scripts/python.exe -m pipeline.local plan` |

Pause is a persistent request consumed after a training batch or at the end of validation. If requested while idle, it pauses the next training run after one update. Status reads the last saved snapshot and may be stale after a crash. A process lock prevents concurrent local jobs through this entry point. An interrupted run restarts from the last complete checkpoint, losing at most 249 updates between periodic saves under normal operation.

The commands in the table use the reference plan. For the compact plan, repeat the compact command above to resume.

## Individual runs

~~~powershell
.venv-app/Scripts/python.exe -m pipeline.local router
.venv-app/Scripts/python.exe -m pipeline.local vae
.venv-app/Scripts/python.exe -m pipeline.local dino252
~~~

Run one command at a time. Use the main plan or the individual commands for the same training jobs. Add --resume for an individual job with an existing checkpoint. Keep the original settings when resuming. For a bounded first segment use --steps 50. The option counts new optimizer updates. A pause at the final update still requires a resume for validation.

The default is six CPU threads. The VAE uses batches of eight and channels-last weights. Dinomaly uses batches of two. A worker loads and hashes the next batch and can execute the frozen encoder on the Iris Xe while PyTorch updates the decoder on CPU. OpenVINO uses FP32 and a compiled-kernel cache. Auto mode tests the first batch against PyTorch and falls back to CPU if setup fails or relative feature error reaches 0.0001. This does not validate deployment scores. Use --device cpu to force CPU, or --device gpu for mandatory GPU encoding. The full Dinomaly run takes more optimizer steps per epoch than the cloud batch of 16, so compare validation behavior before assuming equal quality. Dinomaly always uses 252 px. Preprocessed source files may be larger and are resized before encoding.

## Artifacts and checks

Under work/v1/local each trainer writes its own directory with best.pt selected by validation loss, last.pt with the optimizer, scheduler, random state and progress, metrics.json and status.json. The encoder is omitted from Dinomaly checkpoints and requires the matching frozen assets. The router stores normalized references and product centers in router/router.pt and the closed-set confusion matrix in router/validation.json. The router uses 10 seeded fit examples per category. Its known-class validation does not establish rejection of unknown products.

The --pilot flag selects one fit and one validation image per category for two epochs and isolates outputs in directories ending in -pilot. Pilot checkpoints are for engineering checks only. Run the regression suite with the following command. It exercises pause and resume using temporary directories.

~~~powershell
.venv-app/Scripts/python.exe -m pipeline.test_local
~~~

See [timing measurements](LOCAL_BENCHMARKS.md). Defect scoring, calibrated thresholds, export checks and locked test evaluation are separate release steps. SuperSimpleNet, PatchCore, EfficientAD and UniADet are outside this runner.

## Controlled experiment runner (`pipeline.exp`)

An isolated experiment framework under `pipeline/exp/` adds padding-aware masked cosine loss, `sqrt_balanced` category sampling, gradual per-image valid hard-patch mining, wider/deeper Dinomaly decoders (`2×128`, `3×96`, `3×128`, `4×160`), `MidVAE`, `fit_zscore` score normalization, conformal calibration, and `torch.export` → OpenVINO FP32 export without modifying `pipeline/local.py`.

~~~powershell
# Run tests (legacy + experiment suite)
.venv-app/Scripts/python.exe -m unittest pipeline.exp.tests -v

# Train recommended E_2x128 candidate or baseline A fallback (full cached 4 epochs)
.venv-app/Scripts/python.exe -m pipeline.exp.trainer E_2x128 --run-id my_E_2x128_s44 --seed 44
.venv-app/Scripts/python.exe -m pipeline.exp.trainer A --run-id my_A_s44 --seed 44

# Pause / resume safely (shares worker.lock and pause signal with pipeline.local)
.venv-app/Scripts/python.exe -m pipeline.local pause
.venv-app/Scripts/python.exe -m pipeline.exp.trainer E_2x128 --run-id my_E_2x128_s44 --seed 44 --resume
~~~

See [work/v1_exp/DECISION_REPORT.md](work/v1_exp/DECISION_REPORT.md) for measured accuracy, timing, export parity, and calibration limitations. The default `pipeline.local` profile has not been silently changed.
