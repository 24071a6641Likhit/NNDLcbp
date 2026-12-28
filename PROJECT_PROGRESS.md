# InspectAI progress report

**26 December 2026 · Local training prototype**

InspectAI can prepare data, identify known products and run resumable training pilots on the laptop. The compact models completed a short benchmark **5.31× faster** than the reference models, with higher validation losses. Full training, defect detection accuracy and production readiness remain unverified.

## Scope and decisions

- The project focuses on industrial defect detection, localization and operator review. AD-Copilot is out of scope for now.
- Local training is the default on the Intel Core i5-1334U laptop with 16 GB RAM and Intel Iris Xe graphics. Cloud compute remains optional.
- The router and Dinomaly use **252 × 252** inputs, including PCBs. The earlier 392 px pilot is archived. The compact Conv-VAE also uses 252 px. The original 256 px Conv-VAE remains available as a reference.
- The reference and compact models have separate checkpoints. A balanced decoder with four blocks and 256 channels was proposed but has not been implemented or benchmarked.

## Data preparation

Prepared versioned PNGs and split manifests for MVTec AD, VisA, MPDD and KSDD2. The [verification results](work/v1/verified.json) cover **20,856 images**, including 3,096 labeled defective images and 6,075 mask files. Checks covered image dimensions, mask alignment, split eligibility and exact duplicates across roles.

| Experiment | Data allocation |
|---|---|
| 19 known categories | 4,868 fit, 696 validation, 1,392 calibration and 2,478 test |
| 14 held-out categories | 6,220 support and 1,867 test |
| KSDD2 supervision study | 2,331 train and 1,004 test |

The local trainer uses only clean fit and validation images from the known categories. It checks input records against the manifests and hashes the source PNGs when loading them. Calibration and test examples remain reserved.

## Work completed

1. **Cloud pilot.** A three-epoch bottle Conv-VAE pilot on Kaggle CPU reduced validation loss from 0.3836 to 0.3394. Kaggle acknowledged cancellation of both queued GPU jobs. The local cloud monitor was stopped. The Colab upload was interrupted and the user disconnected the runtime. No Colab training result was produced.
2. **Inference check.** Exported the bottle pilot to OpenVINO and compared it with PyTorch. Across 20 timed runs per device, median warm inference took 15.03 ms on CPU and 4.79 ms on Iris Xe. Maximum absolute output error was below 0.000002 on both. These measurements apply only to the [bottle pilot](work/v1/runs/cpu/parity.json).
3. **Product router.** Built DINOv2 prototypes from 10 clean fit images per category. The router identified [696 of 696 known validation images](work/v1/local/router/validation.json) correctly. This checks product identity among known categories. Unknown-product rejection and defect detection require separate tests.
4. **Local training.** Completed two-epoch pilots with one fit image and one validation image per category for the reference and compact models. Verified pause and resume. In the VAE regression test, resumed and uninterrupted training produced identical weights.
5. **Reliability.** All [five regression tests](work/v1/localtests252.log) passed, covering split isolation, queue execution, resume, compact VAE gradients and feature-cache recovery.

## Local pipeline

The [runner](pipeline/local.py) trains one model at a time. The VAE uses CPU training. For Dinomaly, OpenVINO runs the frozen encoder on Iris Xe while PyTorch updates the decoder on CPU. The runner checks feature agreement on the first batch and can fall back to CPU. It prefetches a batch, records progress and saves the best model separately from the resumable checkpoint.

The optional [FP32 cache](pipeline/feature_cache.py) stores frozen features for reuse. A [two-epoch trial](work/v1/local/timing-dino-cache.json) recorded 171 misses followed by 171 hits. A full cache is estimated at 7.86 GiB per configuration. The speed comparison below ran with this cache disabled.

## Speed and quality trade-off

Each trial used 152 fit images and 19 validation images across all 19 categories for one epoch. Each profile ran twice. Times include runner setup, validation and checkpoint writes. The combined row sums the mean times for the two jobs.

| Model | Reference | Compact | Speedup | Reference validation loss | Compact validation loss |
|---|---:|---:|---:|---:|---:|
| [Conv-VAE](work/v1/local/timing-vae-pair.json) | 13.64 s | 1.98 s | 6.90× | 0.3408 | 0.4084 |
| [Dinomaly](work/v1/local/timing-dino252-pair.json) | 50.56 s | 10.11 s | 5.00× | 0.3711 | 0.4485 |
| **Combined** | **64.20 s** | **12.09 s** | **5.31×** | — | — |

The [compact models](pipeline/compact.py) reduce computation by changing the architectures. Dinomaly keeps the frozen DINOv2 encoder and replaces eight 384-channel decoder blocks with two 96-channel blocks and projection heads. The compact VAE reconstructs at 63 px before interpolation to 252 px. Its training loss uses full-resolution L1 and quarter-resolution SSIM. Both compact models use fused AdamW.

Validation loss increased by about 20% for both models. This does **not** establish a 20% drop in detection accuracy. The VAE comparison also changes input resolution. The benchmark leaves open whether the compact models preserve fine scratches and small PCB defects or reach comparable quality faster.

## Remaining work

- Build the FastAPI + SQLite + React/Vite operator application, global CLS deviation override ablation, and shift/corruption robustness suite.
- Address the two main remaining failure modes observed on real test: (a) fine edge-on scratches / microscopic capsule bubbles at 252 px (e.g., higher-res or multi-scale trained model), and (b) specular normal false alarms on `screw` and `pcb2`.
- Collect additional calibration normals for the 14 categories with `< 99` normals if per-product conformal rejection at `α=0.01` is desired.
- Evaluate unfamiliar-product rejection (`14` unseen categories), KSDD2 18-run supervision study, and UniADet (weights still unavailable). No model has been approved for automatic pass or reject decisions.

## Controlled accuracy & speed experiments (`work/v1_exp/`)

**Status (27 December 2026): Complete.** See the full [DECISION_REPORT.md](work/v1_exp/DECISION_REPORT.md), [PROTOCOL.json](work/v1_exp/PROTOCOL.json), [EVAL_LOCK.json](work/v1_exp/EVAL_LOCK.json), and [FINAL_TEST_SUMMARY.csv](work/v1_exp/results/FINAL_TEST_SUMMARY.csv). All original `pipeline/*.py` files were backed up to `work/backups/pre_exp_20261226/` and left unmodified; new code lives in `pipeline/exp/`.

- **Integrity & tests:** 5/5 legacy tests (`pipeline.test_local`, `39.85 s`) and **13/13 new tests** (`pipeline.exp.tests`, `5.69 s`) passed. Known-19 audit verified `4,868` fit / `696` val / `1,392` cal / `2,478` test (`16.66×` imbalance; 14/19 classes `< 99` cal normals; 0 duplicates; all 5 VisA classes padded).
- **FP32 cache & parity:** Iris Xe GPU FP32 `rel_err = 3.16e-6`; `tail n=1 vs n=2 = 0.0`; `cache miss vs hit = 0.0`; `cached vs uncached A (152/19)` fit diff `1.96e-9`. Full 5,564-image FP32 clean cache warmed once in **`347.8 s`** (`7.86 GiB`, `0` corrupt).
- **Screening (`screen1200`, synthetic proxy — NOT real defects):** Tested `A`, `B`, `C`, `C_wt`, `D_nowt_nobal`, `D`, `E_3x96`, `E_2x128`, `E` (`3×128`). Width (`96→128`) strongly outperformed depth (`2→3`) per compute ms; `sqrt_balanced` (`C`) outperformed `inv_sqrt` weighting (`C_wt`); `max`/`sigma=0.0` preserved small-defect recall vs `top3`/`top5`.
- **ABBA 1,200-image warm timing recheck (drift-canceled):** `A` `26.36 s` (`1.000×`), `D` `24.88 s` (`0.944×`), `E_3x96` `28.33 s` (`1.075×` wall / `1.176×` compute), **`E_2x128` `27.96 s` (`1.061×` wall / `1.151×` compute)**.
- **Full 4-epoch runs (`4,868 fit / 696 val`, paired seeds `s42` & `s43`, proxy `confirm`):**
  - `full_A_s42` (`474.2 s`): `mAP=0.9249`, `AUPRO30=0.9124` · `full_A_s43` (`479.2 s`): `mAP=0.9300`, `AUPRO30=0.9110`.
  - `full_E_2x128_s42` (`812.3 s`*, `1.061×` ABBA): `mAP=0.9386`, `AUPRO30=0.9195` · **`full_E_2x128_s43` (`491.1 s`, `1.025×` fresh)**: `mAP=0.9358`, `AUPRO30=0.9230`, `tsR5=0.3899`.
  - *Thermal drift noted in sequential `full4` runs (`D`/`E_3x96`/`E_2x128`); `s43` fresh run verified `1.025×` end-to-end.*
- **Secondary experiments (not promoted):** Conv-VAE `vae_mid126` (`388.6 s`, `1.268×`, `mAP=0.7654`) barely edged `vae_compact2` (`306.5 s`, `mAP=0.7550`) — far behind Dinomaly. Selective `504→252` tiling (`541 ms` p50 added) dropped `R@1%FPR` from `0.3571` to `0.1429` due to scale shift.
- **Frozen DINOv2 router on reserved data:** **`100.00%` (`0/1,392` misroutes) on calibration**, **`99.76%` (`6/2,478` misroutes) on test**.
- **Single-shot reserved real test (`2,478` images, locked `0.5/0.5, max, sigma=0.0, fit_zscore`, `TEST_CONSUMED.json` written):**

| Model | Macro AP | Macro AUROC | Pooled AP (`raw→zsc`) | Pooled R@1%FPR (`raw→zsc`) | Tiny/Small AP | Macro AUPRO@0.30 | Macro AUPRO@0.05 | PCB Missing AP (n=92) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `full_A_s42` | 0.8359 | 0.7919 | `0.8411→0.8972` | `0.2298→0.3158` | 0.7440 | 0.8358 | 0.5334 | 0.4846 |
| `full_D_s42` | 0.8409 | 0.8034 | `0.8457→0.8982` | `0.2189→0.3299` | 0.7406 | 0.8412 | 0.5453 | 0.5079 |
| `full_E_3x96_s42` | 0.8438 | 0.8052 | `0.8493→0.9036` | `0.2214→0.3267` | 0.7510 | 0.8477 | 0.5625 | 0.5375 |
| **`full_E_2x128_s42`** | **0.8552** | **0.8226** | **`0.8609→0.9111`** | **`0.2343→0.3402`** | **0.7695** | 0.8472 | 0.5608 | 0.5326 |
| `full_A_s43` | 0.8450 | 0.8022 | `0.8414→0.8983` | `0.1797→0.2869` | 0.7488 | 0.8382 | 0.5409 | 0.4601 |
| **`full_E_2x128_s43`** | **0.8620** | **0.8307** | **`0.8681→0.9163`** | **`0.2689→0.3492`** | **0.7804** | **0.8573** | **0.5838** | **0.5508** |

- **OpenVINO FP32 export parity (`torch.export` + OV-safe `matmul` `LinearAttention2`):** Passed on CPU & Iris Xe (`max_abs_err ≤ 3.34e-6`). E2E warm p50 on Iris Xe: **`28.48 ms`** (`A_s42`), **`29.59 ms`** (`E_2x128_s42`), **`29.24 ms`** (`E_2x128_s43`).
- **Recommendation:** Adopt **`E_2x128` + `fit_zscore` (`0.5/0.5, max, sigma=0.0`)** as primary research candidate; keep **`A`** as fallback; keep **auto-pass disabled** and operator review active (`per-product α=0.01 review=97.34%` due to `< 99` normals on 14/19 products; `pooled α=0.01` gave `39.09%` recall at `1.74%` FPR with no per-class guarantee).

## Project references

See the [system specification](PROJECT_SPECIFICATION.md), [local training guide](LOCAL_TRAINING.md) and [benchmark methodology](LOCAL_BENCHMARKS.md). Saved pilot runs, router artifacts and timing summaries are under [work/v1/local](work/v1/local/).
