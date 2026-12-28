# InspectAI local compute tests

## Compact training comparison

The local runner processed the same 152 fit images and 19 validation images, eight and one per category respectively. Each job used six CPU threads for one epoch. Both Dinomaly variants used the Iris Xe for the frozen encoder at 252 px. Both variants took 76 optimizer steps for Dinomaly and 19 for the VAE. Runs were ordered reference, compact, compact, reference. Times are arithmetic means of two trials per profile, measured inside one Python process from runner setup to completion, including validation and checkpoint writes. Feature caching was off. The total sums the two model averages.

| Model | Reference | Compact | Speedup | Reference validation loss | Compact validation loss |
|---|---:|---:|---:|---:|---:|
| Conv-VAE | 13.64 s | 1.98 s | 6.90× | 0.3408 | 0.4084 |
| Dinomaly | 50.56 s | 10.11 s | 5.00× | 0.3711 | 0.4485 |
| Combined | 64.20 s | 12.09 s | 5.31× | | |

The compact Dinomaly variant uses two 96-channel linear attention blocks with separate 384-channel projections in place of eight full-width blocks. Its frozen DINOv2 targets are unchanged. The smaller VAE uses a 252 px input, a 7 × 7 latent grid, and a decoder that upsamples a 63 px reconstruction. Training uses full-resolution L1 and quarter-resolution SSIM. Validation uses the original dense reconstruction loss on each model's own resolution. The reference VAE uses 256 px. Compact models also use fused AdamW. These changes trade capacity for throughput. Loss values are comparable only within each model family and do not establish defect recall. Differences in resolution also affect the VAE comparison.

A separate two-epoch compact Dinomaly trial with --cache recorded 171 misses and 171 hits. Cache performance depends on storage and memory pressure. The measured speedup above excludes that optimization. Full-run speed, time to equal quality and inference speed remain unmeasured.

~~~powershell
.venv-app/Scripts/python.exe -m pipeline.bench_plan vae
.venv-app/Scripts/python.exe -m pipeline.bench_plan dino252
~~~

Raw results are in work/v1/local/timing-vae-pair.json, timing-dino252-pair.json and timing-dino-cache.json. The comparison commands replace their corresponding pair summaries.

## Earlier compute-only tests

The laptop has a Core i5-1334U, 16 GB of shared system memory and an Iris Xe. These tests used six PyTorch CPU threads and OpenVINO on the integrated GPU. They measure compute time only. No optimizer updates were applied. No evaluation data or saved checkpoints were changed.

## Reproduction

Run one command at a time from the project root. The first two commands use the existing project weights under work/v1/uploads/dino and fit examples from work/v1/uploads/known19.

~~~powershell
.venv-app/Scripts/python.exe -m pipeline.bench_local 252 f32

.venv-app/Scripts/python.exe -m pipeline.bench_baselines
~~~

## Dinomaly

The batch size was two. The CPU reference runs the original model, including the frozen encoder. The split test uses OpenVINO for the first ten transformer blocks and three layer averages. A background thread requests the next batch while PyTorch computes the current bottleneck, decoder, loss and gradients. The benchmark checks that the split CPU path reproduces the original evaluation outputs before timing. GPU agreement is checked on the first batch only.

The 252 px full-precision test measured 399 and 417 ms/image on CPU, and 312 and 303 ms/image with both devices. The two-run average gives a 25% time reduction. The encoder alone dropped from 115 to 25 ms. Relative feature error was 0.00000384 in full precision and 0.0182 with the default GPU settings. Use full precision for the next pilot. Check score and map agreement on validation examples before adopting it.

Project four epochs by multiplying the mean time per training image by 4,868, adding CPU validation time for 696 images, then multiplying by four. The projected time excludes the optimizer, input decoding, compilation and checkpoint writes. The CPU validation estimate is conservative for a split pipeline. The cached test repeatedly uses features already in RAM and excludes all cache I/O.


| Input | CPU, four epochs | CPU + Iris Xe, four epochs |
|---|---:|---:|
| 252 × 252 | 2 h 22 min | 1 h 49 min |

These projections use short timed samples. Power settings, sustained load, other applications and the final batch size can change them. Raw logs are in work/v1/bench252f32.log and work/v1/bench_baselines.log.

## Other candidates

These timing probes use random weights and synthetic images. They cannot measure anomaly detection quality.

| Candidate | Tested operation | Approximate time |
|---|---|---|
| SuperSimpleNet | 640 × 232, batch one, noise enabled, both heads, proxy squared loss and backward | 5.13 s/image, 3.3 h per 2,331 images |
| EfficientAD-S | 256 × 256, batch one with auxiliary image, three losses and backward | 2.94 s/step, 49 min per 1,000 steps |
| PatchCore | Wide ResNet feature extraction at 256 × 256, batch two | 220 ms/image, 18 min per 4,868 images |

PatchCore timings exclude coreset selection, memory bank construction and nearest-neighbor search. The SuperSimpleNet estimate assumes one pass over the training images without additional sampling. The DINOv2 router uses frozen embeddings. UniADet task weights were absent and its runtime was not measured.

The scripts are benchmarks. A local training runner would still need optimizer steps, validation, checkpointing and resumption.

## Cached Dinomaly & OpenVINO FP32 benchmarks (`work/v1_exp/`, Dec 2026)

All measurements used the pinned FP32 frozen-feature cache (`work/v1/local/features/06592f86...`, 5,564 images warmed once in `347.8 s`, `7.86 GiB`, Iris Xe FP32 `rel_err = 3.16e-6`), six CPU threads, and batch size two.

### ABBA drift-canceled warm timing (1,200 fit / 696 val, 1 epoch, reversed order)

| Preset | Arch | Params | Mean Wall (s) | Wall Ratio vs `A` | Compute Ratio vs `A` |
|---|---|---:|---:|---:|---:|
| `A` | `2×96` | 316,512 | 26.36 | 1.000× | 1.000× |
| `D` | `2×96` | 316,512 | 24.88 | 0.944× | 0.931× |
| `E_3x96` | `3×96` | 391,296 | 28.33 | 1.075× | 1.176× |
| `E_2x128` | `2×128` | 495,488 | 27.96 | 1.061× | 1.151× |

In the fresh paired full 4-epoch run (`4,868 fit / 696 val`, seed 43), `full_A_s43` completed in `479.2 s` and `full_E_2x128_s43` completed in `491.1 s` (**`1.025×`**). Earlier sequential runs (`full4`) exhibited cumulative laptop thermal throttling (`read_s` rose from `240.8 s` to `334.6 s`).

### End-to-end OpenVINO FP32 inference (`torch.export` + `ov.convert_model`, OV-safe `matmul` `LinearAttention2`)

| Model | Device | Decoder Max Abs Error | Decoder p50 (ms) | E2E Enc+Dec p50 (ms) | E2E p95 (ms) |
|---|---|---:|---:|---:|---:|
| `full_A_s42` (`2×96`) | CPU | 1.43e-6 | 2.67 | 58.04 | 69.18 |
| `full_A_s42` (`2×96`) | Iris Xe | 1.79e-6 | 2.19 | 28.48 | 29.42 |
| `full_E_2x128_s42` (`2×128`) | CPU | 2.62e-6 | 3.49 | 92.66 | 170.11 |
| `full_E_2x128_s42` (`2×128`) | Iris Xe | 3.10e-6 | 2.49 | 29.59 | 31.63 |
| `full_E_2x128_s43` (`2×128`) | CPU | 2.62e-6 | 4.83 | 87.44 | 103.59 |
| `full_E_2x128_s43` (`2×128`) | Iris Xe | 3.34e-6 | 2.27 | 29.24 | 34.07 |

See [work/v1_exp/DECISION_REPORT.md](work/v1_exp/DECISION_REPORT.md) for full secondary VAE/tiling timings and single-shot reserved test results.


