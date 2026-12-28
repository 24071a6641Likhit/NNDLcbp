# InspectAI | System specification

**Revision 3 · Local training and inspection on Windows**

InspectAI inspects photographs of industrial parts. It identifies the product, highlights suspicious regions and recommends **Pass**, **Review** or **Reject**. An operator resolves uncertain cases. Each report preserves both the original recommendation and any later human decision.

**Research question.** How much defect recall can a laptop-based inspection system achieve at a fixed false-rejection budget, and how do pixel annotations, image resolution and human review change that result?

The data, environment and hardware inventory below was checked locally. The pipeline, performance targets and experiments are planned work. An anomaly score measures deviation from training examples. It is neither a probability of failure nor a diagnosis of the manufacturing cause.

## 1. How the system works

### Preparing a release

```mermaid
flowchart LR
    A[Raw datasets on laptop] --> B[Validate files and assign splits]
    B --> C[Versioned PNGs and manifests]
    C --> D[Verified local fit and validation inputs]
    D --> E[Train on CPU with optional Iris Xe encoding]
    E --> F[Choose model on validation data]
    F --> G[Export and check OpenVINO outputs]
    G --> H[Freeze router and calibrate decisions]
    H --> I[Evaluate locked release on test data]
    I --> J[Install approved bundle on laptop]
```

Training starts locally. Cloud compute is optional for larger research experiments. Once a release is installed, routine inspections run on the laptop without a live Kaggle connection. Each release packages model files, input transforms, product references, prototype vectors, thresholds, score definitions, hashes and version identifiers together.

### Following one image

```mermaid
flowchart TD
    A[Single image or batch] --> B[Validate and decode each image]
    B -->|Invalid file| X[Record error and request replacement]
    B -->|Valid| C[DINOv2 product router]
    C -->|Confident match| D[Assigned OpenVINO detector]
    C -->|Ambiguous or poor capture| Q[Operator review]
    C -->|Unregistered| U{Fallback available?}
    U -->|Yes| F[UniADet with 0, 1, 2 or 4 references]
    U -->|No| Q
    F --> Q
    D --> G{Quality, layout and calibration checks}
    G -->|Concern or missing evidence| Q
    G -->|Checks clear| T{Local anomaly score}
    T -->|Low| P[Auto-pass]
    T -->|Intermediate| Q
    T -->|High| R[Auto-reject]
    Q --> H[Confirm normal, confirm defect or request recapture]
    P --> L[Versioned inspection history]
    R --> L
    H --> L
    X --> L
    L --> Z[Batch reports and drift monitoring]
```

All decisions, including open reviews, are logged immediately. Diagrams show the intended flow. A batch is a set of independent image records with a shared batch ID. One failed file must not discard other results.

| Example | What the inspector sees | Action |
|---|---|---|
| Familiar PCB, low local score, normal layout | Matched board and no strong hotspot | Pass if the release is validated for automatic decisions |
| Familiar PCB, strong localized scratch | High score and localized heatmap | Reject with evidence if all checks clear |
| Familiar board, unusual component layout | Low local score but high global deviation | Review next to a clean reference |
| Unfamiliar part | No reliable class match, optional fallback map | Review even if the fallback score is low |
| Bad exposure or unavailable model | Quality warning or explicit unavailable status | Request recapture or manual inspection |

## 2. Routing, evidence and decisions

1. **Ingest.** Preserve original dimensions and orientation, compute a content hash, check decoding, luminance and blur, and record each geometric transform. A readable but poor capture goes to review before it can be mistaken for an unseen product.
2. **Identify.** Use a frozen DINOv2 ViT-S/14 with the matching register-token configuration. L2-normalize the global CLS embeddings of clean training references. Average by product and normalize again. Start with 5–10 representative views per class and test sensitivity to reference count. Match by cosine similarity and retrieve the nearest clean image for display.
3. **Route.** A low best match indicates an unregistered candidate. If the best two matches are too close, request operator identification. Fit these cutoffs using validation data and temporary held-out known classes. Never tune them on the 14 final unseen classes. Record misroutes of defective known parts as well as unknown rejection.
4. **Detect.** Run one assigned model. Dinomaly is the primary candidate for the 19 known categories. Use SuperSimpleNet for the separately configured KSDD2 line. It is outside the 19-class router experiment. Run several models only on explicit comparison requests. Reuse encoder features only after confirming identical transforms, layers and outputs.
5. **Check global deviation.** Compare the matched image with its product's normal reference distribution. A class-specific deviation limit may trigger review even when the image passes the broader identity cutoff. CLS similarity is shared evidence, so these tests are correlated. Evaluate their incremental value on missing, swapped and rotated parts. Global embeddings may miss small layout changes.
6. **Decide.** Use the rules below. Show the score, applicable limits, matched reference, model version, quality flags and decision reason. Project heatmaps back into original image coordinates. Optional boxes surround thresholded connected regions. They identify candidate locations only.

### Decision order for known products

| Priority | Condition | Recorded action |
|---|---|---|
| 1 | Missing detector, incompatible calibration, nonfinite output or unreliable capture | Review with a reason, never silently pass |
| 2 | Global deviation or active drift override | Review regardless of local score |
| 3 | Score strictly above the high threshold | Auto-reject |
| 4 | Score at or below the low threshold | Auto-pass |
| 5 | Remaining cases, including equality at the high threshold | Review |

Require the low threshold to be strictly below the high threshold. Disable automatic decisions for an invalid configuration. High scores indicate greater anomaly. Each model, preprocessing version and product group has its own score scale.

### What calibration can establish

- Keep **fit**, **validation**, **normal calibration** and **final test** IDs disjoint. Fit prototypes and learned transforms on the fit split. Select architecture, normalization, routing and review settings on validation. Freeze the score function before touching calibration. Include the same upstream routing conditions used in deployment.
- For a fixed normal calibration set of size `n` and target false-rejection rate `α`, use the ascending score at rank `ceil((n+1)(1−α))` with one-based indexing. If this exceeds `n`, the threshold is positive infinity. Use strict exceedance to handle ties conservatively.
- At 1% the smallest usable calibration set is 99 normals. MPDD metal_plate has only 54 normal training images before splitting. Where evidence is insufficient, disable automatic rejection or evaluate a separately labeled pooled policy using validation-fitted score normalization. Pooled coverage applies to the assumed mixture, with no per-class promise.
- The normal-score bound assumes exchangeable calibration and future normals. It gives no lower bound on defect recall, no guarantee for an individual image and no fixed review volume. Validate low-score misses on independent labeled data where available. Treat unvalidated policies as review-only.
- Target 10–20% review as a workload hypothesis. Sweep 5–30% on validation and measure actual test traffic, including overrides. Track false rejection before and after human decisions separately. Drift, reference changes, quantization and adaptation require revalidation and potentially fresh calibration.

## 3. Data contract

| Local root | Raw inventory | Role |
|---|---:|---|
| `datasets_raw/mvtec_ad` | 6,644 files · 4.91 GiB | 8 known, 7 unseen |
| `datasets_raw/visa` | 12,037 files · 1.79 GiB | 5 known, 7 unseen |
| `datasets_raw/MPDD/MPDD` | 1,628 files · 1.70 GiB | 6 known |
| `datasets_raw/ksdd2` | 6,677 files · 0.79 GiB | Separate supervision study |

Total raw inventory is 26,986 files, approximately 9.19 GiB across 34 categories. Counts include masks and metadata. Preserve raw sources and their license notices. VisA uses CC BY 4.0. MVTec AD, MPDD and KSDD2 use CC BY-NC-SA 4.0. Keep attribution and provenance per source, use the combined study for noncommercial research and check redistribution and model terms before external release.

| Source | Known products | Unseen evaluation only |
|---|---|---|
| MVTec AD | bottle, cable, capsule, metal_nut, pill, screw, transistor, zipper | carpet, grid, hazelnut, leather, tile, toothbrush, wood |
| VisA | pcb1, pcb2, pcb3, pcb4, capsules | candle, cashew, chewinggum, fryum, macaroni1, macaroni2, pipe_fryum |
| MPDD | bracket_black, bracket_brown, bracket_white, connector, metal_plate, tubes | None |

**Split discipline.** Create a seeded manifest before augmentation. Record source, category, sample ID, image and mask paths, hash, defect tags, group ID where available, official split, assigned role and preprocessing version. Check duplicates and separate related captures. Preserve official test normals for final evaluation. Do not use test statistics for scaling, early stopping, model choice or calibration. Audit upstream evaluation loops for these behaviors. Keep all 14 unseen categories out of primary fitting, routing references and threshold selection.

**Image preparation**

- Read VisA's `split_csv/1cls.csv` as authoritative. It lists 8,659 training normals, 962 test normals and 1,200 test anomalies. Join per-product `image_anno.csv` by image path to retain multi-label annotations, including the 92 PCB test images tagged missing. Materialize an MVTec-style layout for loaders that require it.
- Convert VisA mask values with `(mask > 0).astype(np.uint8) * 255` before resizing. The observed mask maxima range from 1 to 8. A cutoff of 127 would erase every region. Preserve original subtype masks separately. Use OpenCV `INTER_NEAREST` for binary masks, lossless PNG output and a check for unexpected empty masks after resizing.
- Keep lossless RGB derivatives. Converting an original JPEG to PNG prevents further compression loss but cannot recover discarded detail. Measure resulting storage before upload. Avoid irreversible downscaling of the only copy.
- Use 252 × 252 for the router, all Dinomaly jobs including PCBs, and the compact Conv-VAE. Preserve the 256 × 256 reference Conv-VAE for controlled comparisons. Test overlapping tiles if small defects disappear. For KSDD2 use 232 wide × 640 high, matching the loader's height-first tuple `(640, 232)`. Preserve aspect ratio with padding where needed and exclude padded pixels from metrics.
- Test overlay alignment with a known mask through resize, padding, crop, tile merge and inverse mapping. No silent center crop. A multiple of 14 aligns the patch grid but positional embedding interpolation can still occur.

## 4. Models and research design

| Model | Training and purpose | Evidence returned |
|---|---|---|
| Conv-VAE | Custom convolutional encoder, reparameterized latent distribution and decoder trained on normal images | Reconstruction residual map and aggregated score |
| Dinomaly | Original CVPR implementation, frozen DINOv2, noisy bottleneck and linear-attention decoder trained jointly across known products | Multi-layer feature reconstruction discrepancies |
| SuperSimpleNet | Wide ResNet backbone with segmentation and classification heads, using explicit supervision modes | Image score and anomaly map |
| UniADet | Optional unseen-product evidence with a compatible frozen backbone and learned classification and segmentation weights | Advisory score and localization |
| EfficientAD-S and PatchCore | Optional speed and nearest-neighbor baselines | Comparable maps, latency and memory |

For Conv-VAE optimize `λ₁ L1 + λ₂ (1 − SSIM) + β KL(q(z|x) || N(0,I))`. Record weights and schedules. Use the posterior mean for repeatable inference. Define the map-to-image aggregation on validation and freeze it for each model. Keep raw scores available for reproducibility.

**Current assets.** The workspace includes Dinomaly2 and the original Dinomaly implementation pinned for the primary study. Existing ViT-S and ViT-B register checkpoints and 32 SuperSimpleNet files are integration candidates. Check architecture, provenance, supervision, normalization and split compatibility before reporting results. Exclude any model that saw held-out categories from the corresponding unseen claim.

### KSDD2 annotation study

| Regime | Defective training images used | Defects with masks used for training |
|---|---:|---:|
| Unsupervised | 0 | 0 |
| Weak, image labels only | 246 | 0 |
| Mixed | 246 | 16 |
| Mixed | 246 | 53 |
| Mixed | 246 | 126 |
| Full | 246 | 246 |

These are official training-pool budgets, alongside 2,085 normals. The split suffix counts **segmented positives**. Select the supervision mode explicitly, especially for the zero-mask split. Exclude positives entirely in the unsupervised arm. Hide unavailable mask information from sampling, losses and augmentation. Run six conditions with three seeds each for 18 runs. Use fixed training schedules or training-only development folds, document any reduced counts and keep test results out of checkpoint selection.

### Unseen products

Use zero, one, two or four clean support images sampled from the unseen category's training normals, separate from queries. Keep them outside the known router. Record support IDs and seeds. For MVTec queries evaluate the VisA-trained UniADet weights and vice versa. Describe this as cross-dataset evaluation. These two checkpoints do not establish that one model was blind to all 14 classes. Verify upstream training provenance and report the assumed source selection separately from automatic deployment.

The published DINOv2-Reg configuration uses ViT-L/14 at 518 pixels and gated task weights. Verify access, export head and backbone together, measure peak memory and test cold starts. Load only on demand, release model references and check actual memory recovery. If unavailable, route to manual review. Do not silently substitute a different detector or infer the dataset from a test label in live use.

## 5. Execution and deployment

**Local training is the default.** Use the [local runner](LOCAL_TRAINING.md) for the Conv-VAE, Dinomaly and frozen product router. Stream verified examples and run one training job at a time. Keep gradient updates on CPU. Use the Iris Xe for the frozen Dinomaly encoder after a numerical agreement check. Save progress and optimizer state independently of the best validation checkpoint. Use the compact training profile only for experiments until its detection performance has been verified. Reserve cloud GPUs for experiments that exceed local resources, such as extended SuperSimpleNet studies. Keep cloud inputs private and limited to the appropriate training splits.

| Isolated environment or notebook | Policy |
|---|---|
| Application on Windows | Python 3.11, OpenVINO, FastAPI, Uvicorn, SQLAlchemy, SQLite, one OpenCV distribution, ReportLab and Evidently |
| Dinomaly | Pin original repository and compatible research dependencies |
| SuperSimpleNet | Isolate upstream PyTorch 2.1.0 CUDA 11.8, torchvision 0.16.0 and Anomalib 0.7 requirements |
| Conv-VAE | Minimal compatible PyTorch environment with recorded loss implementation |
| Anomalib baselines | Python 3.11+, Anomalib 2.9.1, compatible PyTorch and Lightning, excluding Lightning 2.6.2 and 2.6.3 |
| UniADet evaluation | Isolate upstream PyTorch 2.8.0 CUDA 12.8 and torchvision 0.23.0 requirements |

Record tested lockfiles and repository commits for each job. The upstream pins are starting points pending cloud compatibility checks. The audited laptop has an i5-1334U, 16 GB RAM across two modules and Iris Xe. OpenVINO 2026.5.1 detected CPU and GPU. Detection does not establish model compatibility or speed.

**Export and verify.** For DINOv2 set `XFORMERS_DISABLED=1` before loading where supported. Try static-shape ONNX opset 17 or 18, then OpenVINO IR XML/BIN. Inspect interpolation operations if conversion fails. Compare reference and exported scores, map alignment, decision flips and quality metrics on fixed examples before deployment. Cache compiled kernels under `ov_cache/`. Keep the router and selected primary detector warm if memory allows. Load comparison models sequentially when necessary.

Benchmark FP32 reference outputs, FP16 storage and effective CPU/GPU execution precision separately. Test CNN INT8 first. For transformer INT8, use accuracy-controlled quantization with a predeclared metric and an initial maximum absolute drop of 0.01. Use development data for quantization and reserve independent calibration data for decision thresholds. Keep the higher-precision model if quality or latency worsens.

## 6. Operator application

Use React, Vite, Tailwind and Canvas for upload, paired clean reference and test views, overlay opacity, review queue, model comparisons, searchable history and drift trends. FastAPI handles inference and persistence. Keep images and maps in local artifact storage with versioned paths in SQLite.

| Interface | Contract |
|---|---|
| `POST /inspect` | Single or batch upload, optional line ID and support images. Return batch ID and per-image status, route, evidence, recommendation and timings |
| `GET /inspections/{id}` | Retrieve original, matched reference, transform, map, optional boxes, thresholds and review history |
| `GET /reviews` | List unresolved items and reasons, including unavailable fallbacks |
| `POST /feedback` | Append operator ID, timestamp, verdict, reason and prior record version. Allow corrections without overwriting the initial decision |
| `POST /compare` | Run explicitly selected compatible models on one image. Show their own scores, maps and latency without changing the official verdict |
| `GET /reports/{batch_id}.{format}` | PDF via ReportLab, CSV or JSON with initial and resolved counts, open reviews, errors and model provenance |
| `GET /drift` | Show per-product luminance, Laplacian blur variance, score and routing trends against a frozen baseline |

**Feedback policy.** A confirmed false alarm updates the inspection record only. No automatic prototype or weight changes. An optional later study may compare a frozen detector with a separate nearest-neighbor memory score. Admit only verified normal examples, version memory and fusion weights, recalibrate, test on future disjoint samples and support rollback. Never credit an operator correction as a model prediction.

## 7. Evaluation and completion criteria

1. **Detection and localization.** Compare the three core detectors where applicable, then optional baselines. Report image AUROC, F1-max, image average precision, Recall@1% FPR, pixel AUROC, pixel average precision and normalized AUPRO at 0.30 and 0.05 FPR. Weight connected defect regions equally for AUPRO. Separate test-curve summaries from results at frozen operating thresholds.
2. **Routing and workload.** Report known-class accuracy, unknown rejection, false acceptance of unseen parts, known defects routed away, automatic coverage, false passes among defects, false rejects among normals and review volume. Separate pending, resolved and failed items. Do not presume perfect human review. Include per-class counts, macro averages, pooled results and uncertainty. Flag coarse FPR resolution for small normal sets.
3. **Logical defects.** Compare local-only decisions against the global override on cable swaps and omissions, misplaced transistors, flipped nuts, incorrect pill types and missing PCB components. Count newly reviewed defects and additional normal reviews. For a separate supervised MVTec experiment, create a documented new split by defect type. Never train on official test examples and report the same pool as an untouched benchmark.
4. **Shift.** Use fixed seeds and three declared severities for exposure, Gaussian noise, motion blur, JPEG recompression and rotation. Include quality 60 and rotations up to ±10°. Transform masks geometrically with nearest-neighbor sampling. Keep clean and corrupted variants paired and confined to evaluation. Measure coverage and review changes.
5. **Operations.** Log warm p50/p95 latency, cold starts, peak RAM, throughput and 100-image batch time on both available devices. Include preprocessing, routing, inference and persistence. Report operator waiting time separately. Check PCB localization at 252 px and audit precision changes.

### Delivery order

- **First working path** — validate manifests and overlays, train the Conv-VAE baseline locally, export it and complete one local image-to-report cycle with manual review.
- **Known-product release** — train unified Dinomaly, add routing, calibrate and evaluate locked decisions. Include pass, review, reject and error fixtures, with an audit trail for each.
- **Research extension** — run the 18 KSDD2 configurations, comparison view, global override ablation, drift and precision studies. Add the unseen fallback after access, provenance, export and memory checks pass.
- **Optional further work** — evaluate additional baselines and adaptive memory independently. Publish only measured results with reproducible manifests. Storage, training time, RAM, latency, accuracy and workload remain open measurements.

## Reference implementations and methods

- [Kaggle notebook CLI](https://github.com/Kaggle/kaggle-cli/blob/main/skills/references/kernels.md) · [OpenVINO precision controls](https://docs.openvino.ai/2026/openvino-workflow/running-inference/optimize-inference/precision-control.html)
- [Dinomaly](https://github.com/guojiajeremy/Dinomaly) · [DINOv2 positional embeddings](https://github.com/facebookresearch/dinov2/blob/main/dinov2/models/vision_transformer.py) · [Anomalib dependency definitions](https://github.com/open-edge-platform/anomalib/blob/main/pyproject.toml)
- [VisA preparation](https://github.com/amazon-science/spot-diff/blob/main/utils/prepare_data.py) · [MPDD license](https://github.com/stepanje/MPDD/blob/main/LICENSE) · [KSDD2 dataset](https://www2.vicos.si/resources/kolektorsdd2/) · [SuperSimpleNet loader](https://github.com/blaz-r/SuperSimpleNet/blob/main/datamodules/ksdd2.py)
- [SuperSimpleNet dependencies](https://github.com/blaz-r/SuperSimpleNet/blob/main/requirements.txt) · [UniADet dependencies](https://github.com/gaobb/UniADet/blob/main/requirements.txt) · [UniADet evaluation protocol](https://github.com/gaobb/UniADet/blob/main/docs/train_eval.md)
- [Bates et al., Testing for Outliers with Conformal p-values](https://arxiv.org/abs/2104.08279)
