# InspectAI accuracy and training-time experiments

You are the implementation and research agent for InspectAI. Work in the existing project root at C:\Users\admin\nndl\InspectAI. Implement the changes, test them, run the experiments locally, analyze the evidence and leave a reproducible recommendation. Continue through execution and reporting after planning. Preserve all existing work. Make routine engineering decisions yourself. If blocked, finish independent work and document the exact blocker and resume command.

## Objective and constraints

Improve industrial defect detection and localization across all 19 known products, especially small scratches, PCB defects and underrepresented categories. Use a default budget of at most **1.20 times the measured full cached compact Dinomaly training time** for the selected Dinomaly configuration. This is a proposed budget per training run. Track cumulative research time, cache creation, evaluation time, VAE time, inference latency and peak memory separately. Keep the faster baseline if the evidence for an upgrade is weak. Never promise an accuracy gain.

1. Inventory the workspace, including hidden directories, existing experiments, artifacts and applicable repository instructions. Read PROJECT_PROGRESS.md, PROJECT_SPECIFICATION.md, LOCAL_TRAINING.md and LOCAL_BENCHMARKS.md. Inspect pipeline/, the relevant upstream Dinomaly implementation, manifests, saved metrics and local tests. Verify the actual state before relying on the snapshot below. Treat unrelated environments, raw datasets, third-party repositories and weights as read-only.
2. Use PowerShell and .venv-app/Scripts/python.exe. Stay local on the i5-1334U, 16 GB shared RAM and Iris Xe. Use one training job at a time, default six CPU threads, FP32 OpenVINO frozen encoder with agreement check and PyTorch CPU decoder. Log fallback and compare timing only on matched backends. Monitor disk, memory and sustained throughput. Respect the user's pause signal and existing worker lock. No cloud uploads, destructive cleanup, system changes or automatic production deployment.
3. Preserve existing reference and compact behavior, checkpoints and historical benchmark files. Inspect for active jobs and partial runs. Create a separate versioned experiment directory, CLI profiles, configs and run IDs. Include seed, data and code fingerprints, model architecture, preprocessing, loss, sampler, optimizer, scheduler, device, cache key and all relevant settings in run metadata. Reject incompatible resumes. Save atomic checkpoints, progress, per-epoch metrics, best and last weights, and exact resume commands. Preserve RNG, sampler sequence and batch offset. Prevent accidental reuse of a completed job with different settings. Back up edited project files outside the experiment inputs if version control is unavailable.

## Establish the baseline and protect the data

The expected known split has 4,868 clean fit images, 696 clean validation images, 1,392 normal calibration images and 2,478 final test images. Check IDs, roles, hashes, duplicate isolation, box geometry and class counts. Keep the 14 unseen categories and KSDD2 out of this study. Fit learned transforms, reference statistics and prototypes on fit data only. Never use calibration or test examples for architecture, score, checkpoint, augmentation, routing or hyperparameter selection.

The existing 696/696 router result measures known clean product identification. The 5.31× combined speedup comes from short uncached trials. Neither establishes defect detection quality. Verify these historical results from disk. Run existing regression tests before changes and record any failures. Reproduce the original compact baseline in an isolated output directory. Avoid invoking benchmark scripts that overwrite prior summaries.

Implement the evaluation harness before committing to long runs. Save a versioned protocol with metrics, synthetic generation seeds, timing rules, selection criteria and final comparisons. Use a real labeled development set only if it is independently available, permitted and disjoint from reserved data. Otherwise generate deterministic synthetic defects on copies of clean validation images only. Include thin scratches, small spots, local texture changes and missing-region approximations at multiple sizes. Keep masks, clean pairs and variants grouped by original image, respect valid content and avoid trivial borders. Check which defects survive resizing. Use separate development and confirmation groups split by original ID and stratified by category. Freeze the groups and reuse identical examples across variants. Label all synthetic results as proxies. Never present them as real defect accuracy. If no defensible development evidence is available, state the limitation.

## Implement configurable experiments

### 1. Padding-aware Dinomaly

Inspect pipeline/local_data.py, local.py, split_dino.py, compact.py, feature_cache.py and dinomaly.py. Generate content masks from each manifest box in its original prepared canvas coordinates. Apply the actual image transform and derive fractional valid coverage for the 18 × 18 patches at 252 px with ViT-S/14. Exclude the five special tokens from spatial operations. Carry masks with the correct image IDs through shuffling, prefetch, cache hits, misses, padded tail batches and resume.

Preserve the existing flattened cosine objective when all patches are valid. For weighted cosine, multiply both feature tensors by the square root of coverage before flattening, or use an equivalent weighted dot product and norms. Exclude empty patches from mining, gradients, scoring, smoothing contributions and pixel metrics. Handle partial coverage consistently, prevent double weighting, guard zero norms and reject empty inputs safely. Verify the all-valid equivalence and padded-only perturbation invariance at the feature/loss level. Do not claim the encoder itself is insensitive to padding.

### 2. Balance category contributions

Verify the class imbalance. Implement deterministic sampling with category probability proportional to the square root of its fit count and uniform sampling within category. Keep exactly 4,868 draws per full epoch and unchanged optimizer step counts. Log per-class draws, unique images and repeats. Keep validation unchanged. Include an alternative inverse-square-root per-image loss weighting mode with stable normalization and full image exposure. Test it separately if sampling loses coverage or performance. Do not combine weighting and resampling by default.

### 3. Improve hard-patch mining

Keep the original mode as a control. Add per-image selection over valid patches for each feature level, with p = 0.85 × min(1, global_step / (0.35 × total_steps)). Give the hardest fraction 1 − p full gradient weight and easy patches 0.1. Handle ties, tiny valid regions and at least one hard patch per nonempty image. Preserve schedule continuity on resume. Keep validation free of gradient hooks. Log the actual selected fraction.

### 4. Compare decoder capacity

Keep frozen DINOv2 ViT-S/14 Reg4, 252 × 252 inputs, existing encoder layer groups and two 384-channel reconstruction targets. Preserve the original 2 × 96 compact profile. Add a 3 × 128 profile with four attention heads, MLP ratio 2, bottleneck 384 → 256 → 128 and dropout 0.2. Use two 128 → 384 projections. Map the first decoder block to the deeper target and the final block to the shallower target, verifying ordering against the current implementation. Check gradients in all three blocks. Keep fused AdamW, peak LR 0.001, batch two, four full epochs, existing clipping and OneCycleLR for matched comparisons. Keep initialization consistent where possible.

If 3 × 128 exceeds budget, try one smaller intermediate variant such as 3 × 96 or 2 × 128. Consider 4 × 160 with five heads only if measured headroom and development evidence warrant it. Leave 4 × 256 and the full reference as optional comparisons unless clearly justified. Do not increase the default resolution or unfreeze the backbone.

### 5. Build scoring, localization and calibration

Compute spatial 1 − cosine similarity per feature level. Compare equal fusion against 0.65 shallow / 0.35 deep. Compare maximum valid patch, mean of the top 3, top 5 and top 2% of valid patches. Define rounding, clipping and ties. Reuse saved maps to compare scoring rules without retraining. Test light mask-normalized smoothing against no smoothing. Preserve raw maps and scores. Undo padding and resizing for original-image overlays. Use nearest-neighbor mask transforms, correct VisA mask binarization and a round-trip geometry test. Never let smoothing leak padding into the score.

Evaluate product-specific normalization and routing with existing prototypes. Compare predicted routing against oracle-category diagnostics. Report misroutes, review rate and missing evidence. Select normalization and scoring on development data, then freeze them. Only after all model choices are locked, calibrate each predeclared model separately on independent normal calibration records, including the intended routing conditions. Follow PROJECT_SPECIFICATION.md for rank, strict exceedance, review rules and unavailable thresholds. At 1% false rejection, fewer than 99 eligible normals cannot support a finite per-product threshold under that rule. Report actual eligible counts. Use review-only for insufficient evidence. Any pooled policy needs separate evaluation and no per-class guarantee. Do not invent an automatic pass threshold or enable production decisions.

### 6. Secondary experiments

Keep the compact Conv-VAE baseline. Implement a separate 252 px profile with the same 7 × 7 latent grid, learned reconstruction to 126 × 126 and final 2× interpolation. Retain the same masked loss, KL schedule, posterior-mean inference and 12-epoch full schedule for matched comparisons. Test gradients, output shape, resume and residual-map scoring. Run matched short trials, then full comparisons if competitive under the same relative timing budget against the compact VAE. Report VAE results separately. Keep Dinomaly the primary detector.

Test selective overlapping 252 px inference tiles on higher-resolution source images for small defects, using the same trained weights. Compare against whole-image inference on paired development images. Define a trigger available at inference, independent of defect labels, and include low-scoring images when checking missed defects. Verify source alignment, overlap merging and coordinate inversion. Report added latency, false positives and tiny-defect recall. Tile results require their own frozen scoring and calibration if selected. Skip promotion if the scale shift hurts performance.

## Run a staged, controlled study

Use the existing FP32 frozen-feature cache where compatible. Verify current cache size, checksums, invalidation, numerical agreement and available disk. Cache frozen outputs only. Never serve clean cached features for altered synthetic or tiled inputs. Avoid random input augmentation during cached training. Confirm that cached and uncached runs agree within declared tolerances. Record cold creation and warm reuse separately.

Run these cumulative experiments, preserving the ability to switch each feature independently.

| ID | Configuration |
|---|---|
| A | Original compact 2 × 96 with cache |
| B | A plus padding-aware loss and mining eligibility |
| C | B plus square-root balancing |
| D | C plus gradual per-image hard-patch mining |
| E | D plus 3 × 128 decoder |

Use identical evaluation masks and scoring for the training ablations. Separately measure scoring-only gains on A. If a cumulative change harms quality, isolate it with a matched toggle and carry forward the best supported combination. Compare the best 2 × 96 configuration directly with its wider counterpart. Do not assume E wins.

1. Run smoke tests and matched short timing trials on the original 152 fit / 19 validation subset, with at least two timed repeats in reversed order. Record setup, cache I/O, training, validation, checkpoint writes and wall time. Use this subset for correctness and timing only. The existing benchmark uses temporary output folders, so make cache lifetime explicit.
2. Screen promising variants on a larger fixed stratified fit subset and the same development groups. Preserve natural imbalance in the control. Keep epochs, optimizer updates, device, threads, cache state and evaluation frequency matched. Use seed 42 initially. Record time per image and per epoch after warm-up. Recheck borderline timing on longer trials. Avoid extrapolating short setup-heavy timings as full-run evidence.
3. Run full four-epoch A and the strongest qualifying challenger on all fit images with comparable cache state. Include a second finalist if warranted. Repeat close comparisons with paired seeds when practical. Record uncertainty and thermal or resource issues. If no challenger qualifies, retain A and evaluate scoring-only changes. Report both first-run and warm-cache costs. Apply the 20% gate to matched end-to-end training, including validation and writes, without hiding cache creation differences. State which conditions meet the budget.
4. Prefer macro image average precision and small-defect recall at low false-positive rates, with localization AUPRO and per-category regressions as safeguards. Predeclare the ranking and tie-break rules before screening. Report pooled and macro results, sample counts and paired uncertainty where feasible. Treat tiny samples and low-FPR estimates cautiously. Compare checkpoints using the same development rule. Save minimum clean validation loss separately. Prefer the simpler faster candidate when gains are inconclusive.
5. Freeze the baseline and finalist configurations, checkpoint hashes, scoring rules, routing, calibration procedure and planned comparisons in a lock file before calibration. Check whether reserved data was previously consumed. Avoid repeated final-test access. After calibration, evaluate the predeclared models together once on the 2,478 reserved known test images. Do not tune, reselect or recalibrate from test results. Report any failure honestly and require fresh independent evidence for future revisions.

## Tests and deliverables

Extend the existing tests. Cover split isolation, deterministic sampling, weighting, mask geometry, padded gradients, mining cutoff and ties, two-head order, score aggregation, finite outputs, cache integrity, pause/resume equivalence, incompatible checkpoint rejection, threshold ranks, decision boundaries and evaluation leakage. Verify compact export parity on fixed development examples if exporting the selected model. Report any unsupported export explicitly.

Report image AUROC, average precision, F1-max as a descriptive curve statistic, recall at 1% FPR, pixel AUROC, pixel average precision, normalized region-weighted AUPRO at 0.30 and 0.05 FPR, and realized recall, false alarms, coverage and review rate at frozen thresholds where defined. Separate routed and detector-only results. Define small-defect strata before test access. Report critical-defect recall only where reliable labels exist. Mark undefined metrics as unavailable. Save representative paired heatmaps and failure examples. Separate proxy, real development and final-test evidence clearly.

Deliver working code, tests, a reproducible PowerShell runbook, versioned configs, per-run JSON/CSV results, checkpoints, plots, an experiment comparison table and a concise decision report. Update PROJECT_PROGRESS.md, LOCAL_TRAINING.md and LOCAL_BENCHMARKS.md while preserving historical results. Record exact commands to train, pause, resume, evaluate and reproduce the recommended setup. Explain which changes helped, which failed, measured accuracy and time differences against A, and which results remain uncertain. Preserve the baseline as a selectable fallback. Do not silently change production defaults.

If execution is interrupted, leave a durable status file with completed steps, running process details if applicable, remaining work and safe resume instructions. Never represent queued, estimated, simulated or partially completed experiments as measured full results.
