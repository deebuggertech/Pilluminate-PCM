# Pilluminate Pill Counting Module (PCM)

The Pill Counting Module for the Pilluminate project. Instead of classical CV counting, it regresses a pill density map from a single grayscale image — this holds up under overlapping pills, a hard requirement here that blob/contour counting fails badly on in our tests.

Constraints driving the design:
- Real-world validation data is scarce (~300 labeled images), so training relies on a synthetic generator with the real set held out for validation.
- Input is single-channel (grayscale) by design.
- Inference targets embedded devices with no GPU or an edge GPU, so models stay low-latency and low-parameter.

Each prediction comes with a confidence score (see Counting below); there's no broader out-of-distribution detection yet. (TODO)

## Model architectures

All three architectures here are lightweight density-map regressors: single-channel image in, downscaled density map out. Built for edge devices, they lean heavily on depthwise-separable convolutions. At the tested config, the density map sits at 1/4 the input resolution.

- **`m0`**: depthwise-separable stem with a dilated context stack (dilation 2, 4), fused with a shallow skip connection.
- **`m1`**: same depthwise-separable design, but with a deeper, three-stage dilated context stack (dilation 2, 3, 5) for a larger receptive field.
- **`m2`**: a small encoder-decoder with skip fusion at each decoder stage (stride 16 bottleneck, upsampled back to stride 4).

Roughly in order of capacity and cost — `m2`'s encoder-decoder is the most expressive of the three, but also the priciest.

## Loss

Combines three independently weighted terms into one scalar:

- **SSIM**: a windowed (7×7) structural-similarity term on `pred` vs `gt`. Scores local shape/peak agreement rather than raw magnitude, so it acts more as a regularizer than a core fidelity term.
- **Huber (smooth-L1, `beta=0.01`)**: the main per-pixel fidelity term; quadratic below `beta`, linear above it. This is what shapes the density map pointwise and carries the largest weight.
- **Count-L1**:  `|sum(pred) - sum(gt)|` per image. A global term that ignores *where* the density sits and only checks that the total (the actual pill count) is right — directly aligned with the deployment metric even though its raw weight is small.

Expected dynamics: early on (near-zero output init) per-pixel error is small but count error is large, so count dominates first; as the map fills in, Huber/SSIM take over. Known gap: no foreground/background reweighting, so plain mean-reduced Huber underweights the (sparse) pill pixels relative to background.

## Counting & confidence

Two ways to read a count off a density map (`training/pill_counting.py`): sum the map, or find peaks (Gaussian-smoothed with the map's own sigma first, i.e. a matched filter). `DualCount.reconcile()` blends the two when they disagree — a plain average, not a learned arbitration. The training loss/metric only uses the sum; peaks and confidence are eval-time extras, logged as `count_mae_reconciled` / shown under the TensorBoard previews. Confidence = sum/peak agreement × local mass-per-blob (should be ~1, see `create_density_map`) × flip-TTA stability.

## Datasets

Training uses a synthetically generated dataset (generator: `data/synthetic/generate_dataset.ipynb`, config in `data/synthetic/<N>/config.json`) — deliberately simple, since real data is what it's validated against anyway. A small, manually labeled real dataset (~300 images, `data/observed/`) is used for validation and held-out evaluation.

## Training & results

Run training via `training/train.py`. Progress is tracked live in TensorBoard, with per-run reports and checkpoints written under `runs/`. The values our architecture/hyperparameter search settled on are now the CLI defaults.

## Inference

`inference/inference.py` wraps a loaded model in `PillCounter` (single calls) and `PillCountingService` (an async, queue-based batching layer — submit images, get a `Future`/awaitable back, results arrive once a micro-batch fills or a short timeout elapses). Two things made the biggest difference for CPU throughput, the target being fast enough on a Raspberry Pi:
