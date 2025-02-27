# Pilluminate Pill Counting Module (PCM)

This is the Pill Counting Module for the Pilluminate project. The main idea is to regress a density map from a single grayscale image, thereby enabling the counting of overlapping pills. 

This repository contains various models, training scripts, and an inference pipeline optimized for CPU. Real-world validation data is scarce (~300 labeled images), so training relies on a synthetic generator, with the real dataset held out for validation.

## Model architectures

- **m0**: Depthwise-separable stem with a dilated context stack (dilation 2, 4), fused using a shallow skip connection.
- **m1**: Features the same depthwise-separable design, but includes a deeper, three-stage dilated context stack (dilation 2, 3, 5) for a larger receptive field.
- **m2**: Small encoder-decoder architecture with skip fusion at each decoder stage (stride 16 bottleneck, upsampled back to stride 4).

<p align="center">
    <img src="docs/res/m2.png" alt="Banner" width="99%">
</p>

## Loss

The loss function combines three independently weighted terms into a single scalar, as using individual terms initially led to undesired behavior:

- **SSIM**: Windowed (7×7) structural-similarity term comparing the prediction against the ground truth. It scores local shape and peak agreement rather than raw magnitude, acting more as a regularizer than a core fidelity term.
- **Huber (smooth-L1)**: Main per-pixel fidelity term. It shapes the density map pointwise and carries the largest weight.
- **Count-L1**: Loss based on the absolute count error per image. It ignores the spatial distribution of the density and only verifies that the total count is correct (though its raw weight is relatively small).

## Counting & confidence

Counting is implemented using two methods to extract a count from a density map: summing the map, or finding peaks (by first applying Gaussian smoothing using the map's own sigma, acting as a matched filter).

Confidence = sum/peak agreement * local mass-per-blob * flip-TTA stability.

## Training

The training script is located at `training/train.py` and should be rather self-explanatory. Parameters and the training dataset can be specified via the CLI. Additionally, there is a small synthetic generator notebook provided in `data/synthetic/generate_dataset.ipynb`.

## Some results

Below are some of the synthetic samples used for training:

<p align="center">
    <img src="docs/res/i6_n3.png" alt="Banner" width="24%">
    <img src="docs/res/i16_n0.png" alt="Banner" width="24%">
    <img src="docs/res/i43_n4.png" alt="Banner" width="24%">
    <img src="docs/res/i61_n1.png" alt="Banner" width="24%">
</p>

Here are some inference examples from the real-world validation set, displaying the predicted density map and the reconciled count. The model is capable of counting overlapping pills and is robust to effects such as shadows or reflections from the packaging.

<p align="center">
    <img src="docs/res/07_66.png" alt="Banner" width="49%">
    <img src="docs/res/11_102.png" alt="Banner" width="49%">
    <img src="docs/res/29_269.png" alt="Banner" width="49%">
    <img src="docs/res/30_278_1.png" alt="Banner" width="49%">
</p>
