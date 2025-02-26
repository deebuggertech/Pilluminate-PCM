import logging
import os
import random
import sys
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from config import TARGET_HEIGHT, TARGET_WIDTH

logger = logging.getLogger(__name__)

PIXEL_MIN_F32: float = 0.0
PIXEL_MAX_F32: float = 255.0

FLIP_INDEX_OFFSET: int = 1


def resize_grayscale(image: np.ndarray) -> np.ndarray:
    if image.ndim != 2:
        raise ValueError(f"expected grayscale (HxW), got shape {image.shape}")
    return cv2.resize(image, (TARGET_WIDTH, TARGET_HEIGHT), interpolation=cv2.INTER_LINEAR)


def adjust_brightness(image: np.ndarray, factor: float) -> np.ndarray:
    return np.clip(image.astype(np.float32) * factor, PIXEL_MIN_F32, PIXEL_MAX_F32).astype(np.uint8)


def adjust_contrast(image: np.ndarray, factor: float) -> np.ndarray:
    img_f = image.astype(np.float32)
    mean = img_f.mean()
    return np.clip(mean + (img_f - mean) * factor, PIXEL_MIN_F32, PIXEL_MAX_F32).astype(np.uint8)


def horizontal_flip(image: np.ndarray) -> np.ndarray:
    return np.fliplr(image)


def vertical_flip(image: np.ndarray) -> np.ndarray:
    return np.flipud(image)


def flip_box_centers(
        centers: List[Tuple[float, float]],
        image_width: int,
        image_height: int,
        h_flip: bool,
        v_flip: bool,
) -> List[Tuple[float, float]]:
    result = []
    for x, y in centers:
        if h_flip:
            x = image_width - FLIP_INDEX_OFFSET - x
        if v_flip:
            y = image_height - FLIP_INDEX_OFFSET - y
        result.append((x, y))
    return result


def preprocess_image(
        image: np.ndarray,
        augment: bool = True,
        brightness_range: Tuple[float, float] = (0.6, 1.3),
        contrast_range: Tuple[float, float] = (0.8, 1.3),
        h_flip_prob: float = 0.5,
        v_flip_prob: float = 0.5,
        noise_std_max: float = 6.0,
        debug: bool = False,
        save_path: Optional[str] = None,
) -> Tuple[torch.Tensor, dict]:
    info = {
        "h_flip": False,
        "v_flip": False,
        "brightness": 1.0,
        "contrast": 1.0,
        "noise_std": 0.0,
        "debug_img": None,
    }

    img = resize_grayscale(image)

    if augment:
        b_factor = random.uniform(*brightness_range)
        info["brightness"] = b_factor
        img = adjust_brightness(img, b_factor)

        c_factor = random.uniform(*contrast_range)
        info["contrast"] = c_factor
        img = adjust_contrast(img, c_factor)

        if random.random() < h_flip_prob:
            img = horizontal_flip(img)
            info["h_flip"] = True

        if random.random() < v_flip_prob:
            img = vertical_flip(img)
            info["v_flip"] = True

        noise_std = random.uniform(PIXEL_MIN_F32, noise_std_max)
        if noise_std > PIXEL_MIN_F32:
            noise = np.random.normal(PIXEL_MIN_F32, noise_std, img.shape).astype(np.float32)
            img = np.clip(img.astype(np.float32) + noise, PIXEL_MIN_F32, PIXEL_MAX_F32).astype(np.uint8)
        info["noise_std"] = noise_std

    if debug:
        info["debug_img"] = img.copy()
        if save_path:
            os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
            cv2.imwrite(save_path, img)
            logger.info("debug image saved: %s", save_path)

    tensor = torch.from_numpy(img.astype(np.float32) / PIXEL_MAX_F32).unsqueeze(0)
    return tensor, info


if __name__ == "__main__":
    import argparse
    import matplotlib.pyplot as plt

    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser(description="visual debug for preprocessing pipeline")
    parser.add_argument("--image", default=None)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--out", default="sample-preprocessed.png")
    args = parser.parse_args()

    if args.image:
        src = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
        if src is None:
            raise SystemExit(f"could not load: {args.image}")
    else:
        src = np.tile(np.linspace(30, 220, TARGET_WIDTH, dtype=np.uint8), (TARGET_HEIGHT, 1))
        print("no image provided, using synthetic gradient")

    cols = 4
    rows = (args.n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 3))
    axes = np.array(axes).flatten()

    for i in range(args.n):
        _, info = preprocess_image(src, augment=True, debug=True)
        axes[i].imshow(info["debug_img"], cmap="gray", vmin=0, vmax=255)
        axes[i].set_title(
            f"b={info['brightness']:.2f} c={info['contrast']:.2f}\n"
            f"hflip={info['h_flip']} vflip={info['v_flip']}\nnoise={info['noise_std']:.1f}",
            fontsize=10, pad=12,
        )
        axes[i].axis("off")
    for ax in axes[args.n:]:
        ax.axis("off")

    plt.suptitle(f"preprocessing — {args.n} augmented samples", fontsize=14)
    plt.tight_layout(h_pad=4.0, w_pad=2.0, rect=[0, 0, 1, 0.95])
    plt.savefig(args.out, dpi=120)
    print(f"saved: {args.out}")
