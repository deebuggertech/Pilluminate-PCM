import json
import logging
import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from torch.utils.data import Dataset

from config import OUTPUT_SCALE, TARGET_HEIGHT, TARGET_WIDTH
from training.data.preprocessing import flip_box_centers, preprocess_image

logger = logging.getLogger(__name__)

MIN_SIGMA_LOWRES: float = 1.0

def resolve_image_path(root: str, file_name: str) -> Optional[str]:
    path = os.path.join(root, file_name)
    return path if os.path.isfile(path) else None


def create_density_map(
    image_shape: Tuple[int, int],
    box_centers: list,
    sigma: float,
) -> np.ndarray:
    H, W = image_shape
    density = np.zeros((H, W), dtype=np.float32)

    for x, y in box_centers:
        xi, yi = int(round(x)), int(round(y))
        if 0 <= xi < W and 0 <= yi < H:
            point_map = np.zeros((H, W), dtype=np.float32)
            point_map[yi, xi] = 1.0
            blob = gaussian_filter(point_map, sigma=sigma)
            blob_sum = blob.sum()
            if blob_sum > 0:
                blob /= blob_sum
            density += blob
        else:
            logger.debug("box center (%d, %d) out of bounds (%dx%d), skipped", xi, yi, W, H)

    return density


class PillDensityDataset(Dataset):

    def __init__(
        self,
        coco_dataset_dir: str,
        augment: bool = True,
        density_sigma: float = 1.0,
        debug_preprocess: bool = False,
        debug_save_dir: Optional[str] = None,
    ) -> None:
        self.root = coco_dataset_dir
        self.augment = augment
        self.density_sigma = density_sigma
        self.debug_preprocess = debug_preprocess
        self.debug_save_dir = debug_save_dir

        requested_sigma_lowres = density_sigma / OUTPUT_SCALE
        if requested_sigma_lowres < MIN_SIGMA_LOWRES:
            logger.warning(
                "sigma=%.4g -> %.4g px at output stride %d, which is below the "
                "internal floor of %.4g; the floor will be applied instead, so "
                "--sigma has no effect until it exceeds %.4g",
                density_sigma, requested_sigma_lowres, OUTPUT_SCALE,
                MIN_SIGMA_LOWRES, MIN_SIGMA_LOWRES * OUTPUT_SCALE,
            )
        self.sigma_lowres = max(MIN_SIGMA_LOWRES, requested_sigma_lowres)

        ann_path = os.path.join(coco_dataset_dir, "coco.json")
        if not os.path.exists(ann_path):
            raise FileNotFoundError(f"annotation file not found: {ann_path}")

        with open(ann_path) as f:
            coco = json.load(f)

        all_images = {img["id"]: img for img in coco["images"]}
        self._annotations: Dict[int, list] = {img_id: [] for img_id in all_images}
        for ann in coco.get("annotations", []):
            img_id = ann["image_id"]
            if img_id in self._annotations:
                self._annotations[img_id].append(ann)

        self._images: Dict[int, dict] = {}
        self._image_paths: Dict[int, str] = {}
        missing = 0
        for img_id, meta in all_images.items():
            path = resolve_image_path(coco_dataset_dir, meta["file_name"])
            if path is None:
                missing += 1
                continue
            self._images[img_id] = meta
            self._image_paths[img_id] = path

        self._ids: List[int] = sorted(self._images.keys())

        total = len(all_images)
        if missing:
            pct = 100.0 * missing / total if total else 0.0
            print(
                f"[PillDensityDataset] {coco_dataset_dir}: {missing}/{total} "
                f"images ({pct:.1f}%) referenced in coco.json were not found on "
                f"disk and will be skipped."
            )

        logger.info(
            "dataset: %d images from '%s' (augment=%s)",
            len(self._ids), coco_dataset_dir, augment,
        )

    def __len__(self) -> int:
        return len(self._ids)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_id = self._ids[idx]
        img_path = self._image_paths[img_id]

        raw = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if raw is None:
            logger.warning("image failed to decode, skipping at runtime: %s", img_path)
            fallback_idx = (idx + 1) % len(self._ids)
            if fallback_idx == idx:
                raise RuntimeError(f"no decodable images left in dataset: {self.root}")
            return self.__getitem__(fallback_idx)

        orig_H, orig_W = raw.shape
        scale_x = TARGET_WIDTH / orig_W
        scale_y = TARGET_HEIGHT / orig_H

        box_centers = []
        for ann in self._annotations[img_id]:
            x, y, w, h = ann["bbox"]
            cx = (x + w / 2) * scale_x
            cy = (y + h / 2) * scale_y
            box_centers.append((cx, cy))

        debug_save_path = None
        if self.debug_preprocess and self.debug_save_dir:
            debug_save_path = os.path.join(self.debug_save_dir, f"{img_id}_preprocessed.png")

        image_tensor, aug_info = preprocess_image(
            raw,
            augment=self.augment,
            debug=self.debug_preprocess,
            save_path=debug_save_path,
        )

        box_centers = flip_box_centers(
            box_centers,
            TARGET_WIDTH,
            TARGET_HEIGHT,
            h_flip=aug_info["h_flip"],
            v_flip=aug_info["v_flip"],
        )

        map_H = TARGET_HEIGHT // OUTPUT_SCALE
        map_W = TARGET_WIDTH // OUTPUT_SCALE

        centers_lowres = [(cx / OUTPUT_SCALE, cy / OUTPUT_SCALE) for cx, cy in box_centers]

        density = create_density_map((map_H, map_W), centers_lowres, sigma=self.sigma_lowres)
        density_tensor = torch.from_numpy(density).unsqueeze(0)

        return image_tensor, density_tensor

    def file_name_for(self, dataset_index: int) -> str:
        img_id = self._ids[dataset_index]
        return self._images[img_id]["file_name"]
