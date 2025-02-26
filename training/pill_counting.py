from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter

PEAK_MIN_VALUE = 1e-3  # floor so flat background doesn't count as "peaks"

# identity / h-flip / v-flip / both
TTA_FLIPS = (None, (-1,), (-2,), (-2, -1))

def count_pills_in_frame(density_map: np.ndarray) -> int:
    """for the training loss and main count_mae metric"""
    return int(round(float(density_map.sum())))


def find_peaks(density_map: np.ndarray, sigma: float, min_value: float = PEAK_MIN_VALUE) -> Tuple[int, np.ndarray]:
    smoothed = gaussian_filter(density_map, sigma=sigma)
    pool = max(3, int(round(2 * sigma)) | 1)
    peaks = (smoothed >= maximum_filter(smoothed, size=pool, mode="nearest")) & (smoothed > min_value)
    coords = np.argwhere(peaks)
    return len(coords), coords


@dataclass(frozen=True)
class DualCount:
    sum_count: int
    peak_count: int

    @property
    def disagrees(self) -> bool:
        return self.sum_count != self.peak_count

    def reconcile(self) -> int:
        return self.sum_count if not self.disagrees else round((self.sum_count + self.peak_count) / 2)


def dual_count(density_map: np.ndarray, sigma: float) -> DualCount:
    n_peaks, _ = find_peaks(density_map, sigma)
    return DualCount(count_pills_in_frame(density_map), n_peaks)


def confidence(density_map: np.ndarray, sigma: float, tta_maps: Optional[List[np.ndarray]] = None) -> float:
    n_peaks, coords = find_peaks(density_map, sigma)
    dc = DualCount(count_pills_in_frame(density_map), n_peaks)
    agreement = 1.0 / (1.0 + abs(dc.sum_count - dc.peak_count))

    r = max(1, int(round(sigma)))
    masses = [density_map[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1].sum() for y, x in coords]
    mass_score = float(np.mean([1.0 / (1.0 + abs(m - 1.0)) for m in masses])) if masses else 1.0

    tta_score = 1.0
    if tta_maps:
        sums = [count_pills_in_frame(m) for m in tta_maps]
        tta_score = 1.0 / (1.0 + (max(sums) - min(sums)))

    return agreement * mass_score * tta_score
