import base64
import io
import os
from typing import Dict, List, Optional, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from training.losses import DensityMapLoss
from training.pill_counting import TTA_FLIPS, confidence as pill_confidence, count_pills_in_frame, dual_count

matplotlib.use("Agg")


def _tta_maps(model: nn.Module, img: torch.Tensor, device: torch.device) -> List[np.ndarray]:
    with torch.no_grad():
        maps = []
        for dims in TTA_FLIPS:
            view = img if dims is None else torch.flip(img, dims)
            pred = model(view.unsqueeze(0).to(device))
            pred = pred if dims is None else torch.flip(pred, dims)
            maps.append(pred.squeeze(0).squeeze(0).cpu().numpy())
        return maps

def prediction_confidence(model: nn.Module, img: torch.Tensor, device: torch.device, sigma: float) -> float:
    """TTA-agreement confidence score"""
    maps = _tta_maps(model, img, device)
    return pill_confidence(maps[0], sigma, tta_maps=maps)

def evenly_spaced_indices(n_total: int, k: int) -> List[int]:
    if n_total <= 0:
        return []
    k = min(k, n_total)
    return sorted(set(int(round(i)) for i in np.linspace(0, n_total - 1, k)))


def fig_to_base64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def render_density_figure(img_np, pred_np, gt_np=None, title=None, sigma=1.0,
                           loss_components: Optional[Dict[str, float]] = None,
                           confidence_score: Optional[float] = None,
                           save_path: Optional[str] = None):
    n_panels = 3 if gt_np is not None else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(5 * n_panels, 4))

    axes[0].imshow(img_np, cmap="gray")
    axes[0].set_title("input")
    axes[0].axis("off")

    vmax = max(float(pred_np.max()), float(gt_np.max()) if gt_np is not None else 0.0, 1e-6)

    ax_pred = axes[-1]
    if gt_np is not None:
        im_gt = axes[1].imshow(gt_np, cmap="hot", vmin=0, vmax=vmax)
        axes[1].set_title(f"gt  (≈{count_pills_in_frame(gt_np)})")
        axes[1].axis("off")
        plt.colorbar(im_gt, ax=axes[1], fraction=0.046, pad=0.04)

    dc = dual_count(pred_np, sigma)  # evaluation-time readout, not used in training
    pred_title = f"pred  (sum={dc.sum_count} peak={dc.peak_count}"
    pred_title += ")" if not dc.disagrees else "  [DISAGREE])"

    im_pred = ax_pred.imshow(pred_np, cmap="hot", vmin=0, vmax=vmax)
    ax_pred.set_title(pred_title)
    ax_pred.axis("off")
    plt.colorbar(im_pred, ax=ax_pred, fraction=0.046, pad=0.04)

    if title:
        fig.suptitle(title, fontsize=11)

    entries = [(name, float(value)) for name, value in (loss_components or {}).items()]
    if confidence_score is not None:
        entries.append(("confidence", confidence_score))

    if entries:
        row_height = 0.045
        plt.tight_layout(rect=(0, row_height * len(entries) + 0.02, 1, 1))
        for i, (name, value) in enumerate(entries):
            y = 0.02 + row_height * (len(entries) - 1 - i)
            fig.text(0.5, y, f"{name}: {value:.4f}", fontsize=8, ha="center", va="bottom")
    else:
        plt.tight_layout()

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=120)
        plt.close(fig)
        return None
    return fig


class SamplePreviewSet:
    def __init__(self, dataset, samples: List[Tuple[str, int, str]]):
        self.dataset = dataset
        self.samples = samples

    def render(self, model: nn.Module, criterion: DensityMapLoss, device: torch.device,
               sigma: float) -> List[Tuple[str, "plt.Figure"]]:
        model.eval()
        figures = []
        with torch.no_grad():
            for group, idx, file_name in self.samples:
                img, gt = self.dataset[idx]
                pred = model(img.unsqueeze(0).to(device))
                _, components = criterion.compute(pred, gt.unsqueeze(0).to(device))
                loss_values = {name: float(value.item()) for name, value in components.items()}

                img_np = img.squeeze(0).numpy()
                gt_np = gt.squeeze(0).numpy()
                pred_np = pred.squeeze(0).squeeze(0).cpu().numpy()
                conf = prediction_confidence(model, img, device, sigma)

                stem = os.path.splitext(os.path.basename(file_name))[0]
                fig = render_density_figure(img_np, pred_np, gt_np=gt_np, title=file_name, sigma=sigma,
                                             loss_components=loss_values, confidence_score=conf)
                figures.append((f"Preview/{group}/{stem}", fig))
        return figures