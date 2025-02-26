from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DensityMapLoss(nn.Module):
    def __init__(
        self,
        ssim_weight: float = 5.0,
        huber_weight: float = 20.0,
        count_weight: float = 0.5,
        window_size: int = 7,
        huber_beta: float = 0.01,
    ) -> None:
        super().__init__()
        self.ssim_weight  = ssim_weight
        self.huber_weight = huber_weight
        self.count_weight = count_weight
        self.window_size  = window_size
        self.huber_beta   = huber_beta

    @staticmethod
    def _ssim(pred: torch.Tensor, gt: torch.Tensor, window_size: int) -> torch.Tensor:
        L  = 1.0
        C1 = (0.01 * L) ** 2
        C2 = (0.03 * L) ** 2
        pad = window_size // 2

        mu_p = F.avg_pool2d(pred, window_size, stride=1, padding=pad)
        mu_g = F.avg_pool2d(gt,   window_size, stride=1, padding=pad)

        sig_p  = (F.avg_pool2d(pred * pred, window_size, stride=1, padding=pad) - mu_p * mu_p).clamp(min=0)
        sig_g  = (F.avg_pool2d(gt   * gt,   window_size, stride=1, padding=pad) - mu_g * mu_g).clamp(min=0)
        sig_pg =  F.avg_pool2d(pred * gt,   window_size, stride=1, padding=pad) - mu_p * mu_g

        ssim_map = (
            (2 * mu_p * mu_g + C1) * (2 * sig_pg + C2)
        ) / (
            (mu_p ** 2 + mu_g ** 2 + C1) * (sig_p + sig_g + C2)
        )
        return 1.0 - ssim_map.mean()

    def compute(self, pred: torch.Tensor, gt: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        ssim_loss  = self._ssim(pred, gt, self.window_size)
        huber_loss = F.smooth_l1_loss(pred, gt, beta=self.huber_beta)

        pred_count = pred.sum(dim=[1, 2, 3])
        gt_count   = gt.sum(dim=[1, 2, 3])
        count_loss = F.l1_loss(pred_count, gt_count)

        components = {
            "ssim":  self.ssim_weight  * ssim_loss,
            "huber": self.huber_weight * huber_loss,
            "count": self.count_weight * count_loss,
        }
        total = components["ssim"] + components["huber"] + components["count"]
        return total, components

    def forward(self, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        total, _ = self.compute(pred, gt)
        return total
