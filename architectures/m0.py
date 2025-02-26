import torch
import torch.nn as nn
import torch.nn.functional as F

from architectures.base import DWSepConv, PillCountingModel


class PCNN(PillCountingModel):
    def __init__(self) -> None:
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU6(inplace=True),
        )
        self.enc2 = DWSepConv(16, 24, kernel_size=3, stride=2)
        self.context1 = DWSepConv(24, 32, kernel_size=3, dilation=2)
        self.context2 = DWSepConv(32, 32, kernel_size=3, dilation=4)
        self.drop = nn.Dropout2d(p=0.1)
        # skip (16) + context (32) = 48 channels
        self.head = nn.Sequential(
            nn.Conv2d(48, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU6(inplace=True),
        )
        self.head_out = nn.Conv2d(24, 1, kernel_size=1)
        self.act = nn.ReLU()
        self._init_weights(self.head_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m = self.stem(x)
        b = self.enc2(m)
        c = self.context2(self.context1(b))
        c = self.drop(c)
        skip = F.interpolate(m, size=(c.shape[2], c.shape[3]), mode='nearest')
        h = self.head(torch.cat([c, skip], dim=1))
        return self.act(self.head_out(h))