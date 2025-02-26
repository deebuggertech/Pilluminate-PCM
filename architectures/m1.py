import torch
import torch.nn as nn

from architectures.base import DWSepConv, PillCountingModel


class PCNN(PillCountingModel):
    def __init__(self) -> None:
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(1, 14, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(14),
            nn.ReLU6(inplace=True),
        )
        self.enc2 = DWSepConv(14, 22, kernel_size=3, stride=2)  # stride 4 (skip source)

        self.context1 = DWSepConv(22, 32, kernel_size=3, dilation=2)
        self.context2 = DWSepConv(32, 32, kernel_size=3, dilation=3)
        self.context3 = DWSepConv(32, 32, kernel_size=3, dilation=5)
        self.drop = nn.Dropout2d(p=0.1)

        # skip (22) + context (32) = 54 channels
        self.head = nn.Sequential(
            nn.Conv2d(54, 26, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(26),
            nn.ReLU6(inplace=True),
        )
        self.head_out = nn.Conv2d(26, 1, kernel_size=1)
        self.act = nn.ReLU()
        self._init_weights(self.head_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m = self.stem(x)
        skip = self.enc2(m)

        c = self.context3(self.context2(self.context1(skip)))
        c = self.drop(c)

        h = self.head(torch.cat([c, skip], dim=1))
        return self.act(self.head_out(h))
