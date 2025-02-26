import torch
import torch.nn as nn
import torch.nn.functional as F

from architectures.base import ConvBNAct, DWSepConv, PillCountingModel


class PCNN(PillCountingModel):

    def __init__(self) -> None:
        super().__init__()
        # encoder: stride 2 -> 4 -> 8 -> 16
        self.stem = ConvBNAct(1, 16, kernel_size=3, stride=2)   # stride 2
        self.enc2 = DWSepConv(16, 28, stride=2)                 # stride 4  (skip)
        self.enc3 = DWSepConv(28, 44, stride=2)                 # stride 8  (skip)
        self.enc4 = DWSepConv(44, 64, stride=2)                 # stride 16 (bottleneck)

        # decoder: stride 16 -> 8 -> 4
        self.reduce = ConvBNAct(64, 32, kernel_size=1, stride=1)
        self.fuse8 = DWSepConv(32 + 44, 44, stride=1)
        self.fuse4 = DWSepConv(44 + 28, 32, stride=1)

        self.head = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
        )
        self.head_out = nn.Conv2d(32, 1, kernel_size=1)
        self.act = nn.ReLU()
        self._init_weights(self.head_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s2 = self.stem(x)
        s4 = self.enc2(s2)    # skip @ stride 4
        s8 = self.enc3(s4)    # skip @ stride 8
        s16 = self.enc4(s8)   # bottleneck @ stride 16

        b = self.reduce(s16)
        b = F.interpolate(b, size=s8.shape[-2:], mode="bilinear", align_corners=False)
        d8 = self.fuse8(torch.cat([b, s8], dim=1))

        d8 = F.interpolate(d8, size=s4.shape[-2:], mode="bilinear", align_corners=False)
        d4 = self.fuse4(torch.cat([d8, s4], dim=1))

        h = self.head(d4)
        return self.act(self.head_out(h))
