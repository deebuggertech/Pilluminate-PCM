import logging
import os
from datetime import datetime
from typing import Callable, Dict, List

import torch
import torch.nn as nn

from architectures.m0 import PCNN as m0PCNN
from architectures.m1 import PCNN as m1PCNN
from architectures.m2 import PCNN as m2PCNN

logger = logging.getLogger(__name__)

MODEL_REGISTRY: Dict[str, Callable[[], nn.Module]] = {
    "m0": m0PCNN,
    "m1": m1PCNN,
    "m2": m2PCNN,
}


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def available_model_names() -> List[str]:
    return list(MODEL_REGISTRY.keys())


def build_model(model_name: str) -> nn.Module:
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"unknown model '{model_name}'")
    return MODEL_REGISTRY[model_name]()


def save_checkpoint(run_dir: str, model: nn.Module, epoch: int, val_loss: float) -> str:
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    name = f"model_epoch{epoch:03d}_valloss{val_loss:.6f}_{datetime.now():%Y%m%d-%H%M%S}.pth"
    path = os.path.join(ckpt_dir, name)
    torch.save(model.state_dict(), path)
    logger.info("checkpoint saved: %s", path)
    return path


# Smallest positive normal float32; a converged net's near-dead channels can decay
# below this into subnormal range, where CPU float arithmetic runs ~10x slower
# (confirmed on this project's checkpoints - see training/models.py history).
# Flushing them to exact zero on load is a no-op for accuracy but removes the
# slowdown on every CPU, unlike torch.set_flush_denormal() which only covers x86.
_SUBNORMAL_F32_FLOOR = 1.1754944e-38


def load_checkpoint(model: nn.Module, weights_file: str, device: torch.device) -> None:
    if not os.path.isfile(weights_file):
        raise FileNotFoundError(f"checkpoint not found: {weights_file}")
    state = torch.load(weights_file, map_location=device)
    for tensor in state.values():
        if torch.is_floating_point(tensor):
            tensor[tensor.abs() < _SUBNORMAL_F32_FLOOR] = 0.0
    model.load_state_dict(state)
    logger.info("loaded checkpoint: %s", weights_file)
