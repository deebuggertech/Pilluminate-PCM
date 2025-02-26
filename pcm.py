"""
Pilluminate Pill Counting Module (PCM) - public API.

Meant to be used as a drop-in: clone/submodule this repo into another project,
put its root on sys.path (or just run from here), and `import pcm`. Assumes the
checkpoint referenced by config/config.json is already on disk at the configured
path - nothing here downloads or fetches weights.

    import pcm

    result = pcm.count_pills(image)         # one-off call, lazy shared model
    print(result.count, result.confidence)

    counter = pcm.PillCounter()             # explicit control over arch/checkpoint/device
    result = counter.predict(image)

    with pcm.service() as svc:              # high-throughput batching queue
        result = await svc.predict(image)
        results = await svc.predict_batch(images)
"""
import os
import sys
from typing import Optional

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from inference.inference import PillCounter, PillCountingService, PillCountResult

__all__ = ["PillCounter", "PillCountingService", "PillCountResult", "count_pills", "service"]

_default_counter: Optional[PillCounter] = None


def count_pills(image: np.ndarray, tta: bool = True) -> PillCountResult:
    """One-off count against a lazily-created, shared default PillCounter.

    For more than the occasional call - anything with real throughput needs -
    use `service()` instead, so jobs share one batching queue.
    """
    global _default_counter
    if _default_counter is None:
        _default_counter = PillCounter()
    return _default_counter.predict(image, tta=tta)


def service(**kwargs) -> PillCountingService:
    """Start a PillCountingService (async, batched, CPU-parallel). See its
    docstring in inference/inference.py for the batching/threading design."""
    return PillCountingService(**kwargs)
