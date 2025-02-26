import asyncio
import logging
import os
import queue
import sys
import threading
import time
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from config import INFERENCE_CONFIG, OUTPUT_SCALE
from training.data.preprocessing import preprocess_image
from training.models import build_model, default_device, load_checkpoint
from training.pill_counting import TTA_FLIPS, confidence as confidence_score, dual_count

logger = logging.getLogger(__name__)

# x86-only (SSE3+), but free and harmless elsewhere; catches denormals that arise
# dynamically in activations, on top of the weight sanitizing in load_checkpoint
# (which is what actually matters on ARM/Raspberry Pi).
torch.set_flush_denormal(True)


@dataclass
class PillCountResult:
    count: int
    sum_count: int
    peak_count: int
    disagrees: bool
    confidence: float
    density_map: np.ndarray


def _resolve(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(_REPO_ROOT, path)


class PillCounter:

    def __init__(
        self,
        model_arch: Optional[str] = None,
        weights_path: Optional[str] = None,
        density_sigma: Optional[float] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        model_arch = model_arch or INFERENCE_CONFIG["model_arch"]
        weights_path = _resolve(weights_path or INFERENCE_CONFIG["weights_path"])
        density_sigma = density_sigma if density_sigma is not None else INFERENCE_CONFIG["density_sigma"]
        self.sigma_lowres = max(1.0, density_sigma / OUTPUT_SCALE)

        self.device = device or default_device()
        self.model = build_model(model_arch).to(self.device)
        load_checkpoint(self.model, weights_path, self.device)
        self.model.eval()
        logger.info("%s (%s params) loaded from %s onto %s",
                    model_arch, f"{self.model.count_parameters():,}", weights_path, self.device)

    def predict(self, image: np.ndarray, tta: bool = True) -> PillCountResult:
        return self.predict_many([(image, tta)])[0]

    def predict_many(
        self,
        jobs: List[Tuple[np.ndarray, bool]],
        executor: Optional[Executor] = None,
        shards: int = 1,
    ) -> List[PillCountResult]:
        """Run a list of (image, use_tta) jobs as one batched forward pass.

        With `executor` given, preprocessing, the forward pass (split into `shards`
        chunks), and postprocessing all fan out across it — each job/chunk is an
        independent, thread-safe unit of work (the model is only read from, never
        mutated, in eval mode). Passing no executor keeps the original fully
        sequential path, used for one-off/direct calls where spinning up a pool
        isn't worth it.
        """
        mapper = executor.map if executor is not None else map

        views_per_job = []
        tensors: List[torch.Tensor] = []
        for views, job_tensors in mapper(self._prepare_views, jobs):
            views_per_job.append(views)
            tensors.extend(job_tensors)

        batch = torch.stack(tensors).to(self.device)
        preds = self._forward(batch, executor, shards)

        offsets = []
        offset = 0
        for views in views_per_job:
            offsets.append(offset)
            offset += len(views)

        def finish(args: Tuple[int, Tuple]) -> PillCountResult:
            job_offset, views = args
            maps = [
                (preds[job_offset + i] if dims is None else torch.flip(preds[job_offset + i], dims)
                 ).squeeze(0).cpu().numpy()
                for i, dims in enumerate(views)
            ]
            density_map = maps[0]
            dc = dual_count(density_map, self.sigma_lowres)
            conf = confidence_score(density_map, self.sigma_lowres, tta_maps=maps if len(maps) > 1 else None)
            return PillCountResult(
                count=dc.reconcile(), sum_count=dc.sum_count, peak_count=dc.peak_count,
                disagrees=dc.disagrees, confidence=conf, density_map=density_map,
            )

        return list(mapper(finish, zip(offsets, views_per_job)))

    def _prepare_views(self, job: Tuple[np.ndarray, bool]) -> Tuple[Tuple[Optional[Tuple[int, ...]], ...], List[torch.Tensor]]:
        image, tta = job
        tensor, _ = preprocess_image(image, augment=False)
        views = TTA_FLIPS if tta else TTA_FLIPS[:1]
        return views, [tensor if dims is None else torch.flip(tensor, dims) for dims in views]

    def _forward(self, batch: torch.Tensor, executor: Optional[Executor], shards: int) -> torch.Tensor:
        if executor is None or shards <= 1 or batch.shape[0] <= 1:
            with torch.no_grad():
                return self.model(batch)

        # autograd's grad-enabled flag is thread-local, so torch.no_grad() around the
        # dispatch call would NOT apply inside the worker threads - it has to be set
        # inside each chunk's own task.
        def run_chunk(chunk: torch.Tensor) -> torch.Tensor:
            with torch.no_grad():
                return self.model(chunk)

        chunks = torch.chunk(batch, min(shards, batch.shape[0]))
        return torch.cat(list(executor.map(run_chunk, chunks)))


@dataclass
class _Job:
    image: np.ndarray
    tta: bool
    future: "Future[PillCountResult]"


class PillCountingService:
    """Async batching front-end for PillCounter, tuned for CPU throughput.

    A collector thread pulls queued jobs into adaptively-sized micro-batches
    (up to `max_batch`, or whenever `max_wait_s` elapses since the first job in
    the batch), then hands the whole micro-batch to `worker_pool` threads for
    preprocessing and a sharded forward pass.

    Sharding a batch across single-threaded forward passes beats PyTorch's own
    intra-op multithreading for a model this small - synchronization overhead
    dominates when there's this little compute per op, so `torch.set_num_threads(1)`
    plus N independent single-threaded workers (each running genuinely in parallel,
    since PyTorch releases the GIL during the native op) measured ~2x the
    throughput of one multithreaded call on the same hardware. This only touches
    process-global torch state once a service actually starts - direct PillCounter
    use (e.g. the CLI below) is unaffected.
    """

    def __init__(
        self,
        counter: Optional[PillCounter] = None,
        max_batch: int = 64,
        max_wait_s: float = 0.005,
        num_workers: Optional[int] = None,
    ) -> None:
        self.counter = counter or PillCounter()
        self.max_batch = max_batch
        self.max_wait_s = max_wait_s
        self.num_workers = num_workers or max(1, os.cpu_count() or 1)
        torch.set_num_threads(1)
        self._pool = ThreadPoolExecutor(max_workers=self.num_workers, thread_name_prefix="pcm-worker")
        self._queue: "queue.Queue[_Job]" = queue.Queue()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="pcm-collector", daemon=True)
        self._thread.start()

    def submit(self, image: np.ndarray, tta: bool = True) -> "Future[PillCountResult]":
        job = _Job(image, tta, Future())
        self._queue.put(job)
        return job.future

    async def predict(self, image: np.ndarray, tta: bool = True) -> PillCountResult:
        return await asyncio.wrap_future(self.submit(image, tta))

    async def predict_batch(self, images: List[np.ndarray], tta: bool = True) -> List[PillCountResult]:
        """Submit a batch of images together; they still merge into the shared
        micro-batching queue with everyone else's jobs, so back-to-back
        predict_batch() calls from multiple callers coalesce efficiently."""
        return list(await asyncio.gather(*(self.predict(image, tta) for image in images)))

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                batch = [self._queue.get(timeout=0.5)]
            except queue.Empty:
                continue
            deadline = time.monotonic() + self.max_wait_s
            while len(batch) < self.max_batch:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    batch.append(self._queue.get(timeout=remaining))
                except queue.Empty:
                    break
            self._run_batch(batch)

    def _run_batch(self, jobs: List[_Job]) -> None:
        try:
            results = self.counter.predict_many(
                [(job.image, job.tta) for job in jobs],
                executor=self._pool,
                shards=self.num_workers,
            )
        except Exception as exc:
            for job in jobs:
                job.future.set_exception(exc)
            return
        for job, result in zip(jobs, results):
            job.future.set_result(result)

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        self._thread.join(timeout)
        self._pool.shutdown(wait=True)

    def __enter__(self) -> "PillCountingService":
        return self

    def __exit__(self, *exc_info) -> None:
        self.stop()


if __name__ == "__main__":
    import argparse
    import cv2

    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser(description="count pills in a single image")
    parser.add_argument("image", help="path to a grayscale (or convertible) image")
    parser.add_argument("--model", dest="model_arch", default=None)
    parser.add_argument("--weights", dest="weights_path", default=None)
    parser.add_argument("--sigma", dest="density_sigma", type=float, default=None)
    parser.add_argument("--no-tta", dest="tta", action="store_false", default=True)
    args = parser.parse_args()

    img = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise SystemExit(f"could not read image: {args.image}")

    counter = PillCounter(args.model_arch, args.weights_path, args.density_sigma)
    result = counter.predict(img, tta=args.tta)
    print(f"count: {result.count}  (sum={result.sum_count} peak={result.peak_count}"
          f"{' DISAGREE' if result.disagrees else ''})  confidence={result.confidence:.3f}")
