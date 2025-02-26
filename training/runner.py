"""Training orchestration: dataset split, epoch loop, checkpointing, TensorBoard/report
exports. `TrainingConfig` is what `cli.py` builds from argv and hands to `train()`."""
import logging
import os
import random
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from training.dashboard import TensorboardLogger, render_report
from training.data.coco_dataset import PillDensityDataset
from training.losses import DensityMapLoss
from training.models import build_model, default_device, load_checkpoint, save_checkpoint
from training.pill_counting import count_pills_in_frame, dual_count
from training.visualization import (
    SamplePreviewSet, evenly_spaced_indices, fig_to_base64, prediction_confidence, render_density_figure,
)

logger = logging.getLogger(__name__)

PREVIEW_EVERY_EPOCHS = 5
LOSS_TERMS = ("ssim", "huber", "count")
NUM_WORKERS = os.cpu_count() or 1


def _seed_worker(_id: int) -> None:
    seed = torch.initial_seed() % 2**32  # else every worker draws identical augmentation
    np.random.seed(seed)
    random.seed(seed)


def default_run_dir(model_name: str) -> str:
    return os.path.join("runs", f"{model_name}_{datetime.now():%Y%m%d-%H%M%S}")


@dataclass
class TrainingConfig:
    coco_dataset_dir: str
    output_dir: str
    model_name: str
    resume_weights_file: Optional[str]
    num_epochs: int
    batch_size: int
    lr: float
    val_fraction: float
    density_sigma: float
    ssim_weight: float
    huber_weight: float
    count_weight: float
    debug_preprocess: bool
    tensorboard: bool
    eval_training_count: int
    eval_holdout_count: int
    eval_external_dir: Optional[str]
    eval_external_count: int

    def as_report_dict(self) -> dict:
        keys = ("batch_size", "lr", "density_sigma", "ssim_weight", "huber_weight", "count_weight")
        return {k: getattr(self, k) for k in keys}


def _split_train_val(n: int, val_fraction: float, seed: int = 42):
    n_val = max(1, int(n * val_fraction))
    if n - n_val < 1:
        raise ValueError(f"dataset too small: {n} samples")
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()
    return perm[:n - n_val], perm[n - n_val:]


def _loader(dataset, indices, batch_size: int, shuffle: bool, device: torch.device) -> DataLoader:
    return DataLoader(
        Subset(dataset, indices), batch_size=batch_size, shuffle=shuffle,
        num_workers=NUM_WORKERS, worker_init_fn=_seed_worker if NUM_WORKERS else None,
        persistent_workers=NUM_WORKERS > 0, pin_memory=(device.type == "cuda"),
    )


def run_epoch(model, loader, criterion: DensityMapLoss, optimizer, device, epoch: int, mode: str, sigma: float) -> dict:
    is_train = mode == "train"
    model.train(is_train)
    totals = {"loss": 0.0, "count_mae": 0.0, "count_mae_reconciled": 0.0, "disagree_rate": 0.0, "grad_norm": 0.0}
    totals.update({f"loss_{t}": 0.0 for t in LOSS_TERMS})
    n_batches = len(loader)
    log_every = max(1, n_batches // 10)

    with (torch.enable_grad if is_train else torch.no_grad)():
        for i, (images, density_maps) in enumerate(loader):
            images, density_maps = images.to(device), density_maps.to(device)
            if is_train:
                optimizer.zero_grad()

            preds = model(images)
            loss, components = criterion.compute(preds, density_maps)

            if is_train:
                loss.backward()
                totals["grad_norm"] += torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0).item()
                optimizer.step()

            totals["loss"] += loss.item()
            for t in LOSS_TERMS:
                totals[f"loss_{t}"] += components[t].item()

            pred_np = preds.detach().cpu().numpy()
            gt_np = density_maps.detach().cpu().numpy()
            gt_counts = [count_pills_in_frame(gt_np[b, 0]) for b in range(pred_np.shape[0])]
            duals = [dual_count(pred_np[b, 0], sigma) for b in range(pred_np.shape[0])]

            totals["count_mae"] += float(np.mean([abs(d.sum_count - g) for d, g in zip(duals, gt_counts)]))
            totals["disagree_rate"] += float(np.mean([d.disagrees for d in duals]))
            totals["count_mae_reconciled"] += float(np.mean([abs(d.reconcile() - g) for d, g in zip(duals, gt_counts)]))

            if i % log_every == 0:
                logger.info("[%d | %s] %d/%d  loss=%.4f", epoch, mode, i + 1, n_batches, loss.item())

    n = max(n_batches, 1)
    return {k: v / n for k, v in totals.items()}


def _export_external(model, external_dir: str, density_sigma: float, device, run_dir: str, count: int) -> None:
    dataset = PillDensityDataset(external_dir, augment=False, density_sigma=density_sigma)
    if len(dataset) == 0:
        logger.warning("external eval dataset %s has no usable images, skipping", external_dir)
        return
    indices = evenly_spaced_indices(len(dataset), count)
    out_dir = os.path.join(run_dir, "eval", "external")
    os.makedirs(out_dir, exist_ok=True)
    model.eval()
    for rank, idx in enumerate(indices):
        img, gt = dataset[idx]
        with torch.no_grad():
            pred = model(img.unsqueeze(0).to(device)).squeeze(0).squeeze(0).cpu().numpy()
        conf = prediction_confidence(model, img, device, dataset.sigma_lowres)
        file_name = dataset.file_name_for(idx)
        stem = os.path.splitext(os.path.basename(file_name))[0]
        render_density_figure(img.squeeze(0).numpy(), pred, gt_np=gt.squeeze(0).numpy(), title=file_name,
                               sigma=dataset.sigma_lowres, confidence_score=conf,
                               save_path=os.path.join(out_dir, f"{rank:02d}_{stem}.png"))
    logger.info("eval samples written: %s (%d images)", out_dir, len(indices))


def train(config: TrainingConfig) -> dict:
    run_dir = config.output_dir
    os.makedirs(run_dir, exist_ok=True)
    device = default_device()
    logger.info("device: %s", device)

    debug_dir = os.path.join(run_dir, "debug") if config.debug_preprocess else None
    train_dataset = PillDensityDataset(config.coco_dataset_dir, augment=True, density_sigma=config.density_sigma,
                                        debug_preprocess=config.debug_preprocess, debug_save_dir=debug_dir)
    val_dataset = PillDensityDataset(config.coco_dataset_dir, augment=False, density_sigma=config.density_sigma)

    train_indices, val_indices = _split_train_val(len(train_dataset), config.val_fraction)
    logger.info("split: %d train / %d val", len(train_indices), len(val_indices))

    train_loader = _loader(train_dataset, train_indices, config.batch_size, True, device)
    val_loader = _loader(val_dataset, val_indices, config.batch_size, False, device)

    model = build_model(config.model_name).to(device)
    if config.resume_weights_file:
        load_checkpoint(model, config.resume_weights_file, device)

    param_count = model.count_parameters()
    logger.info("%s — %s params", config.model_name, param_count)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.8, patience=50)
    criterion = DensityMapLoss(ssim_weight=config.ssim_weight, huber_weight=config.huber_weight,
                                count_weight=config.count_weight)

    tb = TensorboardLogger(run_dir, launch_server=config.tensorboard) if config.tensorboard else None

    preview = None
    if tb is not None and tb.enabled:
        samples = []
        for group, split_indices, sample_count in (("train", train_indices, config.eval_training_count),
                                                     ("holdout", val_indices, config.eval_holdout_count)):
            for i in evenly_spaced_indices(len(split_indices), sample_count):
                full_idx = split_indices[i]
                samples.append((group, full_idx, val_dataset.file_name_for(full_idx)))
        if samples:
            preview = SamplePreviewSet(val_dataset, samples)  # also covers unaugmented train previews

    best_val_loss = best_val_mae = float("inf")
    last = {"epochs_run": 0, "train_loss": float("nan"), "val_loss": float("nan"), "val_mae": float("nan"),
            "val_mae_reconciled": float("nan"), "val_disagree_rate": float("nan")}

    logger.info("training %d epochs  batch=%d  lr=%.6f", config.num_epochs, config.batch_size, config.lr)
    try:
        for epoch in range(config.num_epochs):
            current_lr = optimizer.param_groups[0]["lr"]
            train_metrics = run_epoch(model, train_loader, criterion, optimizer, device, epoch, "train",
                                       train_dataset.sigma_lowres)
            val_metrics = run_epoch(model, val_loader, criterion, None, device, epoch, "val", val_dataset.sigma_lowres)
            scheduler.step(val_metrics["loss"])

            improved = val_metrics["loss"] < best_val_loss
            if improved:
                best_val_loss = val_metrics["loss"]
                save_checkpoint(run_dir, model, epoch, best_val_loss)
            best_val_mae = min(best_val_mae, val_metrics["count_mae"])

            last.update(epochs_run=epoch + 1, train_loss=train_metrics["loss"], val_loss=val_metrics["loss"],
                        val_mae=val_metrics["count_mae"], val_mae_reconciled=val_metrics["count_mae_reconciled"],
                        val_disagree_rate=val_metrics["disagree_rate"])

            logger.info("[%d/%d]  train=%.4f  val=%.4f  mae=%.3f  mae_reconciled=%.3f  disagree=%.1f%%  lr=%.6f",
                        epoch + 1, config.num_epochs, last["train_loss"], last["val_loss"], last["val_mae"],
                        last["val_mae_reconciled"], 100.0 * last["val_disagree_rate"], current_lr)

            if tb is not None:
                tb.log_scalars(epoch, train_metrics, val_metrics, current_lr)
                if preview is not None and epoch % PREVIEW_EVERY_EPOCHS == 0:
                    tb.log_histograms(epoch, model)
                    tb.log_sample_figures(epoch, preview.render(model, criterion, device, val_dataset.sigma_lowres))
    except KeyboardInterrupt:
        logger.info("interrupted at epoch %d", last["epochs_run"])
    finally:
        if tb is not None:
            tb.close()

    logger.info("done; best val loss: %.4f  best mae: %.3f", best_val_loss, best_val_mae)

    if config.eval_external_dir:
        _export_external(model, config.eval_external_dir, config.density_sigma, device, run_dir, config.eval_external_count)

    final_figures = None
    if preview is not None:
        final_figures = [(tag, fig_to_base64(fig))
                          for tag, fig in preview.render(model, criterion, device, val_dataset.sigma_lowres)]

    render_report(run_dir=run_dir, display_name=config.model_name, param_count=param_count,
                  config=config.as_report_dict(), epochs_run=last["epochs_run"], last_train_loss=last["train_loss"],
                  last_val_loss=last["val_loss"], last_val_mae=last["val_mae"],
                  last_val_mae_reconciled=last["val_mae_reconciled"], last_val_disagree_rate=last["val_disagree_rate"],
                  best_val_loss=best_val_loss, best_val_mae=best_val_mae, final_preview_figures=final_figures)

    return {"best_val_loss": best_val_loss, "best_val_mae": best_val_mae, "output_dir": run_dir,
            "epochs_run": last["epochs_run"], "param_count": param_count}
