import logging
import os
import socket
import subprocess
import time
from datetime import datetime
from typing import List, Optional, Tuple

import torch.nn as nn
from matplotlib.figure import Figure

logger = logging.getLogger(__name__)


def _find_free_port(start: int = 6006) -> int:
    for port in range(start, start + 100):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("localhost", port)) != 0:
                return port
    return start


def _start_server(logdir: str) -> subprocess.Popen:
    port = _find_free_port()
    proc = subprocess.Popen(["tensorboard", "--logdir", logdir, "--port", str(port), "--bind_all"],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    logger.info("tensorboard started (pid %d) -> http://localhost:%d", proc.pid, port)
    return proc


class TensorboardLogger:
    def __init__(self, run_dir: str, launch_server: bool = True) -> None:
        self.writer = None
        self.process: Optional[subprocess.Popen] = None
        self.logdir = os.path.join(run_dir, "tensorboard")

        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError:
            logger.warning("tensorboard not installed, dashboard logging disabled")
            return

        self.writer = SummaryWriter(log_dir=self.logdir)
        if launch_server:
            self.process = _start_server(self.logdir)
            time.sleep(1)

    @property
    def enabled(self) -> bool:
        return self.writer is not None

    def log_scalars(self, epoch: int, train_metrics: dict, val_metrics: dict, lr: float) -> None:
        if not self.enabled:
            return
        w = self.writer
        w.add_scalar("Loss/train", train_metrics["loss"], epoch)
        w.add_scalar("Loss/val", val_metrics["loss"], epoch)
        for split, m in (("train", train_metrics), ("val", val_metrics)):
            w.add_scalars(f"LossComponents/{split}", {
                "total": m["loss"], "ssim": m["loss_ssim"], "huber": m["loss_huber"], "count": m["loss_count"],
            }, epoch)
        w.add_scalar("MAE/train", train_metrics["count_mae"], epoch)
        w.add_scalar("MAE/val", val_metrics["count_mae"], epoch)
        w.add_scalar("MAE/train_reconciled", train_metrics["count_mae_reconciled"], epoch)
        w.add_scalar("MAE/val_reconciled", val_metrics["count_mae_reconciled"], epoch)
        w.add_scalar("DisagreeRate/train", train_metrics["disagree_rate"], epoch)
        w.add_scalar("DisagreeRate/val", val_metrics["disagree_rate"], epoch)
        w.add_scalar("Params/GradNorm", train_metrics["grad_norm"], epoch)
        w.add_scalar("Params/LR", lr, epoch)

    def log_histograms(self, epoch: int, model: nn.Module) -> None:
        if not self.enabled:
            return
        for name, param in model.named_parameters():
            self.writer.add_histogram(name, param, epoch)

    def log_sample_figures(self, epoch: int, figures: List[Tuple[str, Figure]]) -> None:
        if not self.enabled:
            return
        for tag, fig in figures:
            self.writer.add_figure(tag, fig, epoch, close=True)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()
        if self.process is not None:
            logger.info("stopping tensorboard (pid %d)", self.process.pid)
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()


def _list_images(run_dir: str, subdir: str) -> list:
    d = os.path.join(run_dir, subdir)
    return sorted(f for f in os.listdir(d) if f.lower().endswith(".png")) if os.path.isdir(d) else []


def render_report(run_dir, display_name, param_count, config, epochs_run, last_train_loss, last_val_loss,
                   last_val_mae, last_val_mae_reconciled, last_val_disagree_rate, best_val_loss, best_val_mae,
                   final_preview_figures: Optional[List[Tuple[str, str]]] = None) -> str:
    lines = [
        "# Training Report", "", f"*Generated: {datetime.now():%Y-%m-%d %H:%M:%S}*", "",
        "## Configuration", "", "| Parameter | Value |", "|-----------|-------|",
        f"| Model | `{display_name}` |", f"| Parameters | {param_count:,} |", f"| Epochs run | {epochs_run} |",
        f"| Batch size | {config.get('batch_size', '?')} |", f"| Learning rate | {config.get('lr', '?')} |",
        f"| Density sigma | {config.get('density_sigma', '?')} |", f"| SSIM weight | {config.get('ssim_weight', '?')} |",
        f"| Huber weight | {config.get('huber_weight', '?')} |", f"| Count weight | {config.get('count_weight', '?')} |",
        "", "## Training Results", "", "| Metric | Value |", "|--------|-------|",
        f"| Best val loss | `{best_val_loss:.6f}` |", f"| Last-epoch val loss | `{last_val_loss:.6f}` |",
        f"| Best val MAE | `{best_val_mae:.4f}` |", f"| Last-epoch val MAE | `{last_val_mae:.4f}` |",
        f"| Last-epoch val MAE (sum/peak reconciled) | `{last_val_mae_reconciled:.4f}` |",
        f"| Last-epoch sum/peak disagree rate | `{last_val_disagree_rate:.1%}` |",
        f"| Last-epoch train loss | `{last_train_loss:.6f}` |", "",
    ]

    if final_preview_figures:
        lines += ["## Sample Previews (final epoch)"]
        for tag, b64 in final_preview_figures:
            lines += [f"**{tag}**", "", f"![{tag}](data:image/png;base64,{b64})", ""]

    external_images = _list_images(run_dir, os.path.join("eval", "external"))
    if external_images:
        lines += ["## Eval — External Dataset Samples"]
        lines += [f"![{name}](eval/external/{name})" for name in external_images]
        lines.append("")

    report_path = os.path.join(run_dir, "report.md")
    with open(report_path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    logger.info("report written: %s", report_path)
    return report_path
