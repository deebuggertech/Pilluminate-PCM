import argparse
import logging
import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from training.models import available_model_names
from training.runner import TrainingConfig, default_run_dir, train

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Train (or fine-tune) a pill-counting density-map model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data", default="data/synthetic/0",
                   help="COCO dataset directory (must contain coco.json), e.g. data/synthetic/0 or data/observed/0")
    p.add_argument("--out", default=None,
                   help="run output directory; defaults to runs/<model>_<timestamp>")
    p.add_argument("--epochs", type=int, default=256)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--sigma", type=float, default=8.0,
                   help="Gaussian blur radius (in full-resolution input pixels) for the "
                        "ground-truth density map. The blur actually applied is sigma / "
                        "OUTPUT_SCALE (has no effect while sigma stays below roughly OUTPUT_SCALE)")

    p.add_argument("--model", dest="model_name", default="m2",
                   choices=available_model_names(),
                   help="model architecture to train, selected by name")
    p.add_argument("--resume-weights-file", default=None,
                   help="checkpoint (.pth) to resume/fine-tune from")

    p.add_argument("--ssim-weight", type=float, default=25.0)
    p.add_argument("--huber-weight", type=float, default=100.0)
    p.add_argument("--count-weight", type=float, default=0.5)

    p.add_argument("--debug-preprocess", action="store_true")

    p.add_argument("--tensorboard", dest="tensorboard", action="store_true", default=True)

    p.add_argument("--eval-training-count", type=int, default=10,
                   help="number of images from the training dataset to display in tensorboard")

    p.add_argument("--eval-holdout-count", type=int, default=10,
                   help="number of held-out validation-split images to display in tensorboard")
    p.add_argument("--eval-external-dir", default=None,
                   help="optional: a different COCO dataset directory to export sample "
                        "predictions from into <run>/eval/external (e.g. data/observed/0 "
                        "when training on synthetic data)")
    p.add_argument("--eval-external-count", type=int, default=8)

    return p


def config_from_args(args: argparse.Namespace) -> TrainingConfig:
    output_dir = args.out or default_run_dir(args.model_name)
    return TrainingConfig(
        coco_dataset_dir=args.data,
        output_dir=output_dir,
        model_name=args.model_name,
        resume_weights_file=args.resume_weights_file,
        num_epochs=args.epochs,
        batch_size=args.batch,
        lr=args.lr,
        val_fraction=args.val_frac,
        density_sigma=args.sigma,
        ssim_weight=args.ssim_weight,
        huber_weight=args.huber_weight,
        count_weight=args.count_weight,
        debug_preprocess=args.debug_preprocess,
        tensorboard=args.tensorboard,
        eval_training_count=args.eval_training_count,
        eval_holdout_count=args.eval_holdout_count,
        eval_external_dir=args.eval_external_dir,
        eval_external_count=args.eval_external_count,
    )


def main() -> None:
    args = build_arg_parser().parse_args()
    config = config_from_args(args)
    result = train(config)
    logger.info("finished: %s", result)


if __name__ == "__main__":
    main()
