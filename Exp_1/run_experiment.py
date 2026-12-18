"""Launch one Exp_1 downstream classification run with OOM-safe batch sizing."""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import torch

from dataloader import DATASET_NAMES, make_loaders
from models import BackboneAdapter, LinearClassifier
from trainer import train
from utils.distributed import get_device, prepare_model


MODELS = ("cbramod", "eegpt", "labram", "reve", "biot")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--dataset", default="BCI-IV-2a", choices=DATASET_NAMES)
    parser.add_argument("--training-mode", default="LP", choices=("LP", "FT"))
    parser.add_argument("--mode", default="label", choices=("label", "sub"))
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Initial total batch size for direct single-GPU execution; CUDA OOM retries halve it down to one.",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def output_prefix(args: argparse.Namespace) -> Path:
    directory = "LinearProbe" if args.training_mode == "LP" else "FineTune"
    return Path(__file__).resolve().parent / "Results" / directory / f"{args.model}_{args.dataset}_{args.mode}"


def build_model(
    args: argparse.Namespace,
    datasets,
    n_times: int,
    device: torch.device,
):
    backbone = BackboneAdapter(
        args.model,
        datasets["train"].channels,
        n_times,
        args.training_mode,
    )
    num_outputs = (
        len(datasets["train"].label_names)
        if args.mode == "label"
        else len(datasets["train"].subject_to_id)
    )
    return prepare_model(
        LinearClassifier(backbone, num_outputs, n_times),
        device,
    )


def release_cuda_memory() -> None:
    """Clear Python and CUDA caches after failed attempt references are removed."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    args = parse_args()
    if args.training_mode == "LP":
        from cached_lp import main as run_cached_lp
        args.initialization = "pretrained"
        run_cached_lp(args, output_prefix(args))
        return
    if args.batch_size < 1:
        raise ValueError(f"batch_size must be positive, received {args.batch_size}.")

    device = get_device()
    batch_size = args.batch_size
    prefix = output_prefix(args)

    while True:
        model = None
        loaders = None
        datasets = None
        try:
            print(
                f"[experiment] model={args.model} dataset={args.dataset} "
                f"mode={args.mode} training_mode={args.training_mode} "
                f"batch_size={batch_size} device={device}",
                flush=True,
            )
            loaders, datasets = make_loaders(
                args.dataset,
                batch_size,
                args.workers,
            )
            n_times = datasets["train"][0]["x"].shape[-1]
            model = build_model(args, datasets, n_times, device)
            train(
                model,
                loaders,
                datasets,
                args.mode,
                args.training_mode,
                args.epochs,
                device,
                prefix,
            )
            print(
                f"[experiment] complete model={args.model} dataset={args.dataset} "
                f"mode={args.mode} batch_size={batch_size}",
                flush=True,
            )
            return
        except torch.OutOfMemoryError:
            if device.type != "cuda" or batch_size == 1:
                raise
            next_batch_size = max(1, batch_size // 2)
            print(
                f"[experiment] CUDA OOM at batch_size={batch_size}; "
                f"restarting this run with batch_size={next_batch_size}",
                flush=True,
            )
            model = None
            loaders = None
            datasets = None
            release_cuda_memory()
            batch_size = next_batch_size


if __name__ == "__main__":
    main()
