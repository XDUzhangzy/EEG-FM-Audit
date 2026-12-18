"""Run LP with each foundation model's own native classification head."""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import torch
from torch import nn

from dataloader import DATASET_NAMES, make_loaders
from models import BackboneAdapter
from trainer import train
from utils.distributed import get_device, prepare_model


MODELS = ("cbramod", "eegpt", "labram", "reve", "biot")


def _last_linear(module: nn.Module) -> nn.Linear:
    """Return the terminal Linear layer of a model-native classifier."""
    linear_layers = [layer for layer in module.modules() if isinstance(layer, nn.Linear)]
    if not linear_layers:
        raise TypeError(
            f"Native head {module.__class__.__name__} does not contain an nn.Linear."
        )
    return linear_layers[-1]


class NativeHeadLinearProbe(nn.Module):
    """Freeze a checkpoint encoder while training its model-native final layer."""

    def __init__(
        self,
        model_name: str,
        channel_names,
        n_times: int,
        n_outputs: int,
    ):
        super().__init__()
        self.backbone = BackboneAdapter(
            model_name,
            channel_names,
            n_times,
            training_mode="LP",
        )
        self.backbone.backbone.reset_head(n_outputs)
        self._freeze_except_native_head()

    @property
    def head(self) -> nn.Linear:
        """Expose output dimension for shared training/logging utilities."""
        return _last_linear(self.backbone.backbone.final_layer)

    def _freeze_except_native_head(self) -> None:
        for parameter in self.backbone.backbone.parameters():
            parameter.requires_grad = False
        for parameter in self.backbone.backbone.final_layer.parameters():
            parameter.requires_grad = True

    def train(self, mode: bool = True):
        super().train(mode)
        # Keep the encoder and input adaptation fixed for LP, but preserve the
        # native head's own train-time behavior (e.g. EEGPT head dropout).
        self.backbone.backbone.eval()
        self.backbone.backbone.final_layer.train(mode)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone._adapt_channels(x)
        x = self.backbone._adapt_time_axis(x)
        native_model = self.backbone.backbone

        if self.backbone.model_name == "reve":
            positions = self.backbone.positions.to(device=x.device, dtype=x.dtype)
            positions = positions.unsqueeze(0).expand(x.shape[0], -1, -1)
            return native_model(x, pos=positions)

        return native_model(x)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--dataset", default="BCI-IV-2a", choices=DATASET_NAMES)
    parser.add_argument("--mode", default="label", choices=("label", "sub"))
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Initial total batch size for direct single-GPU execution; CUDA OOM retries halve it down to one.",
    )
    parser.add_argument("--workers", type=int, default=4)
    return parser.parse_args()


def output_prefix(args: argparse.Namespace) -> Path:
    return Path("Results") / "NativeHeadLP" / f"{args.model}_{args.dataset}_{args.mode}"


def build_model(args: argparse.Namespace, datasets, n_times: int, device: torch.device):
    n_outputs = (
        len(datasets["train"].label_names)
        if args.mode == "label"
        else len(datasets["train"].subject_to_id)
    )
    model = NativeHeadLinearProbe(
        args.model,
        datasets["train"].channels,
        n_times,
        n_outputs,
    )
    return prepare_model(model, device)


def release_cuda_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    args = parse_args()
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
                f"[native-head-lp] model={args.model} dataset={args.dataset} "
                f"mode={args.mode} epochs={args.epochs} batch_size={batch_size} "
                f"device={device}",
                flush=True,
            )
            loaders, datasets = make_loaders(args.dataset, batch_size, args.workers)
            n_times = datasets["train"][0]["x"].shape[-1]
            model = build_model(args, datasets, n_times, device)
            train(
                model,
                loaders,
                datasets,
                args.mode,
                "LP",
                args.epochs,
                device,
                prefix,
            )
            print(
                f"[native-head-lp] complete model={args.model} "
                f"dataset={args.dataset} mode={args.mode} batch_size={batch_size}",
                flush=True,
            )
            return
        except torch.OutOfMemoryError:
            if device.type != "cuda" or batch_size == 1:
                raise
            next_batch_size = max(1, batch_size // 2)
            print(
                f"[native-head-lp] CUDA OOM at batch_size={batch_size}; "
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
