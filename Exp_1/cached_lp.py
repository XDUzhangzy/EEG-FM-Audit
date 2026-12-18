#!/usr/bin/env python3
"""Two-stage cached linear probing for the five Exp_1 EEG foundation models."""

from __future__ import annotations

import argparse
import gc
import logging
from pathlib import Path

import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, TensorDataset


SCRIPT_DIR = Path(__file__).resolve().parent

import models as pretrained_models
from dataloader import DATASET_NAMES, make_loaders
from utils.distributed import get_device, prepare_model
from utils.log_info import log_epoch, log_start, log_test_metrics
from utils.metrics import compute_metrics
from models import BackboneAdapter
from trainer import class_weights

MODELS = ("biot", "eegpt", "labram", "cbramod", "reve")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initialization", default="pretrained", choices=("pretrained", "random_init"))
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--dataset", default="BCI-IV-2a", choices=DATASET_NAMES)
    parser.add_argument("--mode", default="label", choices=("sub", "label"))
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def skip_matching_weights(module: nn.Module, path: Path, prefix: str = "") -> None:
    """Retain random constructor weights only for this process."""
    del module, prefix
    print(f"[weights] {path.parent.parent.name}: random initialization (checkpoint loading skipped)", flush=True)


def skip_labram_weights(module: nn.Module, path: Path) -> None:
    """Retain random LaBraM constructor weights only for this process."""
    del module
    print(f"[weights] {path.parent.parent.name}: random initialization (checkpoint loading skipped)", flush=True)


def seed_random_initialization(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_initialization(args: argparse.Namespace) -> None:
    if args.initialization != "random_init":
        return
    pretrained_models.load_matching = skip_matching_weights
    pretrained_models.load_labram = skip_labram_weights
    seed_random_initialization(args.seed)


def unwrap(module: nn.Module) -> nn.Module:
    return module.module if isinstance(module, nn.DataParallel) else module


class CachedLinearClassifier(nn.Module):
    """A linear head over cached features while retaining backbone metadata for logs."""

    def __init__(self, backbone: BackboneAdapter, feature_dim: int, n_outputs: int) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(feature_dim, n_outputs)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.head(features)


def release_cuda_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@torch.inference_mode()
def extract_features(backbone: nn.Module, loader, device: torch.device, split: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run a frozen backbone once and retain feature/label/subject tensors on CPU."""
    backbone.eval()
    features, labels, subjects = [], [], []
    print(f"[feature-cache] split={split} batches={len(loader)} samples={len(loader.dataset)}", flush=True)
    for batch in loader:
        signals = batch["x"].to(device, non_blocking=True)
        features.append(backbone(signals).detach().float().cpu())
        labels.append(batch["label"].cpu())
        subjects.append(batch["sub"].cpu())
    return torch.cat(features), torch.cat(labels), torch.cat(subjects)


def cached_loaders(
    feature_cache: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    mode: str,
    batch_size: int,
    workers: int,
) -> dict[str, DataLoader]:
    loaders = {}
    for split, (features, labels, subjects) in feature_cache.items():
        targets = labels if mode == "label" else subjects
        loaders[split] = DataLoader(
            TensorDataset(features, targets),
            batch_size=batch_size,
            shuffle=split == "train",
            num_workers=workers,
            pin_memory=True,
            persistent_workers=workers > 0,
        )
    return loaders


def evaluate_head(model: CachedLinearClassifier, loader, criterion: nn.Module, device: torch.device) -> tuple[float, dict[str, float]]:
    model.eval()
    loss_sum, labels, predictions = 0.0, [], []
    with torch.inference_mode():
        for features, targets in loader:
            features = features.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            logits = model(features)
            loss_sum += criterion(logits, targets).item()
            labels.extend(targets.cpu().tolist())
            predictions.extend(logits.argmax(1).cpu().tolist())
    return loss_sum / max(1, len(loader)), compute_metrics(labels, predictions)


def train_head(
    model: CachedLinearClassifier,
    loaders: dict[str, DataLoader],
    datasets,
    args: argparse.Namespace,
    device: torch.device,
    output_prefix: Path,
) -> None:
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"cached_exp1_{args.initialization}_{args.model}_{args.dataset}_{args.mode}")
    logger.handlers.clear()
    logger.propagate = False
    logger.setLevel(logging.INFO)
    for handler in (logging.FileHandler(output_prefix.parent / (output_prefix.name + ".log"), mode="w"), logging.StreamHandler()):
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)

    criterion = nn.CrossEntropyLoss(class_weights(datasets["train"], args.mode, device))
    optimizer = AdamW(model.head.parameters(), lr=1e-3, weight_decay=0.01)
    log_start(
        logger,
        output_prefix=output_prefix,
        model=model,
        datasets=datasets,
        mode=args.mode,
        training_mode="LP",
        epochs=args.epochs,
        loaders=loaders,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
    )
    logger.info(f"initialization: {args.initialization} | feature_cache: train/val/test extracted once before head training")

    best_ba, best_state, best_epoch, best_validation = float("-inf"), None, 0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum, labels, predictions = 0.0, [], []
        for features, targets in loaders["train"]:
            features = features.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(features)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
            labels.extend(targets.detach().cpu().tolist())
            predictions.extend(logits.detach().argmax(1).cpu().tolist())

        train_loss = loss_sum / max(1, len(loaders["train"]))
        train_ba = compute_metrics(labels, predictions)["ba"]
        val_loss, validation = evaluate_head(model, loaders["val"], criterion, device)
        is_best = validation["ba"] > best_ba
        if is_best:
            best_ba, best_epoch, best_validation = validation["ba"], epoch, validation
            best_state = {key: value.detach().cpu().clone() for key, value in model.head.state_dict().items()}
            torch.save(
                {
                    "head": best_state,
                    "epoch": epoch,
                    "val": validation,
                    "initialization": args.initialization,
                    "model": args.model,
                    "dataset": args.dataset,
                    "mode": args.mode,
                },
                output_prefix.parent / (output_prefix.name + ".pt"),
            )
        log_epoch(
            logger,
            epoch=epoch,
            epochs=args.epochs,
            train_loss=train_loss,
            train_ba=train_ba,
            val_loss=val_loss,
            val_ba=validation["ba"],
            is_best=is_best,
        )

    if best_state is None or best_validation is None:
        raise RuntimeError("No validation checkpoint was selected.")
    model.head.load_state_dict(best_state)
    _, test = evaluate_head(model, loaders["test"], criterion, device)
    log_test_metrics(logger, best_epoch=best_epoch, best_val_ba=best_ba, metrics=test)


def build_and_cache(args: argparse.Namespace, device: torch.device):
    raw_loaders, datasets = make_loaders(args.dataset, args.batch_size, args.workers)
    n_times = datasets["train"][0]["x"].shape[-1]
    adapter = BackboneAdapter(args.model, datasets["train"].channels, n_times, training_mode="LP")
    parallel_backbone = prepare_model(adapter, device)
    cache = {
        split: extract_features(parallel_backbone, raw_loaders[split], device, split)
        for split in ("train", "val", "test")
    }
    adapter = unwrap(parallel_backbone).to("cpu")
    del parallel_backbone, raw_loaders
    release_cuda_memory()
    return adapter, cache, datasets


def main(args=None, output_prefix=None) -> None:
    args = parse_args() if args is None else args
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        raise ValueError("epochs and batch-size must be positive; workers cannot be negative.")
    configure_initialization(args)
    device = get_device()
    directory = "RandomInit" if args.initialization == "random_init" else "LinearProbe"
    prefix = (SCRIPT_DIR / "Results" / directory / f"{args.model}_{args.dataset}_{args.mode}") if output_prefix is None else output_prefix
    if (prefix.parent / (prefix.name + ".log")).exists() or (prefix.parent / (prefix.name + ".pt")).exists():
        raise FileExistsError(f"Output already exists: {prefix}.[log|pt]")

    attempt_batch_size = args.batch_size
    while True:
        backbone = cache = datasets = model = loaders = None
        try:
            args.batch_size = attempt_batch_size
            print(
                f"[cached-exp1] initialization={args.initialization} model={args.model} "
                f"dataset={args.dataset} mode={args.mode} batch_size={attempt_batch_size} device={device}",
                flush=True,
            )
            if args.initialization == "random_init":
                seed_random_initialization(args.seed)
            backbone, cache, datasets = build_and_cache(args, device)
            feature_dim = cache["train"][0].shape[1]
            outputs = len(datasets["train"].label_names) if args.mode == "label" else len(datasets["train"].subject_to_id)
            model = CachedLinearClassifier(backbone, feature_dim, outputs)
            model.head.to(device)
            loaders = cached_loaders(cache, args.mode, attempt_batch_size, args.workers)
            train_head(model, loaders, datasets, args, device, prefix)
            print(
                f"[cached-exp1] complete initialization={args.initialization} model={args.model} "
                f"dataset={args.dataset} mode={args.mode} batch_size={attempt_batch_size}",
                flush=True,
            )
            return
        except RuntimeError as error:
            if device.type != "cuda" or "out of memory" not in str(error).lower() or attempt_batch_size == 1:
                raise
            next_batch_size = max(1, attempt_batch_size // 2)
            print(f"[cached-exp1] CUDA OOM at batch_size={attempt_batch_size}; retrying with {next_batch_size}", flush=True)
            backbone = cache = datasets = model = loaders = None
            error.__traceback__ = None
            release_cuda_memory()
            attempt_batch_size = next_batch_size


if __name__ == "__main__":
    main()
