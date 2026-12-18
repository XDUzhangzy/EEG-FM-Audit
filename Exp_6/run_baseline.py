
#!/usr/bin/env python3
"""Train randomly initialized Braindecode baselines end to end."""
from __future__ import annotations

import argparse
import logging
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from braindecode.models import Deep4Net, EEGConformer, EEGNet, SPARCNet
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Subset

from dataloader import DATASET_NAMES, EEGManifestDataset

ROOT = Path(__file__).resolve().parent


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("eegnet", "deep4net", "sparcnet", "eegconformer"))
    parser.add_argument("--dataset", required=True, choices=DATASET_NAMES)
    parser.add_argument("--target", required=True, choices=("sub", "label"))
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=256, help="Per-process batch size.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--distributed", action="store_true")
    return parser.parse_args()


def distributed() -> bool:
    return dist.is_available() and dist.is_initialized()


def rank() -> int:
    return dist.get_rank() if distributed() else 0


def world_size() -> int:
    return dist.get_world_size() if distributed() else 1


def main_process() -> bool:
    return rank() == 0


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup(args: argparse.Namespace) -> torch.device:
    if not args.distributed:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not torch.cuda.is_available():
        raise RuntimeError("Distributed training requires CUDA.")
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    dist.init_process_group(backend="nccl", device_id=device)
    return device


def unwrap(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, DDP) else model


def build_model(name: str, channels: int, points: int, outputs: int, sfreq: int = 200) -> nn.Module:
    models = {
        "eegnet": EEGNet,
        "eegconformer": EEGConformer,
        "sparcnet": SPARCNet,
        "deep4net": Deep4Net,
    }
    if name not in models:
        raise ValueError(f"Unknown model: {name}")
    return models[name](n_chans=channels, n_outputs=outputs, n_times=points, sfreq=sfreq)


def architecture_summary(name: str) -> str:
    return f"architecture: {name} | Braindecode constructor defaults"

def weights(dataset, target: str, outputs: int, device: torch.device) -> torch.Tensor:
    if target == "label":
        values = torch.tensor([int(item["label"]) for item in dataset.items])
    else:
        values = torch.tensor([
            dataset.subject_to_id[str(item["subject"])]
            for item in dataset.items
        ])
    counts = torch.bincount(values, minlength=outputs)
    if len(counts) != outputs or torch.any(counts == 0):
        raise ValueError(f"Empty training class(es): {counts.tolist()}")
    return (counts.sum() / (outputs * counts.float())).to(device)


def compute_metrics(confusion: torch.Tensor) -> dict[str, float]:
    recall = confusion.diag() / confusion.sum(1).clamp_min(1)
    precision = confusion.diag() / confusion.sum(0).clamp_min(1)
    f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-12)
    accuracy = confusion.diag().sum() / confusion.sum().clamp_min(1)
    expected = confusion.sum(1).mul(confusion.sum(0)).sum() / confusion.sum().clamp_min(1).pow(2)
    output = {
        "ba": float(recall.mean().item()),
        "kappa": float(((accuracy - expected) / (1 - expected).clamp_min(1e-12)).item()),
        "f1": float(f1.mean().item()),
    }
    if confusion.shape[0] == 2:
        output["tpr"] = float(recall[1].item())
        output["fpr"] = float((confusion[0, 1] / confusion[0].sum().clamp_min(1)).item())
    return output


def evaluate(model, loader, criterion, target: str, outputs: int, device: torch.device):
    model.eval()
    totals = torch.zeros(2, dtype=torch.float64, device=device)
    confusion = torch.zeros((outputs, outputs), dtype=torch.float64, device=device)
    with torch.inference_mode():
        for batch in loader:
            x, y = batch["x"].to(device, non_blocking=True), batch[target].to(device, non_blocking=True)
            logits = model(x)
            totals[0] += criterion(logits, y).double() * len(y)
            totals[1] += len(y)
            prediction = logits.argmax(1)
            confusion.index_put_((y, prediction), torch.ones_like(y, dtype=torch.float64), accumulate=True)
    if distributed():
        dist.all_reduce(totals)
        dist.all_reduce(confusion)
    return float((totals[0] / totals[1].clamp_min(1)).item()), compute_metrics(confusion)


def make_logger(path: Path):
    if not main_process():
        return None
    logger = logging.getLogger(path.stem)
    logger.handlers.clear()
    logger.propagate = False
    logger.setLevel(logging.INFO)
    for handler in (logging.FileHandler(path, mode="w"), logging.StreamHandler()):
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    return logger


def emit(logger, line: str) -> None:
    if logger is not None:
        logger.info(line)


def main() -> None:
    args = arguments()
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("epochs and batch-size must be positive.")
    device = setup(args)
    set_seed(args.seed)
    datasets = {split: EEGManifestDataset(args.dataset, split) for split in ("train", "val", "test")}
    train_set = datasets["train"]
    outputs = len(train_set.subject_to_id) if args.target == "sub" else len(train_set.label_names)
    channels, points = train_set[0]["x"].shape

    sampler = (
        DistributedSampler(train_set, num_replicas=world_size(), rank=rank(), shuffle=True, seed=args.seed)
        if distributed() else None
    )
    def evaluation_subset(dataset):
        return Subset(dataset, range(rank(), len(dataset), world_size())) if distributed() else dataset
    loader_arguments = dict(num_workers=args.workers, pin_memory=device.type == "cuda", persistent_workers=args.workers > 0)
    loaders = {
        "train": DataLoader(train_set, batch_size=args.batch_size, shuffle=sampler is None, sampler=sampler, **loader_arguments),
        "val": DataLoader(evaluation_subset(datasets["val"]), batch_size=args.batch_size, **loader_arguments),
        "test": DataLoader(evaluation_subset(datasets["test"]), batch_size=args.batch_size, **loader_arguments),
    }

    model = build_model(args.model, channels, points, outputs).to(device)
    if distributed():
        model = DDP(model, device_ids=[device.index], broadcast_buffers=False)
    criterion = nn.CrossEntropyLoss(weights(train_set, args.target, outputs, device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    prefix = ROOT / "Results" / f"{args.model}_{args.dataset}_{args.target}"
    prefix.parent.mkdir(parents=True, exist_ok=True)
    if prefix.with_suffix(".log").exists() or prefix.with_suffix(".pt").exists():
        raise FileExistsError(f"Output already exists: {prefix}.[log|pt]")
    logger = make_logger(prefix.with_suffix(".log"))
    total_parameters = sum(parameter.numel() for parameter in unwrap(model).parameters())
    emit(logger, "=" * 88)
    emit(logger, "Experiment start")
    emit(logger, f"output: {prefix}")
    emit(logger, f"task: {args.dataset} {args.target} classification | protocol: population | training: end_to_end")
    emit(logger, f"model: {args.model} | initialization: random | parameters: total={total_parameters:,} | trainable={total_parameters:,}")
    emit(logger, f"device: {device} | world_size={world_size()} | distributed={distributed()}")
    emit(logger, f"data: manifest={train_set.manifest_path} | root={train_set.root}")
    emit(logger, f"splits: train={len(datasets['train']):,} | val={len(datasets['val']):,} | test={len(datasets['test']):,}")
    emit(logger, f"input: channels={channels} | time_points={points} | sample_rate=200Hz | per_channel_zscore=True")
    if args.model == "deep4net" and points < 441:
        emit(logger, "short_input: Braindecode Deep4Net automatically adjusts kernel/pool/stride parameters")
    emit(logger, architecture_summary(args.model))
    emit(logger, f"targets: count={outputs} | names={train_set.subject_to_id if args.target == 'sub' else train_set.label_names}")
    emit(logger, f"loader: per_process_batch_size={args.batch_size} | workers={args.workers}")
    emit(logger, f"optimizer: AdamW | lr={args.lr} | weight_decay={args.weight_decay} | epochs={args.epochs}")
    emit(logger, "checkpoint_selection: highest validation balanced accuracy")
    emit(logger, "=" * 88)

    best_ba, best_epoch, best_state = float("-inf"), 0, None
    for epoch in range(1, args.epochs + 1):
        if sampler is not None:
            sampler.set_epoch(epoch)
        model.train()
        totals = torch.zeros(2, dtype=torch.float64, device=device)
        confusion = torch.zeros((outputs, outputs), dtype=torch.float64, device=device)
        for batch in loaders["train"]:
            x, y = batch["x"].to(device, non_blocking=True), batch[args.target].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            totals[0] += loss.detach().double() * len(y)
            totals[1] += len(y)
            prediction = logits.detach().argmax(1)
            confusion.index_put_((y, prediction), torch.ones_like(y, dtype=torch.float64), accumulate=True)
        if distributed():
            dist.all_reduce(totals)
            dist.all_reduce(confusion)
        train_loss = float((totals[0] / totals[1].clamp_min(1)).item())
        train_ba = compute_metrics(confusion)["ba"]
        val_loss, validation = evaluate(model, loaders["val"], criterion, args.target, outputs, device)
        is_best = validation["ba"] > best_ba
        if is_best:
            best_ba, best_epoch = validation["ba"], epoch
            best_state = {name: value.detach().cpu().clone() for name, value in unwrap(model).state_dict().items()}
            if main_process():
                torch.save({"model": best_state, "args": vars(args), "epoch": epoch, "val": validation}, prefix.with_suffix(".pt"))
        emit(
            logger,
            f"Epoch {epoch:03d}/{args.epochs} | train_loss={train_loss:.6f} | "
            f"train_ba={train_ba:.6f} | val_loss={val_loss:.6f} | "
            f"val_ba={validation['ba']:.6f} | best={'yes' if is_best else 'no'}",
        )

    if best_state is None:
        raise RuntimeError("No validation checkpoint was selected.")
    unwrap(model).load_state_dict(best_state)
    test_loss, test = evaluate(model, loaders["test"], criterion, args.target, outputs, device)
    emit(logger, "=" * 88)
    emit(logger, f"Test metrics (best epoch={best_epoch}, best_val_ba={best_ba:.6f})")
    emit(logger, f"loss: {test_loss:.6f}")
    for name, value in test.items():
        emit(logger, f"{name}: {value:.6f}")
    emit(logger, "=" * 88)
    if distributed():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
