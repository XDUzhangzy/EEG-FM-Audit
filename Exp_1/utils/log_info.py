"""Reusable concise experiment logging for Exp_1."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Mapping

import torch
from torch import nn


def configure_logger(log_path: Path) -> logging.Logger:
    """Create a timestamp-free logger mirrored to a file and the terminal."""
    logger = logging.getLogger("exp1")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter("%(message)s")
    for handler in (
        logging.FileHandler(log_path, mode="w"),
        logging.StreamHandler(),
    ):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def _unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, nn.DataParallel) else model


def _format_count(value: int) -> str:
    return f"{value:,}"


def log_start(
    logger: logging.Logger,
    *,
    output_prefix: Path,
    model: nn.Module,
    datasets,
    mode: str,
    training_mode: str,
    epochs: int,
    loaders,
    optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> None:
    """Write the one-time downstream-classification configuration block."""
    classifier = _unwrap_model(model)
    backbone = classifier.backbone
    dataset = datasets["train"]
    total_parameters = sum(parameter.numel() for parameter in classifier.parameters())
    trainable_parameters = sum(
        parameter.numel()
        for parameter in classifier.parameters()
        if parameter.requires_grad
    )
    excluded_channels = [
        backbone.input_channel_names[index]
        for index in range(backbone.input_n_chans)
        if index not in set(backbone.input_channel_indices.detach().cpu().tolist())
    ]
    class_weight = getattr(criterion, "weight", None)
    weight_range = (
        "None"
        if class_weight is None
        else (
            f"[{class_weight.min().item():.6f}, "
            f"{class_weight.max().item():.6f}]"
        )
    )
    target_names = (
        dataset.label_names
        if mode == "label"
        else {
            index: subject
            for subject, index in dataset.subject_to_id.items()
        }
    )

    logger.info("=" * 88)
    logger.info("Experiment start")
    logger.info(f"output: {output_prefix}")
    logger.info(
        f"task: downstream {mode} classification | "
        f"training_mode: {training_mode} | protocol: {dataset.manifest['protocol']}"
    )
    logger.info(
        f"model: {backbone.model_name} | backbone: {backbone.backbone.__class__.__name__} | "
        f"channel_policy: {backbone.channel_policy}"
    )
    logger.info(
        f"device: {device} | visible_gpus: {torch.cuda.device_count() if torch.cuda.is_available() else 0} | "
        f"data_parallel: {isinstance(model, nn.DataParallel)}"
    )
    logger.info(
        f"parameters: total={_format_count(total_parameters)} | "
        f"trainable={_format_count(trainable_parameters)} | "
        f"frozen={_format_count(total_parameters - trainable_parameters)}"
    )
    logger.info(
        f"data: dataset={dataset.dataset_name} | manifest={dataset.manifest_path} | "
        f"data_root={dataset.root} | data_directory={dataset.manifest['data_directory']}"
    )
    logger.info(
        f"splits: train={_format_count(len(datasets['train']))} | "
        f"val={_format_count(len(datasets['val']))} | "
        f"test={_format_count(len(datasets['test']))}"
    )
    logger.info(
        f"targets: count={classifier.head.out_features} | "
        f"names={target_names}"
    )
    logger.info(
        f"input: channels={backbone.input_n_chans} | "
        f"time_points={backbone.backbone_n_times * backbone.input_sfreq // backbone.checkpoint_sfreq} | "
        f"sampling_rate={backbone.input_sfreq}Hz | "
        f"duration={backbone.backbone_n_times / backbone.checkpoint_sfreq:.3f}s"
    )
    logger.info(
        f"adapter_input: channels={len(backbone.channel_names)} | "
        f"time_points={backbone.backbone_n_times} | "
        f"sampling_rate={backbone.checkpoint_sfreq}Hz | "
        f"duration={backbone.backbone_n_times / backbone.checkpoint_sfreq:.3f}s"
    )
    logger.info(
        f"channel_exclusions: {excluded_channels if excluded_channels else 'None'}"
    )
    logger.info(
        f"loader: batch_size={loaders['train'].batch_size} | workers={loaders['train'].num_workers} | "
        f"pin_memory={loaders['train'].pin_memory} | "
        f"persistent_workers={loaders['train'].persistent_workers}"
    )
    logger.info(
        f"schedule: epochs={epochs} | train_batches={len(loaders['train'])} | "
        f"val_batches={len(loaders['val'])} | test_batches={len(loaders['test'])}"
    )
    logger.info(
        f"objective: {criterion.__class__.__name__} | "
        f"class_weight_range={weight_range} | scheduler=None"
    )
    logger.info(
        f"optimizer: {optimizer.__class__.__name__} | "
        f"param_group_lrs={[group['lr'] for group in optimizer.param_groups]} | "
        f"weight_decay={optimizer.param_groups[0]['weight_decay']} | "
        f"betas={optimizer.param_groups[0]['betas']} | "
        f"eps={optimizer.param_groups[0]['eps']} | "
        f"amsgrad={optimizer.param_groups[0]['amsgrad']}"
    )
    logger.info("checkpoint_selection: highest validation balanced accuracy")
    logger.info("=" * 88)


def log_epoch(
    logger: logging.Logger,
    *,
    epoch: int,
    epochs: int,
    train_loss: float,
    train_ba: float,
    val_loss: float,
    val_ba: float,
    is_best: bool,
) -> None:
    """Write one compact epoch summary."""
    logger.info(
        f"Epoch {epoch:03d}/{epochs} | "
        f"train_loss={train_loss:.6f} | train_ba={train_ba:.6f} | "
        f"val_loss={val_loss:.6f} | val_ba={val_ba:.6f} | "
        f"best={'yes' if is_best else 'no'}"
    )


def log_test_metrics(
    logger: logging.Logger,
    *,
    best_epoch: int,
    best_val_ba: float,
    metrics: Mapping[str, float],
) -> None:
    """Write final metrics from the validation-selected checkpoint."""
    logger.info("=" * 88)
    logger.info(
        f"Test metrics (best epoch={best_epoch}, "
        f"best_val_ba={best_val_ba:.6f})"
    )
    for name, value in metrics.items():
        logger.info(f"{name}: {value:.6f}")
    logger.info("=" * 88)
