"""Training and evaluation utilities for Experiment 1."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.optim import AdamW

from utils.log_info import configure_logger, log_epoch, log_start, log_test_metrics
from utils.metrics import compute_metrics


def class_weights(dataset, mode: str, device: torch.device) -> torch.Tensor:
    """Compute training-only inverse-frequency weights from manifest metadata."""
    if mode == "label":
        values = [int(item["label"]) for item in dataset.items]
    elif mode == "sub":
        values = [dataset.subject_to_id[item["subject"]] for item in dataset.items]
    else:
        raise ValueError(f"Unknown training mode: {mode}")

    counts = torch.bincount(torch.tensor(values))
    if torch.any(counts == 0):
        raise ValueError(
            f"Training split has an empty class for mode={mode}: {counts.tolist()}"
        )
    return (counts.sum() / (len(counts) * counts.float())).to(device)


def evaluate(
    model: nn.Module,
    loader,
    mode: str,
    device: torch.device,
    criterion: nn.Module,
) -> tuple[float, dict[str, float]]:
    """Evaluate mean loss and classification metrics on one split."""
    model.eval()
    loss_sum = 0.0
    labels, predictions = [], []
    with torch.no_grad():
        for batch in loader:
            inputs = batch["x"].to(device, non_blocking=True)
            targets = batch[mode].to(device, non_blocking=True)
            logits = model(inputs)
            loss_sum += criterion(logits, targets).item()
            predictions.extend(logits.argmax(1).cpu().tolist())
            labels.extend(targets.cpu().tolist())

    mean_loss = loss_sum / max(1, len(loader))
    return mean_loss, compute_metrics(labels, predictions)


def train(model, loaders, datasets, mode, training_mode, epochs, device, output_prefix):
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    logger = configure_logger(output_prefix.with_suffix(".log"))

    criterion = nn.CrossEntropyLoss(
        weight=class_weights(datasets["train"], mode, device)
    )
    if training_mode == "FT":
        optimizer = AdamW(
            [
                {"params": model.head.parameters(), "lr": 1e-3},
                {"params": model.backbone.parameters(), "lr": 1e-4},
            ],
            weight_decay=0.01,
        )
    else:
        optimizer = AdamW(
            (parameter for parameter in model.parameters() if parameter.requires_grad),
            lr=1e-3,
            weight_decay=0.01,
        )
    log_start(
        logger,
        output_prefix=output_prefix,
        model=model,
        datasets=datasets,
        mode=mode,
        training_mode=training_mode,
        epochs=epochs,
        loaders=loaders,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
    )

    best_ba = float("-inf")
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        train_labels, train_predictions = [], []
        for batch in loaders["train"]:
            inputs = batch["x"].to(device, non_blocking=True)
            targets = batch[mode].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            loss_sum += loss.item()
            train_predictions.extend(logits.argmax(1).detach().cpu().tolist())
            train_labels.extend(targets.detach().cpu().tolist())

        train_loss = loss_sum / max(1, len(loaders["train"]))
        train_ba = compute_metrics(train_labels, train_predictions)["ba"]
        val_loss, validation = evaluate(
            model,
            loaders["val"],
            mode,
            device,
            criterion,
        )

        is_best = validation["ba"] > best_ba
        if is_best:
            best_ba = validation["ba"]
            torch.save(
                {"model": model.state_dict(), "epoch": epoch, "val": validation},
                output_prefix.with_suffix(".pt"),
            )

        log_epoch(
            logger,
            epoch=epoch,
            epochs=epochs,
            train_loss=train_loss,
            train_ba=train_ba,
            val_loss=val_loss,
            val_ba=validation["ba"],
            is_best=is_best,
        )

    state = torch.load(
        output_prefix.with_suffix(".pt"),
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(state["model"])
    _, test = evaluate(model, loaders["test"], mode, device, criterion)

    log_test_metrics(
        logger,
        best_epoch=state["epoch"],
        best_val_ba=state["val"]["ba"],
        metrics=test,
    )
    return test
