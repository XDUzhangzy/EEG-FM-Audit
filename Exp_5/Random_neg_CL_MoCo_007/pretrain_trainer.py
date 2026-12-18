from __future__ import annotations

import math
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from augmentations import StudentChannelTimeTokenMask
from moco_model import MoCoEEG
from pretrain_dataloader import DatasetBatchSampler, TarShardDataset, collate_fn
from utils.runtime_utils import cleanup_distributed, build_device, is_main_process, setup_distributed_if_needed, setup_seed, unwrap_model
from utils.training_info import format_training_step, print_training_info



class _Tee:
    """Mirror main-process stdout/stderr to a line-buffered run log."""

    def __init__(self, terminal, log_file):
        self.terminal = terminal
        self.log_file = log_file

    def write(self, text):
        self.terminal.write(text)
        return self.log_file.write(text)

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()

    def isatty(self):
        return self.terminal.isatty()


def infer_batch_steps_per_epoch(dataset, batch_size, sampling_alpha, num_replicas):
    counts = [(name, dataset.dataset_sample_counts.get(name, 0)) for name in dataset.dataset_names]
    counts = [(name, count) for name, count in counts if count > 0]
    if not counts:
        raise RuntimeError("No dataset sample counts available")
    weights = {name: count ** sampling_alpha for name, count in counts}
    total_weight = sum(weights.values())
    _, minimum = min(counts, key=lambda item: item[1])
    per_rank = math.ceil(minimum / max(int(num_replicas), 1))
    return math.ceil(math.ceil(per_rank / batch_size) / min(weights.values()) * total_weight)


def run_directory(train_cfg):
    if train_cfg.get("resume_path"):
        return Path(train_cfg["resume_path"]).resolve().parent
    if train_cfg.get("use_output_dir_as_run_dir", False):
        return Path(train_cfg["output_dir"])
    return Path(train_cfg["output_dir"]) / f"{train_cfg.get('run_name', 'moco')}_{datetime.now():%Y%m%d_%H%M%S}"


def scheduler_lambda(step, warmup_steps, decay_start, total_steps, minimum_ratio):
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    if step < decay_start:
        return 1.0
    progress = (step - decay_start) / max(1, total_steps - decay_start)
    return minimum_ratio + (1.0 - minimum_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def _capture_resume_state(sampler, augmentation_generator, device):
    state = {
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
        "augmentation_rng": augmentation_generator.get_state().cpu(),
    }
    if device.type == "cuda":
        state["cuda_rng"] = torch.cuda.get_rng_state(device).cpu()
    if hasattr(sampler, "state_dict"):
        state["sampler"] = sampler.state_dict()
    return state


def _gather_resume_states(local_state, distributed):
    if not distributed:
        return [local_state]
    states = [None] * dist.get_world_size()
    dist.all_gather_object(states, local_state)
    return states


def _restore_resume_state(checkpoint, sampler, augmentation_generator, device, rank, world_size):
    states = checkpoint.get("resume_state_by_rank")
    if not states:
        raise RuntimeError(
            "The selected checkpoint predates strict resume support; "
            "use it only as a weight/optimizer warm start."
        )
    if len(states) != world_size:
        raise RuntimeError(
            f"Checkpoint has {len(states)} rank states, but current world_size={world_size}."
        )
    state = states[rank]
    random.setstate(state["python_rng"])
    np.random.set_state(state["numpy_rng"])
    torch.set_rng_state(state["torch_rng"].cpu())
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda_rng"].cpu(), device=device)
    augmentation_generator.set_state(state["augmentation_rng"].cpu())
    if "sampler" in state and hasattr(sampler, "load_state_dict"):
        sampler.load_state_dict(state["sampler"])


def save_checkpoint(path, model, optimizer, scheduler, scaler, epoch, step, cfg, resume_state_by_rank, best_validation_loss=None):
    torch.save(
        {
            "model": unwrap_model(model).state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "optimizer_step": step,
            "config": cfg,
            "resume_state_by_rank": resume_state_by_rank,
            "best_validation_loss": best_validation_loss,
        },
        path,
    )



@torch.no_grad()
def run_validation(model, loader, student_augmenter, device, distributed):
    if loader is None:
        return None
    model.eval()
    total_loss = torch.zeros(1, device=device)
    total_positive = torch.zeros(1, device=device)
    total_negative = torch.zeros(1, device=device)
    total_samples = torch.zeros(1, device=device)
    for batch in loader:
        signal = batch["signal"].to(device, non_blocking=True)
        query_channel_mask, query_time_patch_ids = student_augmenter(signal)
        output = model(
            signal,
            signal,
            query_channel_mask=query_channel_mask,
            query_time_patch_ids=query_time_patch_ids,
            update_state=False,
        )
        batch_size = signal.shape[0]
        total_loss += output["loss"] * batch_size
        total_positive += output["positive_similarity"] * batch_size
        total_negative += output["negative_similarity"] * batch_size
        total_samples += batch_size
    if distributed and dist.is_available() and dist.is_initialized():
        dist.all_reduce(total_loss)
        dist.all_reduce(total_positive)
        dist.all_reduce(total_negative)
        dist.all_reduce(total_samples)
    if total_samples.item() == 0:
        return None
    return {
        "loss": (total_loss / total_samples).item(),
        "positive_similarity": (total_positive / total_samples).item(),
        "negative_similarity": (total_negative / total_samples).item(),
        "samples": int(total_samples.item()),
    }

def run_pretraining(cfg):
    info = setup_distributed_if_needed(cfg)
    setup_seed(int(cfg["train"]["seed"]))
    device = build_device(cfg["train"]["device"])
    if info["enabled"] and device.type == "cuda":
        torch.cuda.set_device(info["local_rank"])
        device = torch.device("cuda", info["local_rank"])

    data_cfg, model_cfg, train_cfg = cfg["data"], cfg["model"], cfg["train"]
    validation_cfg = cfg.get("validation", {})
    dataset = TarShardDataset(
        data_cfg["manifest_path"],
        max_records=data_cfg.get("max_records"),
        seed=train_cfg["seed"],
        split="train",
    )
    batches = infer_batch_steps_per_epoch(
        dataset,
        train_cfg["batch_size"],
        float(data_cfg.get("sampling_alpha", 1.0)),
        info["world_size"],
    )
    counts = [dataset.dataset_sample_counts.get(name, 0) for name in dataset.dataset_names]
    sampler = DatasetBatchSampler(
        dataset.sample_dataset_ids,
        dataset.dataset_names,
        counts,
        train_cfg["batch_size"],
        batches,
        sampling_alpha=float(data_cfg.get("sampling_alpha", 1.0)),
        num_replicas=info["world_size"],
        rank=info["rank"],
        seed=train_cfg["seed"],
        sampling_mode=str(data_cfg.get("train_sampling_mode", "random")),
        sample_tar_ids=dataset.sample_tar_ids,
        tar_global_num_tars=int(data_cfg.get("tar_global_num_tars", 64)),
    )
    workers = int(data_cfg["num_workers"])
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=workers,
        collate_fn=collate_fn,
        pin_memory=True,
        persistent_workers=workers > 0,
        prefetch_factor=int(data_cfg.get("prefetch_factor", 1)) if workers > 0 else None,
    )

    val_dataset = TarShardDataset(
        data_cfg["manifest_path"],
        max_records=data_cfg.get("val_max_records"),
        seed=train_cfg["seed"],
        split="val",
    )
    val_loader = None
    if validation_cfg.get("enabled", True) and len(val_dataset) > 0:
        val_sampler = None
        if info["enabled"]:
            val_sampler = torch.utils.data.DistributedSampler(
                val_dataset, num_replicas=info["world_size"], rank=info["rank"], shuffle=False
            )
        val_workers = int(validation_cfg.get("num_workers", data_cfg["num_workers"]))
        val_loader = DataLoader(
            val_dataset,
            batch_size=int(validation_cfg.get("batch_size", train_cfg["batch_size"])),
            shuffle=False,
            sampler=val_sampler,
            num_workers=val_workers,
            collate_fn=collate_fn,
            pin_memory=True,
            persistent_workers=val_workers > 0,
            prefetch_factor=int(validation_cfg.get("prefetch_factor", data_cfg.get("prefetch_factor", 1))) if val_workers > 0 else None,
        )

    model = MoCoEEG(
        queue_size=int(model_cfg["queue_size"]),
        momentum=float(model_cfg["momentum"]),
        temperature=float(model_cfg["temperature"]),
        projection_dim=int(model_cfg["projection_dim"]),
        projection_hidden_dim=int(model_cfg["projection_hidden_dim"]),
    ).to(device)
    if info["enabled"]:
        model = DDP(model, device_ids=[device.index] if device.type == "cuda" else None, broadcast_buffers=False)

    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=float(train_cfg["lr"]),
        betas=tuple(train_cfg["betas"]),
        eps=float(train_cfg["eps"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    total_steps = len(loader) * int(train_cfg["num_epochs"])
    warmup = max(1, int(total_steps * float(train_cfg["lr_warmup_ratio"])))
    decay_start = int(total_steps * float(train_cfg["lr_decay_start_ratio"]))
    floor = float(train_cfg["min_lr"]) / float(train_cfg["lr"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: scheduler_lambda(step, warmup, decay_start, total_steps, floor),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=train_cfg["precision"] == "fp16" and device.type == "cuda")
    augmentation_generator = torch.Generator(device=device)
    augmentation_generator.manual_seed(int(train_cfg["seed"]) + int(info["rank"]))
    student_augmenter = StudentChannelTimeTokenMask(
        **model_cfg["student_augmentation"],
        patch_size=unwrap_model(model).encoder_q.patch_size,
        generator=augmentation_generator,
    )
    output_dir = run_directory(train_cfg)
    output_dir.mkdir(parents=True, exist_ok=True)

    epoch_start, step = 0, 0
    best_validation_loss = float("inf")
    resume_path = train_cfg.get("resume_path")
    if resume_path:
        state = torch.load(resume_path, map_location=device, weights_only=False)
        unwrap_model(model).load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        epoch_start, step = int(state["epoch"]), int(state["optimizer_step"])
        best_validation_loss = float(state.get("best_validation_loss", float("inf")))
        _restore_resume_state(
            state, sampler, augmentation_generator, device,
            rank=info["rank"], world_size=info["world_size"],
        )

    if is_main_process():
        with (output_dir / "config.yaml").open("w", encoding="utf-8") as handle:
            yaml.safe_dump(cfg, handle, sort_keys=False)
        log_file = (output_dir / "train.log").open("a", buffering=1, encoding="utf-8")
        sys.stdout = _Tee(sys.stdout, log_file)
        sys.stderr = _Tee(sys.stderr, log_file)
        print(
            f"[Logging] run_dir={output_dir} train_log={output_dir / 'train.log'} "
            f"config={output_dir / 'config.yaml'}",
            flush=True,
        )
        print_training_info(
            cfg=cfg,
            output_dir=output_dir,
            device=device,
            dist_info=info,
            dataset=dataset,
            steps_per_epoch=len(loader),
            total_steps=total_steps,
        )

    start_time = time.perf_counter()
    initial_optimizer_step = step
    for epoch in range(epoch_start, int(train_cfg["num_epochs"])):
        sampler.set_epoch(epoch)
        model.train()
        for batch_index, batch in enumerate(loader):
            signal = batch["signal"].to(device, non_blocking=True)
            query_channel_mask, query_time_patch_ids = student_augmenter(signal)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=train_cfg["precision"] == "bf16" and device.type == "cuda",
            ):
                output = model(
                    signal, signal,
                    query_channel_mask=query_channel_mask,
                    query_time_patch_ids=query_time_patch_ids,
                )
            scaler.scale(output["loss"]).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg["grad_clip"]))
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            step += 1

            if is_main_process() and step % int(train_cfg["log_every"]) == 0:
                elapsed = time.perf_counter() - start_time
                completed_run_steps = max(step - initial_optimizer_step, 1)
                avg_step_time = elapsed / completed_run_steps
                rate = 1.0 / max(avg_step_time, 1e-6)
                print(
                    format_training_step(
                        epoch=epoch + 1,
                        step=step,
                        total_steps=total_steps,
                        loss=float(output["loss"].item()),
                        positive_similarity=float(output["positive_similarity"].item()),
                        negative_similarity=float(output["negative_similarity"].item()),
                        queue_ptr=int(output["queue_ptr"].item()),
                        lr=float(optimizer.param_groups[0]["lr"]),
                        avg_step_time=avg_step_time,
                        eta_seconds=(total_steps - step) / rate,
                    ),
                    flush=True,
                )


        validation = run_validation(
            model, val_loader, student_augmenter, device, info["enabled"]
        )
        if is_main_process():
            if validation is None:
                print(f"[Validation] epoch={epoch + 1} skipped: validation split is empty", flush=True)
            else:
                val_samples = validation["samples"]
                val_loss = validation["loss"]
                val_positive = validation["positive_similarity"]
                val_negative = validation["negative_similarity"]
                print(f"[Validation] epoch={epoch + 1} samples={val_samples} loss={val_loss:.4f} pos_sim={val_positive:.4f} neg_sim={val_negative:.4f} sim_gap={val_positive - val_negative:.4f} queue_locked=true ema_locked=true", flush=True)
            checkpoint_loss = validation["loss"] if validation is not None else float(output["loss"].item())
        resume_state_by_rank = _gather_resume_states(
            _capture_resume_state(sampler, augmentation_generator, device),
            info["enabled"],
        )
        if is_main_process():
            is_best = checkpoint_loss < best_validation_loss
            if is_best:
                best_validation_loss = checkpoint_loss
            save_checkpoint(
                output_dir / "checkpoint_last.pth", model, optimizer, scheduler, scaler,
                epoch + 1, step, cfg, resume_state_by_rank, best_validation_loss,
            )
            if is_best:
                save_checkpoint(
                    output_dir / "checkpoint_best.pth", model, optimizer, scheduler, scaler,
                    epoch + 1, step, cfg, resume_state_by_rank, best_validation_loss,
                )
                print(
                    f"[Checkpoint] epoch={epoch + 1} validation_loss={best_validation_loss:.4f} "
                    f"saved={output_dir / 'checkpoint_best.pth'}",
                    flush=True,
                )
            if not train_cfg.get("save_last_only", False):
                save_checkpoint(
                    output_dir / f"epoch_{epoch + 1:04d}_loss_{checkpoint_loss:.4f}.pth",
                    model, optimizer, scheduler, scaler, epoch + 1, step, cfg,
                    resume_state_by_rank,
                )
    cleanup_distributed()
