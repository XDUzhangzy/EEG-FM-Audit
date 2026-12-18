from __future__ import annotations

from pathlib import Path
from typing import Any, Optional


def format_duration(seconds: float) -> str:
    total_seconds = max(int(round(seconds)), 0)
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}h {minutes:02d}m {seconds:02d}s"


def print_training_info(
    *,
    cfg: dict[str, Any],
    output_dir: Path,
    device: Any,
    dist_info: dict[str, Any],
    dataset: Any,
    steps_per_epoch: int,
    total_steps: int,
) -> None:
    model, train, data = cfg["model"], cfg["train"], cfg["data"]
    per_device_batch = int(train["batch_size"])
    world_size = int(dist_info["world_size"])
    global_batch = per_device_batch * world_size

    print("[Training_Info] =======================================", flush=True)
    print(
        f"[Training_Info] output_dir={output_dir} resume_path={train.get('resume_path')} "
        f"device={device}",
        flush=True,
    )
    print(
        f"[Training_Info] distributed={dist_info['enabled']} world_size={world_size} "
        f"rank={dist_info['rank']} local_rank={dist_info['local_rank']}",
        flush=True,
    )
    print(
        f"[Training_Info] per_device_batch={per_device_batch} global_batch={global_batch} "
        f"epochs={train['num_epochs']} steps_per_epoch={steps_per_epoch} total_steps={total_steps}",
        flush=True,
    )
    print(
        f"[Dataset_Info] manifest={data['manifest_path']} train_records={len(dataset)} "
        f"sampler={data.get('train_sampling_mode', 'random')} "
        f"sampling_alpha={data.get('sampling_alpha', 1.0)}",
        flush=True,
    )
    print(f"[Dataset_Info] sample_counts={dataset.dataset_sample_counts}", flush=True)
    print(
        f"[Model_Info] backbone=MultiscaleContrastiveBackbone projection_dim={model['projection_dim']} "
        f"projection_hidden_dim={model['projection_hidden_dim']}",
        flush=True,
    )
    print(
        f"[MoCo_Info] queue_size={model['queue_size']} momentum={model['momentum']} "
        f"temperature={model['temperature']}",
        flush=True,
    )
    print(f"[StudentAugmentation_Info] {model.get('student_augmentation', {})}", flush=True)
    print(
        f"[Optimizer_Info] AdamW lr={train['lr']} min_lr={train['min_lr']} "
        f"betas={train['betas']} eps={train['eps']} weight_decay={train['weight_decay']} "
        f"warmup_ratio={train['lr_warmup_ratio']} decay_start_ratio={train['lr_decay_start_ratio']} "
        f"grad_clip={train['grad_clip']} precision={train['precision']}",
        flush=True,
    )
    print(
        f"[Runtime_Info] num_workers={data['num_workers']} pin_memory=true "
        f"persistent_workers={int(data['num_workers']) > 0} seed={train['seed']} "
        f"log_every={train['log_every']}",
        flush=True,
    )
    print(f"[Config] model={model}", flush=True)
    print(f"[Config] data={data}", flush=True)
    print(f"[Config] train={train}", flush=True)
    print("[Training_Info] =======================================", flush=True)


def format_training_step(
    *, epoch: int, step: int, total_steps: int, loss: float,
    positive_similarity: float, queue_ptr: int, lr: float,
    avg_step_time: float, eta_seconds: float,
) -> str:
    return (
        f"[Train] epoch={epoch} step={step}/{total_steps} "
        f"loss={loss:.4f} pos_sim={positive_similarity:.4f} queue_ptr={queue_ptr} "
        f"lr={lr:.3e} step_time={avg_step_time:.3f}s eta={format_duration(eta_seconds)}"
    )

def format_subject_queue_step(*, epoch, step, total_steps, loss, pos_sim, neg_sim, valid_negatives, queue_fill, lr, step_time, eta_seconds):
    return (
        f"[Train] epoch={epoch} step={step}/{total_steps} loss={loss:.4f} pos_sim={pos_sim:.4f} "
        f"neg_sim={neg_sim:.4f} sim_gap={pos_sim - neg_sim:.4f} "
        f"valid_negatives={valid_negatives:.1f} queue_fill={queue_fill:.1%} lr={lr:.3e} "
        f"step_time={step_time:.3f}s eta={format_duration(eta_seconds)}"
    )
