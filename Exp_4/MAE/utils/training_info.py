from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


def format_duration(seconds: float) -> str:
    total_minutes = max(int(round(seconds / 60.0)), 0)
    return f"{total_minutes // 60:02d} h {total_minutes % 60:02d} min"


def print_training_info(*, cfg: dict[str, Any], output_dir: Path, device: Any, dist_info: dict[str, Any], dataset: Any, batch_steps: int, total_steps: int, objective_audit: list[dict[str, Any]]) -> None:
    model, train, data = cfg["model"], cfg["train"], cfg["data"]
    world_size = int(dist_info["world_size"])
    batch_size = int(train["batch_size"])
    total_tokens = int(model["num_channels"]) * int(model["max_time_patches"])
    visible_tokens = int(total_tokens * (1.0 - float(model["mask_ratio"])))
    print("[Training_Info] =======================================", flush=True)
    print(f"[Training_Info] output_dir={output_dir} resume_path={train.get('resume_path')} device={device}", flush=True)
    print(f"[Training_Info] distributed.enabled={dist_info['enabled']} world_size={world_size} rank={dist_info['rank']} local_rank={dist_info['local_rank']}", flush=True)
    print(f"[Training_Info] per_device_batch_size={batch_size} global_batch_size={batch_size * world_size} epochs={train['num_epochs']} steps_per_epoch={batch_steps} total_steps={total_steps}", flush=True)
    print(f"[Dataset_Info] manifest_path={data['manifest_path']} train_records={len(dataset)} sampler=sadmr_dataset_balanced_tar_local", flush=True)
    print(f"[Dataset_Info] dataset_sample_counts={dataset.dataset_sample_counts}", flush=True)
    print(f"[Dataset_Info] dataset_subject_counts={getattr(dataset, 'dataset_subject_counts', {})}", flush=True)
    print(f"[Model_Info] channels={model['num_channels']} patch_size={model['patch_size']} max_time_patches={model['max_time_patches']} time_position_encoding=fixed_sinusoidal embed_dim={model['embed_dim']} input_dropout={model['dropout_input']}", flush=True)
    print(f"[Model_Info] mask_ratio={model['mask_ratio']} mask_span={model['mask_span']} total_tokens={total_tokens} visible_tokens={visible_tokens} encoder={model['encoder']} decoder={model['decoder']}", flush=True)
    differing_targets=sum(not check["target_equals_raw"] for check in objective_audit)
    print(f"[Objective_Info] target=subjectwise_ea_signal(W_subject@raw_signal) encoder_input=raw_signal_visible_tokens_only loss=masked_patch_mse audit=passed targets_different_from_raw={differing_targets}/{len(objective_audit)} decoder_input=visible_embeddings_plus_mask_tokens", flush=True)
    print(f"[Optimizer_Info] optimizer=AdamW lr={train['lr']} min_lr={train['min_lr']} betas={train['betas']} eps={train['eps']} weight_decay={train['weight_decay']} lr_warmup_ratio={train['lr_warmup_ratio']} lr_decay_start_ratio={train['lr_decay_start_ratio']} grad_clip={train['grad_clip']} precision={train['precision']}", flush=True)
    print(f"[Runtime_Info] num_workers={data['num_workers']} pin_memory=true persistent_workers={data['num_workers'] > 0} seed={train['seed']} log_every={train['log_every']}", flush=True)
    print(f"[Config] model={model}", flush=True)
    print(f"[Config] data={data}", flush=True)
    print(f"[Config] train={train}", flush=True)
    print("[Training_Info] =======================================", flush=True)


@torch.no_grad()
def format_training_step(*, epoch: int, step: int, total_steps: int, output: dict[str, torch.Tensor], lr: float, step_time: float, eta_seconds: float) -> str:
    return (
        f"[Train] e={epoch} step={step}/{total_steps} loss={output['loss'].item():.4f} "
        f"train_mse={output['loss_mse'].item():.4f} lr={lr:.2e} "
        f"step_time={step_time:.2f}s remainder_time={format_duration(eta_seconds)}"
    )
