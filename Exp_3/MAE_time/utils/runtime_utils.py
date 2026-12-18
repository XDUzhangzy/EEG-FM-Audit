from __future__ import annotations

import argparse
import os
import random
from typing import Any, Dict

import numpy as np
import torch

from utils import misc


def startup_log(message: str) -> None:
    rank = os.environ.get("RANK", "?")
    local_rank = os.environ.get("LOCAL_RANK", "?")
    pid = os.getpid()
    print(f"[Startup][pid={pid}][rank={rank}][local_rank={local_rank}] {message}", flush=True)


def build_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def is_distributed_initialized() -> bool:
    return misc.is_dist_avail_and_initialized()


def get_rank() -> int:
    return misc.get_rank()


def get_world_size() -> int:
    return misc.get_world_size()


def is_main_process() -> bool:
    return misc.is_main_process()


def setup_distributed_if_needed(cfg: Dict[str, Any]) -> Dict[str, Any]:
    distributed_cfg = cfg["train"].get("distributed", {})
    enabled = bool(distributed_cfg.get("enabled", False))
    if enabled and not is_distributed_initialized():
        args = argparse.Namespace(
            dist_on_itp=bool(distributed_cfg.get("dist_on_itp", False)),
            dist_url=str(distributed_cfg.get("dist_url", "env://")),
            dist_backend=str(distributed_cfg.get("backend", "nccl")),
            world_size=int(distributed_cfg.get("world_size", 1)),
            rank=int(distributed_cfg.get("rank", 0)),
            gpu=distributed_cfg.get("gpu"),
            local_rank=int(distributed_cfg.get("local_rank", -1)),
        )
        if args.gpu is None:
            args.gpu = max(args.local_rank, 0)
        misc.init_distributed_mode(args)
    using_distributed = is_distributed_initialized()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = get_rank()
    world_size = get_world_size()
    return {
        "enabled": using_distributed,
        "local_rank": local_rank,
        "rank": rank,
        "world_size": world_size,
    }


def cleanup_distributed() -> None:
    misc.cleanup_distributed()


def setup_seed(seed: int, deterministic: bool = True) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def unwrap_model(model):
    return model.module if hasattr(model, "module") else model
