"""Frozen contrastive query encoder adapter for Exp_5 evaluation."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
EXP5_ROOT = HERE.parent
BRANCHES = {
    "evaluation_Random_neg_CL_MoCo_007": "Random_neg_CL_MoCo_007",
    "evaluation_sub_conditioned_neg_CL": "sub_conditioned_neg_CL",
}
if HERE.name not in BRANCHES:
    raise RuntimeError(f"Unknown Exp_5 evaluation directory: {HERE}")
BRANCH = BRANCHES[HERE.name]
CHECKPOINT = EXP5_ROOT / BRANCH / "outputs" / "checkpoint_best.pth"
sys.path.insert(0, str(EXP5_ROOT))
from backbone.backbone import MultiscaleContrastiveBackbone
from backbone.utils.channel_utils import CHANNEL_TO_INDEX, canonicalize_channel_name


def discover():
    return {"checkpoint_best": CHECKPOINT} if CHECKPOINT.is_file() else {}


class BackboneAdapter(nn.Module):
    """Return mean query-encoder tokens for the available named channels."""

    def __init__(self, model_name, channel_names, n_times, training_mode="LP"):
        super().__init__()
        if model_name != "checkpoint_best" or not CHECKPOINT.is_file():
            raise FileNotFoundError(f"Missing approved checkpoint: {CHECKPOINT}")
        self.model_name = model_name
        self.input_channel_names = list(channel_names)
        self.input_n_chans = len(channel_names)
        self.input_sfreq = self.checkpoint_sfreq = 200
        self.backbone_n_times = int(n_times)
        self.channel_policy = "named_contrastive_vocabulary"
        canonical = [canonicalize_channel_name(name) for name in channel_names]
        keep = [i for i, name in enumerate(canonical) if name in CHANNEL_TO_INDEX]
        if not keep:
            raise ValueError(f"No channels match the pretrained vocabulary: {channel_names}")
        self.channel_names = [channel_names[i] for i in keep]
        self.register_buffer("input_channel_indices", torch.tensor(keep, dtype=torch.long), persistent=False)
        self.register_buffer("channel_ids", torch.tensor([CHANNEL_TO_INDEX[canonical[i]] for i in keep], dtype=torch.long), persistent=False)
        excluded = [name for i, name in enumerate(channel_names) if i not in keep]
        if excluded:
            print(f"[channels] excluded unsupported: {excluded}", flush=True)

        self.backbone = MultiscaleContrastiveBackbone()
        if n_times % self.backbone.patch_size:
            raise ValueError(f"Input length {n_times} is not divisible by patch size {self.backbone.patch_size}")
        if n_times // self.backbone.patch_size > self.backbone.max_time_patches:
            raise ValueError(f"Input length {n_times} exceeds the pretrained positional limit")
        checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
        weights = checkpoint.get("model")
        if not isinstance(weights, dict):
            raise KeyError(f"Missing model state in {CHECKPOINT}")
        weights = {name.removeprefix("encoder_q."): value
                   for name, value in weights.items() if name.startswith("encoder_q.")}
        if not weights:
            raise KeyError(f"No encoder_q tensors found in {CHECKPOINT}")
        self.backbone.load_state_dict(weights, strict=True)
        print(f"[weights] loaded query encoder: {CHECKPOINT} ({len(weights)} tensors)", flush=True)
        if training_mode.upper() == "LP":
            for parameter in self.backbone.parameters():
                parameter.requires_grad_(False)

    def forward(self, x):
        x = x.index_select(1, self.input_channel_indices)
        return self.backbone(x, channel_ids=self.channel_ids)
