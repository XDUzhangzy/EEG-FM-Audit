"""MAE encoder adapter shared by Exp_2 linear probing and analysis."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch
from torch import nn
import yaml

ROOT = Path(__file__).resolve().parent
MAE_ROOT = ROOT.parent / "MAE"
sys.path.insert(0, str(MAE_ROOT))
from model.mae_model import MAEModel

spec = importlib.util.spec_from_file_location("mae_channel_utils", MAE_ROOT / "utils" / "channel_utils.py")
channel_utils = importlib.util.module_from_spec(spec)
spec.loader.exec_module(channel_utils)


def discover():
    output = {}
    for root in (MAE_ROOT / "checkpoints", MAE_ROOT / "outputs"):
        for directory in root.glob("ratio_*_pretrain"):
            name = directory.name.removesuffix("_pretrain")
            best = sorted(directory.glob("checkpoint_best_epoch_*.pth"))
            path = best[-1] if best else directory / "checkpoint_last.pth"
            if path.is_file() and name not in output:
                output[name] = path
    return dict(sorted(output.items(), key=lambda pair: float(pair[0].split("_")[1]), reverse=True))


class BackboneAdapter(nn.Module):
    def __init__(self, model_name, channel_names, n_times, training_mode="LP"):
        super().__init__()
        self.model_name = model_name
        self.input_channel_names = list(channel_names)
        self.input_n_chans = len(channel_names)
        self.input_sfreq = self.checkpoint_sfreq = 200
        self.backbone_n_times = n_times
        self.channel_policy = "named_mae_vocabulary"
        vocabulary = channel_utils.DEFAULT_CHANNEL_LIST
        canonical = [channel_utils.canonicalize_channel_name(n) for n in channel_names]
        keep = [i for i, name in enumerate(canonical) if name in vocabulary]
        if not keep:
            raise ValueError(f"No channels match MAE vocabulary: {channel_names}")
        self.channel_names = [channel_names[i] for i in keep]
        self.register_buffer("input_channel_indices", torch.tensor(keep), persistent=False)
        self.register_buffer("channel_ids", torch.tensor([vocabulary.index(canonical[i]) for i in keep]), persistent=False)
        excluded = [name for i, name in enumerate(channel_names) if i not in keep]
        if excluded:
            print(f"[channels] excluded unsupported: {excluded}", flush=True)

        if model_name == "random_init":
            cfg = yaml.safe_load((MAE_ROOT / "config" / "pretrain_mae.yaml").read_text())
            state = None
        else:
            path = discover().get(model_name)
            if path is None:
                raise FileNotFoundError(f"No MAE checkpoint for {model_name}")
            state = torch.load(path, map_location="cpu", weights_only=False)
            cfg = state.get("config") or state.get("cfg")
            if cfg is None:
                raise ValueError(f"No model config in {path}")
        mc = cfg["model"]
        self.backbone = MAEModel(embed_dim=mc["embed_dim"], patch_size=mc["patch_size"],
            num_channels=mc["num_channels"], max_time_patches=mc["max_time_patches"],
            dropout_input=mc["dropout_input"], encoder_cfg=mc["encoder"], decoder_cfg=mc["decoder"])
        if n_times % self.backbone.patch_size:
            raise ValueError(f"Input length {n_times} is not divisible by MAE patch size {self.backbone.patch_size}")
        if n_times // self.backbone.patch_size > self.backbone.max_time_patches:
            raise ValueError(f"Input length {n_times} exceeds MAE maximum time patches")
        if state is not None:
            weights = state["model"]
            if any(k.startswith("backbone.") for k in weights):
                weights = {k.removeprefix("backbone."): v for k, v in weights.items() if k.startswith("backbone.")}
            self.backbone.load_state_dict(weights, strict=True)
            print(f"[weights] loaded {path}", flush=True)
        else:
            print("[weights] random initialization (checkpoint loading skipped)", flush=True)
        if training_mode == "LP":
            for parameter in self.back.parameters():
                parameter.requires_grad_(False)

    @property
    def back(self):
        return self.backbone

    def forward(self, x):
        x = x.index_select(1, self.input_channel_indices)
        patches = self.backbone.feature_extractor.patchify(x)
        b, c, t, _ = patches.shape
        tokens = self.backbone.input_dropout(self.backbone.feature_extractor.project_patches(patches))
        pos = self.backbone.channel_embedding(self.channel_ids).unsqueeze(1) + self.backbone.time_embedding[:, :t]
        tokens = tokens.reshape(b, c * t, self.backbone.embed_dim) + pos.reshape(1, c * t, self.backbone.embed_dim)
        return self.backbone.encoder(tokens).mean(dim=1)
