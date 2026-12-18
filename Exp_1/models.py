"""Backbone adapters with checkpoint-faithful channel and sampling-rate handling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn
from torchaudio.functional import resample as bandlimited_resample

from utils.electrodes import (
    allowed_channel_indices,
    chs_info as build_chs_info,
    scalp_eeg_indices,
    positions_from_reve,
)

PROJECT_ROOT = Path(__file__).parent.parent
MODEL_ROOT = PROJECT_ROOT / "Well_Known_FM_Models"
MODEL_PATHS = {
    "eegpt": MODEL_ROOT / "EEGPT" / "braindecode" / "model.safetensors",
    "cbramod": MODEL_ROOT / "CBraMod" / "braindecode" / "model.safetensors",
    "labram": MODEL_ROOT / "LaBraM" / "braindecode" / "model.safetensors",
    "reve": MODEL_ROOT / "REVE" / "braindecode" / "model.safetensors",
    "biot": MODEL_ROOT / "BIOT" / "model.safetensors",
}


@dataclass(frozen=True)
class ModelSpec:
    checkpoint_sfreq: int
    channel_policy: str


# These rates are taken from the released local checkpoint configurations and
# official model releases, not inferred from downstream window length.
MODEL_SPECS = {
    "eegpt": ModelSpec(250, "named_embeddings"),
    "labram": ModelSpec(200, "spatial_interpolation_to_128"),
    "cbramod": ModelSpec(200, "channel_agnostic_acpe"),
    "reve": ModelSpec(200, "four_dimensional_positions"),
    "biot": ModelSpec(200, "spatial_interpolation_to_biot_tcp18"),
}


def _adapted_n_times(n_times: int, source_sfreq: int, target_sfreq: int) -> int:
    """Return the exact sample count after model-specific resampling."""
    numerator = n_times * target_sfreq
    if numerator % source_sfreq:
        raise ValueError(
            "The sampling-rate conversion does not yield an integral number of "
            f"samples: n_times={n_times}, {source_sfreq} Hz -> {target_sfreq} Hz."
        )
    return numerator // source_sfreq


def _resample_for_backbone(
    x: torch.Tensor,
    *,
    source_sfreq: int,
    target_sfreq: int,
) -> torch.Tensor:
    """Apply only the sampling-rate change required by a released backbone."""
    if source_sfreq == target_sfreq:
        return x
    return bandlimited_resample(x, orig_freq=source_sfreq, new_freq=target_sfreq)


def load_matching(module: nn.Module, path: Path, prefix: str = "") -> None:
    """Load only checkpoint tensors whose names and shapes match exactly."""
    state = load_file(str(path))
    if prefix:
        state = {
            key.removeprefix(prefix): value
            for key, value in state.items()
            if key.startswith(prefix)
        }

    own = module.state_dict()
    compatible = {
        key: value
        for key, value in state.items()
        if key in own and own[key].shape == value.shape
    }
    module.load_state_dict(compatible, strict=False)
    print(
        f"[weights] {path.parent.parent.name if path.name == 'model.safetensors' else path.parent.name}: "
        f"loaded {len(compatible)}/{len(state)} compatible tensors",
        flush=True,
    )


def load_labram(module: nn.Module, path: Path) -> None:
    """Load LaBraM and resize only its learned temporal embedding."""
    state = load_file(str(path))
    temporal_embedding = state.pop("temporal_embedding")
    own = module.state_dict()
    compatible = {
        key: value
        for key, value in state.items()
        if key in own and own[key].shape == value.shape
    }
    module.load_state_dict(compatible, strict=False)

    resized = F.interpolate(
        temporal_embedding.transpose(1, 2),
        size=module.temporal_embedding.shape[1],
        mode="linear",
        align_corners=False,
    ).transpose(1, 2)
    module.temporal_embedding.data.copy_(resized.to(module.temporal_embedding))
    print(
        f"[weights] LaBraM: loaded {len(compatible)}/{len(state)} compatible tensors; "
        "resized temporal_embedding",
        flush=True,
    )


class BackboneAdapter(nn.Module):
    """Expose one pooled representation while preserving each model's input policy."""

    def __init__(
        self,
        model_name: str,
        channel_names: Sequence[str],
        n_times: int,
        training_mode: str = "LP",
        input_sfreq: int = 200,
    ):
        super().__init__()
        self.model_name = model_name.lower()
        self.training_mode = training_mode.upper()
        if self.model_name not in MODEL_SPECS:
            raise ValueError(f"Unknown model: {model_name}")

        self.input_channel_names = list(channel_names)
        self.input_n_chans = len(self.input_channel_names)
        self.register_buffer(
            "input_channel_indices",
            torch.arange(self.input_n_chans, dtype=torch.long),
            persistent=False,
        )
        self.channel_names = list(self.input_channel_names)
        self.input_sfreq = input_sfreq
        self.checkpoint_sfreq = MODEL_SPECS[self.model_name].checkpoint_sfreq
        self.channel_policy = MODEL_SPECS[self.model_name].channel_policy
        self.backbone_n_times = _adapted_n_times(
            n_times,
            source_sfreq=input_sfreq,
            target_sfreq=self.checkpoint_sfreq,
        )

        if self.model_name == "eegpt":
            from braindecode.models.eegpt import CHANNEL_DICT

            selected = allowed_channel_indices(
                self.input_channel_names,
                CHANNEL_DICT.keys(),
            )
            if not selected:
                raise ValueError("EEGPT: no input channels match its pretrained name table.")
            if len(selected) != self.input_n_chans:
                removed = [
                    self.input_channel_names[index]
                    for index in range(self.input_n_chans)
                    if index not in set(selected)
                ]
                print(
                    f"[channels] EEGPT excluded unsupported channels: {removed}",
                    flush=True,
                )
            self.input_channel_indices = torch.tensor(selected, dtype=torch.long)
            self.channel_names = [
                self.input_channel_names[index] for index in selected
            ]

        trainable = self.training_mode == "FT"

        if self.model_name == "eegpt":
            from braindecode.models import EEGPT

            info = build_chs_info(self.channel_names)
            self.backbone = EEGPT(
                n_outputs=1,
                n_chans=len(info),
                n_times=self.backbone_n_times,
                sfreq=self.checkpoint_sfreq,
                chs_info=info,
                patch_size=64,
                patch_stride=32,
                embed_num=4,
                embed_dim=512,
                depth=8,
                num_heads=8,
                chan_proj_type="none",
            )
            load_matching(
                self.backbone.target_encoder,
                MODEL_PATHS["eegpt"],
                prefix="target_encoder.",
            )

        elif self.model_name == "cbramod":
            from braindecode.models import CBraMod

            self.backbone = CBraMod(
                n_outputs=1,
                n_chans=self.input_n_chans,
                n_times=self.backbone_n_times,
                sfreq=self.checkpoint_sfreq,
                return_encoder_output=True,
            )
            load_matching(self.backbone, MODEL_PATHS["cbramod"])

        elif self.model_name == "biot":
            from braindecode.models import InterpolatedBIOT

            selected = scalp_eeg_indices(self.input_channel_names)
            if not selected:
                raise ValueError("BIOT: no input channels have standard scalp coordinates.")
            self.input_channel_indices = torch.tensor(selected, dtype=torch.long)
            self.channel_names = [self.input_channel_names[index] for index in selected]
            if len(selected) != self.input_n_chans:
                removed = [
                    self.input_channel_names[index]
                    for index in range(self.input_n_chans)
                    if index not in set(selected)
                ]
                print(
                    f"[channels] BIOT excluded channels without scalp locations: {removed}",
                    flush=True,
                )
            info = build_chs_info(self.channel_names)
            self.backbone = InterpolatedBIOT(
                chs_info=info,
                n_outputs=1,
                n_times=self.backbone_n_times,
                sfreq=self.checkpoint_sfreq,
                interpolation_mode="name_match",
                interpolation_method="spline",
                trainable=trainable,
            )
            load_matching(self.backbone, MODEL_PATHS["biot"])

        elif self.model_name == "labram":
            from braindecode.models import InterpolatedLaBraM

            selected = scalp_eeg_indices(self.input_channel_names)
            if not selected:
                raise ValueError("LaBraM: no input channels have standard scalp coordinates.")
            self.input_channel_indices = torch.tensor(selected, dtype=torch.long)
            self.channel_names = [self.input_channel_names[index] for index in selected]
            if len(selected) != self.input_n_chans:
                removed = [
                    self.input_channel_names[index]
                    for index in range(self.input_n_chans)
                    if index not in set(selected)
                ]
                print(f"[channels] LaBraM excluded channels without scalp locations: {removed}", flush=True)
            info = build_chs_info(self.channel_names)
            self.backbone = InterpolatedLaBraM(
                chs_info=info,
                n_outputs=1,
                n_times=self.backbone_n_times,
                sfreq=self.checkpoint_sfreq,
                patch_size=200,
                embed_dim=200,
                num_layers=12,
                num_heads=10,
                interpolation_mode="name_match",
                interpolation_method="spline",
                trainable=trainable,
            )
            load_labram(self.backbone, MODEL_PATHS["labram"])

        else:
            from braindecode.models import REVE

            self.backbone = REVE(
                n_outputs=1,
                n_chans=self.input_n_chans,
                n_times=self.backbone_n_times,
                sfreq=self.checkpoint_sfreq,
                embed_dim=512,
                depth=22,
                heads=8,
                patch_size=200,
                patch_overlap=20,
                attention_pooling=True,
            )
            load_matching(self.backbone, MODEL_PATHS["reve"])
            selected = allowed_channel_indices(
                self.input_channel_names,
                self.backbone._position_bank.position_names,
            )
            if not selected:
                raise ValueError("REVE: no input channels match its position bank.")
            self.input_channel_indices = torch.tensor(selected, dtype=torch.long)
            self.channel_names = [self.input_channel_names[index] for index in selected]
            if len(selected) != self.input_n_chans:
                removed = [
                    self.input_channel_names[index]
                    for index in range(self.input_n_chans)
                    if index not in set(selected)
                ]
                print(f"[channels] REVE excluded channels without position-bank entries: {removed}", flush=True)
            self.register_buffer(
                "positions",
                positions_from_reve(self.backbone, self.channel_names),
                persistent=False,
            )

        if self.training_mode == "LP":
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False
            self.backbone.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.training_mode == "LP":
            self.backbone.eval()
        return self

    def _adapt_channels(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] != self.input_n_chans:
            raise ValueError(
                f"{self.model_name}: expected {self.input_n_chans} source channels, "
                f"received {x.shape[1]}."
            )
        return x.index_select(1, self.input_channel_indices.to(x.device))

    def _adapt_time_axis(self, x: torch.Tensor) -> torch.Tensor:
        x = _resample_for_backbone(
            x,
            source_sfreq=self.input_sfreq,
            target_sfreq=self.checkpoint_sfreq,
        )
        if x.shape[-1] != self.backbone_n_times:
            raise RuntimeError(
                f"{self.model_name}: resampling produced {x.shape[-1]} samples, "
                f"expected {self.backbone_n_times}."
            )
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._adapt_channels(x)
        x = self._adapt_time_axis(x)

        if self.model_name == "eegpt":
            output = self.backbone(x, return_features=True)["features"]
            output = output.view(x.shape[0], -1, self.backbone.embed_num, self.backbone.embed_dim)
            return output.mean((1, 2))

        if self.model_name == "cbramod":
            output = self.backbone(x, return_features=True)["features"]
            return output.mean((1, 2))

        if self.model_name == "biot":
            return self.backbone(x, return_features=True)["features"]

        if self.model_name == "labram":
            return self.backbone(x, return_features=True)["cls_token"]

        positions = self.positions.to(device=x.device, dtype=x.dtype)
        positions = positions.unsqueeze(0).expand(x.shape[0], -1, -1)
        output = self.backbone(x, pos=positions, return_features=True)["features"]
        return self.backbone._attention_pooling(output)


class LinearClassifier(nn.Module):
    def __init__(self, backbone: BackboneAdapter, n_outputs: int, n_times: int):
        super().__init__()
        self.backbone = backbone
        with torch.no_grad():
            dim = backbone(
                torch.zeros(1, backbone.input_n_chans, n_times)
            ).shape[-1]
        self.head = nn.Linear(dim, n_outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))
