"""Reconstruct downstream or pretraining samples using pretrained MAE."""
import argparse
import importlib.util
import io
import json
import sys
import tarfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "Exp_1"))
from dataloader import DATASET_NAMES, make_loaders
from utils.colors import configure_plot_font
from mae_adapter import BackboneAdapter, MAE_ROOT, channel_utils, discover

PRETRAIN_DATASETS = {
    "SEED_webdataset": "SEED", "SEED_VII_webdataset": "SEED_VII",
    "TSU_SSVEP_webdataset": "TSU_SSVEP_webdataset",
    "Stieger21_webdataset": "Stieger21_webdataset", "RSVP_MyData_webdataset": "RSVP_MyData",
}

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

load_module("utils.mask_utils", MAE_ROOT / "utils" / "mask_utils.py")
masking_utils = load_module("mae_masking", MAE_ROOT / "utils" / "checkpoint_masking.py")

def pretrain_records(root, count, seed):
    path = MAE_ROOT / "datasets" / "pretrain" / "manifests" / "manifest_all.npz"
    meta = json.loads(path.with_suffix(".meta.json").read_text())
    manifest = np.load(path)
    rng = np.random.default_rng(seed)
    for folder, dataset in PRETRAIN_DATASETS.items():
        dataset_id = meta["dataset_names"].index(dataset)
        indices = np.flatnonzero(manifest["sample_dataset_ids"] == dataset_id)
        for idx in rng.choice(indices, min(count, len(indices)), replace=False):
            tar = root / meta["tar_paths"][int(manifest["sample_tar_ids"][idx])]
            key = str(meta["sample_keys"][int(idx)])
            with tarfile.open(tar) as archive:
                signal = np.load(io.BytesIO(archive.extractfile(key + ".signal.npy").read()), allow_pickle=False)
            yield folder, key, torch.as_tensor(signal[:60], dtype=torch.float32), channel_utils.DEFAULT_CHANNEL_LIST

def plot_one(adapter, signal, masking, filename, seed):
    x = signal.unsqueeze(0).to(next(adapter.parameters()).device)
    x = x.index_select(1, adapter.input_channel_indices)
    b, c, length = x.shape
    model = adapter.backbone
    t = length // model.patch_size
    generator = torch.Generator(device=x.device).manual_seed(seed)
    mask = masking_utils.build_mask(b, c, t, device=x.device, generator=generator, **masking)
    with torch.inference_mode():
        patches = model.feature_extractor.patchify(x)
        tokens = model.input_dropout(model.feature_extractor.project_patches(patches)).reshape(b, c*t, model.embed_dim)
        pos = (model.channel_embedding(adapter.channel_ids).unsqueeze(1) + model.time_embedding[:, :t]).reshape(1, c*t, model.embed_dim)
        flat = mask.reshape(b, c*t)
        indices = (~flat).nonzero().view(b, -1, 2)[..., 1]
        visible = model.decoder_input(model.encoder((tokens + pos).gather(1, indices.unsqueeze(-1).expand(-1, -1, model.embed_dim))))
        full = model.decoder_mask_token.expand(b, c*t, -1).clone()
        full.scatter_(1, indices.unsqueeze(-1).expand_as(visible), visible)
        pred = model.prediction_head(model.decoder(full + model.decoder_pos(pos))).reshape(b, c, t, model.patch_size)
        composite = torch.where(mask.unsqueeze(-1), pred, patches).reshape_as(x)
    orig, comp, m = x[0].cpu().numpy(), composite[0].cpu().numpy(), mask[0].cpu().numpy()
    fig, ax = plt.subplots(figsize=(13, 12))
    time = np.arange(length) / 200
    for channel in range(c):
        selected = np.repeat(m[channel], model.patch_size)
        offset = channel * 3
        ax.plot(time, orig[channel] + offset, color="#9a9a9a", linewidth=.5)
        ax.plot(time, np.where(~selected, orig[channel], np.nan) + offset, color="#1f77b4", linewidth=.8)
        ax.plot(time, np.where(selected, comp[channel], np.nan) + offset, color="#d62728", linewidth=.8)
    ax.set_yticks(np.arange(c)*3, adapter.channel_names)
    ax.set_xlabel("Time (s)")
    fig.tight_layout(pad=.25)
    filename.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(filename, dpi=600)
    plt.close(fig)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=("downstream", "pretrain"), required=True)
    p.add_argument("--dataset", choices=DATASET_NAMES, default="BCI-IV-2a")
    p.add_argument("--model", choices=tuple(discover()), required=True)
    p.add_argument("--count", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pretrain-root", type=Path, default=Path("/media/zhangzy/Data-4T/Zhangzy/PretrainingDataset"))
    args = p.parse_args()
    configure_plot_font()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(discover()[args.model], map_location="cpu", weights_only=False)
    masking = masking_utils.checkpoint_masking_config(checkpoint)
    if args.source == "downstream":
        _, sets = make_loaders(args.dataset, 1, 0)
        data = sets["test"]
        records = ((args.dataset, str(i), data[i]["x"], data.channels) for i in range(min(args.count, len(data))))
    else:
        records = pretrain_records(args.pretrain_root, args.count, args.seed)
    adapter = None
    for i, (group, key, signal, channels) in enumerate(records):
        if adapter is None or adapter.input_channel_names != list(channels) or adapter.backbone_n_times != signal.shape[-1]:
            adapter = BackboneAdapter(args.model, channels, signal.shape[-1]).to(device).eval()
        target = HERE / "Results" / ("reconstruction" if args.source == "downstream" else "reconstruction_pretrain") / group / args.model / f"sample_{i:03d}.png"
        plot_one(adapter, signal, masking, target, args.seed + i)
        print(f"[reconstruction] {key} -> {target}", flush=True)

if __name__ == "__main__":
    main()
