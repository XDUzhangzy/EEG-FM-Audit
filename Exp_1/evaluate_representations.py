"""Frozen-backbone t-SNE, cell-equal variance decomposition and similarity matrices.

Definitions ported from EEG_FM_ICLR/Exp_2/evaluation/mae_evaluation/analysis.py.
All-trial statistics use the union of population train/val/test; no head is fitted.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch

from dataloader import DATASET_NAMES, make_loaders
from models import BackboneAdapter, MODEL_PATHS
from representation_analysis import build_all_trials, extract, tsne, variance, similarity
from utils.colors import COLORS, configure_plot_font
from utils.distributed import get_device, prepare_model

ROOT = Path(__file__).resolve().parent
MODELS = ("biot", "eegpt", "labram", "cbramod", "reve")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, choices=MODELS)
    p.add_argument("--dataset", required=True, choices=DATASET_NAMES)
    p.add_argument("--tasks", nargs="+", choices=("tsne", "variance_decomposition", "representation_similarity"),
                   default=("variance_decomposition", "representation_similarity", "tsne"))
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--initialization", choices=("pretrained", "random_init"), default="pretrained")
    p.add_argument("--model-seed", type=int, default=42)
    p.add_argument("--l2-normalize", dest="tsne_l2", action="store_true")
    p.add_argument("--no-l2-normalize", dest="tsne_l2", action="store_false")
    p.add_argument("--variance-l2-normalize", dest="variance_l2", action="store_true")
    p.add_argument("--no-variance-l2-normalize", dest="variance_l2", action="store_false")
    p.set_defaults(tsne_l2=True, variance_l2=True)
    return p.parse_args()


def main():
    a = parse_args()
    if a.batch_size < 1 or a.workers < 0:
        raise ValueError("batch-size must be positive and workers non-negative")
    torch.manual_seed(a.seed)
    configure_plot_font()
    dev = get_device()
    if a.initialization == "random_init":
        from cached_lp import configure_initialization
        configure_initialization(argparse.Namespace(initialization="random_init", seed=a.model_seed))
    loaders, sets = make_loaders(a.dataset, a.batch_size, a.workers)
    del loaders
    dataset = build_all_trials(sets)
    reference = sets["train"]
    backbone = BackboneAdapter(a.model, reference.channels, reference[0]["x"].shape[-1], training_mode="LP")
    model = prepare_model(backbone, dev)
    print(f"[analysis] model={a.model} dataset={a.dataset} all_trials={len(dataset)} "
          f"tasks={a.tasks} tsne_l2={a.tsne_l2} variance_l2={a.variance_l2}", flush=True)
    x, y, s = extract(model, dataset, a.batch_size, a.workers, dev)
    del model, backbone
    if dev.type == "cuda": torch.cuda.empty_cache()
    metadata = dict(model_name=a.model, initialization=a.initialization,
                    model_seed=a.model_seed if a.initialization == "random_init" else None,
                    checkpoint_path="" if a.initialization == "random_init" else str(MODEL_PATHS[a.model]),
                    mask_strategy="none", mask_ratio="", dataset=a.dataset,
                    representation_readout="BackboneAdapter.forward", l2_normalized=a.variance_l2,
                    distance_metric="euclidean", weighting_method="cell_equal_all_trials",
                    n_trials=len(x), n_subjects=len(np.unique(s)), n_tasks=len(np.unique(y)))
    results = ROOT / "Results"
    prefix = "randominit_" if a.initialization == "random_init" else ""
    audit = results / f"{prefix}representation_analysis" / a.dataset / f"{a.model}.json"
    audit.parent.mkdir(parents=True, exist_ok=True)
    audit.write_text(json.dumps(dict(metadata, source_splits=["train", "val", "test"],
                                    subject_to_id=reference.subject_to_id, label_names=reference.label_names,
                                    tasks=a.tasks, tsne_l2=a.tsne_l2, seed=a.seed,
                                    similarity_definition="all-trial group mean cosine; self-pairs excluded"), indent=2))
    if "variance_decomposition" in a.tasks:
        variance(x, y, s, results / f"{prefix}variance_decomposition" / a.dataset / f"{a.model}.csv", metadata)
    if "representation_similarity" in a.tasks:
        similarity(x, y, s, results / f"{prefix}representation_similarity" / a.dataset / f"{a.model}.png")
    if "tsne" in a.tasks:
        tsne(x, y, s, dataset, a.dataset, results / f"{prefix}tSNE" / a.dataset, a.model, a.seed, a.tsne_l2, COLORS)
    print(f"[analysis] completed {a.model}/{a.dataset}", flush=True)


if __name__ == "__main__":
    main()
