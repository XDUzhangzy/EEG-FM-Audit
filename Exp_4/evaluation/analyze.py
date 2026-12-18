"""Exp_1 representation analysis with the Exp_4 MAE adapter."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
EXP1 = HERE.parent.parent / "Exp_1"
sys.path.insert(0, str(EXP1))
from dataloader import DATASET_NAMES, make_loaders
from representation_analysis import build_all_trials, extract, tsne, variance, similarity
from utils.colors import COLORS, configure_plot_font
from utils.distributed import get_device, prepare_model
from mae_adapter import BackboneAdapter, discover

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=tuple(discover()) + ("random_init",))
    p.add_argument("--dataset", required=True, choices=DATASET_NAMES)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    torch.manual_seed(42 if args.model == "random_init" else args.seed)
    configure_plot_font()
    device = get_device()
    _, sets = make_loaders(args.dataset, args.batch_size, args.workers)
    data = build_all_trials(sets)
    ref = sets["train"]
    model = prepare_model(BackboneAdapter(args.model, ref.channels, ref[0]["x"].shape[-1]), device)
    x, y, s = extract(model, data, args.batch_size, args.workers, device)
    output = HERE / "Results"
    metadata = dict(model_name=args.model, checkpoint_path=str(discover().get(args.model, "random_init_seed_42")),
        mask_strategy="pretraining", mask_ratio=args.model.removeprefix("ratio_"), dataset=args.dataset,
        representation_readout="encoder_token_mean", l2_normalized=True, distance_metric="euclidean",
        weighting_method="cell_equal_all_trials", n_trials=len(x), n_subjects=len(np.unique(s)), n_tasks=len(np.unique(y)))
    audit = output / "representation_analysis" / args.dataset / f"{args.model}.json"
    audit.parent.mkdir(parents=True, exist_ok=True)
    audit.write_text(json.dumps(dict(metadata, subject_to_id=ref.subject_to_id, label_names=ref.label_names,
        source_splits=["train", "val", "test"], seed=args.seed), indent=2))
    variance(x, y, s, output / "variance_decomposition" / args.dataset / f"{args.model}.csv", metadata)
    similarity(x, y, s, output / "representation_similarity" / args.dataset / f"{args.model}.png")
    tsne(x, y, s, data, args.dataset, output / "tSNE" / args.dataset, args.model, args.seed, True, COLORS)

if __name__ == "__main__":
    main()
