"""Run cached linear probing using the pretrained contrastive query encoder."""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP1 = HERE.parent.parent / "Exp_1"
sys.path.insert(0, str(EXP1))
import cached_lp
from contrastive_adapter import BackboneAdapter, discover

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=tuple(discover()))
    p.add_argument("--dataset", required=True, choices=cached_lp.DATASET_NAMES)
    p.add_argument("--mode", required=True, choices=("sub", "label"))
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    args.initialization = "pretrained"
    cached_lp.BackboneAdapter = BackboneAdapter
    destination = HERE / "Results" / "LinearProbe"
    cached_lp.main(args, destination / f"{args.model}_{args.dataset}_{args.mode}")

if __name__ == "__main__":
    main()
