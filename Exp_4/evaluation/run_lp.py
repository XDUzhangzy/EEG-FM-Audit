"""Run Exp_1's cached LP trainer using the Exp_4 MAE adapter."""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP1 = HERE.parent.parent / "Exp_1"
sys.path.insert(0, str(EXP1))
import cached_lp
from mae_adapter import BackboneAdapter, discover

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=tuple(discover()) + ("random_init",))
    p.add_argument("--dataset", required=True, choices=cached_lp.DATASET_NAMES)
    p.add_argument("--mode", required=True, choices=("sub", "label"))
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    args.initialization = "random_init" if args.model == "random_init" else "pretrained"
    # Exp_1's random hook targets foundation-model loaders, not this adapter.
    cached_lp.configure_initialization = lambda args: (
        cached_lp.seed_random_initialization(args.seed) if args.initialization == "random_init" else None
    )
    cached_lp.BackboneAdapter = BackboneAdapter
    destination = HERE / "Results" / ("RandomInit" if args.initialization == "random_init" else "LinearProbe")
    cached_lp.main(args, destination / f"{args.model}_{args.dataset}_{args.mode}")

if __name__ == "__main__":
    main()
