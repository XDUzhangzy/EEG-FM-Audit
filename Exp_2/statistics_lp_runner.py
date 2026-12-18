"""Run a seeded cached probe for an Exp_2--Exp_5 adapter."""
import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--evaluation', required=True)
parser.add_argument('--model', required=True)
parser.add_argument('--dataset', required=True)
parser.add_argument('--mode', required=True, choices=('sub', 'label'))
parser.add_argument('--seed', type=int, required=True)
parser.add_argument('--epochs', type=int, default=500)
parser.add_argument('--batch-size', type=int, default=256)
parser.add_argument('--workers', type=int, default=4)
args = parser.parse_args()
evaluation = root / args.evaluation
sys.path.insert(0, str(evaluation))
sys.path.insert(0, str(root.parent / 'Exp_1'))
import cached_lp

adapter = __import__('contrastive_adapter' if root.name == 'Exp_5' else 'mae_adapter')
if args.model != 'random_init' and args.model not in adapter.discover():
    raise ValueError(f'Checkpoint not found: {args.evaluation}/{args.model}')
args.initialization = 'random_init' if args.model == 'random_init' else 'pretrained'
cached_lp.BackboneAdapter = adapter.BackboneAdapter
# MAE/contrastive adapters handle checkpoint loading internally.
cached_lp.configure_initialization = lambda a: cached_lp.seed_random_initialization(a.seed) if a.initialization == 'random_init' else None
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(args.seed)
directory = 'RandomInit' if args.initialization == 'random_init' else 'LinearProbe'
prefix = root / 'Result_Statistics' / f'seed_{args.seed}' / args.evaluation / directory / f'{args.model}_{args.dataset}_{args.mode}'
print(f'[statistics] seed={args.seed} initialization={args.initialization} output={prefix}', flush=True)
cached_lp.main(args, prefix)
