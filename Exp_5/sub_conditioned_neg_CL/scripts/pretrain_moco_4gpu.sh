#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
torchrun --nproc_per_node=4 pretrain_main.py --config config/pretrain_moco.yaml --distributed "$@"
