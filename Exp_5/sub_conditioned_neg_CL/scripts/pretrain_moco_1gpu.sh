#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
python3 pretrain_main.py --config config/pretrain_moco.yaml --no-distributed "$@"
