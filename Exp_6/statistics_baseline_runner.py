"""Run the existing distributed baseline with an isolated statistics output root."""
import os
from pathlib import Path
import run_baseline

seed = int(os.environ['STATISTICS_SEED'])
run_baseline.ROOT = Path(__file__).resolve().parent / 'Result_Statistics' / f'seed_{seed}'
run_baseline.main()
