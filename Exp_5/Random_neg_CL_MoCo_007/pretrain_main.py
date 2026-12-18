import argparse
from pathlib import Path

import yaml

from pretrain_trainer import run_pretraining


root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--config", default=str(root / "config/pretrain_moco.yaml"))
parser.add_argument("--output-dir")
parser.add_argument("--resume-path")
parser.add_argument("--queue-size", type=int)
parser.add_argument("--save-last-only", action="store_true")
parser.add_argument("--distributed", dest="distributed", action="store_true")
parser.add_argument("--no-distributed", dest="distributed", action="store_false")
parser.set_defaults(distributed=None)
args = parser.parse_args()

with Path(args.config).resolve().open(encoding="utf-8") as handle:
    cfg = yaml.safe_load(handle)
if args.output_dir:
    cfg["train"]["output_dir"] = args.output_dir
    cfg["train"]["use_output_dir_as_run_dir"] = True
if args.resume_path:
    cfg["train"]["resume_path"] = args.resume_path
if args.queue_size is not None:
    cfg["model"]["queue_size"] = args.queue_size
if args.save_last_only:
    cfg["train"]["save_last_only"] = True
if args.distributed is not None:
    cfg["train"]["distributed"]["enabled"] = args.distributed
for section, key in (("data", "manifest_path"), ("train", "output_dir"), ("train", "resume_path")):
    if cfg[section].get(key) and not Path(cfg[section][key]).is_absolute():
        cfg[section][key] = str(root / cfg[section][key])

run_pretraining(cfg)
