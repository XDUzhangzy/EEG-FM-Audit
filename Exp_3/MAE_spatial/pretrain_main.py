import argparse
from pathlib import Path
import yaml
from pretrain_trainer import run_pretraining
root=Path(__file__).resolve().parent
p=argparse.ArgumentParser(); p.add_argument("--config",default=str(root/"config/pretrain_mae.yaml")); p.add_argument("--output-dir"); p.add_argument("--resume-path"); p.add_argument("--mask-ratio", type=float); p.add_argument("--save-last-only", action="store_true"); p.add_argument("--distributed",dest="distributed",action="store_true"); p.add_argument("--no-distributed",dest="distributed",action="store_false"); p.set_defaults(distributed=None)
a=p.parse_args()
with Path(a.config).resolve().open() as f: cfg=yaml.safe_load(f)
if a.output_dir: cfg["train"]["output_dir"]=a.output_dir; cfg["train"]["use_output_dir_as_run_dir"]=True
if a.resume_path: cfg["train"]["resume_path"]=a.resume_path
if a.mask_ratio is not None: cfg["model"]["mask_ratio"]=a.mask_ratio
if a.save_last_only: cfg["train"]["save_last_only"]=True
if a.distributed is not None: cfg["train"]["distributed"]["enabled"]=a.distributed
for s,k in (("data","manifest_path"),("train","output_dir"),("train","resume_path")):
    if cfg[s].get(k) and not Path(cfg[s][k]).is_absolute(): cfg[s][k]=str(root/cfg[s][k])
run_pretraining(cfg)
