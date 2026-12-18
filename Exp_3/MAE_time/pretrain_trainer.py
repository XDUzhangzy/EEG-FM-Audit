import math,random,sys,time
from datetime import datetime
from pathlib import Path
import numpy as np
import yaml
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from model.mae_model import MAEModel
from pretrain_dataloader import DatasetBatchSampler, SequentialDatasetBatchSampler, TarShardDataset, collate_fn
from pretrain_task import MAEPretrainingTask
from utils.runtime_utils import cleanup_distributed,build_device,is_main_process,setup_distributed_if_needed,setup_seed,unwrap_model
from utils.training_info import format_training_step,print_training_info

def infer_batch_steps_per_epoch(dataset, batch_size, sampling_alpha, num_replicas):
    sample_counts = [(name, dataset.dataset_sample_counts.get(name, 0)) for name in dataset.dataset_names]
    sample_counts = [(name, count) for name, count in sample_counts if count > 0]
    if not sample_counts:
        raise RuntimeError("No dataset sample counts available")
    weights = {name: count ** sampling_alpha for name, count in sample_counts}
    total_weight = sum(weights.values())
    min_name, min_count = min(sample_counts, key=lambda item: item[1])
    per_rank_min_count = math.ceil(min_count / max(int(num_replicas), 1))
    min_batches = math.ceil(per_rank_min_count / batch_size)
    return int(math.ceil(min_batches / (weights[min_name] / total_weight)))

class _Tee:
    def __init__(self, terminal, log_file):
        self.terminal, self.log_file = terminal, log_file
    def write(self, text):
        self.terminal.write(text); self.log_file.write(text)
    def flush(self):
        self.terminal.flush(); self.log_file.flush()
    def isatty(self):
        return self.terminal.isatty()
def _state():
    d={"torch":torch.get_rng_state(),"numpy":np.random.get_state(),"python":random.getstate()}
    if torch.cuda.is_available(): d["cuda"]=torch.cuda.get_rng_state_all()
    return d
def _restore(d):
    if not d:return
    torch.set_rng_state(d["torch"]);np.random.set_state(d["numpy"]);random.setstate(d["python"])
    if "cuda" in d and torch.cuda.is_available():torch.cuda.set_rng_state_all(d["cuda"])
def _run_directory(train_cfg):
    resume_path=train_cfg.get("resume_path")
    if resume_path:
        return Path(resume_path).resolve().parent
    if train_cfg.get("use_output_dir_as_run_dir", False):
        return Path(train_cfg["output_dir"])
    run_name=str(train_cfg.get("run_name","mae"))
    timestamp=datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path(train_cfg["output_dir"]) / f"{run_name}_{timestamp}"
@torch.no_grad()
def _validate(task,loader,device,seed,rank):
    if loader is None:return None
    task.eval();g=torch.Generator(device=device);g.manual_seed(seed+100000+rank);tot=torch.zeros(2,dtype=torch.float64,device=device)
    for b in loader:
        x=b["signal"].to(device,non_blocking=True)
        with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=="cuda"):o=task(x,mask_generator=g)
        tot[0]+=o["loss_mse"].item()*x.shape[0];tot[1]+=x.shape[0]
    if dist.is_available() and dist.is_initialized():dist.all_reduce(tot)
    task.train();return float(tot[0]/tot[1].clamp_min(1))
def run_pretraining(cfg):
    info=setup_distributed_if_needed(cfg);setup_seed(int(cfg["train"]["seed"]));device=build_device(cfg["train"]["device"])
    if info["enabled"] and device.type=="cuda":torch.cuda.set_device(info["local_rank"]);device=torch.device("cuda",info["local_rank"])
    dc,tc,mc=cfg["data"],cfg["train"],cfg["model"];w=int(dc["num_workers"]);ds=TarShardDataset(dc["manifest_path"],max_records=dc.get("max_records"),seed=tc["seed"],split="train");vds=TarShardDataset(dc["manifest_path"],seed=tc["seed"],split="val")
    batches=infer_batch_steps_per_epoch(ds,tc["batch_size"],float(dc.get("sampling_alpha",1.0)),info["world_size"]);counts=[ds.dataset_sample_counts.get(name,0) for name in ds.dataset_names];sampler=DatasetBatchSampler(ds.sample_dataset_ids,ds.dataset_names,counts,tc["batch_size"],batches,sampling_alpha=float(dc.get("sampling_alpha",1.0)),num_replicas=info["world_size"],rank=info["rank"],seed=tc["seed"],sampling_mode=str(dc.get("train_sampling_mode","tar_local")),sample_tar_ids=ds.sample_tar_ids);loader=DataLoader(ds,batch_sampler=sampler,num_workers=w,collate_fn=collate_fn,pin_memory=True,persistent_workers=w>0)
    vs=SequentialDatasetBatchSampler(vds.sample_dataset_ids,vds.dataset_names,tc["batch_size"],num_replicas=info["world_size"],rank=info["rank"],sort_keys=vds.sample_tar_ids) if len(vds)>0 else None;vloader=DataLoader(vds,batch_sampler=vs,num_workers=w,collate_fn=collate_fn,pin_memory=True,persistent_workers=w>0) if vs is not None else None
    backbone=MAEModel(embed_dim=mc["embed_dim"],patch_size=mc["patch_size"],num_channels=mc["num_channels"],max_time_patches=mc["max_time_patches"],dropout_input=mc["dropout_input"],encoder_cfg=mc["encoder"],decoder_cfg=mc["decoder"]);task=MAEPretrainingTask(backbone,mc).to(device)
    if info["enabled"]:task=DDP(task,device_ids=[device.index] if device.type=="cuda" else None,broadcast_buffers=False)
    opt=torch.optim.AdamW(task.parameters(),lr=tc["lr"],betas=tuple(tc["betas"]),eps=tc["eps"],weight_decay=tc["weight_decay"]);steps=len(loader)*tc["num_epochs"];warm=max(1,int(steps*tc["lr_warmup_ratio"]));start=int(steps*tc["lr_decay_start_ratio"])
    def lf(s):
        if s<warm:return(s+1)/warm
        if s<start:return 1.
        q=(s-start)/max(1,steps-start);floor=tc["min_lr"]/tc["lr"];return floor+(1-floor)*.5*(1+math.cos(math.pi*q))
    sch=torch.optim.lr_scheduler.LambdaLR(opt,lf);scaler=torch.amp.GradScaler("cuda",enabled=tc["precision"]=="fp16" and device.type=="cuda");outdir=_run_directory(tc);outdir.mkdir(parents=True,exist_ok=True)
    if is_main_process():
        with (outdir / "config.yaml").open("w", encoding="utf-8") as handle: yaml.safe_dump(cfg,handle,sort_keys=False)
        log_file=(outdir / "train.log").open("a", buffering=1)
        sys.stdout=_Tee(sys.stdout,log_file); sys.stderr=_Tee(sys.stderr,log_file)
        print(f"[Logging] run_dir={outdir} train_log={outdir / 'train.log'} config={outdir / 'config.yaml'}",flush=True)
        print_training_info(cfg=cfg,output_dir=outdir,device=device,dist_info=info,dataset=ds,batch_steps=len(loader),total_steps=steps)
    e0=b0=step=0;best_val_mse=float("inf");best_checkpoint_filename=None
    if not tc.get("resume_path"):
        for checkpoint_path in outdir.glob("checkpoint_best_epoch_*.pth"):
            checkpoint_path.unlink()
    if tc.get("resume_path"):
        st=torch.load(tc["resume_path"],map_location=device,weights_only=False);unwrap_model(task).load_state_dict(st["model"]);opt.load_state_dict(st["optimizer"]);sch.load_state_dict(st["scheduler"]);scaler.load_state_dict(st["scaler"]);e0,b0,step=st["epoch"],st["batch_step"],st["optimizer_step"];best_val_mse=float(st.get("best_val_mse",float("inf")));best_checkpoint_filename=st.get("best_checkpoint_filename");_restore(st.get("rng_state"))
    run_start_time=time.perf_counter();initial_optimizer_step=step
    for e in range(e0,tc["num_epochs"]):
        if sampler is not None:sampler.set_epoch(e)
        task.train()
        if torch.cuda.is_available(): torch.cuda.synchronize(device)
        last_log_time=time.perf_counter()
        for bi,b in enumerate(loader):
            if e==e0 and bi<b0:
                continue
            x=b["signal"].to(device,non_blocking=True);opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=tc["precision"]=="bf16" and device.type=="cuda"):o=task(x)
            scaler.scale(o["loss"]).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(task.parameters(),tc["grad_clip"]);scaler.step(opt);scaler.update();sch.step();step+=1
            if is_main_process() and step%tc["log_every"]==0:
                if torch.cuda.is_available(): torch.cuda.synchronize(device)
                step_time=(time.perf_counter()-last_log_time)/tc["log_every"]
                elapsed_total=time.perf_counter()-run_start_time
                completed_run_steps=max(step-initial_optimizer_step,1)
                eta_seconds=elapsed_total/completed_run_steps*max(steps-step,0)
                print(format_training_step(epoch=e+1,step=step,total_steps=steps,output=o,lr=opt.param_groups[0]["lr"],step_time=step_time,eta_seconds=eta_seconds),flush=True)
                last_log_time=time.perf_counter()
        b0=0;val=_validate(task,vloader,device,tc["seed"],info["rank"])
        if is_main_process():
            vl=float("nan") if val is None else val;print(f"[Validation] e={e+1} val_mse={vl:.4f}",flush=True)
            is_best=not math.isnan(vl) and vl < best_val_mse
            if is_best:
                if best_checkpoint_filename:
                    previous_best_path=outdir / str(best_checkpoint_filename)
                    if previous_best_path.parent.resolve() == outdir.resolve() and previous_best_path.exists():
                        previous_best_path.unlink()
                best_val_mse=vl
                best_checkpoint_filename=f"checkpoint_best_epoch_{e+1:04d}.pth"
            st={"model":unwrap_model(task).state_dict(),"optimizer":opt.state_dict(),"scheduler":sch.state_dict(),"scaler":scaler.state_dict(),"epoch":e+1,"batch_step":0,"optimizer_step":step,"validation_loss":vl,"best_val_mse":best_val_mse,"best_checkpoint_filename":best_checkpoint_filename,"rng_state":_state(),"config":cfg}
            torch.save(st,outdir/"checkpoint_last.pth")
            if is_best:
                torch.save(st,outdir / best_checkpoint_filename)
                print(f"[Checkpoint] best={outdir / best_checkpoint_filename} val_mse={best_val_mse:.4f}",flush=True)
            if tc.get("save_last_only", False):
                print(f"[Checkpoint] last={outdir / 'checkpoint_last.pth'}",flush=True)
            else:
                epoch_path=outdir/f"epoch_{e+1:04d}_val_mse_{vl:.4f}.pth"
                torch.save(st,epoch_path)
                print(f"[Checkpoint] last={outdir / 'checkpoint_last.pth'} epoch={epoch_path}",flush=True)
    cleanup_distributed()
