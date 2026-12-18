import hashlib,io,math,os,random,sys,tarfile,time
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
from utils.ea_utils import load_or_fit_subject_ea_transforms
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
def _validate(task,loader,device,seed,rank,ea_transform_bank):
    if loader is None:return None
    task.eval();g=torch.Generator(device=device);g.manual_seed(seed+100000+rank);tot=torch.zeros(2,dtype=torch.float64,device=device)
    for b in loader:
        x=b["signal"].to(device,non_blocking=True);target=_ea_target(x,b["subject_label"],ea_transform_bank)
        with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=="cuda"):o=task(x,target_signal=target,mask_generator=g)
        tot[0]+=o["loss_mse"].item()*x.shape[0];tot[1]+=x.shape[0]
    if dist.is_available() and dist.is_initialized():dist.all_reduce(tot)
    task.train();return float(tot[0]/tot[1].clamp_min(1))
def _ea_sync_status_path(outdir):
    run_key = "|".join((
        os.environ.get("TORCHELASTIC_RUN_ID", ""),
        os.environ.get("MASTER_ADDR", ""),
        os.environ.get("MASTER_PORT", ""),
        str(outdir.resolve()),
    ))
    token = hashlib.sha256(run_key.encode("utf-8")).hexdigest()[:16]
    return outdir / f".ea_transform_bank_{token}.status"


def _write_ea_sync_status(path, status):
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(status, encoding="utf-8")
    os.replace(temporary, path)


def _wait_for_ea_sync_status(path, timeout_seconds=24 * 60 * 60):
    deadline = time.monotonic() + timeout_seconds
    while True:
        if path.is_file():
            status = path.read_text(encoding="utf-8")
            if status == "ready":
                return
            if status.startswith("failed:"):
                raise RuntimeError(f"Rank 0 EA transform construction failed: {status[7:]}")
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out waiting for rank 0 EA transform construction: {path}")
        time.sleep(1.0)


def _build_ea_transform_bank(dataset, cfg, info, device, outdir):
    sync_path = _ea_sync_status_path(outdir)
    if is_main_process():
        sync_path.unlink(missing_ok=True)
        try:
            transforms = load_or_fit_subject_ea_transforms(
                cfg["data"]["manifest_path"],
                cfg["data"].get("data_root"),
                dataset.subject_to_index,
                show_progress=True,
            )
            _write_ea_sync_status(sync_path, "ready")
            print(f"[EA target] rank-0 construction complete; releasing ranks via {sync_path}", flush=True)
        except BaseException as exc:
            _write_ea_sync_status(sync_path, f"failed:{type(exc).__name__}: {exc}")
            raise
    else:
        _wait_for_ea_sync_status(sync_path)
        transforms = load_or_fit_subject_ea_transforms(
            cfg["data"]["manifest_path"],
            cfg["data"].get("data_root"),
            dataset.subject_to_index,
            show_progress=False,
        )
    bank = torch.from_numpy(transforms).to(device)
    print(f"[EA target] rank={info['rank']} transform bank loaded locally on {device}", flush=True)
    return bank


def _audit_ea_targets(dataset, transform_bank, device):
    """Verify raw-to-EA target construction on one deterministic train sample per dataset."""
    checks = []
    for dataset_id, dataset_name in enumerate(dataset.dataset_names):
        matches = np.flatnonzero(dataset.sample_dataset_ids == dataset_id)
        if len(matches) == 0:
            continue
        sample_index = int(matches[0])
        sample_key = dataset.sample_keys[sample_index]
        subject_key = dataset.sample_subject_keys[sample_index]
        subject_label_value = dataset.subject_to_index[subject_key]
        tar_id = int(dataset.sample_tar_ids[sample_index])
        tar_path = dataset.tar_paths[tar_id]
        # Do not use dataset[sample_index] here: the dataset tar cache would be inherited
        # by forked DataLoader workers and corrupt their shared file offsets.
        with tarfile.open(tar_path, "r") as archive:
            member = archive.extractfile(f"{sample_key}.signal.npy")
            if member is None:
                raise FileNotFoundError(f"Missing {sample_key}.signal.npy inside audit tar {tar_path}")
            signal = np.load(io.BytesIO(member.read()), allow_pickle=False).astype(np.float32)
        if signal.ndim != 2 or signal.shape[0] < 60:
            raise RuntimeError(f"Invalid audit signal shape for {sample_key}: {signal.shape}")
        raw = torch.from_numpy(signal[:60]).unsqueeze(0).to(device, dtype=torch.float32)
        subject_label = torch.tensor([subject_label_value], device=device, dtype=torch.long)
        target = _ea_target(raw, subject_label, transform_bank)
        matrix = transform_bank[int(subject_label.item())]
        expected = torch.matmul(matrix, raw[0]).unsqueeze(0)
        max_abs_error = float((target - expected).abs().max().item())
        raw_difference = target - raw
        raw_target_mse = float(raw_difference.square().mean().item())
        raw_target_max_abs_delta = float(raw_difference.abs().max().item())
        target_equals_raw = bool(torch.equal(target, raw))
        valid = (
            tuple(raw.shape) == (1, 60, 800)
            and tuple(target.shape) == tuple(raw.shape)
            and bool(torch.isfinite(raw).all().item())
            and bool(torch.isfinite(target).all().item())
            and max_abs_error == 0.0
        )
        if not valid:
            raise RuntimeError(
                f"EA target audit failed for dataset={dataset_name} sample={sample_key}: "
                f"raw_shape={tuple(raw.shape)} target_shape={tuple(target.shape)} "
                f"max_abs_error={max_abs_error}"
            )
        matrix_fingerprint = hashlib.sha256(matrix.detach().cpu().numpy().tobytes()).hexdigest()[:12]
        check = {
            "dataset": dataset_name,
            "sample_key": sample_key,
            "subject_key": subject_key,
            "subject_label": int(subject_label.item()),
            "matrix_sha256_12": matrix_fingerprint,
            "raw_mean": float(raw.mean().item()),
            "raw_std": float(raw.std(unbiased=False).item()),
            "target_mean": float(target.mean().item()),
            "target_std": float(target.std(unbiased=False).item()),
            "target_equals_raw": target_equals_raw,
            "raw_to_ea_mse": raw_target_mse,
            "raw_to_ea_max_abs_delta": raw_target_max_abs_delta,
        }
        checks.append(check)
        print(
            f"[EA target audit] dataset={dataset_name} subject={check['subject_key']} "
            f"label={check['subject_label']} matrix={matrix_fingerprint} "
            f"shape={tuple(target.shape)} target_equals_raw={target_equals_raw} "
            f"raw_to_ea_mse={raw_target_mse:.6g} raw_to_ea_max_abs_delta={raw_target_max_abs_delta:.6g} "
            f"raw_mean_std=({check['raw_mean']:.4g},{check['raw_std']:.4g}) "
            f"target_mean_std=({check['target_mean']:.4g},{check['target_std']:.4g})",
            flush=True,
        )
    if len(checks) != len(dataset.dataset_names):
        raise RuntimeError(f"EA target audit covered {len(checks)} datasets, expected {len(dataset.dataset_names)}")
    different_targets = sum(not check["target_equals_raw"] for check in checks)
    if different_targets == 0:
        raise RuntimeError("EA target audit found every sampled target exactly equal to raw input; refusing to start training")
    print(
        f"[EA target audit] passed datasets={len(checks)} targets_different_from_raw={different_targets}/{len(checks)} "
        "target=W_subject@raw_signal",
        flush=True,
    )
    return checks


def _ea_target(signal, subject_labels, transform_bank):
    matrices = transform_bank[subject_labels.to(signal.device, non_blocking=True)]
    return torch.bmm(matrices, signal.float())


def run_pretraining(cfg):
    info=setup_distributed_if_needed(cfg);setup_seed(int(cfg["train"]["seed"]));device=build_device(cfg["train"]["device"])
    if info["enabled"] and device.type=="cuda":torch.cuda.set_device(info["local_rank"]);device=torch.device("cuda",info["local_rank"])
    dc,tc,mc=cfg["data"],cfg["train"],cfg["model"];w=int(dc["num_workers"]);outdir=_run_directory(tc);outdir.mkdir(parents=True,exist_ok=True)
    if is_main_process():
        with (outdir / "config.yaml").open("w", encoding="utf-8") as handle: yaml.safe_dump(cfg,handle,sort_keys=False)
        log_file=(outdir / "train.log").open("a", buffering=1)
        sys.stdout=_Tee(sys.stdout,log_file); sys.stderr=_Tee(sys.stderr,log_file)
        print(f"[Logging] run_dir={outdir} train_log={outdir / 'train.log'} config={outdir / 'config.yaml'}",flush=True)
    ds=TarShardDataset(dc["manifest_path"],max_records=dc.get("max_records"),seed=tc["seed"],split="train",data_root=dc.get("data_root"));vds=TarShardDataset(dc["manifest_path"],seed=tc["seed"],split="val",data_root=dc.get("data_root"));ea_transform_bank=_build_ea_transform_bank(ds,cfg,info,device,outdir)
    print(f"[Startup][rank={info['rank']}] EA transform bank ready; preparing dataloaders", flush=True)
    batches=infer_batch_steps_per_epoch(ds,tc["batch_size"],float(dc.get("sampling_alpha",1.0)),info["world_size"]);counts=[ds.dataset_sample_counts.get(name,0) for name in ds.dataset_names];sampler=DatasetBatchSampler(ds.sample_dataset_ids,ds.dataset_names,counts,tc["batch_size"],batches,sampling_alpha=float(dc.get("sampling_alpha",1.0)),num_replicas=info["world_size"],rank=info["rank"],seed=tc["seed"],sampling_mode=str(dc.get("train_sampling_mode","tar_local")),sample_tar_ids=ds.sample_tar_ids);loader=DataLoader(ds,batch_sampler=sampler,num_workers=w,collate_fn=collate_fn,pin_memory=True,persistent_workers=w>0)
    vs=SequentialDatasetBatchSampler(vds.sample_dataset_ids,vds.dataset_names,tc["batch_size"],num_replicas=info["world_size"],rank=info["rank"],sort_keys=vds.sample_tar_ids) if len(vds)>0 else None;vloader=DataLoader(vds,batch_sampler=vs,num_workers=w,collate_fn=collate_fn,pin_memory=True,persistent_workers=w>0) if vs is not None else None
    print(f"[Startup][rank={info['rank']}] dataloaders ready; building MAE backbone on CPU", flush=True)
    backbone=MAEModel(embed_dim=mc["embed_dim"],patch_size=mc["patch_size"],num_channels=mc["num_channels"],max_time_patches=mc["max_time_patches"],dropout_input=mc["dropout_input"],encoder_cfg=mc["encoder"],decoder_cfg=mc["decoder"])
    print(f"[Startup][rank={info['rank']}] MAE backbone ready; moving task to {device}", flush=True)
    task=MAEPretrainingTask(backbone,mc).to(device)
    print(f"[Startup][rank={info['rank']}] MAE model on device; entering DDP", flush=True)
    if info["enabled"]:task=DDP(task,device_ids=[device.index] if device.type=="cuda" else None,broadcast_buffers=False)
    print(f"[Startup][rank={info['rank']}] DDP ready", flush=True)
    opt=torch.optim.AdamW(task.parameters(),lr=tc["lr"],betas=tuple(tc["betas"]),eps=tc["eps"],weight_decay=tc["weight_decay"]);steps=len(loader)*tc["num_epochs"];warm=max(1,int(steps*tc["lr_warmup_ratio"]));start=int(steps*tc["lr_decay_start_ratio"])
    def lf(s):
        if s<warm:return(s+1)/warm
        if s<start:return 1.
        q=(s-start)/max(1,steps-start);floor=tc["min_lr"]/tc["lr"];return floor+(1-floor)*.5*(1+math.cos(math.pi*q))
    sch=torch.optim.lr_scheduler.LambdaLR(opt,lf);scaler=torch.amp.GradScaler("cuda",enabled=tc["precision"]=="fp16" and device.type=="cuda")
    if is_main_process():
        objective_audit=_audit_ea_targets(ds,ea_transform_bank,device)
        print_training_info(cfg=cfg,output_dir=outdir,device=device,dist_info=info,dataset=ds,batch_steps=len(loader),total_steps=steps,objective_audit=objective_audit)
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
            x=b["signal"].to(device,non_blocking=True);target=_ea_target(x,b["subject_label"],ea_transform_bank);opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=tc["precision"]=="bf16" and device.type=="cuda"):o=task(x,target_signal=target)
            scaler.scale(o["loss"]).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(task.parameters(),tc["grad_clip"]);scaler.step(opt);scaler.update();sch.step();step+=1
            if is_main_process() and step%tc["log_every"]==0:
                if torch.cuda.is_available(): torch.cuda.synchronize(device)
                step_time=(time.perf_counter()-last_log_time)/tc["log_every"]
                elapsed_total=time.perf_counter()-run_start_time
                completed_run_steps=max(step-initial_optimizer_step,1)
                eta_seconds=elapsed_total/completed_run_steps*max(steps-step,0)
                print(format_training_step(epoch=e+1,step=step,total_steps=steps,output=o,lr=opt.param_groups[0]["lr"],step_time=step_time,eta_seconds=eta_seconds),flush=True)
                last_log_time=time.perf_counter()
        b0=0;val=_validate(task,vloader,device,tc["seed"],info["rank"],ea_transform_bank)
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
