from __future__ import annotations
import csv
import inspect
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch
from sklearn.manifold import TSNE
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset

MATCH_WINDOWS = {"Tsinghua-RSVP": (6, 10), "PhysioNet-P3": (3, 5)}

class AllTrials(Dataset):
    def __init__(self, datasets):
        self.sources = [datasets[name] for name in ("train", "val", "test")]
        self.offsets = np.cumsum([0] + [len(x) for x in self.sources])
        self.test_indices = np.arange(self.offsets[2], self.offsets[3], dtype=np.int64)
        self.rows = [row for source in self.sources for row in source.items]
        reference = datasets["test"]
        self.subject_to_id = reference.subject_to_id
        self.channels = reference.channels
    def __len__(self): return len(self.rows)
    def _where(self, index):
        part = int(np.searchsorted(self.offsets, index, side="right") - 1)
        return self.sources[part], index - int(self.offsets[part])
    def __getitem__(self, index):
        source, local = self._where(index)
        return source[local]
    def metadata(self, index):
        source, local = self._where(index)
        return source._metadata(source.items[local])

def build_all_trials(datasets): return AllTrials(datasets)

def extract(model, dataset, batch_size, workers, device):
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=workers,
        pin_memory=device.type == "cuda", persistent_workers=workers > 0)
    values, labels, subjects = [], [], []
    model.eval()
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader):
            # Retry only the current chunk: completed chunks remain cached on CPU.
            offset = 0
            size = min(batch_size, len(batch["x"]))
            while offset < len(batch["x"]):
                try:
                    chunk = model(batch["x"][offset:offset+size].to(device, non_blocking=True))
                    values.append(chunk.float().cpu())
                    offset += size
                    del chunk
                except torch.OutOfMemoryError:
                    if device.type != "cuda" or size == 1: raise
                    torch.cuda.empty_cache()
                    size = max(1, size // 2)
                    print(f"[analysis] OOM: micro_batch={size}", flush=True)
            labels.extend(batch["label"].tolist()); subjects.extend(batch["sub"].tolist())
            if batch_index % 25 == 0 or batch_index + 1 == len(loader):
                print(f"[analysis] extracted {len(labels)}/{len(dataset)}", flush=True)
    return torch.cat(values).numpy(), np.asarray(labels), np.asarray(subjects)

def _normalize(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-12)

def _selected_tsne_indices(dataset, labels, subjects, name, seed):
    source = (np.arange(len(labels), dtype=np.int64) if name == "Kim2025"
              else np.asarray(dataset.test_indices, dtype=np.int64))
    # Match the legacy protocol: restrict factors before sampling and t-SNE fitting.
    kept_labels = np.unique(labels[source])[:16]
    kept_subjects = np.unique(subjects[source])[:16]
    candidates = source[np.isin(labels[source], kept_labels) &
                        np.isin(subjects[source], kept_subjects)]
    rng = np.random.default_rng(seed)
    def sample(indices, limit):
        indices = np.asarray(indices, dtype=np.int64)
        return rng.choice(indices, limit, replace=False) if len(indices) > limit else indices
    if name in MATCH_WINDOWS:
        lo, hi = MATCH_WINDOWS[name]
        rows = dataset.rows
        meta_by_index = {int(i): dataset.metadata(int(i)) for i in candidates}
        pos = candidates[labels[candidates] == 1]
        neg = candidates[labels[candidates] == 0]
        selected = []
        for subject in np.unique(subjects[candidates]):
            p = pos[subjects[pos] == subject]
            if not len(p): continue
            p = sample(p, 400)
            positive_groups = defaultdict(list)
            for q in p:
                meta = meta_by_index[int(q)]
                group = (str(rows[int(q)]["subject"]), str(meta.get("session_id", "")), str(meta.get("block_index", "")))
                positive_groups[group].append(int(meta["trial_index"]))
            positive_groups = {key: np.sort(value) for key, value in positive_groups.items()}
            eligible = []
            for n in neg[subjects[neg] == subject]:
                meta = meta_by_index[int(n)]; group = (str(rows[int(n)]["subject"]), str(meta.get("session_id","")), str(meta.get("block_index","")))
                trials = positive_groups.get(group)
                if trials is None: continue
                trial = int(meta["trial_index"])
                left = np.searchsorted(trials, trial - lo, side="right") - np.searchsorted(trials, trial - hi, side="left")
                right = np.searchsorted(trials, trial + hi, side="right") - np.searchsorted(trials, trial + lo, side="left")
                if left or right: eligible.append(int(n))
            if len(eligible) < len(p): raise ValueError(f"{name}: insufficient matched negatives")
            selected.extend(p.tolist()); selected.extend(sample(eligible, len(p)).tolist())
        return np.array(sorted(selected), dtype=np.int64)
    selected = []
    for subject in np.unique(subjects[candidates]):
        for label in np.unique(labels[candidates]):
            cell = candidates[(subjects[candidates] == subject) & (labels[candidates] == label)]
            if len(cell): selected.extend(sample(cell, 400).tolist())
    return np.array(sorted(selected), dtype=np.int64)

def _limits(values):
    lo, hi = float(values.min()), float(values.max()); pad = max((hi-lo)*.05, 1e-6)
    return lo-pad, hi+pad


def tsne_display_rows(labels, subjects, limit=16):
    """Cap each factor only if needed; use one shared point set for both plots."""
    keep = np.ones(len(labels), dtype=bool)
    for values in (subjects, labels):
        ids = np.sort(np.unique(values))
        if len(ids) > limit:
            keep &= np.isin(values, ids[:limit])
    return np.flatnonzero(keep)

def tsne(features, labels, subjects, dataset, dataset_name, output, prefix, seed, l2_normalize, colors):
    selected = _selected_tsne_indices(dataset, labels, subjects, dataset_name, seed)
    print(f"[t-SNE] selected={len(selected)} subjects={len(np.unique(subjects[selected]))} "
          f"tasks={len(np.unique(labels[selected]))}; pre-fit limits=16 subjects/16 tasks; cell cap=400", flush=True)
    n_test = int(np.isin(selected, dataset.test_indices).sum())
    print(f"[t-SNE] source: test={n_test}, train+val={len(selected)-n_test}; "
          f"policy={'train+val+test union' if dataset_name == 'Kim2025' else 'test only'}", flush=True)
    x = features[selected]
    if len(x) < 3: raise ValueError("t-SNE needs at least three selected trials")
    if l2_normalize: x = _normalize(x)
    perplexity = min(20, max(1, int(np.sqrt(len(x)))), len(x)-1)
    kwargs = dict(n_components=2, metric="cosine", perplexity=perplexity, early_exaggeration=16,
        init="pca", learning_rate="auto", random_state=seed)
    kwargs["max_iter" if "max_iter" in inspect.signature(TSNE).parameters else "n_iter"] = 1500
    points = TSNE(**kwargs).fit_transform(x)
    output.mkdir(parents=True, exist_ok=True)
    source_splits = np.where(np.isin(selected, dataset.test_indices), "test", "train_or_val")
    if hasattr(dataset, "offsets"):
        source_splits = np.asarray(["train", "val", "test"])[np.searchsorted(dataset.offsets[1:], selected, side="right")]
    display_rows = np.arange(len(selected), dtype=np.int64)
    np.savez(output / f"{prefix}_embedding.npz", points=points, indices=selected,
             labels=labels[selected], subjects=subjects[selected], source_splits=source_splits,
             display_rows=display_rows)
    for values, suffix in ((labels[selected], "task"), (subjects[selected], "subject")):
        display_mask = np.zeros(len(points), dtype=bool)
        display_mask[display_rows] = True
        print(f"[t-SNE] {suffix} plot: {len(display_rows)} shared points; fitted on this selected subset", flush=True)
        fig, ax = plt.subplots(figsize=(9,7))
        for i, value in enumerate(sorted(np.unique(values))):
            m = (values == value) & display_mask
            if not m.any(): continue
            ax.scatter(points[m,0], points[m,1], s=20,
                alpha=.75, color=colors[i % len(colors)], linewidths=0)
        ax.set_xlim(*_limits(points[:,0])); ax.set_ylim(*_limits(points[:,1]))
        ax.tick_params(axis="both", labelsize=14)
        fig.subplots_adjust(left=.07,right=.99,bottom=.07,top=.99)
        fig.savefig(output / f"{prefix}_{suffix}.png", dpi=600); plt.close(fig)


def save_subject_subset(points, subjects, output, prefix, colors, limit=16):
    """Filter display only; retain the full embedding's coordinates, colors and axes."""
    all_subjects = np.sort(np.unique(subjects))
    chosen = all_subjects[:limit]
    keep = np.isin(subjects, chosen)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 7))
    for i, subject in enumerate(all_subjects):
        if subject not in chosen:
            continue
        mask = subjects == subject
        ax.scatter(points[mask, 0], points[mask, 1], s=20, alpha=.75,
                   color=colors[i % len(colors)], linewidths=0)
    ax.set_xlim(*_limits(points[:, 0])); ax.set_ylim(*_limits(points[:, 1]))
    ax.tick_params(axis="both", labelsize=14)
    fig.subplots_adjust(left=.07, right=.99, bottom=.07, top=.99)
    path = output / f"{prefix}_subject_first{limit}.png"
    fig.savefig(path, dpi=600); plt.close(fig)
    np.savez(path.with_suffix(".npz"), points=points[keep], subjects=subjects[keep],
             embedding_rows=np.flatnonzero(keep), selected_subject_ids=chosen)
    print(f"[t-SNE] display-only subset: {len(chosen)} subjects, {keep.sum()} points; {path}", flush=True)
    return path

def _groups(values): return [(int(v), np.flatnonzero(values == v)) for v in sorted(np.unique(values))]

def _matrix(z, values):
    groups = _groups(values); out = np.empty((len(groups),len(groups)),dtype=float)
    sums = [z[idx].sum(0) for _, idx in groups]
    for i, (_, a) in enumerate(groups):
        for j, (_, b) in enumerate(groups):
            if i == j:
                out[i,j] = ((float(sums[i] @ sums[i]) - float((z[a] ** 2).sum())) /
                            (len(a)*(len(a)-1))) if len(a) > 1 else np.nan
            else: out[i,j] = float(sums[i] @ sums[j]) / (len(a)*len(b))
    return out, [str(v) for v,_ in groups]

def similarity(features, labels, subjects, output):
    z = _normalize(features.astype(np.float64, copy=False))
    task, _ = _matrix(z, labels); sub, _ = _matrix(z, subjects)
    raw_lower, raw_upper = float(min(task.min(), sub.min())), float(max(task.max(), sub.max()))
    color_step = .05
    lower = np.floor(raw_lower / color_step) * color_step
    upper = np.ceil(raw_upper / color_step) * color_step
    if upper - lower < color_step:
        upper = lower + color_step
    color_ticks = np.arange(lower, upper + color_step * .5, color_step)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output.with_suffix(".npz"), task=task, subject=sub,
             task_ids=np.unique(labels), subject_ids=np.unique(subjects))
    fig = plt.figure(figsize=(16,8))
    grid = fig.add_gridspec(1, 3, width_ratios=(1, 1, .045), wspace=.06)
    axes = (fig.add_subplot(grid[0,0]), fig.add_subplot(grid[0,1]))
    color_axis = fig.add_subplot(grid[0,2])
    image = None
    for ax, matrix in zip(axes, (task, sub)):
        image = ax.imshow(matrix, vmin=lower, vmax=upper, cmap="coolwarm", aspect="equal")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xticks(np.arange(-.5, matrix.shape[1], 1), minor=True)
        ax.set_yticks(np.arange(-.5, matrix.shape[0], 1), minor=True)
        ax.grid(which="minor", color="black", linewidth=.5, linestyle="--")
        ax.tick_params(which="minor", bottom=False, left=False)
        for spine in ax.spines.values(): spine.set_visible(False)
    fig.colorbar(image, cax=color_axis, ticks=color_ticks)
    color_axis.tick_params(labelsize=14)
    fig.subplots_adjust(left=.03, right=.95, bottom=.04, top=.93)
    fig.canvas.draw()
    image_box = axes[0].get_position()
    color_box = color_axis.get_position()
    color_axis.set_position([color_box.x0, image_box.y0, color_box.width, image_box.height])
    fig.savefig(output, dpi=600); plt.close(fig)

def variance(features, labels, subjects, output, metadata):
    features = np.asarray(features, dtype=np.float64)
    z = _normalize(features) if metadata["l2_normalized"] else features
    sg, tg = _groups(subjects), _groups(labels); cells = {(s,t): np.flatnonzero((subjects==s)&(labels==t)) for s,_ in sg for t,_ in tg}
    missing = sum(not len(v) for v in cells.values())
    if missing: raise ValueError("variance decomposition requires complete subject-task crossing")
    counts = [len(v) for v in cells.values()]
    metadata.update(n_cells=len(cells), expected_cells=len(sg)*len(tg), missing_cells=missing,
        cell_min_trials=min(counts), cell_max_trials=max(counts))
    means = {(s,t): z[idx].mean(0) for (s,t),idx in cells.items()}
    S,T=len(sg),len(tg); grand=np.stack(list(means.values())).mean(0)
    ms={s:np.stack([means[s,t] for t,_ in tg]).mean(0) for s,_ in sg}; mt={t:np.stack([means[s,t] for s,_ in sg]).mean(0) for t,_ in tg}
    ss_total=sum(((z[idx]-grand)**2).sum()/len(idx) for idx in cells.values())
    if ss_total <= 0: raise ValueError("Zero total embedding variance")
    ss_subject=T*sum(((ms[s]-grand)**2).sum() for s,_ in sg)
    ss_task=S*sum(((mt[t]-grand)**2).sum() for t,_ in tg)
    ss_inter=sum(((means[s,t]-ms[s]-mt[t]+grand)**2).sum() for s,_ in sg for t,_ in tg)
    ss_res=sum(((z[idx]-means[s,t])**2).sum()/len(idx) for (s,t),idx in cells.items())
    ss={"total":ss_total,"subject":ss_subject,"task":ss_task,"interaction":ss_inter,"residual":ss_res}; W=S*T
    output.parent.mkdir(parents=True,exist_ok=True)
    fields=list(metadata)+["component","ss","variance","pct","mean_square","stvr","stvr_df","decomposition_error"]
    stvr=ss_subject/(ss_task+1e-8); stvrdf=(ss_subject/max(S-1,1))/(ss_task/max(T-1,1)+1e-8); err=abs(ss_total-sum(ss[k] for k in ("subject","task","interaction","residual")))
    with output.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader()
        for key in ("total","subject","task","interaction","residual"):
            row=dict(metadata,component=key,ss=ss[key],variance=ss[key]/W,pct=ss[key]/ss_total,mean_square="")
            if key=="subject": row["mean_square"]=ss[key]/max(S-1,1)
            if key=="task": row["mean_square"]=ss[key]/max(T-1,1)
            if key=="interaction": row["mean_square"]=ss[key]/max((S-1)*(T-1),1)
            if key=="total": row.update(stvr=stvr,stvr_df=stvrdf,decomposition_error=err)
            writer.writerow(row)
