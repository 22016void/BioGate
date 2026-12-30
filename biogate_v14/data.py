#!/usr/bin/env python3
"""Data stores, ZCA whitening, MMseqs2 feature extraction, PU consensus, and CutMix for BioGate V14."""
from __future__ import annotations

import collections
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold


WINDOW_SIZES = (32, 64, 128)
MODALITY_ORDER = ("esm2_ft", "esm2_pre", "esmc", "prostt5")
UNBIASED_MODALITIES = ("esm2_pre", "esmc", "prostt5")
SUBGROUP_NAMES = ("short_lowcys", "short_highcys", "long_lowcys", "long_highcys")

# Local inputs relative to the working directory
SPLITS_DIR = Path("inputs/datasets/splits/pooling_cc40_cov80_fourway")
PU_MASK_JSON = SPLITS_DIR / "pu_train_mask.json"
HIST_TSV = Path("inputs/historical_test.tsv")

CACHE_PATHS = {
    "train": {
        "esm2_ft": (Path("inputs/outputs/pooling_cc40_cov80_confirmation/seed_43/window_features"), "train"),
        "esm2_pre": (Path("inputs/esm2_pretrained_ml_cache"), "train"),
        "esmc": (Path("inputs/esmc600m_ml_cache"), "train"),
        "prostt5": (Path("inputs/prostt5_cache"), "train"),
    },
    "validation": {
        "esm2_ft": (Path("inputs/outputs/pooling_cc40_cov80_confirmation/seed_43/window_features"), "validation"),
        "esm2_pre": (Path("inputs/esm2_pretrained_ml_cache"), "validation"),
        "esmc": (Path("inputs/esmc600m_ml_cache"), "validation"),
        "prostt5": (Path("inputs/prostt5_cache"), "validation"),
    },
    "calibration": {
        "esm2_ft": (Path("inputs/outputs/pooling_cc40_cov80_confirmation/seed_43/window_features"), "calibration"),
        "esm2_pre": (Path("inputs/esm2_pretrained_ml_cache"), "calibration"),
        "esmc": (Path("inputs/esmc600m_ml_cache"), "calibration"),
        "prostt5": (Path("inputs/prostt5_cache"), "calibration"),
    },
    "confirmation": {
        "esm2_ft": (Path("inputs/outputs/pooling_cc40_cov80_confirmation/seed_43/confirmation_features"), "evaluation"),
        "esm2_pre": (Path("inputs/esm2_pretrained_ml_cache"), "confirmation"),
        "esmc": (Path("inputs/esmc600m_ml_cache"), "confirmation"),
        "prostt5": (Path("inputs/prostt5_cache"), "confirmation"),
    },
    "historical_test": {
        "esm2_ft": (Path("inputs/seed_43/query_features"), "historical_test"),
        "esm2_pre": (Path("inputs/cache/esm2_pre"), "historical_test"),
        "esmc": (Path("inputs/cache/esmc"), "historical_test"),
        "prostt5": (Path("inputs/cache/prostt5"), "historical_test"),
    },
}

MMSEQS_DIRS = {
    "validation": Path("inputs/mmseqs_cache/validation"),
    "calibration": Path("inputs/mmseqs_cache/cal"),
    "confirmation": Path("inputs/mmseqs/confirmation"),
    "historical_test": Path("inputs/mmseqs/historical_test"),
}


def cgroup_ram_gib() -> float:
    for p in ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory/memory.usage_in_bytes"):
        path = Path(p)
        if path.exists():
            try:
                return int(path.read_text().strip()) / (1024.0 ** 3)
            except Exception:
                pass
    return -1.0


def rss_gib() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / (1024.0 ** 2)
    except Exception:
        pass
    return -1.0


def normalize_offsets(offsets: np.ndarray) -> np.ndarray:
    arr = np.asarray(offsets, dtype=np.int64)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3 and arr.shape[2] == 2:
        out = np.empty((arr.shape[0], arr.shape[1] + 1), dtype=np.int64)
        out[:, :arr.shape[1]] = arr[:, :, 0]
        out[:, -1] = arr[:, -1, 1]
        return out
    raise ValueError(f"Unsupported offsets shape: {arr.shape}")


def compute_subgroups(rows: list[dict], len_thresh: int = 160, cys_thresh: float = 0.035) -> np.ndarray:
    sg = np.zeros(len(rows), dtype=np.int64)
    for i, r in enumerate(rows):
        seq = r["Sequence"]
        L = max(1, len(seq))
        is_long = 1 if L >= len_thresh else 0
        is_cys = 1 if (seq.count("C") / float(L)) >= cys_thresh else 0
        sg[i] = 2 * is_long + is_cys
    return sg


def read_split_rows(split_name: str) -> list[dict]:
    import train_bioseq_classifier as base
    if split_name == "historical_test":
        return base.read_rows(HIST_TSV)
    fname = "test.tsv" if split_name == "confirmation" else f"{split_name}.tsv"
    return base.read_rows(SPLITS_DIR / fname)


def fit_shrinkage_zca(X: np.ndarray, reg: float = 0.025, sample_limit: int = 60000, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    n, d = X.shape
    rng = np.random.default_rng(seed)
    if n > sample_limit:
        idx = rng.choice(n, size=sample_limit, replace=False)
        Xs = np.asarray(X[idx], dtype=np.float64)
    else:
        Xs = np.asarray(X, dtype=np.float64)
    mu = Xs.mean(axis=0)
    Xc = Xs - mu
    cov = (Xc.T @ Xc) / max(len(Xc) - 1, 1)
    tr = float(np.trace(cov)) / max(d, 1)
    cov_reg = cov + (float(reg) * max(tr, 1e-8)) * np.eye(d, dtype=np.float64)
    evals, evecs = np.linalg.eigh(cov_reg)
    evals = np.maximum(evals, 1e-8)
    W = (evecs * (1.0 / np.sqrt(evals))[None, :]) @ evecs.T
    return mu.astype(np.float32), W.astype(np.float32)


def apply_zca_torch(X: torch.Tensor, mu: torch.Tensor, W: torch.Tensor, l2_norm: bool = True) -> torch.Tensor:
    Z = (X.float() - mu.float()) @ W.float()
    if l2_norm:
        Z = F.normalize(Z, dim=-1, eps=1e-6)
    return Z


def apply_zca_np(X: np.ndarray, mu: np.ndarray, W: np.ndarray, l2_norm: bool = True) -> np.ndarray:
    Z = (np.asarray(X, dtype=np.float32) - mu[None, :]) @ W
    if l2_norm:
        nrm = np.linalg.norm(Z, axis=-1, keepdims=True)
        Z = Z / np.maximum(nrm, 1e-6)
    return Z.astype(np.float32)


class ModalityStore:
    """Fast feature store supporting RAM preload (for AutoFS) or NVMe mmap."""

    def __init__(self, cache_dir: Path, prefix: str, name: str, preload_windows: bool = False):
        self.name = name
        self.cache_dir = Path(cache_dir)
        self.prefix = prefix
        g_path = self.cache_dir / f"{prefix}.global.npy"
        w_path = self.cache_dir / f"{prefix}.windows.npy"
        o_path = self.cache_dir / f"{prefix}.offsets.npy"
        t0 = time.monotonic()
        self.g = np.load(g_path).astype(np.float32)
        self.offsets = normalize_offsets(np.load(o_path))
        if preload_windows:
            self.w = np.load(w_path)
            if self.w.dtype != np.float16:
                self.w = self.w.astype(np.float16)
            mode = "RAM"
        else:
            self.w = np.load(w_path, mmap_mode="r")
            mode = "mmap"
        self.dim = int(self.g.shape[1])
        self.n = int(self.g.shape[0])
        assert self.offsets.shape[0] == self.n, f"{name}: offsets {self.offsets.shape} vs global {self.n}"
        print(f"  [Store:{name:8s}:{prefix:15s}] N={self.n} D={self.dim} W={self.w.shape} mode={mode} ({time.monotonic()-t0:.1f}s)", flush=True)

    def sample_windows(self, n_proteins: int = 6000, seed: int = 42) -> np.ndarray:
        rng = np.random.default_rng(seed)
        pick = np.sort(rng.choice(self.n, size=min(n_proteins, self.n), replace=False))
        chunks = []
        for gi in pick:
            a, b = int(self.offsets[gi, 0]), int(self.offsets[gi, -1])
            if b > a:
                chunks.append(np.asarray(self.w[a:b], dtype=np.float32))
        return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, self.dim), dtype=np.float32)

    def batch_to_device(self, idx: np.ndarray, device: str | torch.device) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        g_t = torch.from_numpy(np.asarray(self.g[idx], dtype=np.float32)).to(device, non_blocking=True)
        offs = self.offsets
        w_buf = self.w
        wins_out, cnts_out = [], []
        n_scales = len(WINDOW_SIZES)
        for s_idx in range(n_scales):
            slices = []
            cnts = np.empty(len(idx), dtype=np.int64)
            for k, i in enumerate(idx):
                a = int(offs[i, s_idx])
                b = int(offs[i, s_idx + 1])
                cnts[k] = b - a
                if b > a:
                    slices.append(w_buf[a:b])
            if slices:
                cat_np = np.concatenate(slices, axis=0)
                if cat_np.dtype != np.float16:
                    cat_np = cat_np.astype(np.float16)
                wt = torch.from_numpy(cat_np).to(device=device, dtype=torch.float32, non_blocking=True)
            else:
                wt = torch.zeros((0, self.dim), dtype=torch.float32, device=device)
            wins_out.append(wt)
            cnts_out.append(torch.from_numpy(cnts).to(device=device, dtype=torch.long, non_blocking=True))
        return g_t, wins_out, cnts_out


def open_stores(split_name: str, preload_mods: set[str] | None = None, modalities: tuple[str, ...] = MODALITY_ORDER) -> list[ModalityStore]:
    preload_mods = preload_mods or set()
    stores = []
    for nm in modalities:
        cdir, prefix = CACHE_PATHS[split_name][nm]
        stores.append(ModalityStore(cdir, prefix, nm, preload_windows=(nm in preload_mods)))
    return stores


def compute_or_load_zca(tr_stores: list[ModalityStore], out_path: Path, reg: float = 0.025, seed: int = 42) -> dict[str, dict[str, torch.Tensor]]:
    if out_path.exists():
        stats = torch.load(out_path, map_location="cpu", weights_only=True)
        if all(st.name in stats for st in tr_stores):
            print(f"[ZCA] Loaded cached {out_path}", flush=True)
            return stats
    stats = {}
    for i, st in enumerate(tr_stores):
        t0 = time.monotonic()
        mu_g, W_g = fit_shrinkage_zca(st.g, reg=reg, sample_limit=60000, seed=seed + 10 * i)
        w_sub = st.sample_windows(n_proteins=6000, seed=seed + 10 * i + 1)
        mu_w, W_w = fit_shrinkage_zca(w_sub, reg=reg, sample_limit=160000, seed=seed + 10 * i + 2)
        stats[st.name] = {
            "mu_g": torch.from_numpy(mu_g).float(),
            "W_g": torch.from_numpy(W_g).float(),
            "mu_w": torch.from_numpy(mu_w).float(),
            "W_w": torch.from_numpy(W_w).float(),
        }
        del w_sub
        print(f"  [ZCA:{st.name:8s}] reg={reg} ({time.monotonic()-t0:.1f}s)", flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(stats, out_path)
    return stats


def _fit_gpu_logreg(X: torch.Tensor, y: torch.Tensor, w: torch.Tensor, l2: float = 2e-5, max_iter: int = 45) -> tuple[torch.Tensor, torch.Tensor]:
    w_n = w / w.sum().clamp_min(1e-12)
    param_w = torch.zeros(X.shape[1], device=X.device, dtype=torch.float32, requires_grad=True)
    pr = float(torch.clamp((w_n * y).sum(), 1e-4, 1.0 - 1e-4).item())
    param_b = torch.tensor(math.log(pr / (1.0 - pr)), device=X.device, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([param_w, param_b], lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = X @ param_w + param_b
        loss = (F.binary_cross_entropy_with_logits(z, y, reduction="none") * w_n).sum() + l2 * (param_w * param_w).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return param_w.detach(), param_b.detach()


def compute_or_load_pu_consensus(
    tr_stores: list[ModalityStore],
    zca_stats: dict[str, dict[str, torch.Tensor]],
    train_rows: list[dict],
    out_path: Path,
    device: str = "cuda:0",
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Zero-leakage train.tsv-only 5-fold Cluster-CV OOF consensus PU probabilities on 3 frozen PLMs."""
    if out_path.exists():
        d = np.load(out_path)
        print(f"[PU Consensus] Loaded cached {out_path} (meta={int(d['meta_mask'].sum())}, p_cons>0.3={int((d['p_cons'][d['y']==0]>0.3).sum())})", flush=True)
        return {k: d[k] for k in d.files}

    t0 = time.monotonic()
    import train_bioseq_classifier as base
    y = base.labels(train_rows).astype(np.float32)
    groups = np.array([r.get("cluster_id") or r["Entry"] for r in train_rows])
    pu_set = set()
    if PU_MASK_JSON.exists():
        pu_set = set(json.loads(PU_MASK_JSON.read_text(encoding="utf-8")).get("pu_masked_neg_entries", []))
    meta_mask = np.array([r["Entry"] in pu_set for r in train_rows], dtype=bool)

    gkf = GroupKFold(n_splits=5)
    folds = list(gkf.split(np.zeros(len(y)), y, groups))
    store_map = {st.name: st for st in tr_stores}
    probs_dict: dict[str, np.ndarray] = {}
    logits_dict: dict[str, np.ndarray] = {}

    for nm in UNBIASED_MODALITIES:
        st = store_map[nm]
        mu_g = zca_stats[nm]["mu_g"].numpy()
        W_g = zca_stats[nm]["W_g"].numpy()
        Xg = torch.from_numpy(apply_zca_np(st.g, mu_g, W_g, l2_norm=True)).to(device)
        yt = torch.from_numpy(y).to(device)
        # Mild class weighting for crisp ranking, then temperature/intercept recalibrated on OOF
        wt = torch.ones_like(yt)
        oof_z = np.zeros(len(y), dtype=np.float32)
        for tr_i, va_i in folds:
            tr_idx = torch.from_numpy(tr_i).to(device)
            va_idx = torch.from_numpy(va_i).to(device)
            # Exclude metadata-masked rows from fold fitting
            w_f = wt[tr_idx] * torch.from_numpy((~meta_mask[tr_i]).astype(np.float32)).to(device)
            pw, pb = _fit_gpu_logreg(Xg[tr_idx], yt[tr_idx], w_f, l2=1e-5, max_iter=50)
            oof_z[va_i] = (Xg[va_idx] @ pw + pb).cpu().numpy()
        # Note: true prior logistic regression already produces calibrated probabilities
        probs_dict[nm] = (1.0 / (1.0 + np.exp(-np.clip(oof_z, -20.0, 20.0)))).astype(np.float32)
        logits_dict[nm] = oof_z.astype(np.float32)
        ap = average_precision_score(y, oof_z)
        auc = roc_auc_score(y, oof_z)
        neg_m = (y == 0)
        print(f"  [PU-OOF:{nm:8s}] AP={ap:.4f} AUC={auc:.4f} | neg p>0.3={int((probs_dict[nm][neg_m]>0.3).sum())} p>0.5={int((probs_dict[nm][neg_m]>0.5).sum())}", flush=True)
        del Xg
        torch.cuda.empty_cache()

    p_stack = np.stack([probs_dict[nm] for nm in UNBIASED_MODALITIES], axis=0)
    z_stack = np.stack([logits_dict[nm] for nm in UNBIASED_MODALITIES], axis=0)
    p_cons = p_stack.min(axis=0).astype(np.float32)  # unanimous cross-backbone agreement
    p_mean = p_stack.mean(axis=0).astype(np.float32)
    p_med = np.median(p_stack, axis=0).astype(np.float32)
    z_mean = z_stack.mean(axis=0).astype(np.float32)

    neg_m = (y == 0)
    print(
        f"[PU Consensus] Done in {time.monotonic()-t0:.1f}s | meta={int(meta_mask.sum())} | "
        f"unanimous p_cons>0.2={int((p_cons[neg_m]>0.2).sum())} p_cons>0.3={int((p_cons[neg_m]>0.3).sum())} "
        f"p_cons>0.5={int((p_cons[neg_m]>0.5).sum())} | mean p>0.5={int((p_mean[neg_m]>0.5).sum())}",
        flush=True,
    )

    out_dict = {
        "y": y,
        "meta_mask": meta_mask,
        "p_cons": p_cons,
        "p_mean": p_mean,
        "p_med": p_med,
        "z_mean": z_mean,
        **{f"p_{nm}": probs_dict[nm] for nm in UNBIASED_MODALITIES},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **out_dict)
    return out_dict


def load_mmseqs_features(split_name: str, rows: list[dict]) -> tuple[np.ndarray, list[np.ndarray]]:
    """Load cached dual-target MMseqs2 alignment hits and return compact 8-dim features + coverage masks."""
    mm_dir = MMSEQS_DIRS[split_name]
    out_a = mm_dir / "hits_s75.tsv"
    out_b = mm_dir / "hits_prof2.tsv"
    out_p1 = mm_dir / "hits_pos_s75.tsv"
    out_p2 = mm_dir / "hits_pos_prof2.tsv"
    for p in (out_a, out_b, out_p1, out_p2):
        assert p.exists(), f"Missing MMseqs2 cache file: {p}"

    import train_bioseq_classifier as base
    train_rows = base.read_rows(SPLITS_DIR / "train.tsv")
    pu_set = set(json.loads(PU_MASK_JSON.read_text(encoding="utf-8")).get("pu_masked_neg_entries", []))
    train_label: dict[str, int] = {}
    for r in train_rows:
        if r["label"] == "positive":
            train_label[r["Entry"]] = 1
        elif r["Entry"] not in pu_set:
            train_label[r["Entry"]] = 0

    import biogate_modules as bgm
    mm_a, cov_a = bgm.compute_dual_target_mmseqs_features(out_a, out_p1, rows, train_label)
    mm_b, cov_b = bgm.compute_dual_target_mmseqs_features(out_b, out_p2, rows, train_label)
    cov = [ca | cb for ca, cb in zip(cov_a, cov_b)]

    # Compact, non-collinear alignment feature vector (8 features):
    # [pos_bits_s75, pos_bits_prof2, uncov_pos_bits_max, neg_bits_max, pos_neg_margin,
    #  pos_ident_max, neg_cov_max, any_hit_flag]
    pos_a = mm_a[:, 0]
    pos_b = mm_b[:, 0]
    up_max = np.maximum(mm_a[:, 9], mm_b[:, 9])
    neg_max = np.maximum(mm_a[:, 3], mm_b[:, 3])
    neg_ex = np.maximum(mm_a[:, 5], mm_b[:, 5])
    pos_id = np.maximum(mm_a[:, 6], mm_b[:, 6])
    neg_cov = np.maximum(mm_a[:, 4], mm_b[:, 4])
    can_margin = np.maximum(mm_a[:, 0] - mm_a[:, 3], mm_b[:, 0] - mm_b[:, 3])
    any_hit = np.maximum(np.maximum(mm_a[:, 7], mm_b[:, 7]), neg_max > 0)

    X_hom = np.column_stack([
        pos_a, pos_b, up_max, neg_max, can_margin, pos_id, neg_cov, neg_ex,
    ]).astype(np.float64)
    return X_hom, cov


def compute_pos_cluster_weights(rows: list[dict], y: np.ndarray, cluster_power: float = 0.60) -> np.ndarray:
    cids = [r.get("cluster_id") or r["Entry"] for r in rows]
    pos_cc = collections.Counter(cids[i] for i in range(len(rows)) if y[i] == 1)
    w = np.ones(len(rows), dtype=np.float32)
    for i in range(len(rows)):
        if y[i] == 1:
            w[i] = 1.0 / (max(1, pos_cc[cids[i]]) ** float(cluster_power))
    return w


def apply_chimeric_cutmix(
    g_list: list[torch.Tensor],
    wins_list: list[list[torch.Tensor]],
    cnts_list: list[list[torch.Tensor]],
    y: torch.Tensor,
    lengths: torch.Tensor,
    sg: torch.Tensor,
    pos_cutmix_prob: float = 0.25,
    neg_seam_prob: float = 0.12,
    noise_std: float = 0.015,
    drop_win_prob: float = 0.05,
):
    """Multi-scale chimeric CutMix keeping global & local supervision cleanly decoupled."""
    bsz = len(y)
    device = y.device
    new_g = [g + (torch.randn_like(g) * noise_std if noise_std > 0 else 0.0) for g in g_list]
    new_w = [[w + (torch.randn_like(w) * noise_std if noise_std > 0 else 0.0) for w in ws] for ws in wins_list]
    new_c = [[c.clone() for c in cs] for cs in cnts_list]
    new_len = lengths.clone()
    is_chim = torch.zeros(bsz, dtype=torch.bool, device=device)

    pos_idx = torch.nonzero(y > 0.5, as_tuple=False).squeeze(-1)
    neg_idx = torch.nonzero(y <= 0.5, as_tuple=False).squeeze(-1)
    short_neg_idx = torch.nonzero((y <= 0.5) & (lengths < 180.0), as_tuple=False).squeeze(-1)
    carrier_idx = torch.nonzero((y <= 0.5) & (lengths >= 200.0), as_tuple=False).squeeze(-1)
    if len(carrier_idx) == 0:
        carrier_idx = neg_idx

    chosen_donors, scaffs, fracs, slots = [], [], [], []
    if pos_cutmix_prob > 0 and len(pos_idx) > 0 and len(carrier_idx) > 0:
        n_p = max(1, int(round(len(pos_idx) * float(pos_cutmix_prob))))
        p_sel = pos_idx[torch.randperm(len(pos_idx), device=device)[:n_p]].tolist()
        for p_i in p_sel:
            k_s = 1 if float(torch.rand(()).item()) < 0.7 else 2
            picks = carrier_idx[torch.randint(0, len(carrier_idx), (k_s,), device=device)].tolist()
            chosen_donors.append(p_i)
            scaffs.append(picks)
            fracs.append(float(0.5 + 0.5 * torch.rand(()).item()))
            slots.append(int(torch.randint(0, k_s + 1, ()).item()))

    if neg_seam_prob > 0 and len(short_neg_idx) > 0 and len(carrier_idx) > 0:
        n_n = max(1, int(round(len(neg_idx) * float(neg_seam_prob))))
        sn_sel = short_neg_idx[torch.randint(0, len(short_neg_idx), (n_n,), device=device)].tolist()
        c_dst = carrier_idx[torch.randint(0, len(carrier_idx), (n_n,), device=device)].tolist()
        for d_i, s_i in zip(sn_sel, c_dst):
            chosen_donors.append(d_i)
            scaffs.append([s_i])
            fracs.append(float(0.5 + 0.5 * torch.rand(()).item()))
            slots.append(int(torch.randint(0, 2, ()).item()))

    win_is_pos: list[list[torch.Tensor]] = []
    for s_idx in range(len(WINDOW_SIZES)):
        c_ref = new_c[0][s_idx].tolist()
        win_is_pos.append([
            torch.full((ci,), bool(y[i].item() > 0.5), dtype=torch.bool, device=device)
            for i, ci in enumerate(c_ref)
        ])

    if chosen_donors:
        n_mod = len(new_g)
        for d_i, s_grp, frac, _slot in zip(chosen_donors, scaffs, fracs, slots):
            d_len = float(lengths[d_i].item()) * frac
            s_lens = [float(lengths[si].item()) for si in s_grp]
            tot_l = d_len + sum(s_lens)
            is_chim[d_i] = True
            new_len[d_i] = tot_l
            for mi in range(n_mod):
                gm = new_g[mi][d_i] * (d_len / max(tot_l, 1.0))
                for si, sl in zip(s_grp, s_lens):
                    gm = gm + new_g[mi][si] * (sl / max(tot_l, 1.0))
                new_g[mi][d_i] = gm

        for s_idx in range(len(WINDOW_SIZES)):
            c_ref = new_c[0][s_idx].tolist()
            mod_splits = [list(torch.split(new_w[m][s_idx], c_ref, dim=0)) for m in range(n_mod)]
            orig_pos = list(win_is_pos[s_idx])
            new_splits = [[t for t in ms] for ms in mod_splits]
            new_pos = list(orig_pos)
            for d_i, s_grp, frac, slot in zip(chosen_donors, scaffs, fracs, slots):
                parts_m = [[] for _ in range(n_mod)]
                parts_p = []
                d_cnt = max(1, int(round(mod_splits[0][d_i].shape[0] * frac)))
                seq_items = []
                for ki, si in enumerate(s_grp):
                    if ki == slot:
                        seq_items.append(("d", d_i))
                    seq_items.append(("s", si))
                if slot >= len(s_grp):
                    seq_items.append(("d", d_i))
                for kind, idx_it in seq_items:
                    if kind == "d":
                        for m in range(n_mod):
                            parts_m[m].append(mod_splits[m][idx_it][:d_cnt])
                        parts_p.append(orig_pos[idx_it][:d_cnt])
                    else:
                        for m in range(n_mod):
                            parts_m[m].append(mod_splits[m][idx_it])
                        parts_p.append(orig_pos[idx_it])
                for m in range(n_mod):
                    new_splits[m][d_i] = torch.cat(parts_m[m], dim=0)
                new_pos[d_i] = torch.cat(parts_p, dim=0)
            for m in range(n_mod):
                new_w[m][s_idx] = torch.cat(new_splits[m], dim=0)
                new_c[m][s_idx] = torch.tensor([t.shape[0] for t in new_splits[m]], dtype=torch.long, device=device)
            win_is_pos[s_idx] = new_pos

    if drop_win_prob > 0:
        n_mod = len(new_g)
        for s_idx in range(len(WINDOW_SIZES)):
            c_ref = new_c[0][s_idx]
            c_list = c_ref.tolist()
            mod_splits = [list(torch.split(new_w[m][s_idx], c_list, dim=0)) for m in range(n_mod)]
            c_new = c_ref.clone()
            for i, ci in enumerate(c_list):
                if ci >= 4:
                    keep = torch.rand(ci, device=device) >= drop_win_prob
                    if not keep.any():
                        keep[0] = True
                    p_orig = win_is_pos[s_idx][i]
                    if p_orig.any() and not (keep & p_orig).any():
                        keep[int(torch.nonzero(p_orig, as_tuple=False)[0].item())] = True
                    for m in range(n_mod):
                        mod_splits[m][i] = mod_splits[m][i][keep]
                    win_is_pos[s_idx][i] = p_orig[keep]
                    c_new[i] = int(keep.sum().item())
            for m in range(n_mod):
                new_w[m][s_idx] = torch.cat(mod_splits[m], dim=0)
                new_c[m][s_idx] = c_new

    win_pos_masks = [torch.cat(ps, dim=0) for ps in win_is_pos]
    return new_g, new_w, new_c, y, new_len, sg, is_chim, win_pos_masks
