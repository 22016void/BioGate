#!/usr/bin/env python3
"""Persistent-Store BioGate V14 Trainer (loads AutoFS caches once, trains 1 or all 5 configs cleanly)."""
from __future__ import annotations

import argparse
import collections
import gc
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score


from biogate_v14 import data as vdata
from biogate_v14.model import BioGateV14Net
from biogate_v14.losses import BioGateV14Loss


TRAIN_CONFIGS = {
    "full":             {"use_pdpauc": True,  "use_subgroup_dro": True,  "use_dcpu": True},
    "wo_T1_pdpauc":     {"use_pdpauc": False, "use_subgroup_dro": True,  "use_dcpu": True},
    "wo_T2_subgroup_dro": {"use_pdpauc": True, "use_subgroup_dro": False, "use_dcpu": True},
    "wo_T3_dcpu":       {"use_pdpauc": True,  "use_subgroup_dro": True,  "use_dcpu": False},
    "wo_all_train_opts": {"use_pdpauc": False, "use_subgroup_dro": False, "use_dcpu": False},
}


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_macro_cluster_ap(rows: list[dict], scores: np.ndarray) -> float:
    import train_bioseq_classifier as base
    y = base.labels(rows)
    cids = np.array([r.get("cluster_id") or r["Entry"] for r in rows])
    neg_m = (y == 0)
    neg_s = scores[neg_m]
    pos_c = collections.defaultdict(list)
    for i in np.flatnonzero(y == 1):
        pos_c[cids[i]].append(scores[i])
    aps = []
    for ps in pos_c.values():
        yc = np.concatenate([np.ones(len(ps), dtype=np.int32), np.zeros(len(neg_s), dtype=np.int32)])
        sc = np.concatenate([np.asarray(ps, dtype=np.float64), neg_s])
        aps.append(float(average_precision_score(yc, sc)))
    return float(np.mean(aps)) if aps else 0.0


@torch.inference_mode()
def infer_split(model: BioGateV14Net, stores: list[vdata.ModalityStore], n: int, batch_size: int = 512, device: str = "cuda:0") -> dict[str, np.ndarray]:
    model.eval()
    logit = np.empty(n, dtype=np.float32)
    local_logit = np.empty(n, dtype=np.float32)
    mod_disagree = np.empty(n, dtype=np.float32)
    h_joint = np.empty((n, model.embed_dim), dtype=np.float16)
    h_dom = np.empty((n, model.embed_dim), dtype=np.float16)
    rel_w = np.empty((n, model.num_modalities), dtype=np.float32)

    for s in range(0, n, batch_size):
        e = min(n, s + batch_size)
        idx = np.arange(s, e)
        batches = [st.batch_to_device(idx, device) for st in stores]
        g_l = [b[0] for b in batches]
        w_l = [b[1] for b in batches]
        c_l = [b[2] for b in batches]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(g_l, w_l, c_l, is_chim=None)
        logit[s:e] = out["logit"].float().cpu().numpy()
        local_logit[s:e] = out["local_logit"].float().cpu().numpy()
        mod_disagree[s:e] = out["mod_disagree"].float().cpu().numpy()
        h_joint[s:e] = out["h_joint"].float().cpu().numpy().astype(np.float16)
        h_dom[s:e] = out["h_dom"].float().cpu().numpy().astype(np.float16)
        rel_w[s:e] = out["rel_weights"].float().cpu().numpy()

    return {
        "logit": logit,
        "local_logit": local_logit,
        "mod_disagree": mod_disagree,
        "h_joint": h_joint,
        "h_dom": h_dom,
        "rel_weights": rel_w,
    }


def eval_metrics_quick(y: np.ndarray, scores: np.ndarray, rows: list[dict]) -> dict[str, float]:
    L = np.array([len(r["Sequence"]) for r in rows])
    cys = np.array([r["Sequence"].count("C") / max(len(r["Sequence"]), 1) for r in rows])
    ap = float(average_precision_score(y, scores))
    auc = float(roc_auc_score(y, scores))
    m200 = L >= 200
    ap200 = float(average_precision_score(y[m200], scores[m200])) if y[m200].sum() > 0 else 0.0
    m_llc = (L >= 160) & (cys < 0.035)
    ap_llc = float(average_precision_score(y[m_llc], scores[m_llc])) if y[m_llc].sum() > 0 else 0.0
    neg_s = np.sort(scores[y == 0])
    t001 = neg_s[-max(1, int(math.floor(0.001 * len(neg_s))))]
    r001 = float((scores[y == 1] >= t001).mean())
    t01 = neg_s[-max(1, int(math.floor(0.01 * len(neg_s))))]
    r01 = float((scores[y == 1] >= t01).mean())
    mc = compute_macro_cluster_ap(rows, scores)
    return {
        "ap": ap, "auroc": auc, "ap_ge200": ap200, "ap_long_lowcys": ap_llc,
        "r_fpr001": r001, "r_fpr01": r01, "macro_cluster_ap": mc,
    }


def train_one_config(
    cfg_name: str,
    flags: dict[str, bool],
    args,
    tr_stores: list[vdata.ModalityStore],
    va_stores: list[vdata.ModalityStore],
    ca_stores: list[vdata.ModalityStore],
    tr_rows: list[dict],
    va_rows: list[dict],
    ca_rows: list[dict],
    zca_stats: dict,
    pu_dict: dict[str, np.ndarray],
    out_root: Path,
) -> dict:
    import train_bioseq_classifier as base
    seed_all(args.seed)
    out_dir = out_root / cfg_name
    out_dir.mkdir(parents=True, exist_ok=True)
    device = args.device

    tr_y = base.labels(tr_rows).astype(np.float32)
    va_y = base.labels(va_rows).astype(np.int32)
    ca_y = base.labels(ca_rows).astype(np.int32)
    tr_L = np.array([len(r["Sequence"]) for r in tr_rows], dtype=np.float32)
    tr_sg = vdata.compute_subgroups(tr_rows)

    # Subgroup priors & global prior on train.tsv
    g_priors = torch.tensor([float(tr_y[tr_sg == g].mean()) for g in range(4)], dtype=torch.float32)
    global_prior = float(tr_y.mean())

    # T2 positive cluster weights
    pos_cluster_w = vdata.compute_pos_cluster_weights(tr_rows, tr_y, cluster_power=0.60)
    # T3 negative reliability weights (meta mask + 3-backbone OOF consensus)
    meta_mask = pu_dict["meta_mask"]
    p_cons = pu_dict["p_cons"]
    neg_rel_w = np.ones(len(tr_y), dtype=np.float32)
    tau_pu = float(args.tau_pu)
    high_cons = (tr_y == 0) & (p_cons > tau_pu)
    neg_rel_w[high_cons] = 1.0 - np.clip((p_cons[high_cons] - tau_pu) / max(1.0 - tau_pu, 1e-6), 0.0, 0.90)
    neg_rel_w[(tr_y == 0) & meta_mask] = 0.05
    n_down = int(((tr_y == 0) & (neg_rel_w < 0.99)).sum())

    print(
        f"\n================ TRAIN [{cfg_name}] flags={flags} seed={args.seed} "
        f"pu_downweighted={n_down} RSS={vdata.rss_gib():.1f}GiB ================",
        flush=True,
    )

    dims = [st.dim for st in tr_stores]
    mod_names = [st.name for st in tr_stores]
    model = BioGateV14Net(
        dims=dims,
        modality_names=mod_names,
        zca_stats=zca_stats,
        embed_dim=args.embed_dim,
        dropout=args.dropout,
        mod_drop_prob=args.mod_drop_prob,
        esm_ft_drop_prob=args.esm_ft_drop_prob,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    criterion = BioGateV14Loss(
        group_priors=g_priors,
        global_prior=global_prior,
        pos_fraction=args.pos_fraction,
        use_pdpauc=flags["use_pdpauc"],
        use_subgroup_dro=flags["use_subgroup_dro"],
        use_dcpu=flags["use_dcpu"],
        pdpauc_weight=args.pdpauc_weight,
        pdpauc_beta=args.pdpauc_beta,
        tau_la=args.tau_la,
        eta_q=args.eta_q,
        pi_u_eff=args.pi_u_eff,
        dcpu_gamma=args.dcpu_gamma,
        local_weight=args.local_weight,
        mod_aux_weight=args.mod_aux_weight,
        inst_weight=args.inst_weight,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_ep = math.ceil(args.epoch_samples / args.batch_size)
    total_steps = args.epochs * steps_per_ep
    warmup_steps = max(1, int(0.08 * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda st: (st + 1) / warmup_steps if st < warmup_steps else 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * (st - warmup_steps) / max(1, total_steps - warmup_steps))),
    )

    ema_state = [p.detach().clone() for p in model.parameters()]
    rng = np.random.default_rng(args.seed)
    pos_idx = np.flatnonzero(tr_y == 1)
    neg_idx = np.flatnonzero(tr_y == 0)
    # Positive sampling probabilities (cluster-balanced ONLY when T2 is ON!)
    if flags["use_subgroup_dro"]:
        pos_p = pos_cluster_w[pos_idx].astype(np.float64)
        # Mild subgroup mass balancing for sampling coverage
        pos_sg = tr_sg[pos_idx]
        for g in range(4):
            gm = (pos_sg == g)
            if gm.any():
                pos_p[gm] = pos_p[gm] / pos_p[gm].sum() * (0.15 + 0.85 * (float(gm.sum()) / len(pos_idx)))
        pos_p = pos_p / pos_p.sum()
    else:
        pos_p = np.full(len(pos_idx), 1.0 / len(pos_idx), dtype=np.float64)

    best_comp = -1.0
    best_val_m = {}
    best_ep = 0
    stale = 0
    history = []
    t0_all = time.monotonic()

    for epoch in range(args.epochs):
        if epoch >= args.min_epochs and stale >= args.patience:
            print(f"  Early stopping at epoch {epoch + 1} (min_epochs={args.min_epochs})", flush=True)
            break
        t_ep = time.monotonic()
        model.train()

        n_pos_ep = int(round(args.epoch_samples * args.pos_fraction))
        n_neg_ep = args.epoch_samples - n_pos_ep
        ep_pos = rng.choice(pos_idx, size=n_pos_ep, replace=True, p=pos_p)
        ep_neg = rng.choice(neg_idx, size=n_neg_ep, replace=False)
        ep_all = np.concatenate([ep_pos, ep_neg])
        rng.shuffle(ep_all)

        loss_acc = collections.defaultdict(float)
        n_batches = 0
        for b_s in range(0, len(ep_all), args.batch_size):
            idx = ep_all[b_s:b_s + args.batch_size]
            batches = [st.batch_to_device(idx, device) for st in tr_stores]
            g_l = [b[0] for b in batches]
            w_l = [b[1] for b in batches]
            c_l = [b[2] for b in batches]
            y_t = torch.from_numpy(tr_y[idx]).to(device)
            sg_t = torch.from_numpy(tr_sg[idx]).to(device)
            len_t = torch.from_numpy(tr_L[idx]).to(device)
            pw_t = torch.from_numpy(pos_cluster_w[idx]).to(device)
            nrw_t = torch.from_numpy(neg_rel_w[idx]).to(device)

            gm, wm, cm, ym, _lm, sgm, is_chim, win_pos = vdata.apply_chimeric_cutmix(
                g_l, w_l, c_l, y_t, len_t, sg_t,
                pos_cutmix_prob=args.pos_cutmix_prob,
                neg_seam_prob=args.neg_seam_prob,
                noise_std=args.noise_std,
                drop_win_prob=args.drop_win_prob,
            )

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out1 = model(gm, wm, cm, is_chim=is_chim)
            ld1 = criterion(out1, ym, sgm, pw_t, nrw_t, is_chim, win_pos, cm[0], update_state=True)
            ld1["total"].backward()

            if args.sam_rho > 0:
                gn = torch.norm(torch.stack([p.grad.norm() for p in model.parameters() if p.grad is not None])) + 1e-12
                e_ws = []
                with torch.no_grad():
                    for p in model.parameters():
                        if p.grad is not None:
                            ew = p.grad * (args.sam_rho / gn)
                            p.add_(ew)
                            e_ws.append((p, ew))
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out2 = model(gm, wm, cm, is_chim=is_chim)
                ld2 = criterion(out2, ym, sgm, pw_t, nrw_t, is_chim, win_pos, cm[0], update_state=False)
                ld2["total"].backward()
                with torch.no_grad():
                    for p, ew in e_ws:
                        p.sub_(ew)

            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()

            gs = epoch * steps_per_ep + (b_s // args.batch_size) + 1
            ema_d = min(0.985, (1.0 + gs) / (10.0 + gs))
            with torch.no_grad():
                for ep_p, p in zip(ema_state, model.parameters()):
                    ep_p.mul_(ema_d).add_(p.detach(), alpha=1.0 - ema_d)

            for k, v in ld1.items():
                loss_acc[k] += float(v.item())
            n_batches += 1
            if epoch == 0 and n_batches in (1, 20, 40, 60):
                dt_b = time.monotonic() - t_ep
                print(f"    [ep1 batch {n_batches}/{steps_per_ep}] L={float(ld1['total'].item()):.4f} pAUC={float(ld1['pdpauc'].item()):.3f} bag={float(ld1['bag'].item()):.4f} ({dt_b/n_batches:.2f}s/batch, RSS={vdata.rss_gib():.1f}G)", flush=True)

        # Evaluate raw on epochs 1-2, EMA on epochs 3+ (halves validation overhead!)
        orig_state = [p.detach().clone() for p in model.parameters()]
        if epoch < 2:
            va_res = infer_split(model, va_stores, len(va_rows), batch_size=512, device=device)
            vm = eval_metrics_quick(va_y, va_res["logit"], va_rows)
            comp = 0.40 * vm["ap"] + 0.25 * vm["ap_ge200"] + 0.20 * vm["r_fpr001"] + 0.15 * vm["auroc"]
            pick = "raw"
        else:
            with torch.no_grad():
                for p, ep_p in zip(model.parameters(), ema_state):
                    p.copy_(ep_p)
            va_res = infer_split(model, va_stores, len(va_rows), batch_size=512, device=device)
            vm = eval_metrics_quick(va_y, va_res["logit"], va_rows)
            comp = 0.40 * vm["ap"] + 0.25 * vm["ap_ge200"] + 0.20 * vm["r_fpr001"] + 0.15 * vm["auroc"]
            pick = "ema"
            with torch.no_grad():
                for p, op in zip(model.parameters(), orig_state):
                    p.copy_(op)

        q_str = ",".join(f"{x:.2f}" for x in criterion.dro.q.tolist())
        rec = {
            "epoch": epoch + 1, "pick": pick, "comp": comp, "seconds": time.monotonic() - t_ep,
            "losses": {k: v / max(n_batches, 1) for k, v in loss_acc.items()},
            "val": vm, "dro_q": criterion.dro.q.tolist(), "eta_cvar": float(criterion.pdpauc.eta_cvar.item()),
            "ram_gib": vdata.rss_gib(),
        }
        history.append(rec)
        print(
            f"  Ep {epoch+1:02d} [{pick}] L={rec['losses']['total']:.4f}(pAUC={rec['losses']['pdpauc']:.3f}) | "
            f"val AP={vm['ap']:.4f} AP200={vm['ap_ge200']:.4f} LLC={vm['ap_long_lowcys']:.4f} "
            f"R@.1%={vm['r_fpr001']:.4f} AUC={vm['auroc']:.4f} c={comp:.4f} | "
            f"q=[{q_str}] eta={rec['eta_cvar']:.2f} RAM={rec['ram_gib']:.1f}G ({rec['seconds']:.1f}s)",
            flush=True,
        )
        if (epoch + 1) >= max(1, args.min_ckpt_epoch) and comp > best_comp:
            best_comp = comp
            best_val_m = vm
            best_ep = epoch + 1
            stale = 0
            if pick == "ema":
                with torch.no_grad():
                    for p, ep_p in zip(model.parameters(), ema_state):
                        p.copy_(ep_p)
            torch.save({
                "model_state": {k: v.cpu() for k, v in model.state_dict().items()},
                "dims": dims,
                "modality_names": mod_names,
                "embed_dim": args.embed_dim,
                "dropout": args.dropout,
                "mod_drop_prob": args.mod_drop_prob,
                "esm_ft_drop_prob": args.esm_ft_drop_prob,
                "flags": flags,
                "epoch": best_ep,
                "val_metrics": vm,
            }, out_dir / "best_model.pt")
            if pick == "ema":
                with torch.no_grad():
                    for p, op in zip(model.parameters(), orig_state):
                        p.copy_(op)
        else:
            if (epoch + 1) >= max(1, args.min_ckpt_epoch):
                stale += 1

    # Reload best checkpoint and export embeddings for validation, calibration, and train (for MetricProtoRet!)
    ckpt = torch.load(out_dir / "best_model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    emb_dir = out_dir / "embeddings"
    emb_dir.mkdir(parents=True, exist_ok=True)
    va_out = infer_split(model, va_stores, len(va_rows), batch_size=512, device=device)
    ca_out = infer_split(model, ca_stores, len(ca_rows), batch_size=512, device=device)
    tr_out = infer_split(model, tr_stores, len(tr_rows), batch_size=1024, device=device)
    np.savez(emb_dir / "validation.npz", **va_out)
    np.savez(emb_dir / "calibration.npz", **ca_out)
    np.savez(emb_dir / "train.npz", **tr_out)

    ca_m = eval_metrics_quick(ca_y, ca_out["logit"], ca_rows)
    summary = {
        "config": cfg_name,
        "flags": flags,
        "seed": args.seed,
        "n_params": n_params,
        "best_epoch": best_ep,
        "best_comp": best_comp,
        "val_metrics": best_val_m,
        "cal_raw_metrics": ca_m,
        "training_seconds": time.monotonic() - t0_all,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(
        f"[DONE {cfg_name}] ep={best_ep} | VAL AP={best_val_m['ap']:.5f} AP200={best_val_m['ap_ge200']:.5f} "
        f"LLC={best_val_m['ap_long_lowcys']:.5f} R@.1%={best_val_m['r_fpr001']:.4f} | "
        f"CAL AP={ca_m['ap']:.5f} AP200={ca_m['ap_ge200']:.5f} R@.1%={ca_m['r_fpr001']:.4f} ({summary['training_seconds']:.1f}s)",
        flush=True,
    )
    del model, optimizer, ema_state, tr_out, va_out, ca_out
    torch.cuda.empty_cache()
    gc.collect()
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--configs", nargs="+", default=["full"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--min-epochs", type=int, default=0)
    p.add_argument("--min-ckpt-epoch", type=int, default=1)
    p.add_argument("--epoch-samples", type=int, default=40960)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--pos-fraction", type=float, default=0.16)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--weight-decay", type=float, default=0.02)
    p.add_argument("--embed-dim", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.30)
    p.add_argument("--mod-drop-prob", type=float, default=0.15)
    p.add_argument("--esm-ft-drop-prob", type=float, default=0.20)
    p.add_argument("--sam-rho", type=float, default=0.03)
    p.add_argument("--pos-cutmix-prob", type=float, default=0.25)
    p.add_argument("--neg-seam-prob", type=float, default=0.12)
    p.add_argument("--noise-std", type=float, default=0.015)
    p.add_argument("--drop-win-prob", type=float, default=0.05)
    # T1 / T2 / T3 hyperparameters
    p.add_argument("--pdpauc-weight", type=float, default=0.25)
    p.add_argument("--pdpauc-beta", type=float, default=0.02)
    p.add_argument("--tau-la", type=float, default=0.0)
    p.add_argument("--eta-q", type=float, default=0.08)
    p.add_argument("--tau-pu", type=float, default=0.35)
    p.add_argument("--pi-u-eff", type=float, default=0.008)
    p.add_argument("--dcpu-gamma", type=float, default=0.15)
    p.add_argument("--local-weight", type=float, default=0.25)
    p.add_argument("--mod-aux-weight", type=float, default=0.10)
    p.add_argument("--inst-weight", type=float, default=0.15)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--preload-mods", nargs="*", default=["prostt5", "esmc", "esm2_pre"])
    args = p.parse_args()

    args.out_root.mkdir(parents=True, exist_ok=True)
    shared = args.out_root / "shared"
    shared.mkdir(parents=True, exist_ok=True)

    tr_rows = vdata.read_split_rows("train")
    va_rows = vdata.read_split_rows("validation")
    ca_rows = vdata.read_split_rows("calibration")

    print(f"[Load] Opening stores (preload train={args.preload_mods}; val/cal=mmap)...", flush=True)
    tr_stores = vdata.open_stores("train", preload_mods=set(args.preload_mods))
    va_stores = vdata.open_stores("validation", preload_mods=set())
    ca_stores = vdata.open_stores("calibration", preload_mods=set())
    print(f"[Load] RAM after preload: cgroup={vdata.cgroup_ram_gib():.1f}GiB rss={vdata.rss_gib():.1f}GiB", flush=True)

    zca_stats = vdata.compute_or_load_zca(tr_stores, shared / "zca_stats.pt", reg=0.025, seed=args.seed)
    pu_dict = vdata.compute_or_load_pu_consensus(tr_stores, zca_stats, tr_rows, shared / "pu_consensus.npz", device=args.device, seed=args.seed)

    results = {}
    for cfg in args.configs:
        flags = TRAIN_CONFIGS[cfg]
        results[cfg] = train_one_config(
            cfg, flags, args, tr_stores, va_stores, ca_stores, tr_rows, va_rows, ca_rows, zca_stats, pu_dict, args.out_root
        )
    (args.out_root / "train_batch_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
