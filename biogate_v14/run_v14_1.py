#!/usr/bin/env python3
"""BioGate V14.1 Runner: Proven clean V14 arch + T1 PD-pAUC + D1/D2/D3 across 3 seeds (42, 43, 44)."""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score


from biogate_v14 import data as vdata
from biogate_v14.model import BioGateV14Net
from biogate_v14.retrieval import MetricProtoRetriever
from biogate_v14.downstream import fit_and_predict_downstream
from biogate_v14.train import train_one_config, infer_split
from biogate_v14.evaluate import full_metrics, paired_cluster_bootstrap


def _save_pred_tsv(path: Path, rows: list[dict], z: np.ndarray, p: np.ndarray, thr: float):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["Entry", "label", "length", "cluster_id", "logit", "probability", "prediction"])
        pr_b = (p >= thr).astype(np.int32)
        for r, zz, pp, bb in zip(rows, z, p, pr_b):
            w.writerow([r["Entry"], r["label"], len(r["Sequence"]), r.get("cluster_id") or r["Entry"], f"{zz:.8f}", f"{pp:.8f}", int(bb)])


def main():
    import biogate_modules as bgm
    import train_bioseq_classifier as base
    p = argparse.ArgumentParser()
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--shared-dir", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--epochs", type=int, default=9)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--min-epochs", type=int, default=6)
    p.add_argument("--min-ckpt-epoch", type=int, default=4)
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
    p.add_argument("--pdpauc-weight", type=float, default=0.25)
    p.add_argument("--pdpauc-beta", type=float, default=0.02)
    p.add_argument("--tau-la", type=float, default=0.0)
    p.add_argument("--eta-q", type=float, default=0.08)
    p.add_argument("--tau-pu", type=float, default=0.35)
    p.add_argument("--pi-u-eff", type=float, default=0.0)
    p.add_argument("--dcpu-gamma", type=float, default=0.15)
    p.add_argument("--local-weight", type=float, default=0.25)
    p.add_argument("--mod-aux-weight", type=float, default=0.10)
    p.add_argument("--inst-weight", type=float, default=0.15)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--preload-mods", nargs="*", default=["prostt5", "esmc", "esm2_pre"])
    args = p.parse_args()

    args.out_root.mkdir(parents=True, exist_ok=True)
    tr_rows = vdata.read_split_rows("train")
    va_rows = vdata.read_split_rows("validation")
    ca_rows = vdata.read_split_rows("calibration")

    print(f"[V14.1 Load] Opening stores (preload train={args.preload_mods})...", flush=True)
    tr_stores = vdata.open_stores("train", preload_mods=set(args.preload_mods))
    va_stores = vdata.open_stores("validation", preload_mods=set())
    ca_stores = vdata.open_stores("calibration", preload_mods=set())
    print(f"[V14.1 Load] RSS={vdata.rss_gib():.1f}GiB", flush=True)

    zca_stats = vdata.compute_or_load_zca(tr_stores, args.shared_dir / "zca_stats.pt", reg=0.025, seed=42)
    pu_dict = vdata.compute_or_load_pu_consensus(tr_stores, zca_stats, tr_rows, args.shared_dir / "pu_consensus.npz", device=args.device, seed=42)

    # 1. Train 3 seeds x {full_v14_1 (with T1 PD-pAUC), no_pdpauc (plain BCE)}
    train_runs = []
    for seed in args.seeds:
        for kind, use_t1 in [("full", True), ("no_pdpauc", False)]:
            name = f"{kind}_s{seed}"
            flags = {"use_pdpauc": use_t1, "use_subgroup_dro": False, "use_dcpu": False}
            args.seed = seed
            if not (args.out_root / name / "embeddings" / "train.npz").exists():
                train_one_config(
                    name, flags, args, tr_stores, va_stores, ca_stores,
                    tr_rows, va_rows, ca_rows, zca_stats, pu_dict, args.out_root,
                )
            else:
                print(f"[SKIP] {name} already trained.", flush=True)
            train_runs.append((name, kind, seed))

    # Release train stores before loading holdouts
    del tr_stores, va_stores, ca_stores
    gc.collect()

    # 2. Compute frozen holdout embeddings ONCE for all 6 checkpoints
    co_rows = vdata.read_split_rows("confirmation")
    ht_rows = vdata.read_split_rows("historical_test")
    co_stores = vdata.open_stores("confirmation", preload_mods=set())
    ht_stores = vdata.open_stores("historical_test", preload_mods=set())

    for name, _kind, _seed in train_runs:
        cfg_dir = args.out_root / name
        emb_dir = cfg_dir / "embeddings"
        if (emb_dir / "confirmation.npz").exists() and (emb_dir / "historical_test.npz").exists():
            continue
        ckpt = torch.load(cfg_dir / "best_model.pt", map_location="cpu", weights_only=True)
        model = BioGateV14Net(
            dims=ckpt["dims"], modality_names=ckpt["modality_names"], zca_stats=zca_stats,
            embed_dim=ckpt["embed_dim"], dropout=ckpt["dropout"],
            mod_drop_prob=ckpt["mod_drop_prob"], esm_ft_drop_prob=ckpt["esm_ft_drop_prob"],
        ).to(args.device)
        model.load_state_dict(ckpt["model_state"])
        co_e = infer_split(model, co_stores, len(co_rows), batch_size=512, device=args.device)
        ht_e = infer_split(model, ht_stores, len(ht_rows), batch_size=512, device=args.device)
        np.savez(emb_dir / "confirmation.npz", **co_e)
        np.savez(emb_dir / "historical_test.npz", **ht_e)
        del model
        torch.cuda.empty_cache()

    del co_stores, ht_stores
    gc.collect()

    # 3. Downstream D1 + D2 + D3 evaluation per seed + leave-one-out + 3-seed ensemble
    print("\n================ V14.1 EVALUATION (3 SEEDS + ENSEMBLE + ABLATIONS) ================", flush=True)
    tr_y = base.labels(tr_rows)
    ca_y = base.labels(ca_rows)
    va_y = base.labels(va_rows)
    co_y = base.labels(co_rows)
    ht_y = base.labels(ht_rows)
    tr_cids = [r.get("cluster_id") or r["Entry"] for r in tr_rows]
    ca_groups = np.array([r.get("cluster_id") or r["Entry"] for r in ca_rows])
    ca_L = np.array([len(r["Sequence"]) for r in ca_rows], dtype=np.float64)
    co_cids = np.array([r.get("cluster_id") or r["Entry"] for r in co_rows])
    ht_cids = np.array([r.get("cluster_id") or r["Entry"] for r in ht_rows])

    neg_rel = np.ones(len(tr_y), dtype=bool)
    neg_rel[(tr_y == 0) & (pu_dict["meta_mask"])] = False

    X_hom_ca, _ = vdata.load_mmseqs_features("calibration", ca_rows)
    X_hom_va, _ = vdata.load_mmseqs_features("validation", va_rows)
    X_hom_co, _ = vdata.load_mmseqs_features("confirmation", co_rows)
    X_hom_ht, _ = vdata.load_mmseqs_features("historical_test", ht_rows)

    motif_expert = bgm.SequenceMotifExpert.load(Path("inputs/motif_expert.joblib"))
    mot_ca = motif_expert.score_sequences(ca_rows)
    mot_va = motif_expert.score_sequences(va_rows)
    mot_co = motif_expert.score_sequences(co_rows)
    mot_ht = motif_expert.score_sequences(ht_rows)

    res = {"per_seed": {"historical_test": {}, "confirmation": {}, "validation": {}, "calibration_oof": {}},
           "ensemble": {"historical_test": {}, "confirmation": {}, "validation": {}, "calibration_oof": {}}}

    ht_boot = {}
    co_boot = {}
    pred_dir = args.out_root / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    # Collect per-seed embeddings for 3-seed ensemble
    ens_buf = {kind: {sp: {"nn": [], "loc": [], "dis": [], "hj": [], "hd": []} for sp in ("train", "validation", "calibration", "confirmation", "historical_test")} for kind in ("full", "no_pdpauc")}

    def _eval_bundle(tag: str, emb: dict[str, dict], variants: list[tuple[str, dict]], add_boot: bool = True):
        ret = MetricProtoRetriever(k_neg_proto=2048, k_neg_hard=2048, k_hub=15)
        ret.fit(emb["train"]["h_joint"], emb["train"]["h_dom"], emb["train"]["logit"], tr_y, tr_cids, neg_rel, device=args.device)
        r_ca = ret.score(emb["calibration"]["h_joint"], emb["calibration"]["h_dom"], device=args.device)
        r_va = ret.score(emb["validation"]["h_joint"], emb["validation"]["h_dom"], device=args.device)
        r_co = ret.score(emb["confirmation"]["h_joint"], emb["confirmation"]["h_dom"], device=args.device)
        r_ht = ret.score(emb["historical_test"]["h_joint"], emb["historical_test"]["h_dom"], device=args.device)

        X_ret_ca = ret.feature_matrix(r_ca, mot_ca)
        X_ret_va = ret.feature_matrix(r_va, mot_va)
        X_ret_co = ret.feature_matrix(r_co, mot_co)
        X_ret_ht = ret.feature_matrix(r_ht, mot_ht)

        out_map = {}
        for v_tag, vf in variants:
            ds = fit_and_predict_downstream(
                cal_y=ca_y, cal_groups=ca_groups, cal_lengths=ca_L,
                cal_nn=emb["calibration"]["logit"], cal_loc=emb["calibration"]["local_logit"], cal_disagree=emb["calibration"]["mod_disagree"],
                cal_X_hom=X_hom_ca, cal_X_ret=X_ret_ca, cal_ret_density=r_ca["ret_density"],
                use_homology=vf.get("use_homology", True),
                use_retrieval=vf.get("use_retrieval", True),
                use_evidential=vf.get("use_evidential", True),
                use_any_downstream=vf.get("use_any_downstream", True),
                queries={
                    "validation": {"nn": emb["validation"]["logit"], "loc": emb["validation"]["local_logit"], "disagree": emb["validation"]["mod_disagree"], "X_hom": X_hom_va, "X_ret": X_ret_va, "ret_density": r_va["ret_density"]},
                    "confirmation": {"nn": emb["confirmation"]["logit"], "loc": emb["confirmation"]["local_logit"], "disagree": emb["confirmation"]["mod_disagree"], "X_hom": X_hom_co, "X_ret": X_ret_co, "ret_density": r_co["ret_density"]},
                    "historical_test": {"nn": emb["historical_test"]["logit"], "loc": emb["historical_test"]["local_logit"], "disagree": emb["historical_test"]["mod_disagree"], "X_hom": X_hom_ht, "X_ret": X_ret_ht, "ret_density": r_ht["ret_density"]},
                },
            )
            m_ca = full_metrics(ca_y, ds["cal_oof_prob"], ds["cal_oof_z"], ca_rows, ds["threshold"], ds["op_thrs_z"], ds["mondrian_tau"])
            m_va = full_metrics(va_y, ds["queries"]["validation"]["prob"], ds["queries"]["validation"]["z"], va_rows, ds["threshold"], ds["op_thrs_z"], ds["mondrian_tau"])
            m_co = full_metrics(co_y, ds["queries"]["confirmation"]["prob"], ds["queries"]["confirmation"]["z"], co_rows, ds["threshold"], ds["op_thrs_z"], ds["mondrian_tau"])
            m_ht = full_metrics(ht_y, ds["queries"]["historical_test"]["prob"], ds["queries"]["historical_test"]["z"], ht_rows, ds["threshold"], ds["op_thrs_z"], ds["mondrian_tau"])
            out_map[v_tag] = (m_ht, m_co, m_va, m_ca)
            if add_boot:
                ht_boot[v_tag] = (ds["queries"]["historical_test"]["prob"], ds["threshold"])
                co_boot[v_tag] = (ds["queries"]["confirmation"]["prob"], ds["threshold"])
            _save_pred_tsv(pred_dir / f"{v_tag}_historical_test.tsv", ht_rows, ds["queries"]["historical_test"]["z"], ds["queries"]["historical_test"]["prob"], ds["threshold"])
            _save_pred_tsv(pred_dir / f"{v_tag}_confirmation.tsv", co_rows, ds["queries"]["confirmation"]["z"], ds["queries"]["confirmation"]["prob"], ds["threshold"])
            print(
                f"  [{v_tag:28s}] HIST: AP={m_ht['average_precision']:.5f} AUC={m_ht['auroc']:.5f} MCC={m_ht['mcc']:.5f} F1={m_ht['f1']:.5f} AP200={m_ht['ap_ge200']:.4f} R@.1%={100*m_ht['roc_recall_at_fpr']['0.001']:.2f}% | "
                f"CONF: AP={m_co['average_precision']:.5f} MCC={m_co['mcc']:.5f} AP200={m_co['ap_ge200']:.4f}",
                flush=True,
            )
        return out_map

    for name, kind, seed in train_runs:
        emb_dir = args.out_root / name / "embeddings"
        emb = {sp: dict(np.load(emb_dir / f"{sp}.npz")) for sp in ("train", "validation", "calibration", "confirmation", "historical_test")}
        for sp in ("train", "validation", "calibration", "confirmation", "historical_test"):
            ens_buf[kind][sp]["nn"].append(emb[sp]["logit"].astype(np.float32))
            ens_buf[kind][sp]["loc"].append(emb[sp]["local_logit"].astype(np.float32))
            ens_buf[kind][sp]["dis"].append(emb[sp]["mod_disagree"].astype(np.float32))
            ens_buf[kind][sp]["hj"].append(emb[sp]["h_joint"].astype(np.float32))
            ens_buf[kind][sp]["hd"].append(emb[sp]["h_dom"].astype(np.float32))
        om = _eval_bundle(name, emb, [(name, {})], add_boot=False)
        for v_tag, (m_ht, m_co, m_va, m_ca) in om.items():
            res["per_seed"]["historical_test"][v_tag] = m_ht
            res["per_seed"]["confirmation"][v_tag] = m_co
            res["per_seed"]["validation"][v_tag] = m_va
            res["per_seed"]["calibration_oof"][v_tag] = m_ca

    # Build 3-seed ensemble embeddings (averaged logits + L2-normalized mean metric vectors)
    for kind in ("full", "no_pdpauc"):
        emb_ens = {}
        for sp in ("train", "validation", "calibration", "confirmation", "historical_test"):
            hj = np.mean(ens_buf[kind][sp]["hj"], axis=0)
            hj = (hj / np.maximum(np.linalg.norm(hj, axis=-1, keepdims=True), 1e-6)).astype(np.float16)
            hd = np.mean(ens_buf[kind][sp]["hd"], axis=0)
            hd = (hd / np.maximum(np.linalg.norm(hd, axis=-1, keepdims=True), 1e-6)).astype(np.float16)
            emb_ens[sp] = {
                "logit": np.mean(ens_buf[kind][sp]["nn"], axis=0),
                "local_logit": np.mean(ens_buf[kind][sp]["loc"], axis=0),
                "mod_disagree": np.mean(ens_buf[kind][sp]["dis"], axis=0),
                "h_joint": hj,
                "h_dom": hd,
            }
        if kind == "full":
            variants = [
                ("v14_1_ens_full", {}),
                ("v14_1_ens_wo_D1_homology", {"use_homology": False}),
                ("v14_1_ens_wo_D2_motif_csls", {"use_retrieval": False}),
                ("v14_1_ens_wo_D3_evidential", {"use_evidential": False}),
                ("v14_1_ens_neural_only", {"use_any_downstream": False}),
            ]
        else:
            variants = [("v14_1_ens_wo_T1_pdpauc", {})]
        om = _eval_bundle(f"ens_{kind}", emb_ens, variants, add_boot=True)
        for v_tag, (m_ht, m_co, m_va, m_ca) in om.items():
            res["ensemble"]["historical_test"][v_tag] = m_ht
            res["ensemble"]["confirmation"][v_tag] = m_co
            res["ensemble"]["validation"][v_tag] = m_va
            res["ensemble"]["calibration_oof"][v_tag] = m_ca

    print("[Bootstrap] Running 2,000-draw paired cluster bootstrap (seed=20261226)...", flush=True)
    res["bootstrap_historical_test"] = paired_cluster_bootstrap(ht_y, ht_cids, ht_boot, "v14_1_ens_full", n_draws=2000, seed=20261226)
    res["bootstrap_confirmation"] = paired_cluster_bootstrap(co_y, co_cids, co_boot, "v14_1_ens_full", n_draws=2000, seed=20261226)

    (args.out_root / "v14_1_summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("[V14.1 ALL DONE]", flush=True)


if __name__ == "__main__":
    main()
