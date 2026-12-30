#!/usr/bin/env python3
"""BioGate V14 Evaluation & Ablation Runner (Phase A: val/cal-OOF only; Phase B: blind holdouts + bootstrap CIs)."""
from __future__ import annotations

import argparse
import collections
import csv
import gc
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve, brier_score_loss


from biogate_v14 import data as vdata
from biogate_v14.model import BioGateV14Net
from biogate_v14.retrieval import MetricProtoRetriever
from biogate_v14.downstream import fit_and_predict_downstream
from biogate_v14.train import infer_split, compute_macro_cluster_ap


def full_metrics(y: np.ndarray, probs: np.ndarray, z: np.ndarray, rows: list[dict], thr: float, op_thrs_z: dict[str, float], tau_m: tuple[float, float]) -> dict:
    y = np.asarray(y, dtype=np.int32)
    L = np.array([len(r["Sequence"]) for r in rows], dtype=np.int64)
    cys = np.array([r["Sequence"].count("C") / max(len(r["Sequence"]), 1) for r in rows])
    pred = (probs >= thr).astype(np.int32)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    den = math.sqrt(max(1, (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = (tp * tn - fp * fn) / den

    # Empirical ROC recall@FPR (no interpolation)
    fpr_arr, tpr_arr, _ = roc_curve(y, probs)
    roc_r = {}
    for lim in (0.001, 0.01, 0.05):
        m = fpr_arr <= lim
        roc_r[str(lim)] = float(tpr_arr[m].max()) if m.any() else 0.0

    # Fixed calibration operating points on raw score z
    fixed_op = {}
    for lim_s, t_val in op_thrs_z.items():
        pr_op = (z >= float(t_val)).astype(np.int32)
        tp_o = int(((pr_op == 1) & (y == 1)).sum())
        fp_o = int(((pr_op == 1) & (y == 0)).sum())
        tn_o = int(((pr_op == 0) & (y == 0)).sum())
        fn_o = int(((pr_op == 0) & (y == 1)).sum())
        fixed_op[lim_s] = {
            "threshold": float(t_val),
            "recall": tp_o / max(1, tp_o + fn_o),
            "precision": tp_o / max(1, tp_o + fp_o),
            "fpr": fp_o / max(1, fp_o + tn_o),
            "tp": tp_o, "fp": fp_o, "tn": tn_o, "fn": fn_o,
        }

    m200 = L >= 200
    cids = np.array([r.get("cluster_id") or r["Entry"] for r in rows])
    neg_m = (y == 0)
    pos_c = collections.defaultdict(list)
    pos_c_200 = collections.defaultdict(list)
    for i in np.flatnonzero(y == 1):
        pos_c[cids[i]].append(probs[i])
        if L[i] >= 200:
            pos_c_200[cids[i]].append(probs[i])
    mc_ap = float(np.mean([average_precision_score(np.r_[np.ones(len(ps)), np.zeros(int(neg_m.sum()))], np.r_[ps, probs[neg_m]]) for ps in pos_c.values()]))
    mc_ap200 = float(np.mean([average_precision_score(np.r_[np.ones(len(ps)), np.zeros(int(neg_m.sum()))], np.r_[ps, probs[neg_m]]) for ps in pos_c_200.values()])) if pos_c_200 else 0.0

    # 4-subgroup recall & flag rate
    subgroups = {}
    for l_cond, l_lbl in ((L < 160, "short"), (L >= 160, "long")):
        for c_cond, c_lbl in ((cys < 0.035, "lowcys"), (cys >= 0.035, "highcys")):
            sm = l_cond & c_cond
            pm = sm & (y == 1)
            nm = sm & (y == 0)
            subgroups[f"{l_lbl}_{c_lbl}"] = {
                "n_pos": int(pm.sum()), "tp": int((pred & pm).sum()),
                "pos_recall": float((pred & pm).sum() / max(1, pm.sum())),
                "n_neg": int(nm.sum()), "fp": int((pred & nm).sum()),
                "neg_flag_rate": float((pred & nm).sum() / max(1, nm.sum())),
            }

    # Mondrian CRC 3-way routing at FPR<=1% block threshold
    thr_tau = np.where(L < 200, float(tau_m[0]), float(tau_m[1]))
    allow_m = z < thr_tau
    block_m = z >= float(op_thrs_z["0.01"])
    esc_m = (~allow_m) & (~block_m)
    crc = {
        "allow_fraction": float(allow_m.mean()),
        "escalate_fraction": float(esc_m.mean()),
        "block_fraction": float(block_m.mean()),
        "allow_missed_pos_rate": float((allow_m & (y == 1)).sum() / max(1, (y == 1).sum())),
    }

    return {
        "n": len(y), "positive": int(y.sum()),
        "average_precision": float(average_precision_score(y, probs)),
        "average_precision_raw_z": float(average_precision_score(y, z)),
        "auroc": float(roc_auc_score(y, probs)),
        "auroc_raw_z": float(roc_auc_score(y, z)),
        "precision": prec, "recall": rec, "f1": f1, "mcc": mcc,
        "brier": float(brier_score_loss(y, probs)),
        "flagged": tp + fp, "referral_fraction": (tp + fp) / len(y),
        "confusion_matrix_tn_fp_fn_tp": [tn, fp, fn, tp],
        "ap_ge200": float(average_precision_score(y[m200], probs[m200])) if y[m200].sum() > 0 else 0.0,
        "macro_cluster_ap": mc_ap,
        "macro_cluster_ap_ge200": mc_ap200,
        "roc_recall_at_fpr": roc_r,
        "fixed_operating_points": fixed_op,
        "subgroups": subgroups,
        "crc_routing_fpr01": crc,
    }


def paired_cluster_bootstrap(
    y: np.ndarray,
    cids: np.ndarray,
    preds_map: dict[str, tuple[np.ndarray, float]],
    ref_name: str,
    n_draws: int = 2000,
    seed: int = 20261226,
) -> dict[str, dict]:
    """2,000-draw paired cluster bootstrap (same draws across all variants, matching V13 protocol)."""
    uniq_c, inv = np.unique(cids, return_inverse=True)
    n_c = len(uniq_c)
    rng = np.random.default_rng(seed)

    # Pre-index sample positions per cluster isn't even needed: draw cluster counts -> sample weights!
    ref_p, ref_thr = preds_map[ref_name]
    ref_b = (ref_p >= ref_thr).astype(np.int32)
    ref_ap = average_precision_score(y, ref_p)

    out = {}
    ap_draws = {k: np.empty(n_draws, dtype=np.float64) for k in preds_map}
    mcc_draws = {k: np.empty(n_draws, dtype=np.float64) for k in preds_map}

    # Fast exact cluster-weighted AP & MCC per draw
    y_f = y.astype(np.float64)
    bin_preds = {k: (p >= t).astype(np.float64) for k, (p, t) in preds_map.items()}
    sort_orders = {k: np.argsort(-p, kind="mergesort") for k, (p, _t) in preds_map.items()}

    def _weighted_ap(y_s, w_s):
        tp = np.cumsum(y_s * w_s)
        wp = np.cumsum(w_s)
        tot_p = tp[-1]
        if tot_p <= 0:
            return 0.0
        # exact step-wise weighted AP
        prec = tp / np.maximum(wp, 1e-12)
        drec = (y_s * w_s) / tot_p
        return float(np.sum(prec * drec))

    def _weighted_mcc(y_s, pred_s, w_s):
        tp = float(np.sum(w_s * y_s * pred_s))
        fp = float(np.sum(w_s * (1.0 - y_s) * pred_s))
        fn = float(np.sum(w_s * y_s * (1.0 - pred_s)))
        tn = float(np.sum(w_s * (1.0 - y_s) * (1.0 - pred_s)))
        den = math.sqrt(max((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn), 1e-12))
        return (tp * tn - fp * fn) / den

    for d in range(n_draws):
        cw = np.bincount(rng.integers(0, n_c, size=n_c), minlength=n_c).astype(np.float64)
        w = cw[inv]
        for k in preds_map:
            ord_k = sort_orders[k]
            ap_draws[k][d] = _weighted_ap(y_f[ord_k], w[ord_k])
            mcc_draws[k][d] = _weighted_mcc(y_f, bin_preds[k], w)

    ref_mcc_obs = _weighted_mcc(y_f, bin_preds[ref_name], np.ones_like(y_f))
    for k, (pk, tk) in preds_map.items():
        dap_obs = float(average_precision_score(y, pk) - ref_ap)
        dmcc_obs = float(_weighted_mcc(y_f, bin_preds[k], np.ones_like(y_f)) - ref_mcc_obs)
        dap = ap_draws[k] - ap_draws[ref_name]
        dmcc = mcc_draws[k] - mcc_draws[ref_name]
        out[k] = {
            "ap_delta": dap_obs,
            "ap_ci95": [float(np.quantile(dap, 0.025)), float(np.quantile(dap, 0.975))],
            "ap_p_one_sided_full_better": float(np.mean(dap >= 0.0)) if k != ref_name else 1.0,
            "mcc_delta": dmcc_obs,
            "mcc_ci95": [float(np.quantile(dmcc, 0.025)), float(np.quantile(dmcc, 0.975))],
            "mcc_p_one_sided_full_better": float(np.mean(dmcc >= 0.0)) if k != ref_name else 1.0,
        }
    return out


def run_phase_a(out_root: Path, device: str = "cuda:0") -> dict:
    """Phase A: Strictly validation.tsv + calibration.tsv Cluster-CV OOF verification of all 6 components!"""
    import biogate_modules as bgm
    import train_bioseq_classifier as base
    print("\n================ PHASE A: VALIDATION / CALIBRATION-OOF GATE (NO HOLDOUTS!) ================", flush=True)
    tr_rows = vdata.read_split_rows("train")
    va_rows = vdata.read_split_rows("validation")
    ca_rows = vdata.read_split_rows("calibration")
    tr_y = base.labels(tr_rows)
    va_y = base.labels(va_rows)
    ca_y = base.labels(ca_rows)
    tr_cids = [r.get("cluster_id") or r["Entry"] for r in tr_rows]
    ca_groups = np.array([r.get("cluster_id") or r["Entry"] for r in ca_rows])
    ca_L = np.array([len(r["Sequence"]) for r in ca_rows], dtype=np.float64)

    pu_dict = np.load(out_root / "shared" / "pu_consensus.npz")
    neg_rel = np.ones(len(tr_y), dtype=bool)
    neg_rel[(tr_y == 0) & (pu_dict["p_cons"] > 0.35)] = False
    neg_rel[(tr_y == 0) & (pu_dict["meta_mask"])] = False

    X_hom_ca, _ = vdata.load_mmseqs_features("calibration", ca_rows)
    X_hom_va, _ = vdata.load_mmseqs_features("validation", va_rows)

    motif_path = Path("inputs/motif_expert.joblib")
    motif_expert = bgm.SequenceMotifExpert.load(motif_path)
    mot_ca = motif_expert.score_sequences(ca_rows)
    mot_va = motif_expert.score_sequences(va_rows)

    def _eval_model_dir(cfg_dir: Path, variant_flags: dict[str, bool], tag: str, retriever: MetricProtoRetriever | None = None):
        emb_dir = cfg_dir / "embeddings"
        tr_e = np.load(emb_dir / "train.npz")
        va_e = np.load(emb_dir / "validation.npz")
        ca_e = np.load(emb_dir / "calibration.npz")

        if variant_flags.get("use_retrieval", True):
            if retriever is None:
                retriever = MetricProtoRetriever(k_neg_proto=2048, k_neg_hard=2048, k_hub=15)
                retriever.fit(tr_e["h_joint"], tr_e["h_dom"], tr_e["logit"], tr_y, tr_cids, neg_rel, device=device)
            r_ca = retriever.score(ca_e["h_joint"], ca_e["h_dom"], device=device)
            r_va = retriever.score(va_e["h_joint"], va_e["h_dom"], device=device)
            X_ret_ca = retriever.feature_matrix(r_ca, motif_scores=mot_ca)
            X_ret_va = retriever.feature_matrix(r_va, motif_scores=mot_va)
            dens_ca, dens_va = r_ca["ret_density"], r_va["ret_density"]
        else:
            X_ret_ca = X_ret_va = dens_ca = dens_va = None

        ds = fit_and_predict_downstream(
            cal_y=ca_y, cal_groups=ca_groups, cal_lengths=ca_L,
            cal_nn=ca_e["logit"], cal_loc=ca_e["local_logit"], cal_disagree=ca_e["mod_disagree"],
            cal_X_hom=X_hom_ca, cal_X_ret=X_ret_ca, cal_ret_density=dens_ca,
            use_homology=variant_flags.get("use_homology", True),
            use_retrieval=variant_flags.get("use_retrieval", True),
            use_evidential=variant_flags.get("use_evidential", True),
            use_any_downstream=variant_flags.get("use_any_downstream", True),
            queries={"validation": {"nn": va_e["logit"], "loc": va_e["local_logit"], "disagree": va_e["mod_disagree"], "X_hom": X_hom_va, "X_ret": X_ret_va, "ret_density": dens_va}},
        )
        m_ca = full_metrics(ca_y, ds["cal_oof_prob"], ds["cal_oof_z"], ca_rows, ds["threshold"], ds["op_thrs_z"], ds["mondrian_tau"])
        m_va = full_metrics(va_y, ds["queries"]["validation"]["prob"], ds["queries"]["validation"]["z"], va_rows, ds["threshold"], ds["op_thrs_z"], ds["mondrian_tau"])
        # Raw neural AP on validation for training attribution transparency
        va_nn_ap = float(average_precision_score(va_y, va_e["logit"]))
        ca_nn_ap = float(average_precision_score(ca_y, ca_e["logit"]))
        print(
            f"  [{tag:24s}] VAL(nn={va_nn_ap:.4f}) AP={m_va['average_precision']:.5f} MCC={m_va['mcc']:.5f} AP200={m_va['ap_ge200']:.4f} R@.1%={m_va['roc_recall_at_fpr']['0.001']:.4f} | "
            f"CAL_OOF(nn={ca_nn_ap:.4f}) AP={m_ca['average_precision']:.5f} MCC={m_ca['mcc']:.5f} AP200={m_ca['ap_ge200']:.4f} R@.1%={m_ca['roc_recall_at_fpr']['0.001']:.4f}",
            flush=True,
        )
        return {"val": m_va, "cal_oof": m_ca, "val_nn_ap": va_nn_ap, "cal_nn_ap": ca_nn_ap}, retriever

    report = {}
    full_ret = None
    if (out_root / "full" / "embeddings" / "train.npz").exists():
        res_full, full_ret = _eval_model_dir(out_root / "full", {}, "full")
        report["full"] = res_full
        # Downstream ablations on full checkpoint
        for d_name, d_flags in [
            ("wo_D1_homology", {"use_homology": False}),
            ("wo_D2_metric_retrieval", {"use_retrieval": False}),
            ("wo_D3_evidential_fusion", {"use_evidential": False}),
            ("neural_only", {"use_any_downstream": False}),
        ]:
            report[d_name], _ = _eval_model_dir(out_root / "full", d_flags, d_name, retriever=full_ret)

    # Training ablations (each evaluated with FULL downstream D1+D2+D3!)
    for t_name in ("wo_T1_pdpauc", "wo_T2_subgroup_dro", "wo_T3_dcpu", "wo_all_train_opts"):
        t_dir = out_root / t_name
        if (t_dir / "embeddings" / "train.npz").exists():
            report[t_name], _ = _eval_model_dir(t_dir, {}, t_name)

    (out_root / "phase_a_val_cal.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_phase_b(out_root: Path, device: str = "cuda:0") -> dict:
    """Phase B: Frozen ablation matrix evaluated ONCE on historical_test & confirmation + 2,000-draw paired cluster bootstrap."""
    import biogate_modules as bgm
    import train_bioseq_classifier as base
    print("\n================ PHASE B: FROZEN HOLDOUT EVALUATION (historical_test & confirmation) ================", flush=True)
    tr_rows = vdata.read_split_rows("train")
    ca_rows = vdata.read_split_rows("calibration")
    co_rows = vdata.read_split_rows("confirmation")
    ht_rows = vdata.read_split_rows("historical_test")
    tr_y = base.labels(tr_rows)
    ca_y = base.labels(ca_rows)
    co_y = base.labels(co_rows)
    ht_y = base.labels(ht_rows)
    tr_cids = [r.get("cluster_id") or r["Entry"] for r in tr_rows]
    ca_groups = np.array([r.get("cluster_id") or r["Entry"] for r in ca_rows])
    ca_L = np.array([len(r["Sequence"]) for r in ca_rows], dtype=np.float64)
    co_cids = np.array([r.get("cluster_id") or r["Entry"] for r in co_rows])
    ht_cids = np.array([r.get("cluster_id") or r["Entry"] for r in ht_rows])

    pu_dict = np.load(out_root / "shared" / "pu_consensus.npz")
    neg_rel = np.ones(len(tr_y), dtype=bool)
    neg_rel[(tr_y == 0) & (pu_dict["p_cons"] > 0.35)] = False
    neg_rel[(tr_y == 0) & (pu_dict["meta_mask"])] = False

    X_hom_ca, _ = vdata.load_mmseqs_features("calibration", ca_rows)
    X_hom_co, _ = vdata.load_mmseqs_features("confirmation", co_rows)
    X_hom_ht, _ = vdata.load_mmseqs_features("historical_test", ht_rows)

    motif_path = Path("inputs/motif_expert.joblib")
    motif_expert = bgm.SequenceMotifExpert.load(motif_path)
    mot_ca = motif_expert.score_sequences(ca_rows)
    mot_co = motif_expert.score_sequences(co_rows)
    mot_ht = motif_expert.score_sequences(ht_rows)

    zca_stats = torch.load(out_root / "shared" / "zca_stats.pt", map_location="cpu", weights_only=True)
    co_stores = vdata.open_stores("confirmation", preload_mods=set())
    ht_stores = vdata.open_stores("historical_test", preload_mods=set())

    def _get_or_compute_holdout_embs(cfg_dir: Path):
        emb_dir = cfg_dir / "embeddings"
        if (emb_dir / "confirmation.npz").exists() and (emb_dir / "historical_test.npz").exists():
            return np.load(emb_dir / "confirmation.npz"), np.load(emb_dir / "historical_test.npz")
        ckpt = torch.load(cfg_dir / "best_model.pt", map_location="cpu", weights_only=True)
        model = BioGateV14Net(
            dims=ckpt["dims"], modality_names=ckpt["modality_names"], zca_stats=zca_stats,
            embed_dim=ckpt["embed_dim"], dropout=ckpt["dropout"],
            mod_drop_prob=ckpt["mod_drop_prob"], esm_ft_drop_prob=ckpt["esm_ft_drop_prob"],
        ).to(device)
        model.load_state_dict(ckpt["model_state"])
        co_e = infer_split(model, co_stores, len(co_rows), batch_size=512, device=device)
        ht_e = infer_split(model, ht_stores, len(ht_rows), batch_size=512, device=device)
        np.savez(emb_dir / "confirmation.npz", **co_e)
        np.savez(emb_dir / "historical_test.npz", **ht_e)
        del model
        torch.cuda.empty_cache()
        return co_e, ht_e

    all_res = {"historical_test": {}, "confirmation": {}, "calibration_oof": {}}
    ht_preds_for_boot = {}
    co_preds_for_boot = {}
    pred_dir = out_root / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    full_cache = {}
    for cfg_name in ("full", "wo_T1_pdpauc", "wo_T2_subgroup_dro", "wo_T3_dcpu", "wo_all_train_opts"):
        cfg_dir = out_root / cfg_name
        emb_dir = cfg_dir / "embeddings"
        tr_e = np.load(emb_dir / "train.npz")
        ca_e = np.load(emb_dir / "calibration.npz")
        co_e, ht_e = _get_or_compute_holdout_embs(cfg_dir)

        ret = MetricProtoRetriever(k_neg_proto=2048, k_neg_hard=2048, k_hub=15)
        ret.fit(tr_e["h_joint"], tr_e["h_dom"], tr_e["logit"], tr_y, tr_cids, neg_rel, device=device)
        r_ca = ret.score(ca_e["h_joint"], ca_e["h_dom"], device=device)
        r_co = ret.score(co_e["h_joint"], co_e["h_dom"], device=device)
        r_ht = ret.score(ht_e["h_joint"], ht_e["h_dom"], device=device)
        X_ret_ca = ret.feature_matrix(r_ca, motif_scores=mot_ca)
        X_ret_co = ret.feature_matrix(r_co, motif_scores=mot_co)
        X_ret_ht = ret.feature_matrix(r_ht, motif_scores=mot_ht)

        if cfg_name == "full":
            full_cache = dict(
                ca_e=ca_e, co_e=co_e, ht_e=ht_e,
                r_ca=r_ca, r_co=r_co, r_ht=r_ht,
                X_ret_ca=X_ret_ca, X_ret_co=X_ret_co, X_ret_ht=X_ret_ht,
            )

        variants = [(cfg_name, {})]
        if cfg_name == "full":
            variants.extend([
                ("wo_D1_homology", {"use_homology": False}),
                ("wo_D2_metric_retrieval", {"use_retrieval": False}),
                ("wo_D3_evidential_fusion", {"use_evidential": False}),
                ("neural_only", {"use_any_downstream": False}),
            ])

        for v_name, vf in variants:
            ds = fit_and_predict_downstream(
                cal_y=ca_y, cal_groups=ca_groups, cal_lengths=ca_L,
                cal_nn=ca_e["logit"], cal_loc=ca_e["local_logit"], cal_disagree=ca_e["mod_disagree"],
                cal_X_hom=X_hom_ca, cal_X_ret=X_ret_ca, cal_ret_density=r_ca["ret_density"],
                use_homology=vf.get("use_homology", True),
                use_retrieval=vf.get("use_retrieval", True),
                use_evidential=vf.get("use_evidential", True),
                use_any_downstream=vf.get("use_any_downstream", True),
                queries={
                    "confirmation": {"nn": co_e["logit"], "loc": co_e["local_logit"], "disagree": co_e["mod_disagree"], "X_hom": X_hom_co, "X_ret": X_ret_co, "ret_density": r_co["ret_density"]},
                    "historical_test": {"nn": ht_e["logit"], "loc": ht_e["local_logit"], "disagree": ht_e["mod_disagree"], "X_hom": X_hom_ht, "X_ret": X_ret_ht, "ret_density": r_ht["ret_density"]},
                },
            )
            m_ca = full_metrics(ca_y, ds["cal_oof_prob"], ds["cal_oof_z"], ca_rows, ds["threshold"], ds["op_thrs_z"], ds["mondrian_tau"])
            m_co = full_metrics(co_y, ds["queries"]["confirmation"]["prob"], ds["queries"]["confirmation"]["z"], co_rows, ds["threshold"], ds["op_thrs_z"], ds["mondrian_tau"])
            m_ht = full_metrics(ht_y, ds["queries"]["historical_test"]["prob"], ds["queries"]["historical_test"]["z"], ht_rows, ds["threshold"], ds["op_thrs_z"], ds["mondrian_tau"])
            m_ht["neural_only_ap"] = float(average_precision_score(ht_y, ht_e["logit"]))
            m_co["neural_only_ap"] = float(average_precision_score(co_y, co_e["logit"]))
            all_res["calibration_oof"][v_name] = m_ca
            all_res["confirmation"][v_name] = m_co
            all_res["historical_test"][v_name] = m_ht
            ht_preds_for_boot[v_name] = (ds["queries"]["historical_test"]["prob"], ds["threshold"])
            co_preds_for_boot[v_name] = (ds["queries"]["confirmation"]["prob"], ds["threshold"])

            # Save aligned TSV predictions for reproducibility
            for split_nm, rows_s, q_out in [("historical_test", ht_rows, ds["queries"]["historical_test"]), ("confirmation", co_rows, ds["queries"]["confirmation"])]:
                tsv_p = pred_dir / f"{v_name}_{split_nm}.tsv"
                with tsv_p.open("w", encoding="utf-8", newline="") as f:
                    w = csv.writer(f, delimiter="\t")
                    w.writerow(["Entry", "label", "length", "cluster_id", "logit", "probability", "prediction"])
                    pr_b = (q_out["prob"] >= ds["threshold"]).astype(np.int32)
                    for r, zz, pp, bb in zip(rows_s, q_out["z"], q_out["prob"], pr_b):
                        w.writerow([r["Entry"], r["label"], len(r["Sequence"]), r.get("cluster_id") or r["Entry"], f"{zz:.8f}", f"{pp:.8f}", int(bb)])

            print(
                f"  [{v_name:24s}] HIST: AP={m_ht['average_precision']:.5f} AUC={m_ht['auroc']:.5f} MCC={m_ht['mcc']:.5f} F1={m_ht['f1']:.5f} AP200={m_ht['ap_ge200']:.4f} R@.1%={m_ht['roc_recall_at_fpr']['0.001']:.4f} | "
                f"CONF: AP={m_co['average_precision']:.5f} MCC={m_co['mcc']:.5f} AP200={m_co['ap_ge200']:.4f}",
                flush=True,
            )

    print("[Bootstrap] Running 2,000-draw paired cluster bootstrap (seed=20261226)...", flush=True)
    all_res["bootstrap_historical_test"] = paired_cluster_bootstrap(ht_y, ht_cids, ht_preds_for_boot, "full", n_draws=2000, seed=20261226)
    all_res["bootstrap_confirmation"] = paired_cluster_bootstrap(co_y, co_cids, co_preds_for_boot, "full", n_draws=2000, seed=20261226)

    (out_root / "phase_b_summary.json").write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    return all_res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--phase", choices=["a", "b"], required=True)
    p.add_argument("--device", type=str, default="cuda:0")
    args = p.parse_args()
    if args.phase == "a":
        run_phase_a(args.out_root, args.device)
    else:
        run_phase_b(args.out_root, args.device)


if __name__ == "__main__":
    main()
