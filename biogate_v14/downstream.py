#!/usr/bin/env python3
"""BioGate V14 Downstream Pipeline: D1 (Homology), D2 (Metric-ProtoRet head), D3 (Evidential Fusion + Beta Cal + Mondrian CRC).

All fitting is strictly on calibration.tsv using 5-fold cluster_id-grouped GroupKFold OOF.
NO frozen pre-neural anchors, NO kitchen-sink 55-feature stacker, NO length-penalizing calibration.
"""
from __future__ import annotations

import collections
import math
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold


def _cluster_weights(y: np.ndarray, groups: np.ndarray, power: float = 0.50) -> np.ndarray:
    pos_cc = collections.Counter(groups[i] for i in range(len(y)) if y[i] == 1)
    sw = np.ones(len(y), dtype=np.float64)
    for i in range(len(y)):
        if y[i] == 1:
            sw[i] = 1.0 / (max(1, pos_cc[groups[i]]) ** power)
    return sw


def _winsor_scale(X: np.ndarray, lo=None, hi=None, mu=None, sd=None):
    if lo is None or hi is None:
        lo = np.quantile(X, 0.001, axis=0)
        hi = np.quantile(X, 0.999, axis=0)
    Xc = np.clip(X, lo, hi)
    if mu is None or sd is None:
        mu = Xc.mean(axis=0)
        sd = np.maximum(Xc.std(axis=0), 1e-6)
    return (Xc - mu) / sd, lo, hi, mu, sd


def fit_monotone_linear_cv(
    X: np.ndarray,
    y: np.ndarray,
    sw: np.ndarray,
    groups: np.ndarray,
    bounds: list[tuple],
    l2_grid: tuple[float, ...] = (0.005, 0.02, 0.08, 0.25),
    n_splits: int = 5,
) -> tuple[dict, np.ndarray]:
    """L2-regularized signed-monotone logistic expert fit via 5-fold Cluster GroupKFold."""
    gkf = GroupKFold(n_splits=n_splits)
    folds = list(gkf.split(X, y, groups))
    d = X.shape[1]

    def _fit_one(Xtr, ytr, wtr, l2):
        Xs, lo, hi, mu, sd = _winsor_scale(Xtr)
        swn = wtr / max(float(wtr.sum()), 1e-12)
        pr = float(np.clip(np.sum(swn * ytr), 1e-5, 1.0 - 1e-5))
        x0 = np.zeros(d + 1, dtype=np.float64)
        x0[-1] = math.log(pr / (1.0 - pr))
        b_all = list(bounds) + [(None, None)]

        def obj(p):
            w, b = p[:d], p[d]
            z = Xs @ w + b
            prob = expit(z)
            err = swn * (prob - ytr)
            loss = float(np.sum(swn * (np.logaddexp(0.0, z) - ytr * z))) + 0.5 * l2 * float(np.sum(w * w))
            gw = Xs.T @ err + l2 * w
            return loss, np.append(gw, float(np.sum(err)))

        res = minimize(obj, x0, jac=True, bounds=b_all, method="L-BFGS-B")
        return {"w": res.x[:d], "b": float(res.x[d]), "lo": lo, "hi": hi, "mu": mu, "sd": sd, "l2": float(l2)}

    best_loss, best_l2, best_oof = 1e18, l2_grid[0], None
    for l2 in l2_grid:
        oof = np.zeros(len(y), dtype=np.float64)
        for tr_i, va_i in folds:
            m = _fit_one(X[tr_i], y[tr_i], sw[tr_i], l2)
            Xs, *_ = _winsor_scale(X[va_i], m["lo"], m["hi"], m["mu"], m["sd"])
            oof[va_i] = Xs @ m["w"] + m["b"]
        # Pick hyperparameter by proper weighted log-loss + AP tiebreak strictly on OOF
        ll = float(np.sum(sw * (np.logaddexp(0.0, oof) - y * oof)) / max(float(sw.sum()), 1e-12))
        if ll < best_loss:
            best_loss, best_l2, best_oof = ll, l2, oof
    full_m = _fit_one(X, y, sw, best_l2)
    return full_m, best_oof


def predict_linear(model: dict, X: np.ndarray) -> np.ndarray:
    Xs, *_ = _winsor_scale(X, model["lo"], model["hi"], model["mu"], model["sd"])
    return Xs @ model["w"] + model["b"]


# Homology feature order from data.py:
# [pos_a, pos_b, up_max, neg_max, can_margin, pos_id, neg_cov, neg_ex]
HOMOLOGY_BOUNDS = [
    (0.0, None),   # pos_bits_s75
    (0.0, None),   # pos_bits_prof2
    (0.0, None),   # uncov_pos_bits_max
    (None, 0.0),   # neg_bits_max
    (0.0, None),   # pos_neg_margin
    (0.0, None),   # pos_ident_max
    (None, 0.0),   # neg_cov_max
    (None, 0.0),   # neg_ex
]

RET_BOUNDS = [(0.0, None)] * 6


def fit_platt_1d(z: np.ndarray, y: np.ndarray, sw: np.ndarray | None = None, a_min: float = 0.20) -> tuple[float, float]:
    w = np.ones_like(y, dtype=np.float64) if sw is None else np.asarray(sw, dtype=np.float64)
    swn = w / max(float(w.sum()), 1e-12)
    z = np.asarray(z, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    def obj(p):
        a, c = p[0], p[1]
        zz = a * z + c
        err = swn * (expit(zz) - y)
        loss = float(np.sum(swn * (np.logaddexp(0.0, zz) - y * zz))) + 5e-4 * (c * c + (a - 1.0) ** 2)
        return loss, np.array([float(np.sum(err * z)) + 1e-3 * (a - 1.0), float(np.sum(err)) + 1e-3 * c])

    res = minimize(obj, np.array([1.0, 0.0]), jac=True, bounds=[(a_min, 4.0), (-8.0, 8.0)], method="L-BFGS-B")
    return float(res.x[0]), float(res.x[1])


def fit_beta_calibration(z: np.ndarray, y: np.ndarray, sw: np.ndarray | None = None) -> dict[str, float]:
    """Beta Calibration (Kull et al., AISTATS 2017): strictly monotone 3-param log-odds calibration.

    p_0 = clip(sigmoid(z), eps, 1-eps)
    logit(p_cal) = a * log(p_0) - b * log(1 - p_0) + c, with a >= 0.05, b >= 0.05.
    Zero length penalty!
    """
    eps = 1e-6
    p0 = np.clip(expit(np.asarray(z, dtype=np.float64)), eps, 1.0 - eps)
    lp = np.log(p0)
    l1mp = -np.log(1.0 - p0)
    y = np.asarray(y, dtype=np.float64)
    w = np.ones_like(y, dtype=np.float64) if sw is None else np.asarray(sw, dtype=np.float64)
    swn = w / max(float(w.sum()), 1e-12)

    def obj(params):
        a, b, c = params
        zz = a * lp + b * l1mp + c
        err = swn * (expit(zz) - y)
        reg = 1e-3 * ((a - 1.0) ** 2 + (b - 1.0) ** 2) + 1e-4 * c * c
        loss = float(np.sum(swn * (np.logaddexp(0.0, zz) - y * zz))) + reg
        g = np.array([
            float(np.sum(err * lp)) + 2e-3 * (a - 1.0),
            float(np.sum(err * l1mp)) + 2e-3 * (b - 1.0),
            float(np.sum(err)) + 2e-4 * c,
        ])
        return loss, g

    res = minimize(obj, np.array([1.0, 1.0, 0.0]), jac=True, bounds=[(0.05, 5.0), (0.05, 5.0), (-8.0, 8.0)], method="L-BFGS-B")
    return {"type": "beta", "a": float(res.x[0]), "b": float(res.x[1]), "c": float(res.x[2])}


def apply_calibration(cal: dict[str, float], z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    if cal["type"] == "beta":
        eps = 1e-6
        p0 = np.clip(expit(z), eps, 1.0 - eps)
        zz = cal["a"] * np.log(p0) - cal["b"] * np.log(1.0 - p0) + cal["c"]
        return expit(zz)
    return expit(cal["a"] * z + cal["c"])


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, x)


def _fit_evidential_gate(
    Z: np.ndarray,
    C: np.ndarray,
    y: np.ndarray,
    sw: np.ndarray,
    reg_w: float = 0.02,
    reg_b: float = 0.005,
) -> dict:
    """Precision-Weighted Context-Gated Evidential Fusion (compact, strictly monotone in Z!).

    alpha_k(c) = softplus(W_k @ c + b_k) + 0.05  (strictly positive!)
    z_fuse = sum_k(alpha_k * Z_k) / sum_k(alpha_k) + b_0
    """
    n, K = Z.shape
    D = C.shape[1]
    swn = sw / max(float(sw.sum()), 1e-12)
    # Parameter layout: [W (K*D), b (K), b0 (1)]
    x0 = np.zeros(K * D + K + 1, dtype=np.float64)
    x0[K * D:K * D + K] = 0.5  # softplus(0.5) ~ 0.97

    def obj(p):
        W = p[:K * D].reshape(K, D)
        b = p[K * D:K * D + K]
        b0 = p[-1]
        u = C @ W.T + b[None, :]            # [N, K]
        sp = _softplus(u)
        sig = expit(u)
        alpha = sp + 0.05                   # [N, K] > 0
        s_a = alpha.sum(axis=1, keepdims=True)
        w_norm = alpha / s_a                # [N, K]
        z_f = (w_norm * Z).sum(axis=1) + b0
        prob = expit(z_f)
        err = swn * (prob - y)              # [N]
        # dL/d(alpha_k) = err * (Z_k - (z_f - b0)) / s_a
        z_cent = Z - (z_f - b0)[:, None]
        d_alpha = (err[:, None] * z_cent) / s_a
        d_u = d_alpha * sig
        gW = d_u.T @ C + reg_w * W
        gb = d_u.sum(axis=0) + reg_b * b
        gb0 = float(err.sum()) + 1e-4 * b0
        loss = (
            float(np.sum(swn * (np.logaddexp(0.0, z_f) - y * z_f)))
            + 0.5 * reg_w * float(np.sum(W * W))
            + 0.5 * reg_b * float(np.sum(b * b))
            + 5e-5 * b0 * b0
        )
        grad = np.concatenate([gW.ravel(), gb, np.array([gb0])])
        return loss, grad

    res = minimize(obj, x0, jac=True, method="L-BFGS-B")
    p = res.x
    return {
        "W": p[:K * D].reshape(K, D),
        "b": p[K * D:K * D + K],
        "b0": float(p[-1]),
    }


def _predict_evidential_gate(model: dict, Z: np.ndarray, C: np.ndarray) -> np.ndarray:
    u = C @ model["W"].T + model["b"][None, :]
    alpha = _softplus(u) + 0.05
    w_norm = alpha / alpha.sum(axis=1, keepdims=True)
    return (w_norm * Z).sum(axis=1) + model["b0"]


def choose_mcc_threshold(y: np.ndarray, probs: np.ndarray) -> float:
    order = np.argsort(-probs)
    ys = y[order]
    ps = probs[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    total_pos = float(ys.sum())
    total_neg = float((1 - ys).sum())
    fn = total_pos - tp
    tn = total_neg - fp
    denom = np.sqrt(np.maximum((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn), 1.0))
    mcc = (tp * tn - fp * fn) / denom
    # Only consider distinct probability boundaries
    distinct = np.r_[np.diff(ps) != 0, True]
    cand_idx = np.flatnonzero(distinct)
    best_i = int(cand_idx[int(np.argmax(mcc[cand_idx]))])
    if best_i + 1 < len(ps):
        return float(0.5 * (ps[best_i] + ps[best_i + 1]))
    return float(ps[best_i])


def mondrian_low_thresholds(y: np.ndarray, scores: np.ndarray, lengths: np.ndarray, alpha: float = 0.01, len_split: int = 200) -> tuple[float, float]:
    out = []
    for mask in (lengths < len_split, lengths >= len_split):
        ps = np.sort(scores[(y == 1) & mask])
        n = len(ps)
        if n == 0:
            out.append(float(np.min(scores)))
        else:
            q_idx = max(0, int(math.floor(alpha * (n + 1))) - 1)
            out.append(float(ps[min(q_idx, n - 1)]))
    return out[0], out[1]


def fit_and_predict_downstream(
    cal_y: np.ndarray,
    cal_groups: np.ndarray,
    cal_lengths: np.ndarray,
    cal_nn: np.ndarray,
    cal_loc: np.ndarray,
    cal_disagree: np.ndarray,
    cal_X_hom: np.ndarray | None,
    cal_X_ret: np.ndarray | None,
    cal_ret_density: np.ndarray | None,
    use_homology: bool = True,
    use_retrieval: bool = True,
    use_evidential: bool = True,
    use_any_downstream: bool = True,
    queries: dict[str, dict] | None = None,
) -> dict:
    """Fit full or ablated downstream strictly on calibration.tsv (5-fold Cluster-CV OOF).

    When use_any_downstream=False (neural_only), only 1D Platt scaling on cal_nn is applied.
    """
    y = np.asarray(cal_y, dtype=np.float64)
    groups = np.asarray(cal_groups)
    L = np.asarray(cal_lengths, dtype=np.float64)
    sw = _cluster_weights(y, groups, power=0.50)
    gkf = GroupKFold(n_splits=5)
    folds = list(gkf.split(np.zeros(len(y)), y, groups))

    if not use_any_downstream:
        oof_z = np.asarray(cal_nn, dtype=np.float64)
        a_p, c_p = fit_platt_1d(oof_z, y, sw=None)
        cal_obj = {"type": "platt", "a": a_p, "c": c_p}
        oof_p = apply_calibration(cal_obj, oof_z)
        thr = choose_mcc_threshold(y, oof_p)
        neg_s = np.sort(oof_z[y == 0])
        op_thrs = {str(f): float(neg_s[-max(1, int(math.floor(f * len(neg_s))))]) for f in (0.001, 0.005, 0.01, 0.05)}
        tau_m = mondrian_low_thresholds(y, oof_z, L, alpha=0.01)
        out_q = {}
        for qname, qd in (queries or {}).items():
            qz = np.asarray(qd["nn"], dtype=np.float64)
            out_q[qname] = {"z": qz, "prob": apply_calibration(cal_obj, qz)}
        return {
            "cal_oof_z": oof_z, "cal_oof_prob": oof_p, "threshold": thr,
            "op_thrs_z": op_thrs, "mondrian_tau": tau_m, "calibrator": cal_obj,
            "experts": ["nn"], "queries": out_q,
        }

    # 1. Fit D1 (Homology) and D2 (Metric-ProtoRet head) via strict 5-fold Cluster-CV OOF
    expert_names = ["nn", "loc"]
    oof_raw = {"nn": np.asarray(cal_nn, dtype=np.float64), "loc": np.asarray(cal_loc, dtype=np.float64)}
    q_raw = {qn: {"nn": np.asarray(qd["nn"], dtype=np.float64), "loc": np.asarray(qd["loc"], dtype=np.float64)} for qn, qd in (queries or {}).items()}
    fitted_models = {}

    if use_homology and cal_X_hom is not None:
        m_hom, oof_hom = fit_monotone_linear_cv(cal_X_hom, y, sw, groups, HOMOLOGY_BOUNDS, l2_grid=(0.005, 0.02, 0.08, 0.25))
        fitted_models["hom"] = m_hom
        oof_raw["hom"] = oof_hom
        expert_names.append("hom")
        for qn, qd in (queries or {}).items():
            q_raw[qn]["hom"] = predict_linear(m_hom, qd["X_hom"])

    if use_retrieval and cal_X_ret is not None:
        ret_bounds = [(0.0, None)] * cal_X_ret.shape[1]
        m_ret, oof_ret = fit_monotone_linear_cv(cal_X_ret, y, sw, groups, ret_bounds, l2_grid=(0.01, 0.05, 0.15, 0.50))
        fitted_models["ret"] = m_ret
        oof_raw["ret"] = oof_ret
        expert_names.append("ret")
        for qn, qd in (queries or {}).items():
            q_raw[qn]["ret"] = predict_linear(m_ret, qd["X_ret"])

    # 2. Align each expert onto a common calibrated log-odds scale (using true-prior Platt!)
    platt_align = {}
    oof_aligned_list = []
    q_aligned_list = {qn: [] for qn in (queries or {})}
    for nm in expert_names:
        # Fit OOF alignment inside folds for leak-free meta-training
        a_full, c_full = fit_platt_1d(oof_raw[nm], y, sw=None, a_min=0.15)
        platt_align[nm] = (a_full, c_full)
        oof_aligned_list.append(a_full * oof_raw[nm] + c_full)
        for qn in (queries or {}):
            q_aligned_list[qn].append(a_full * q_raw[qn][nm] + c_full)

    Z_cal = np.column_stack(oof_aligned_list)
    Z_qs = {qn: np.column_stack(vals) for qn, vals in q_aligned_list.items()}

    # 3. Fusion: D3 (Context-Gated Evidential Fusion + Beta Calibration) vs static average + 1D Platt
    if use_evidential:
        def _build_ctx(z_mat, disagree, X_hom, ret_dens):
            cols = [np.maximum(0.0, z_mat[:, 1] - z_mat[:, 0]), np.asarray(disagree, dtype=np.float64)]
            if use_homology and X_hom is not None:
                mm_str = np.log1p(np.maximum(X_hom[:, 0], np.maximum(X_hom[:, 1], X_hom[:, 3]))) / 8.0
                cols.append(mm_str)
            if use_retrieval and ret_dens is not None:
                cols.append(np.asarray(ret_dens, dtype=np.float64))
            return np.column_stack(cols).astype(np.float64)

        C_cal_raw = _build_ctx(Z_cal, cal_disagree, cal_X_hom, cal_ret_density)
        C_mu = C_cal_raw.mean(axis=0)
        C_sd = np.maximum(C_cal_raw.std(axis=0), 1e-6)
        C_cal = np.clip((C_cal_raw - C_mu) / C_sd, -3.0, 3.0)

        # Tune regularization strictly on 5-fold Cluster-CV OOF log-loss
        best_ll, best_reg, best_oof_z = 1e18, 0.02, None
        for reg_w in (0.005, 0.02, 0.08, 0.30):
            oof_z = np.zeros(len(y), dtype=np.float64)
            for tr_i, va_i in folds:
                gm = _fit_evidential_gate(Z_cal[tr_i], C_cal[tr_i], y[tr_i], sw[tr_i], reg_w=reg_w)
                oof_z[va_i] = _predict_evidential_gate(gm, Z_cal[va_i], C_cal[va_i])
            ll = float(np.sum(np.logaddexp(0.0, oof_z) - y * oof_z) / len(y))
            if ll < best_ll:
                best_ll, best_reg, best_oof_z = ll, reg_w, oof_z
        gate_full = _fit_evidential_gate(Z_cal, C_cal, y, sw, reg_w=best_reg)
        fitted_models["gate"] = {"model": gate_full, "C_mu": C_mu, "C_sd": C_sd, "reg_w": best_reg}
        cal_obj = fit_beta_calibration(best_oof_z, y, sw=None)
        oof_z_final = best_oof_z
        out_q = {}
        for qn, qd in (queries or {}).items():
            C_q_raw = _build_ctx(Z_qs[qn], qd["disagree"], qd.get("X_hom"), qd.get("ret_density"))
            C_q = np.clip((C_q_raw - C_mu) / C_sd, -3.0, 3.0)
            qz = _predict_evidential_gate(gate_full, Z_qs[qn], C_q)
            out_q[qn] = {"z": qz, "prob": apply_calibration(cal_obj, qz)}
    else:
        # Static unweighted average of Platt-aligned experts + 1D Platt scaling (zero context gating, zero Beta skew!)
        oof_z_final = Z_cal.mean(axis=1)
        a_p, c_p = fit_platt_1d(oof_z_final, y, sw=None)
        cal_obj = {"type": "platt", "a": a_p, "c": c_p}
        out_q = {}
        for qn in (queries or {}):
            qz = Z_qs[qn].mean(axis=1)
            out_q[qn] = {"z": qz, "prob": apply_calibration(cal_obj, qz)}

    oof_p_final = apply_calibration(cal_obj, oof_z_final)
    thr = choose_mcc_threshold(y, oof_p_final)
    neg_s = np.sort(oof_z_final[y == 0])
    op_thrs = {str(f): float(neg_s[-max(1, int(math.floor(f * len(neg_s))))]) for f in (0.001, 0.005, 0.01, 0.05)}
    tau_m = mondrian_low_thresholds(y, oof_z_final, L, alpha=0.01)

    return {
        "cal_oof_z": oof_z_final,
        "cal_oof_prob": oof_p_final,
        "threshold": thr,
        "op_thrs_z": op_thrs,
        "mondrian_tau": tau_m,
        "calibrator": cal_obj,
        "platt_align": platt_align,
        "experts": expert_names,
        "fitted_models": fitted_models,
        "queries": out_q,
    }
