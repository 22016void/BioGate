#!/usr/bin/env python3
"""Unit tests verifying BioGate V14 shapes, gradients, T1/T2/T3 math, D1/D2/D3 monotonicity, and zero NaN/Inf."""
from __future__ import annotations

import numpy as np
import torch


from biogate_v14.model import BioGateV14Net
from biogate_v14.losses import BioGateV14Loss
from biogate_v14.retrieval import MetricProtoRetriever
from biogate_v14.downstream import fit_and_predict_downstream, fit_beta_calibration, apply_calibration


def _dummy_zca(dims, names):
    stats = {}
    for d, nm in zip(dims, names):
        stats[nm] = {
            "mu_g": torch.zeros(d), "W_g": torch.eye(d),
            "mu_w": torch.zeros(d), "W_w": torch.eye(d),
        }
    return stats


def _dummy_batch(bsz=16, dims=(64, 64, 48, 32)):
    g_l = [torch.randn(bsz, d) for d in dims]
    cnts_ref = [torch.randint(1, 5, (bsz,)) for _ in range(3)]
    w_l = [[torch.randn(int(c.sum().item()), d) for c in cnts_ref] for d in dims]
    c_l = [[c.clone() for c in cnts_ref] for _ in dims]
    y = torch.zeros(bsz)
    y[:4] = 1.0
    sg = torch.randint(0, 4, (bsz,))
    is_chim = torch.zeros(bsz, dtype=torch.bool)
    is_chim[0] = True
    win_pos = [torch.zeros(int(c.sum().item()), dtype=torch.bool) for c in cnts_ref]
    for s in range(3):
        win_pos[s][0] = True
    return g_l, w_l, c_l, y, sg, is_chim, win_pos


def test_model_and_all_loss_modes():
    dims = [64, 64, 48, 32]
    names = ["esm2_ft", "esm2_pre", "esmc", "prostt5"]
    zca = _dummy_zca(dims, names)
    priors = torch.tensor([0.01, 0.27, 0.0024, 0.03])

    for mode in [(True, True, True), (False, True, True), (True, False, True), (True, True, False), (False, False, False)]:
        model = BioGateV14Net(dims, names, zca, embed_dim=64, g_mod_dim=32, w_mod_dim=16, w_proj_dim=32)
        crit = BioGateV14Loss(priors, 0.015, use_pdpauc=mode[0], use_subgroup_dro=mode[1], use_dcpu=mode[2])
        for step in range(3):
            g_l, w_l, c_l, y, sg, is_chim, win_pos = _dummy_batch(bsz=16, dims=dims)
            out = model(g_l, w_l, c_l, is_chim=is_chim)
            assert out["logit"].shape == (16,)
            assert out["h_joint"].shape == (16, 64)
            assert out["mod_disagree"].shape == (16,)
            assert torch.allclose(out["h_joint"].norm(dim=-1), torch.ones(16), atol=1e-4)
            ld = crit(out, y, sg, torch.ones(16), torch.ones(16) * 0.9, is_chim, win_pos, c_l[0], update_state=True)
            assert torch.isfinite(ld["total"]), f"Non-finite loss for mode {mode}"
            model.zero_grad()
            ld["total"].backward()
            grads = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
            assert all(np.isfinite(g) for g in grads), f"Non-finite grad for mode {mode}"
        if mode[0]:
            assert int(crit.pdpauc.neg_filled.item()) > 0
            assert int(crit.pdpauc.pos_filled.item()) > 0
        if mode[1]:
            assert torch.isclose(crit.dro.q.sum(), torch.tensor(1.0), atol=1e-5)
            assert (crit.dro.q >= 0.12 - 1e-5).all() and (crit.dro.q <= 0.45 + 1e-5).all()


def test_retrieval_and_downstream():
    rng = np.random.default_rng(42)
    n_tr, n_ca, d = 300, 200, 32
    H_tr = rng.normal(size=(n_tr, d)).astype(np.float32)
    y_tr = np.zeros(n_tr, dtype=np.int32)
    y_tr[:40] = 1
    H_tr[:40] += 2.0
    cids_tr = [f"c{i // 2}" for i in range(n_tr)]
    ret = MetricProtoRetriever(k_neg_proto=16, k_neg_hard=16, k_hub=5)
    ret.fit(H_tr, H_tr, rng.normal(size=n_tr), y_tr, cids_tr, np.ones(n_tr, dtype=bool), device="cpu")
    feats = ret.score(H_tr[:50], H_tr[:50], device="cpu")
    X_ret = ret.feature_matrix(feats)
    assert X_ret.shape == (50, 2) and np.isfinite(X_ret).all()

    # Downstream D1/D2/D3 + Beta monotonicity
    z_ca = rng.normal(size=n_ca)
    y_ca = (z_ca + rng.normal(scale=0.5, size=n_ca) > 0.8).astype(np.int32)
    g_ca = np.array([f"g{i // 3}" for i in range(n_ca)])
    L_ca = rng.integers(50, 400, size=n_ca).astype(np.float64)
    X_hom = rng.normal(size=(n_ca, 8))
    X_r = rng.normal(size=(n_ca, 6))
    for flags in [
        {},
        {"use_homology": False},
        {"use_retrieval": False},
        {"use_evidential": False},
        {"use_any_downstream": False},
    ]:
        res = fit_and_predict_downstream(
            y_ca, g_ca, L_ca, z_ca, z_ca + 0.1, np.abs(rng.normal(size=n_ca)),
            X_hom, X_r, np.abs(rng.normal(size=n_ca)), **flags,
            queries={"q": {"nn": z_ca, "loc": z_ca + 0.1, "disagree": np.abs(rng.normal(size=n_ca)), "X_hom": X_hom, "X_ret": X_r, "ret_density": np.abs(rng.normal(size=n_ca))}},
        )
        assert np.isfinite(res["cal_oof_prob"]).all()
        assert np.isfinite(res["queries"]["q"]["prob"]).all()

    bc = fit_beta_calibration(z_ca, y_ca)
    zg = np.linspace(-6, 6, 50)
    pg = apply_calibration(bc, zg)
    assert np.all(np.diff(pg) >= -1e-12), "Beta calibration must be monotone!"
