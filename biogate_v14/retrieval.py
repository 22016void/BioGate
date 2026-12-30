#!/usr/bin/env python3
"""D2: Supervised Metric-Space Anisotropic Prototype Retrieval (Metric-ProtoRet).

Runs hubness-corrected CSLS Log-Density Ratio (LDR) retrieval inside BioGate V14's
learned 256d unit-hypersphere joint & local-domain metric spaces (NOT raw 4,736d PLMs).
"""
from __future__ import annotations

import collections
import math
import time
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score


@torch.no_grad()
def spherical_kmeans(X: torch.Tensor, k: int, n_iters: int = 15, seed: int = 42, max_samples: int = 40000) -> torch.Tensor:
    Xn = F.normalize(X.float(), dim=-1, eps=1e-6)
    n, d = Xn.shape
    if n == 0:
        return torch.zeros((0, d), device=X.device, dtype=torch.float32)
    k_eff = min(int(k), n)
    gen = torch.Generator(device=X.device)
    gen.manual_seed(int(seed))
    if n > max_samples:
        idx = torch.randperm(n, generator=gen, device=X.device)[:max_samples]
        Xs = Xn[idx]
    else:
        Xs = Xn
    ns = Xs.shape[0]
    centers = torch.empty((k_eff, d), device=X.device, dtype=torch.float32)
    # Fast k-means++ seeding
    first = int(torch.randint(0, ns, (1,), generator=gen, device=X.device).item())
    centers[0] = Xs[first]
    min_d = (1.0 - (Xs @ centers[0])).clamp_min(0.0)
    for ci in range(1, k_eff):
        probs = (min_d * min_d).clamp_min(1e-12)
        probs = probs / probs.sum()
        pick = int(torch.multinomial(probs, 1, generator=gen).item())
        centers[ci] = Xs[pick]
        min_d = torch.minimum(min_d, (1.0 - (Xs @ centers[ci])).clamp_min(0.0))

    for _ in range(n_iters):
        assign = torch.empty(ns, device=X.device, dtype=torch.long)
        for s in range(0, ns, 8192):
            e = min(ns, s + 8192)
            assign[s:e] = (Xs[s:e] @ centers.T).argmax(dim=-1)
        new_c = torch.zeros_like(centers)
        new_c.index_add_(0, assign, Xs)
        nrm = new_c.norm(dim=-1, keepdim=True)
        valid = nrm.squeeze(-1) > 1e-6
        centers[valid] = new_c[valid] / nrm[valid]
    return F.normalize(centers, dim=-1, eps=1e-6)


@torch.no_grad()
def _compute_hubness(bank: torch.Tensor, ref_neg: torch.Tensor, k_hub: int = 15, batch_size: int = 1024) -> torch.Tensor:
    out = torch.empty(bank.shape[0], device=bank.device, dtype=torch.float32)
    k_eff = min(k_hub, ref_neg.shape[0])
    if k_eff == 0:
        return torch.zeros(bank.shape[0], device=bank.device, dtype=torch.float32)
    for s in range(0, bank.shape[0], batch_size):
        e = min(bank.shape[0], s + batch_size)
        sims = bank[s:e] @ ref_neg.T
        out[s:e] = sims.topk(k_eff, dim=-1).values.mean(dim=-1)
    return out


class MetricProtoRetriever:
    """Supervised 256d Metric-Space Prototype Bank with Hubness-Corrected CSLS-LDR."""

    def __init__(self, k_neg_proto: int = 2048, k_neg_hard: int = 2048, k_hub: int = 15, taus: tuple[float, ...] = (16.0, 32.0)):
        self.k_neg_proto = int(k_neg_proto)
        self.k_neg_hard = int(k_neg_hard)
        self.k_hub = int(k_hub)
        self.taus = tuple(float(t) for t in taus)
        self.banks: dict[str, dict[str, torch.Tensor]] = {}

    @torch.no_grad()
    def fit(
        self,
        h_joint: np.ndarray,
        h_dom: np.ndarray,
        train_logits: np.ndarray,
        y: np.ndarray,
        cluster_ids: list[str],
        neg_reliable_mask: np.ndarray,
        device: str = "cuda:0",
        seed: int = 42,
    ) -> None:
        t0 = time.monotonic()
        pos_idx = np.flatnonzero(y == 1)
        neg_idx = np.flatnonzero((y == 0) & neg_reliable_mask)

        # Group positive rows by cluster_id -> cluster centroids + cluster-weighted prototypes
        c_map: dict[str, list[int]] = collections.defaultdict(list)
        for i in pos_idx:
            c_map[cluster_ids[i]].append(int(i))

        # Select top hard negative exemplars (closest to decision boundary, PU-filtered!)
        neg_z = train_logits[neg_idx]
        n_hard = min(self.k_neg_hard, len(neg_idx))
        hard_local = np.argsort(neg_z)[-n_hard:]
        hard_neg_idx = neg_idx[hard_local]

        for space_name, H_np in (("joint", h_joint), ("dom", h_dom)):
            H_pos_all = F.normalize(torch.from_numpy(H_np[pos_idx].astype(np.float32)).to(device), dim=-1, eps=1e-6)
            pos_local_map = {int(gi): li for li, gi in enumerate(pos_idx)}
            # 1) All 1,137 positive cluster centroids
            cen_list = []
            for idxs in c_map.values():
                l_idxs = [pos_local_map[g] for g in idxs]
                cen_list.append(F.normalize(H_pos_all[l_idxs].mean(dim=0), dim=0, eps=1e-6))
            P_cen = torch.stack(cen_list, dim=0)
            # 2) Sub-center positive exemplars (captures multi-modal within-cluster folds)
            P_sub = spherical_kmeans(H_pos_all, k=min(1024, len(pos_idx)), n_iters=12, seed=seed)
            P_bank = torch.cat([P_cen, P_sub], dim=0)

            # Negative bank: spherical k-means prototypes + top hard-negative exemplars
            H_neg_all = F.normalize(torch.from_numpy(H_np[neg_idx].astype(np.float32)).to(device), dim=-1, eps=1e-6)
            N_proto = spherical_kmeans(H_neg_all, k=self.k_neg_proto, n_iters=12, seed=seed + 1)
            H_neg_hard = F.normalize(torch.from_numpy(H_np[hard_neg_idx].astype(np.float32)).to(device), dim=-1, eps=1e-6)
            N_bank = torch.cat([N_proto, H_neg_hard], dim=0)

            # Precompute hubness against opposite/reference negative bank
            r0_p = _compute_hubness(P_bank, N_bank, k_hub=self.k_hub)
            r0_n = _compute_hubness(N_bank, N_bank, k_hub=self.k_hub)
            self.banks[space_name] = {
                "P": P_bank.cpu(),
                "N": N_bank.cpu(),
                "P_cen": P_cen.cpu(),
                "r0_p": r0_p.cpu(),
                "r0_n": r0_n.cpu(),
            }
            del H_pos_all, H_neg_all, H_neg_hard
            torch.cuda.empty_cache()

        print(
            f"[MetricProtoRet] Built banks in {time.monotonic()-t0:.1f}s | "
            f"P={self.banks['joint']['P'].shape[0]} (cen={self.banks['joint']['P_cen'].shape[0]}) "
            f"N={self.banks['joint']['N'].shape[0]}",
            flush=True,
        )

    @torch.no_grad()
    def score(self, h_joint: np.ndarray, h_dom: np.ndarray, device: str = "cuda:0", batch_size: int = 2048) -> dict[str, np.ndarray]:
        n = h_joint.shape[0]
        feats: dict[str, np.ndarray] = {}

        for space_name, H_np in (("joint", h_joint), ("dom", h_dom)):
            b = self.banks[space_name]
            P = b["P"].to(device)
            N = b["N"].to(device)
            r0_p = b["r0_p"].to(device)
            r0_n = b["r0_n"].to(device)
            log_p = math.log(max(P.shape[0], 1))
            log_n = math.log(max(N.shape[0], 1))

            csls_diff = np.empty(n, dtype=np.float32)
            max_pos_cos = np.empty(n, dtype=np.float32)
            max_neg_cos = np.empty(n, dtype=np.float32)
            ldr_buf = {t: np.empty(n, dtype=np.float32) for t in self.taus}

            for s in range(0, n, batch_size):
                e = min(n, s + batch_size)
                Q = F.normalize(torch.from_numpy(H_np[s:e].astype(np.float32)).to(device), dim=-1, eps=1e-6)
                sp = Q @ P.T
                sn = Q @ N.T
                # Hubness-corrected CSLS similarities
                cp = 2.0 * sp - r0_p[None, :]
                cn = 2.0 * sn - r0_n[None, :]
                csls_diff[s:e] = (cp.topk(min(3, cp.shape[1]), dim=-1).values.mean(dim=-1) - cn.topk(min(3, cn.shape[1]), dim=-1).values.mean(dim=-1)).cpu().numpy()
                max_pos_cos[s:e] = sp.topk(min(3, sp.shape[1]), dim=-1).values.mean(dim=-1).cpu().numpy()
                max_neg_cos[s:e] = sn.topk(min(3, sn.shape[1]), dim=-1).values.mean(dim=-1).cpu().numpy()
                for t in self.taus:
                    lp = (torch.logsumexp(t * cp, dim=-1) - log_p) / t
                    ln = (torch.logsumexp(t * cn, dim=-1) - log_n) / t
                    ldr_buf[t][s:e] = (lp - ln).cpu().numpy()

            feats[f"{space_name}_csls_diff"] = csls_diff
            feats[f"{space_name}_max_pos"] = max_pos_cos
            feats[f"{space_name}_max_neg"] = max_neg_cos
            for t in self.taus:
                feats[f"{space_name}_ldr_t{int(t)}"] = ldr_buf[t]

        # Compact manifold density (in-distribution confidence indicator)
        feats["ret_density"] = np.maximum(feats["joint_max_pos"], feats["joint_max_neg"]).astype(np.float32)
        return feats

    def feature_matrix(self, feats: dict[str, np.ndarray], motif_scores: np.ndarray | None = None) -> np.ndarray:
        # Use strictly orthogonal, low-collinearity hubness-corrected CSLS margins
        # (dropping ldr_t16/t32 which had 0.973 collinearity with neural z_nn!).
        cols = [feats["joint_csls_diff"], feats["dom_csls_diff"]]
        if motif_scores is not None:
            cols.insert(0, np.asarray(motif_scores, dtype=np.float64))
        return np.column_stack(cols).astype(np.float64)

    def state_dict(self) -> dict:
        return {
            "k_neg_proto": self.k_neg_proto,
            "k_neg_hard": self.k_neg_hard,
            "k_hub": self.k_hub,
            "taus": self.taus,
            "banks": {k: {bk: bv.numpy() for bk, bv in v.items()} for k, v in self.banks.items()},
        }

    @classmethod
    def from_state_dict(cls, sd: dict) -> "MetricProtoRetriever":
        obj = cls(sd["k_neg_proto"], sd["k_neg_hard"], sd["k_hub"], sd["taus"])
        obj.banks = {k: {bk: torch.from_numpy(bv) for bk, bv in v.items()} for k, v in sd["banks"].items()}
        return obj
