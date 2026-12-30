#!/usr/bin/env python3
"""BioGateV14Net: Reliability-Gated Multi-Modal Encoder + Counting-Aware Probability-Space Multi-Scale MIL."""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm


from . import pooling
from .data import WINDOW_SIZES, apply_zca_torch


def _segment_sum(values: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    out = values.new_zeros((len(counts),) + values.shape[1:])
    if values.shape[0] > 0:
        ids = pooling.segment_ids(counts)
        out.index_add_(0, ids, values)
    return out


def _segment_logsumexp(values: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    m = pooling.segment_max(values, counts)
    ids = pooling.segment_ids(counts)
    s = _segment_sum(torch.exp(values - m[ids]), counts).clamp_min(1e-12)
    return m + torch.log(s)


def _segment_topk_mean(scores: torch.Tensor, counts: torch.Tensor, k: int = 2) -> torch.Tensor:
    out = scores.new_empty((len(counts),))
    offset = 0
    for i, ci in enumerate(counts.tolist()):
        if ci == 0:
            out[i] = 0.0
        else:
            seg = scores[offset:offset + ci]
            kk = min(ci, k)
            out[i] = seg.topk(kk).values.mean()
        offset += ci
    return out


class ModalityResEncoder(nn.Module):
    """Per-modality residual MLP with spectral-normed bottleneck for smooth OOD geometry."""

    def __init__(self, in_dim: int, out_dim: int = 192, dropout: float = 0.30):
        super().__init__()
        self.skip = nn.Linear(in_dim, out_dim)
        self.block = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.75),
            spectral_norm(nn.Linear(out_dim, out_dim)),
        )
        self.norm = nn.LayerNorm(out_dim)
        self.res_scale = nn.Parameter(torch.tensor(0.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.skip(x) + self.res_scale * self.block(x))


class RegionalContextConv1d(nn.Module):
    """Segment-aware 3-tap depthwise convolution over adjacent protein windows."""

    def __init__(self, dim: int, dropout: float = 0.20):
        super().__init__()
        self.dw_l = nn.Parameter(torch.zeros(dim))
        self.dw_c = nn.Parameter(torch.ones(dim))
        self.dw_r = nn.Parameter(torch.zeros(dim))
        self.dw_b = nn.Parameter(torch.zeros(dim))
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)
        self.pw = spectral_norm(nn.Linear(dim, dim))
        self.res_scale = nn.Parameter(torch.tensor(0.15))

    def forward(self, h: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        if h.shape[0] == 0:
            return h
        ids = pooling.segment_ids(counts)
        h_prev = torch.zeros_like(h)
        h_next = torch.zeros_like(h)
        if h.shape[0] > 1:
            eq = (ids[1:] == ids[:-1]).to(h.dtype).unsqueeze(-1)
            h_prev[1:] = h[:-1] * eq
            h_next[:-1] = h[1:] * eq
        ctx = h_prev * self.dw_l + h * self.dw_c + h_next * self.dw_r + self.dw_b
        return h + self.res_scale * self.pw(self.drop(F.gelu(self.norm(ctx))))


class CountingProbMILScale(nn.Module):
    """Counting-aware probability-space MIL pooling (ICLR 2025 MILCA / Noisy-OR Log-Survival).

    Avoids softmax sum-to-1 dilution in long proteins: each window produces an independent
    bounded activation a_j in (0, 1) and a local toxicity hazard logit ell_j.
    """

    def __init__(self, dim: int, dropout: float = 0.25):
        super().__init__()
        self.act_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(dim, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, 1),
        )
        nn.init.constant_(self.act_head[-1].bias, -1.5)  # sparse initial focus

        self.haz_head = nn.Sequential(
            nn.Dropout(dropout),
            spectral_norm(nn.Linear(dim, dim // 2)),
            nn.LayerNorm(dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, 1),
        )
        nn.init.constant_(self.haz_head[-1].bias, -2.0)

        self.raw_tau = nn.Parameter(torch.tensor(math.log(math.exp(0.9) - 1.0)))
        self.raw_len_alpha = nn.Parameter(torch.tensor(-2.0))  # sigmoid ~ 0.12 (close to Noisy-OR / max)
        self.raw_peak_mix = nn.Parameter(torch.tensor(0.0))

    def forward(self, u: torch.Tensor, counts: torch.Tensor) -> dict[str, torch.Tensor]:
        # Independent bounded activation (NO softmax sum-to-1!)
        a = torch.sigmoid(self.act_head(u))  # [W, 1]
        haz = self.haz_head(u).squeeze(-1)   # [W]

        # Counting-weighted domain embedding (also track mean activation count feature)
        sum_a = _segment_sum(a, counts).clamp_min(1e-4)  # [B, 1]
        h_dom = _segment_sum(a * u, counts) / sum_a      # [B, D]

        # Probability-space hazard pooling: blend length-calibrated LSE & top-2 peak
        tau = (F.softplus(self.raw_tau) + 0.15).clamp(0.15, 4.0)
        alpha_l = torch.sigmoid(self.raw_len_alpha)
        log_cnt = counts.float().clamp_min(1.0).log()
        z_lse = (_segment_logsumexp(haz / tau, counts) * tau) - alpha_l * tau * log_cnt
        z_top2 = _segment_topk_mean(haz, counts, k=2)
        z_max = pooling.segment_max(haz, counts)
        pm = torch.sigmoid(self.raw_peak_mix)
        z_loc = pm * z_lse + (1.0 - pm) * (0.5 * z_max + 0.5 * z_top2)
        # Softplus-bounded activation count normalized by log length for diagnostics
        act_count = sum_a.squeeze(-1)
        return {
            "inst_logits": haz,
            "inst_act": a.squeeze(-1),
            "h_dom": h_dom,
            "z_loc": z_loc,
            "z_max": z_max,
            "act_count": act_count,
        }


class BioGateV14Net(nn.Module):
    """Unified End-to-End 4-Backbone Screening Network with Clean Cosine-Scaled Metric Bottleneck.

    Key root-cause fixes vs V13:
    1. Zero frozen pre-neural linear anchors -> training optimizations directly govern predictions.
    2. Modality-reliability precision gating -> dynamically weights ProstT5/ESM-C/ESM2-pre/ESM2-ft
       and emits cross-modality epistemic disagreement `mod_disagree` for downstream gating.
    3. Counting-aware probability-space multi-scale MIL -> no softmax dilution on long proteins.
    4. Clean 256d L2-normalized joint & local metric embeddings for supervised prototype retrieval.
    """

    def __init__(
        self,
        dims: list[int],
        modality_names: list[str],
        zca_stats: dict[str, dict[str, torch.Tensor]],
        embed_dim: int = 256,
        g_mod_dim: int = 192,
        w_mod_dim: int = 96,
        w_proj_dim: int = 192,
        dropout: float = 0.30,
        mod_drop_prob: float = 0.15,
        esm_ft_drop_prob: float = 0.20,
    ):
        super().__init__()
        self.dims = [int(d) for d in dims]
        self.modality_names = list(modality_names)
        self.num_modalities = len(self.dims)
        self.num_scales = len(WINDOW_SIZES)
        self.embed_dim = int(embed_dim)
        self.mod_drop_prob = float(mod_drop_prob)
        self.esm_ft_drop_prob = float(esm_ft_drop_prob)

        for i, nm in enumerate(self.modality_names):
            st = zca_stats[nm]
            self.register_buffer(f"mu_g_{i}", st["mu_g"].float().clone())
            self.register_buffer(f"W_g_{i}", st["W_g"].float().clone())
            self.register_buffer(f"mu_w_{i}", st["mu_w"].float().clone())
            self.register_buffer(f"W_w_{i}", st["W_w"].float().clone())

        # 1. Modality-Reliability Gated Global Encoder
        self.g_encs = nn.ModuleList([
            ModalityResEncoder(d_m, g_mod_dim, dropout=dropout) for d_m in self.dims
        ])
        self.g_rel_gates = nn.ModuleList([
            nn.Sequential(nn.Linear(g_mod_dim, 64), nn.GELU(), nn.Linear(64, 1))
            for _ in self.dims
        ])
        self.g_mod_cls = nn.ModuleList([
            nn.Linear(g_mod_dim, 1) for _ in self.dims
        ])
        for c_m in self.g_mod_cls:
            nn.init.constant_(c_m.bias, -2.0)

        self.g_proj = nn.Sequential(
            nn.Dropout(dropout * 0.75),
            nn.Linear(g_mod_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )

        # 2. Counting-Aware Probability-Space Multi-Scale MIL
        self.w_mod_encs = nn.ModuleList([
            nn.Sequential(
                nn.Dropout(dropout * 0.8),
                nn.Linear(d_m, w_mod_dim),
                nn.LayerNorm(w_mod_dim),
                nn.GELU(),
            )
            for d_m in self.dims
        ])
        self.w_fuse = spectral_norm(nn.Linear(w_mod_dim * self.num_modalities, w_proj_dim))
        self.w_norm = nn.LayerNorm(w_proj_dim)
        self.scale_emb = nn.Parameter(torch.zeros(self.num_scales, w_proj_dim))
        self.w_ctx = RegionalContextConv1d(w_proj_dim, dropout=dropout * 0.6)
        self.mil_scales = nn.ModuleList([
            CountingProbMILScale(w_proj_dim, dropout=dropout * 0.75) for _ in range(self.num_scales)
        ])
        self.scale_logits = nn.Parameter(torch.zeros(self.num_scales))
        self.loc_proj = nn.Sequential(
            nn.Linear(w_proj_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )

        # 3. Unified Cosine-Scaled Metric Bottleneck (Joint + Local-Domain)
        self.joint_proj = nn.Sequential(
            nn.Dropout(dropout * 0.75),
            nn.Linear(embed_dim * 3, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.cls_w = nn.Parameter(torch.randn(embed_dim) * 0.05)
        self.cls_raw_scale = nn.Parameter(torch.tensor(math.log(math.exp(12.0) - 1.0)))
        self.cls_bias = nn.Parameter(torch.tensor(-2.0))

        self.loc_cls_w = nn.Parameter(torch.randn(embed_dim) * 0.05)
        self.loc_raw_scale = nn.Parameter(torch.tensor(math.log(math.exp(12.0) - 1.0)))
        self.loc_bias = nn.Parameter(torch.tensor(-2.0))

        # Learnable gated residual from raw local hazard logit into unified local logit
        self.loc_res_mix = nn.Parameter(torch.tensor(0.0))

    def _whiten_g(self, g: torch.Tensor, i: int) -> torch.Tensor:
        return apply_zca_torch(g, getattr(self, f"mu_g_{i}"), getattr(self, f"W_g_{i}"), l2_norm=True)

    def _whiten_w(self, w: torch.Tensor, i: int) -> torch.Tensor:
        return apply_zca_torch(w, getattr(self, f"mu_w_{i}"), getattr(self, f"W_w_{i}"), l2_norm=True)

    def _sample_mod_mask(self, bsz: int, device: torch.device) -> torch.Tensor:
        mask = torch.ones((bsz, self.num_modalities), dtype=torch.float32, device=device)
        if not self.training or self.num_modalities <= 1:
            return mask
        if self.esm_ft_drop_prob > 0 and "esm2_ft" in self.modality_names:
            ei = self.modality_names.index("esm2_ft")
            mask[torch.rand(bsz, device=device) < self.esm_ft_drop_prob, ei] = 0.0
        if self.mod_drop_prob > 0:
            drop_any = torch.rand(bsz, device=device) < self.mod_drop_prob
            if drop_any.any():
                picks = torch.randint(0, self.num_modalities, (int(drop_any.sum().item()),), device=device)
                rows_d = torch.nonzero(drop_any, as_tuple=False).squeeze(-1)
                mask[rows_d, picks] = 0.0
        all_zero = (mask.sum(dim=1) == 0)
        if all_zero.any():
            mask[all_zero, 0] = 1.0
        return mask

    def forward(
        self,
        g_list: list[torch.Tensor],
        wins_list: list[list[torch.Tensor]],
        cnts_list: list[list[torch.Tensor]],
        is_chim: torch.Tensor | None = None,
    ) -> dict[str, object]:
        bsz = g_list[0].shape[0]
        device = g_list[0].device
        m_mask = self._sample_mod_mask(bsz, device)  # [B, M]

        # Global reliability-gated fusion
        e_list, lam_list, z_mod_list = [], [], []
        for i in range(self.num_modalities):
            zg = self._whiten_g(g_list[i], i)
            em = self.g_encs[i](zg)
            lam_m = (F.softplus(self.g_rel_gates[i](em)) + 0.05).squeeze(-1) * m_mask[:, i]
            zm = self.g_mod_cls[i](em).squeeze(-1)
            e_list.append(em)
            lam_list.append(lam_m)
            z_mod_list.append(zm)

        e_stack = torch.stack(e_list, dim=1)          # [B, M, D]
        lam_stack = torch.stack(lam_list, dim=1)      # [B, M]
        lam_norm = lam_stack / lam_stack.sum(dim=1, keepdim=True).clamp_min(1e-6)
        e_bar = (e_stack * lam_norm.unsqueeze(-1)).sum(dim=1)
        e_var = (((e_stack - e_bar.unsqueeze(1)) ** 2) * lam_norm.unsqueeze(-1)).sum(dim=1)
        h_g = self.g_proj(torch.cat([e_bar, torch.sqrt(e_var + 1e-6)], dim=-1))

        z_mod_stack = torch.stack(z_mod_list, dim=1)  # [B, M]
        # Cross-backbone epistemic disagreement (always computed cleanly over all modalities on eval)
        z_mod_mean = (z_mod_stack * lam_norm).sum(dim=1, keepdim=True)
        mod_disagree = torch.sqrt((((z_mod_stack - z_mod_mean) ** 2) * lam_norm).sum(dim=1) + 1e-6)

        # Counting-aware multi-scale MIL
        scale_h, scale_z, scale_zmax, inst_logits, inst_acts = [], [], [], [], []
        m_scale_res = self.num_modalities / m_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        m_w = m_mask * m_scale_res
        for s_idx in range(self.num_scales):
            c_ref = cnts_list[0][s_idx]
            ids = pooling.segment_ids(c_ref)
            zw_parts = [
                enc(self._whiten_w(wins_list[mi][s_idx], mi)) * m_w[ids, mi:mi + 1]
                for mi, enc in enumerate(self.w_mod_encs)
            ]
            u0 = F.gelu(self.w_norm(self.w_fuse(torch.cat(zw_parts, dim=-1)) + self.scale_emb[s_idx]))
            u = self.w_ctx(u0, c_ref)
            mo = self.mil_scales[s_idx](u, c_ref)
            scale_h.append(mo["h_dom"])
            scale_z.append(mo["z_loc"])
            scale_zmax.append(mo["z_max"])
            inst_logits.append(mo["inst_logits"])
            inst_acts.append(mo["inst_act"])

        sw = F.softmax(self.scale_logits, dim=0)
        h_loc_raw = (torch.stack(scale_h, dim=1) * sw.view(1, -1, 1)).sum(dim=1)
        h_loc = self.loc_proj(h_loc_raw)
        z_loc_pool = (torch.stack(scale_z, dim=1) * sw.view(1, -1)).sum(dim=1)
        z_loc_max = torch.stack(scale_zmax, dim=1).max(dim=1).values
        z_mil = 0.55 * z_loc_pool + 0.45 * z_loc_max

        # Unified cosine-scaled metric bottleneck
        h_dom = F.normalize(h_loc, dim=-1, eps=1e-6)
        s_loc = (F.softplus(self.loc_raw_scale) + 4.0).clamp(4.0, 48.0)
        z_dom_cos = (h_dom @ F.normalize(self.loc_cls_w, dim=0, eps=1e-6)) * s_loc + self.loc_bias
        lm = torch.sigmoid(self.loc_res_mix)
        z_loc = lm * z_dom_cos + (1.0 - lm) * z_mil

        # Strictly decouple chimeric diluted global representation from joint embedding during CutMix
        h_g_eff = torch.where(is_chim.unsqueeze(-1), h_loc.detach() * 0.0, h_g) if (is_chim is not None and is_chim.any()) else h_g
        joint_in = torch.cat([h_g_eff, h_loc, h_g_eff * h_loc], dim=-1)
        h_joint = F.normalize(self.joint_proj(joint_in), dim=-1, eps=1e-6)
        s_cls = (F.softplus(self.cls_raw_scale) + 4.0).clamp(4.0, 48.0)
        z_joint = (h_joint @ F.normalize(self.cls_w, dim=0, eps=1e-6)) * s_cls + self.cls_bias
        z_nn = torch.where(is_chim, z_loc, z_joint) if (is_chim is not None and is_chim.any()) else z_joint

        return {
            "logit": z_nn,
            "local_logit": z_loc,
            "z_mod": z_mod_stack,
            "mod_disagree": mod_disagree,
            "h_joint": h_joint,
            "h_dom": h_dom,
            "rel_weights": lam_norm,
            "inst_logits": inst_logits,
            "inst_acts": inst_acts,
        }
