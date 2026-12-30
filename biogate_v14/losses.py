#!/usr/bin/env python3
"""Three Novel, Strictly Orthogonal Training-Optimization Components for BioGate V14.

- T1 (PD-pAUC): Stochastic Primal-Dual Memory-Bank One-Way Partial AUC Optimization
  (Exact ReLU Rockafellar-Uryasev CVaR dual quantile frontier targeting FPR <= beta,
  with PU-safe upper trimming and bounded outlier-robust tanh excess).
- T2 (Subgroup-DRO): Mirror-Ascent GroupDRO over the 4 biophysical regimes
  (L<160/>=160 x Cys<3.5%/>=3.5%) with clamped simplex bounds [0.12, 0.45],
  0.40*pooled + 0.60*DRO blend, and cluster-size inverse positive weighting.
- T3 (DC-PU): Doubly-Corrected Self-Calibrated Non-Negative Positive-Unlabeled Risk
  (NeurIPS 2025 DC-PU floor + 3-backbone OOF consensus reliability weighting).
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class PDpAUCMemoryLoss(nn.Module):
    """T1: Primal-Dual Memory-Bank One-Way pAUC targeting low-FPR frontier beta."""

    def __init__(
        self,
        beta: float = 0.02,
        margin: float = 1.5,
        temp: float = 0.5,
        neg_queue_size: int = 8192,
        pos_queue_size: int = 1024,
        eta_lr: float = 0.05,
        upper_trim_frac: float = 0.001,
    ):
        super().__init__()
        self.beta = float(beta)
        self.margin = float(margin)
        self.temp = float(temp)
        self.neg_queue_size = int(neg_queue_size)
        self.pos_queue_size = int(pos_queue_size)
        self.eta_lr = float(eta_lr)
        self.upper_trim_frac = float(upper_trim_frac)

        self.register_buffer("neg_logits", torch.full((neg_queue_size,), -6.0, dtype=torch.float32))
        self.register_buffer("neg_weights", torch.zeros((neg_queue_size,), dtype=torch.float32))
        self.register_buffer("neg_ptr", torch.zeros((), dtype=torch.long))
        self.register_buffer("neg_filled", torch.zeros((), dtype=torch.long))

        self.register_buffer("pos_logits", torch.zeros((pos_queue_size,), dtype=torch.float32))
        self.register_buffer("pos_weights", torch.zeros((pos_queue_size,), dtype=torch.float32))
        self.register_buffer("pos_ptr", torch.zeros((), dtype=torch.long))
        self.register_buffer("pos_filled", torch.zeros((), dtype=torch.long))

        self.register_buffer("eta_cvar", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("eta_init", torch.zeros((), dtype=torch.bool))

    @torch.no_grad()
    def _enqueue(self, buf_z: torch.Tensor, buf_w: torch.Tensor, ptr: torch.Tensor, filled: torch.Tensor, z: torch.Tensor, w: torch.Tensor):
        n = z.shape[0]
        if n == 0:
            return
        cap = buf_z.shape[0]
        z_d = z.detach().float()
        w_d = w.detach().float()
        if n >= cap:
            buf_z.copy_(z_d[-cap:])
            buf_w.copy_(w_d[-cap:])
            ptr.fill_(0)
            filled.fill_(cap)
            return
        p = int(ptr.item())
        end = p + n
        if end <= cap:
            buf_z[p:end] = z_d
            buf_w[p:end] = w_d
        else:
            first = cap - p
            buf_z[p:] = z_d[:first]
            buf_w[p:] = w_d[:first]
            rem = n - first
            buf_z[:rem] = z_d[first:]
            buf_w[:rem] = w_d[first:]
        ptr.fill_(end % cap)
        filled.fill_(min(cap, int(filled.item()) + n))

    def forward(
        self,
        logits: torch.Tensor,
        y: torch.Tensor,
        pos_w: torch.Tensor,
        neg_rel_w: torch.Tensor,
        update_queue: bool = True,
    ) -> torch.Tensor:
        z = logits.float()
        pos_m = (y > 0.5) & (pos_w > 0)
        # Exclude heavily suspect PU-contaminated negatives from driving hard-negative pushdown
        neg_m = (y <= 0.5) & (neg_rel_w > 0.35)

        pos_z = z[pos_m]
        pos_sw = pos_w[pos_m].float()
        neg_z = z[neg_m]
        neg_rw = neg_rel_w[neg_m].float()

        loss = z.new_zeros(())
        n_neg_q = int(self.neg_filled.item())
        n_pos_q = int(self.pos_filled.item())

        # Warm up memory bank before activating pAUC gradients
        if n_neg_q >= 256 and n_pos_q >= 32:
            qz = self.neg_logits[:n_neg_q]
            qw = self.neg_weights[:n_neg_q]
            valid = qw > 0.35
            qv = qz[valid]

            # 1. Positive-side term: push current-batch positives above PU-trimmed top-beta negative band
            if len(pos_z) > 0 and len(qv) >= 64:
                k_top = max(32, min(len(qv), int(math.ceil(self.beta * len(qv)))))
                n_trim = int(math.floor(self.upper_trim_frac * len(qv)))
                if n_trim > 0 and len(qv) - n_trim >= k_top:
                    qv_sorted = torch.sort(qv).values
                    hard_neg = qv_sorted[-(k_top + n_trim):-n_trim].detach()
                else:
                    hard_neg = qv.topk(k_top).values.detach()
                pw_n = pos_sw / pos_sw.sum().clamp_min(1e-8)
                diff = (self.margin - (pos_z[:, None] - hard_neg[None, :])) / self.temp
                l_pos = (F.softplus(diff).mean(dim=1) * pw_n).sum() * self.temp
                loss = loss + 0.50 * l_pos

            # 2. Negative-side term: exact ReLU CVaR excess with outlier-robust tanh cap
            if len(neg_z) > 0:
                ref_pos = self.pos_logits[:n_pos_q].detach()
                ref_pw = self.pos_weights[:n_pos_q].detach()
                if len(ref_pos) > 128:
                    pick = torch.linspace(0, len(ref_pos) - 1, 128, device=z.device).long()
                    ref_pos = ref_pos[pick]
                    ref_pw = ref_pw[pick]
                ref_pw = ref_pw / ref_pw.sum().clamp_min(1e-8)

                # Expected pairwise violation per current-batch negative
                viol = (F.softplus((self.margin - (ref_pos[None, :] - neg_z[:, None])) / self.temp) * ref_pw[None, :]).sum(dim=1) * self.temp

                # Initialize eta_cvar from live (1 - beta)-quantile on first active step
                if not bool(self.eta_init.item()):
                    with torch.no_grad():
                        if len(qv) >= 64:
                            q_thr = torch.quantile(qv, max(0.5, 1.0 - self.beta))
                        else:
                            q_thr = torch.quantile(neg_z.detach(), max(0.5, 1.0 - self.beta))
                        eta0 = float((F.softplus((self.margin - (ref_pos - q_thr)) / self.temp) * ref_pw).sum().item() * self.temp)
                        self.eta_cvar.fill_(eta0)
                        self.eta_init.fill_(True)

                eta = float(self.eta_cvar.item())
                # Exact ReLU excess: ZERO leakage when viol <= eta!
                excess = torch.relu(viol - eta)
                capped = 3.0 * torch.tanh(excess / 3.0)
                rw_n = neg_rw / neg_rw.sum().clamp_min(1e-8)
                l_neg = (capped * rw_n).sum() / max(self.beta, 1e-2)
                loss = loss + 0.50 * l_neg

                # Update dual quantile threshold eta_cvar smoothly toward live (1 - beta)-quantile
                if update_queue:
                    with torch.no_grad():
                        q_pool = torch.cat([neg_z.detach(), qv]) if len(qv) >= 64 else neg_z.detach()
                        q_thr = torch.quantile(q_pool, max(0.5, 1.0 - self.beta))
                        eta_tgt = float((F.softplus((self.margin - (ref_pos - q_thr)) / self.temp) * ref_pw).sum().item() * self.temp)
                        self.eta_cvar.fill_((1.0 - self.eta_lr) * eta + self.eta_lr * eta_tgt)

        if update_queue:
            self._enqueue(self.neg_logits, self.neg_weights, self.neg_ptr, self.neg_filled, z[neg_m], neg_rw)
            self._enqueue(self.pos_logits, self.pos_weights, self.pos_ptr, self.pos_filled, z[pos_m], pos_sw)

        return loss


class SubgroupDROController(nn.Module):
    """T2: Online Mirror-Ascent GroupDRO with clamped simplex bounds [q_floor, q_ceil]."""

    def __init__(
        self,
        num_groups: int = 4,
        eta_q: float = 0.08,
        q_floor: float = 0.12,
        q_ceil: float = 0.45,
        loss_ema: float = 0.90,
    ):
        super().__init__()
        self.num_groups = int(num_groups)
        self.eta_q = float(eta_q)
        self.q_floor = float(q_floor)
        self.q_ceil = float(q_ceil)
        self.loss_ema = float(loss_ema)

        self.register_buffer("q", torch.full((self.num_groups,), 1.0 / self.num_groups, dtype=torch.float32))
        self.register_buffer("r_ema", torch.zeros((self.num_groups,), dtype=torch.float32))
        self.register_buffer("initialized", torch.zeros((self.num_groups,), dtype=torch.bool))

    @staticmethod
    def _project_box_simplex(q: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
        """Project positive weights iteratively onto {q: sum(q)=1, lo <= q_i <= hi}."""
        x = q / q.sum().clamp_min(1e-8)
        for _ in range(12):
            x = torch.clamp(x, min=lo, max=hi)
            s = float(x.sum().item())
            if abs(s - 1.0) < 1e-6:
                break
            free = (x > lo + 1e-6) if s > 1.0 else (x < hi - 1e-6)
            if not free.any():
                x = x / s
                break
            x = x.clone()
            x[free] = x[free] + (1.0 - s) / float(free.sum().item())
        return x / x.sum().clamp_min(1e-8)

    def combine_and_update(self, group_losses: torch.Tensor, group_present: torch.Tensor, update_q: bool = True) -> torch.Tensor:
        if update_q:
            with torch.no_grad():
                for g in range(self.num_groups):
                    if bool(group_present[g].item()):
                        lv = float(group_losses[g].detach().item())
                        if not bool(self.initialized[g].item()):
                            self.r_ema[g] = lv
                            self.initialized[g] = True
                        else:
                            self.r_ema[g] = self.loss_ema * self.r_ema[g] + (1.0 - self.loss_ema) * lv
                if bool(self.initialized.any().item()):
                    r_ref = self.r_ema[self.initialized].mean()
                    adv = (self.r_ema - r_ref).clamp(-1.5, 1.5)
                    q_new = self.q * torch.exp(self.eta_q * adv)
                    q_new = self._project_box_simplex(q_new, self.q_floor, self.q_ceil)
                    self.q.copy_(q_new)
        w = self.q * group_present.float()
        if float(w.sum().item()) <= 1e-8:
            return group_losses.new_zeros(())
        return (group_losses * (w / w.sum())).sum()


class BioGateV14Loss(nn.Module):
    """Unified BioGate V14 training objective with exact independent flags for T1, T2, T3."""

    def __init__(
        self,
        group_priors: torch.Tensor | None = None,
        global_prior: float = 0.0155,
        pos_fraction: float = 0.16,
        use_pdpauc: bool = True,
        use_subgroup_dro: bool = True,
        use_dcpu: bool = True,
        pdpauc_weight: float = 0.25,
        pdpauc_beta: float = 0.02,
        tau_la: float = 0.0,
        eta_q: float = 0.08,
        dro_blend: float = 0.60,
        pi_u_eff: float = 0.008,
        dcpu_gamma: float = 0.15,
        local_weight: float = 0.25,
        mod_aux_weight: float = 0.10,
        inst_weight: float = 0.15,
    ):
        super().__init__()
        self.use_pdpauc = bool(use_pdpauc)
        self.use_subgroup_dro = bool(use_subgroup_dro)
        self.use_dcpu = bool(use_dcpu)
        self.pdpauc_weight = float(pdpauc_weight)
        self.dro_blend = float(dro_blend)
        self.pi_u_eff = float(pi_u_eff) if use_dcpu else 0.0
        self.dcpu_gamma = float(dcpu_gamma)
        self.local_weight = float(local_weight)
        self.mod_aux_weight = float(mod_aux_weight)
        self.inst_weight = float(inst_weight)

        num_groups = 4 if group_priors is None else len(group_priors)
        self.pdpauc = PDpAUCMemoryLoss(beta=pdpauc_beta, margin=1.5, temp=0.5)
        self.dro = SubgroupDROController(
            num_groups=num_groups,
            eta_q=eta_q,
            q_floor=0.12,
            q_ceil=0.45,
        )

    def _dcpu_bce(
        self,
        logits: torch.Tensor,
        y: torch.Tensor,
        pos_w: torch.Tensor,
        neg_rw: torch.Tensor,
    ) -> torch.Tensor:
        """Clean 3:1 precision-focused DC-PU bounded non-negative risk (zero logit distortion!).

        Reduces to exact 0.25 * R_+(1) + 0.75 * R_-(0) when use_dcpu=False.
        """
        pos_m = (y > 0.5) & (pos_w > 0)
        neg_m = (y <= 0.5) & (neg_rw > 0)
        loss = logits.new_zeros(())
        if pos_m.any():
            pw = pos_w[pos_m].float()
            l_p_plus = (F.binary_cross_entropy_with_logits(logits[pos_m].float(), torch.ones_like(pw), reduction="none") * pw).sum() / pw.sum().clamp_min(1e-8)
            loss = loss + 0.25 * l_p_plus
        if neg_m.any():
            rw = neg_rw[neg_m].float()
            r_u_neg = (F.binary_cross_entropy_with_logits(logits[neg_m].float(), torch.zeros_like(rw), reduction="none") * rw).sum() / rw.sum().clamp_min(1e-8)
            if self.use_dcpu and self.pi_u_eff > 0 and pos_m.any():
                pw = pos_w[pos_m].float()
                r_p_minus = (F.binary_cross_entropy_with_logits(logits[pos_m].float(), torch.zeros_like(pw), reduction="none") * pw).sum() / pw.sum().clamp_min(1e-8)
                corr = (r_u_neg - self.pi_u_eff * r_p_minus) / max(1.0 - self.pi_u_eff, 0.5)
                floor = self.dcpu_gamma * r_u_neg
                r_neg = torch.maximum(floor, corr)
            else:
                r_neg = r_u_neg
            loss = loss + 0.75 * r_neg
        return loss

    def _main_loss(
        self,
        logits: torch.Tensor,
        y: torch.Tensor,
        sg: torch.Tensor,
        pos_w: torch.Tensor,
        neg_rw: torch.Tensor,
        update_state: bool = True,
    ) -> torch.Tensor:
        l_pooled = self._dcpu_bce(logits, y, pos_w, neg_rw)
        if not self.use_subgroup_dro:
            return l_pooled
        g_losses = []
        g_present = torch.zeros(self.dro.num_groups, dtype=torch.bool, device=logits.device)
        for g in range(self.dro.num_groups):
            gm = (sg == g)
            if gm.any():
                g_present[g] = True
                g_losses.append(self._dcpu_bce(logits[gm], y[gm], pos_w[gm], neg_rw[gm]))
            else:
                g_losses.append(logits.new_zeros(()))
        l_dro = self.dro.combine_and_update(torch.stack(g_losses), g_present, update_q=update_state)
        return (1.0 - self.dro_blend) * l_pooled + self.dro_blend * l_dro

    def forward(
        self,
        out: dict[str, object],
        y: torch.Tensor,
        sg: torch.Tensor,
        pos_w: torch.Tensor,
        neg_rw: torch.Tensor,
        is_chim: torch.Tensor,
        win_pos_masks: list[torch.Tensor],
        cnts_ref: list[torch.Tensor],
        update_state: bool = True,
    ) -> dict[str, torch.Tensor]:
        z_nn = out["logit"]
        z_loc = out["local_logit"]
        eff_pos_w = pos_w if self.use_subgroup_dro else torch.ones_like(pos_w)
        eff_neg_rw = neg_rw if self.use_dcpu else torch.ones_like(neg_rw)

        l_bag = self._main_loss(z_nn, y, sg, eff_pos_w, eff_neg_rw, update_state=update_state)
        l_loc = self._main_loss(z_loc, y, sg, eff_pos_w, eff_neg_rw, update_state=False)

        total = l_bag + self.local_weight * l_loc

        # T1: Primal-Dual Memory-Bank One-Way pAUC
        l_pdpauc = z_nn.new_zeros(())
        if self.use_pdpauc and self.pdpauc_weight > 0:
            l_pdpauc = self.pdpauc(z_nn, y, eff_pos_w, eff_neg_rw, update_queue=update_state)
            total = total + self.pdpauc_weight * l_pdpauc

        # Auxiliary per-modality heads (keeps mod_disagree meaningful)
        l_mod = z_nn.new_zeros(())
        if self.mod_aux_weight > 0 and "z_mod" in out:
            z_mod = out["z_mod"]
            non_chim = ~is_chim
            if non_chim.any():
                mod_ls = []
                for m_i in range(z_mod.shape[1]):
                    mod_ls.append(self._dcpu_bce(z_mod[non_chim, m_i], y[non_chim], eff_pos_w[non_chim], eff_neg_rw[non_chim]))
                l_mod = torch.stack(mod_ls).mean()
                total = total + self.mod_aux_weight * l_mod

        # Instance-level sparse supervision (anti-dilution on chimeric positives + hard benign windows)
        l_inst = z_nn.new_zeros(())
        if self.inst_weight > 0 and "inst_logits" in out:
            chim_pos = torch.nonzero(is_chim & (y > 0.5), as_tuple=False).squeeze(-1).tolist()
            inst_ls = []
            for s_idx, iz in enumerate(out["inst_logits"]):
                c_k = cnts_ref[s_idx]
                ids = torch.repeat_interleave(torch.arange(len(c_k), device=iz.device), c_k)
                w_pos = win_pos_masks[s_idx]
                neg_wm = (eff_neg_rw[ids] > 0.4) & (~w_pos)
                if neg_wm.any():
                    nz = iz[neg_wm].float()
                    k_h = max(8, min(32, len(nz) // 12))
                    hard_nz = nz.topk(min(len(nz), k_h)).values
                    inst_ls.append(F.binary_cross_entropy_with_logits(hard_nz, torch.zeros_like(hard_nz)))
                if chim_pos:
                    offs = torch.cumsum(torch.cat([torch.zeros(1, device=c_k.device, dtype=torch.long), c_k]), dim=0).tolist()
                    pt = []
                    for pi in chim_pos:
                        a, b = int(offs[pi]), int(offs[pi + 1])
                        pm = w_pos[a:b]
                        if pm.any():
                            pt.append(iz[a:b][pm].float().max())
                    if pt:
                        pt_t = torch.stack(pt)
                        inst_ls.append(F.binary_cross_entropy_with_logits(pt_t, torch.ones_like(pt_t)))
            if inst_ls:
                l_inst = torch.stack(inst_ls).mean()
                total = total + self.inst_weight * l_inst

        return {
            "total": total,
            "bag": l_bag,
            "local": l_loc,
            "pdpauc": l_pdpauc,
            "mod": l_mod,
            "inst": l_inst,
        }
