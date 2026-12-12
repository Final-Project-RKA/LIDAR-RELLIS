"""Losses: CE (optionally ENet-weighted), Lovasz-Softmax, and the fusion-consistent multimodal
loss L_FCM = L_seg(F) + l_L L_seg(L) + l_C L_seg^FOV(C) + l_KD KL(sg[p_F] || p_L)^FOV + l_NCE InfoNCE."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def lovasz_grad(gt_sorted):
    gts = gt_sorted.sum()
    inter = gts - gt_sorted.cumsum(0)
    union = gts + (1 - gt_sorted).cumsum(0)
    j = 1.0 - inter / union
    if len(gt_sorted) > 1:
        j[1:] = j[1:] - j[:-1]
    return j


def lovasz_softmax(logits, labels, ignore=-100):
    """Berman et al. 2018, averaged over classes present in the batch."""
    valid = labels != ignore
    if not valid.any():
        return logits.sum() * 0
    p = F.softmax(logits[valid].float(), 1)
    y = labels[valid]
    losses = []
    for c in torch.unique(y):
        fg = (y == c).float()
        err = (fg - p[:, c]).abs()
        err_s, perm = torch.sort(err, descending=True)
        losses.append(torch.dot(err_s, lovasz_grad(fg[perm])))
    return torch.stack(losses).mean()


class SegLoss(nn.Module):
    def __init__(self, weights=None, lovasz=False):
        super().__init__()
        self.register_buffer("w", None if weights is None else torch.as_tensor(weights, dtype=torch.float))
        self.lovasz = lovasz

    def forward(self, logits, y):
        loss = F.cross_entropy(logits.float(), y, weight=self.w, ignore_index=-100)
        if self.lovasz:
            loss = loss + lovasz_softmax(logits, y)
        return loss


def kd_loss(student, teacher, mask, T=2.0):
    if not mask.any():
        return student.sum() * 0
    t = F.softmax(teacher[mask].detach().float() / T, 1)
    s = F.log_softmax(student[mask].float() / T, 1)
    return F.kl_div(s, t, reduction="batchmean") * T * T


def info_nce(zL, zC, mask, y=None, tau=0.1, n=4096):
    """Point-level InfoNCE between z_L and z_C of the same point (in-FOV). With `y`, same-class
    pairs are positives too (supervised contrastive variant)."""
    idx = torch.nonzero(mask).squeeze(1)
    if len(idx) < 8:
        return zL.sum() * 0
    idx = idx[torch.randperm(len(idx), device=idx.device)[:n]]
    a = F.normalize(zL[idx].float(), dim=1)
    b = F.normalize(zC[idx].float(), dim=1)
    logits = a @ b.T / tau
    if y is None:
        return F.cross_entropy(logits, torch.arange(len(idx), device=idx.device))
    pos = (y[idx][:, None] == y[idx][None]).float()
    logp = logits.log_softmax(1)
    return -(logp * pos).sum(1).div(pos.sum(1)).mean()


class FCMLoss(nn.Module):
    """Fusion-consistent multimodal loss. `terms` switches each component (E008 ladder)."""

    def __init__(self, terms: dict, weights=None):
        super().__init__()
        self.t = dict(terms)
        self.seg = SegLoss(weights, lovasz=self.t.get("lovasz", False))
        self.lam = dict(L=self.t.get("lam_L", 0.5), C=self.t.get("lam_C", 0.5), KD=self.t.get("lam_KD", 0.5),
                        NCE=self.t.get("lam_NCE", 0.1))
        self.log_var = nn.Parameter(torch.zeros(5)) if self.t.get("uncert") else None

    def forward(self, out, y, fov):
        parts = {"F": self.seg(out["F"], y)}
        if self.t.get("aux_L"):
            parts["L"] = self.seg(out["L"], y)
        if self.t.get("aux_C") and fov.any():
            parts["C"] = self.seg(out["C"][fov], y[fov])
        if self.t.get("kd"):
            parts["KD"] = kd_loss(out["L"], out["F"], fov)
        if self.t.get("nce"):
            parts["NCE"] = info_nce(out["zL"], out["zC"], fov, y if self.t.get("supcon") else None)
        if self.log_var is None:
            total = parts["F"] + sum(self.lam[k] * v for k, v in parts.items() if k != "F")
        else:
            keys = ["F", "L", "C", "KD", "NCE"]
            total = sum(0.5 * torch.exp(-self.log_var[keys.index(k)]) * v + 0.5 * self.log_var[keys.index(k)]
                        for k, v in parts.items())
        return total, {k: float(v.detach()) for k, v in parts.items()}
