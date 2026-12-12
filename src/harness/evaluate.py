"""Evaluation and post-processing shared by every scenario."""

from __future__ import annotations

import numpy as np
import torch

from .. import model as base
from . import data as D


def metrics(y, pred, fov=None):
    out = {"all": base.metrics_from_cm(base.confusion(y, pred))}
    if fov is not None:
        out["fov"] = base.metrics_from_cm(base.confusion(y[fov], pred[fov]))
    for k in list(out):
        iou = np.array(out[k]["iou"], dtype=float)
        out[k]["miou13"] = float(np.nanmean(np.delete(iou, D.PERSON)))
    return out


def frame_confusions(sp: D.Split, pred: np.ndarray, fov_only=False) -> np.ndarray:
    cms = np.zeros((sp.n_frames, D.N_CLASSES, D.N_CLASSES), np.int32)
    fov = sp.fov
    for i in range(sp.n_frames):
        sl = sp.frame(i)
        m = fov[sl] if fov_only else slice(None)
        cms[i] = base.confusion(sp.y[sl][m], pred[sl][m])
    return cms


def miou_from_cms(cms: np.ndarray) -> float:
    return base.metrics_from_cm(cms.sum(0))["miou"]


def paired_bootstrap(cm_a, cm_b, n_boot=2000, seed=0, blocks=None):
    """Delta mIoU (b - a) with a frame-level (or block-level) bootstrap CI."""
    rng = np.random.default_rng(seed)
    units = np.arange(len(cm_a)) if blocks is None else blocks
    uniq = np.unique(units)
    groups = [np.flatnonzero(units == u) for u in uniq]
    deltas = []
    for _ in range(n_boot):
        pick = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        deltas.append(miou_from_cms(cm_b[pick]) - miou_from_cms(cm_a[pick]))
    d = miou_from_cms(cm_b) - miou_from_cms(cm_a)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return dict(delta=float(d), lo=float(lo), hi=float(hi))


# ---------------------------------------------------------------------------
# post-processing
# ---------------------------------------------------------------------------
def fit_temperature(probs, y, max_n=1_000_000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(y), min(max_n, len(y)), replace=False)
    logp = torch.log(torch.as_tensor(probs[idx]).clamp_min(1e-8)).cuda()
    yt = torch.as_tensor(y[idx]).cuda()
    t = torch.zeros(1, device="cuda", requires_grad=True)
    opt = torch.optim.LBFGS([t], lr=0.1, max_iter=100)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(logp / t.exp(), yt)
        loss.backward()
        return loss

    opt.step(closure)
    return float(t.exp())


def apply_temperature(probs, T):
    lp = np.log(np.clip(probs, 1e-8, None)) / T
    lp -= lp.max(1, keepdims=True)
    p = np.exp(lp)
    return (p / p.sum(1, keepdims=True)).astype(np.float32)


@torch.no_grad()
def knn_vote(sp: D.Split, probs: np.ndarray, k: int = 7, radius: float = 1.0) -> np.ndarray:
    """Average class probabilities over the k nearest neighbours (within radius) in 3D, per frame."""
    out = np.empty_like(probs)
    for i in range(sp.n_frames):
        sl = sp.frame(i)
        xyz = torch.as_tensor(sp.X_raw[sl, :3], device="cuda")
        p = torch.as_tensor(probs[sl], device="cuda")
        acc = torch.zeros_like(p)
        for j in range(0, len(xyz), 8192):
            d = torch.cdist(xyz[j : j + 8192], xyz)
            dist, nb = d.topk(min(k, len(xyz)), largest=False)
            w = (dist <= radius).float()
            acc[j : j + 8192] = (p[nb] * w[..., None]).sum(1) / w.sum(1, keepdim=True).clamp_min(1)
        out[sl] = acc.cpu().numpy()
    return out


def ece(probs, y, n_bins=15):
    conf = probs.max(1)
    acc = probs.argmax(1) == y
    bins = np.linspace(0, 1, n_bins + 1)
    e, rows = 0.0, []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
            rows.append((float(conf[m].mean()), float(acc[m].mean()), int(m.sum())))
    return float(e), rows
