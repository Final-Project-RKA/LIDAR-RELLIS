"""PointMLPNet, GPU training loop and segmentation metrics used by notebook/04_modeling.ipynb.

Data stay as whole-split tensors on the GPU (train split is ~1 GB), so an epoch is a
random permutation plus mini-batch slicing; no DataLoader is needed.
"""

from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn

NUM_CLASSES = 14
FOV_COL = 14  # in_fov flag column in the 15-dim E002 feature matrix


class ResBlock(nn.Module):
    def __init__(self, d: int = 128, p: float = 0.15):
        super().__init__()
        self.f = nn.Sequential(
            nn.Linear(d, d), nn.BatchNorm1d(d), nn.GELU(), nn.Dropout(p), nn.Linear(d, d), nn.BatchNorm1d(d)
        )
        self.act = nn.GELU()

    def forward(self, h):
        return self.act(h + self.f(h))


class PointMLPNet(nn.Module):
    """Residual point-wise MLP from the proposal: F -> 128 -> n_blocks x ResBlock -> 14."""

    def __init__(self, in_dim: int, d: int = 128, n_blocks: int = 3, p: float = 0.15, n_classes: int = NUM_CLASSES):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(in_dim, d), nn.BatchNorm1d(d), nn.GELU())
        self.blocks = nn.Sequential(*[ResBlock(d, p) for _ in range(n_blocks)])
        self.head = nn.Linear(d, n_classes)

    def embed(self, x):
        return self.blocks(self.stem(x))

    def forward(self, x):
        return self.head(self.embed(x))


def enet_weights(y: np.ndarray, n_classes: int = NUM_CLASSES, c: float = 1.02) -> np.ndarray:
    """w_c = 1 / ln(c + f_c), f_c = relative class frequency on the training split."""
    f = np.bincount(y, minlength=n_classes) / len(y)
    return (1.0 / np.log(c + f)).astype(np.float32)


def confusion(y_true: np.ndarray, y_pred: np.ndarray, n: int = NUM_CLASSES) -> np.ndarray:
    return np.bincount(y_true.astype(np.int64) * n + y_pred, minlength=n * n).reshape(n, n)


def metrics_from_cm(cm: np.ndarray) -> dict:
    """OA, per-class IoU/P/R/F1, and means over classes present in ground truth (support > 0)."""
    cm = cm.astype(np.float64)
    tp = np.diag(cm)
    support = cm.sum(1)
    pred = cm.sum(0)
    present = support > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = tp / (support + pred - tp)
        prec = tp / pred
        rec = tp / support
        f1 = 2 * prec * rec / (prec + rec)
    iou, prec, rec, f1 = (np.where(present, np.nan_to_num(a), np.nan) for a in (iou, prec, rec, f1))
    w = support / max(support.sum(), 1)
    return dict(
        oa=float(tp.sum() / max(cm.sum(), 1)),
        miou=float(np.nanmean(iou)),
        macro_f1=float(np.nanmean(f1)),
        weighted_f1=float(np.nansum(np.nan_to_num(f1) * w)),
        n_classes=int(present.sum()),
        iou=iou.tolist(), precision=prec.tolist(), recall=rec.tolist(), f1=f1.tolist(),
        support=support.astype(int).tolist(),
    )


@torch.no_grad()
def predict(model: nn.Module, X: torch.Tensor, batch: int = 1 << 18, return_prob: bool = False):
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        logits = model(X[i : i + batch])
        out.append(torch.softmax(logits, 1) if return_prob else logits.argmax(1))
    return torch.cat(out)


def evaluate(model, X: torch.Tensor, y: np.ndarray, fov: np.ndarray) -> dict:
    """Metrics on all points (360°) and on in-FOV points only."""
    pred = predict(model, X).cpu().numpy()
    return {
        "all": metrics_from_cm(confusion(y, pred)),
        "fov": metrics_from_cm(confusion(y[fov], pred[fov])),
    }, pred


def train_model(
    Xtr: torch.Tensor, ytr: torch.Tensor, Xva: torch.Tensor, yva: np.ndarray, *,
    seed: int, class_weights: np.ndarray | None, epochs: int = 30, batch: int = 8192, lr: float = 1e-3,
    weight_decay: float = 1e-4, n_blocks: int = 3, log=print,
):
    """AdamW + cosine annealing; keeps the weights of the epoch with the best val mIoU."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = Xtr.device
    model = PointMLPNet(Xtr.shape[1], n_blocks=n_blocks).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, fused=dev.type == "cuda")
    steps = epochs * ((len(Xtr) + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    w = None if class_weights is None else torch.as_tensor(class_weights, device=dev)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    gen = torch.Generator(device=dev).manual_seed(seed)
    best, best_state, hist = -1.0, None, []
    for ep in range(epochs):
        t0 = time.time()
        model.train()
        perm = torch.randperm(len(Xtr), device=dev, generator=gen)
        tot = torch.zeros((), device=dev)
        for i in range(0, len(perm), batch):
            idx = perm[i : i + batch]
            if len(idx) < 2:  # BatchNorm needs > 1 sample
                continue
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.detach() * len(idx)
        m = metrics_from_cm(confusion(yva, predict(model, Xva).cpu().numpy()))  # val selection uses all points
        hist.append(dict(epoch=ep + 1, train_loss=float(tot) / len(Xtr), val_miou=m["miou"],
                         val_oa=m["oa"], sec=time.time() - t0))
        if m["miou"] > best:
            best = m["miou"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        log(f"seed {seed} ep {ep + 1:02d} loss {hist[-1]['train_loss']:.4f} val mIoU {m['miou']:.4f}")
    model.load_state_dict(best_state)
    return model, hist


def _self_check():
    cm = confusion(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]), n=3)
    m = metrics_from_cm(cm)
    assert m["n_classes"] == 2 and abs(m["oa"] - 0.75) < 1e-9
    assert abs(m["iou"][0] - 0.5) < 1e-9 and abs(m["iou"][1] - 2 / 3) < 1e-9 and np.isnan(m["iou"][2])
    assert abs(m["miou"] - (0.5 + 2 / 3) / 2) < 1e-9
    w = enet_weights(np.array([0, 0, 0, 1]), n_classes=2)
    assert w[1] > w[0]
    net = PointMLPNet(11)
    assert sum(p.numel() for p in net.parameters()) == 104206
    assert sum(p.numel() for p in PointMLPNet(15).parameters()) == 104718
    Xtr = torch.randn(512, 4)
    ytr = (Xtr[:, 0] > 0).long()
    model, hist = train_model(Xtr, ytr, Xtr, ytr.numpy(), seed=0, class_weights=None, epochs=3, batch=64,
                              log=lambda s: None)
    assert hist[-1]["val_oa"] > 0.8, hist[-1]


if __name__ == "__main__":
    _self_check()
    print("model.py self-check OK")
