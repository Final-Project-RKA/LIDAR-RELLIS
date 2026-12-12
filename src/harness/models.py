"""Model zoo for the scenarios. Pure PyTorch (no sparse-conv extension is available for
CUDA 13 / Blackwell on molab), so the spatial LiDAR encoder is a multi-scale kNN point U-Net.

    S1, S2  PointMLPNet (per point)                  -> src.model.PointMLPNet
    S3      PointUNet  (LiDAR, multi-scale kNN)       -> z_L
    S4      CameraMLP  (frozen ResNet-34 features)    -> z_C
    S5, S6  GatedFusion(PointUNet, CameraMLP, gate)   -> z_L, z_C, z_F
    S7      SalsaNext  (range image, Cortinhal et al. 2020)
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from ..model import PointMLPNet  # noqa: F401  (re-exported for S1/S2)

N_CLASSES = 14


# ---------------------------------------------------------------------------
# geometry helpers (batched by a contiguous `batch` vector)
# ---------------------------------------------------------------------------
def _segments(batch: torch.Tensor):
    counts = torch.bincount(batch)
    ends = torch.cumsum(counts, 0).tolist()
    starts = [0] + ends[:-1]
    return [(s, e) for s, e in zip(starts, ends) if e > s]


def knn(xyz: torch.Tensor, batch: torch.Tensor, k: int, chunk: int = 8192) -> torch.Tensor:
    """Indices (N, k) of the k nearest points within the same frame (self included)."""
    out = torch.empty(len(xyz), k, dtype=torch.long, device=xyz.device)
    for s, e in _segments(batch):
        p = xyz[s:e]
        kk = min(k, e - s)
        for i in range(0, e - s, chunk):
            d = torch.cdist(p[i : i + chunk], p)
            idx = d.topk(kk, largest=False).indices + s
            if kk < k:
                idx = torch.cat([idx, idx[:, :1].expand(-1, k - kk)], 1)
            out[s + i : s + i + len(idx)] = idx
    return out


def grid_pool(xyz: torch.Tensor, batch: torch.Tensor, size: float):
    """Voxel-grid clustering: returns (inverse index, pooled xyz, pooled batch)."""
    q = torch.floor(xyz / size).long()
    q = q - q.min(0).values
    key = ((batch.long() * 4096 + q[:, 0]) * 4096 + q[:, 1]) * 4096 + q[:, 2]
    uniq, inv = torch.unique(key, sorted=True, return_inverse=True)
    m = len(uniq)
    cnt = torch.zeros(m, device=xyz.device).index_add_(0, inv, torch.ones_like(inv, dtype=torch.float))
    pxyz = torch.zeros(m, 3, device=xyz.device).index_add_(0, inv, xyz) / cnt[:, None]
    pb = torch.zeros(m, dtype=batch.dtype, device=xyz.device).scatter_(0, inv, batch)
    return inv, pxyz, pb


def pool_max(f: torch.Tensor, inv: torch.Tensor, m: int) -> torch.Tensor:
    out = torch.full((m, f.shape[1]), -1e4, device=f.device, dtype=f.dtype)
    return out.scatter_reduce(0, inv[:, None].expand(-1, f.shape[1]), f, "amax", include_self=True)


class LocalAgg(nn.Module):
    """Residual PointNet++-style aggregation over k neighbours: max_j MLP([f_j - f_i, (p_j - p_i)/s])."""

    def __init__(self, c: int):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(c + 3, c), nn.GELU(), nn.Linear(c, c))
        self.norm = nn.LayerNorm(c)

    def forward(self, f, xyz, nbr, scale):
        rel = (xyz[nbr] - xyz[:, None]) / scale
        h = self.mlp(torch.cat([f[nbr] - f[:, None], rel], -1)).max(1).values
        return F.gelu(self.norm(f + h))


def lin(i, o):
    return nn.Sequential(nn.Linear(i, o), nn.LayerNorm(o), nn.GELU())


class PointUNet(nn.Module):
    """Multi-scale kNN U-Net. Levels: 0.08 m (input voxels), 0.32 m, 1.0 m, 3.0 m."""

    sizes = (0.32, 1.0, 3.0)
    dims = (64, 128, 192, 256)

    def __init__(self, in_dim: int, out_dim: int = 96, k: int = 16, head: bool = True):
        super().__init__()
        d = self.dims
        self.k = k
        self.stem = lin(in_dim, d[0])
        self.enc0 = LocalAgg(d[0])
        self.down = nn.ModuleList([lin(d[i], d[i + 1]) for i in range(3)])
        self.enc = nn.ModuleList([nn.ModuleList([LocalAgg(d[i + 1]), LocalAgg(d[i + 1])]) for i in range(3)])
        self.up = nn.ModuleList([lin(d[i] + d[i + 1], d[i] if i else out_dim) for i in (2, 1, 0)])
        self.dec0 = LocalAgg(out_dim)
        self.head = nn.Linear(out_dim, N_CLASSES) if head else None

    def embed(self, feats, xyz, batch):
        f = self.stem(feats)
        nbr = knn(xyz, batch, self.k)
        f0 = self.enc0(f, xyz, nbr, 0.08 * 4)
        skips, invs = [f0], []
        f, x, b = f0, xyz, batch
        for i, s in enumerate(self.sizes):
            inv, x, b = grid_pool(x, b, s)
            f = self.down[i](pool_max(f, inv, len(x)))
            nb = knn(x, b, self.k)
            for blk in self.enc[i]:
                f = blk(f, x, nb, s * 4)
            invs.append(inv)
            if i < 2:
                skips.append(f)
        for j, i in enumerate((2, 1, 0)):
            f = self.up[j](torch.cat([skips[i], f[invs[i]]], 1))
        return self.dec0(f, xyz, nbr, 0.08 * 4)

    def forward(self, feats, xyz, batch):
        return self.head(self.embed(feats, xyz, batch))


class CameraMLP(nn.Module):
    def __init__(self, in_dim: int = 384, out_dim: int = 96):
        super().__init__()
        self.net = nn.Sequential(lin(in_dim, 192), lin(192, out_dim))

    def forward(self, x):
        return self.net(x)


class GatedFusion(nn.Module):
    """z_F = g * z_L + (1 - g) * W z_C on in-FOV points, z_F = z_L elsewhere."""

    def __init__(self, lidar_in: int, cam_dim: int = 384, d: int = 96):
        super().__init__()
        self.lidar = PointUNet(lidar_in, d, head=False)
        self.cam = CameraMLP(cam_dim, d)
        self.gate = nn.Linear(2 * d, d)
        self.proj = nn.Linear(d, d)
        self.head_L = nn.Linear(d, N_CLASSES)
        self.head_C = nn.Linear(d, N_CLASSES)
        self.head_F = nn.Linear(d, N_CLASSES)

    def forward(self, feats, xyz, batch, cam, fov, mask_L=False, mask_C=False, zL_fill=None, zC_fill=None):
        zL = self.lidar.embed(feats, xyz, batch)
        if mask_L:
            zL = zL_fill.expand_as(zL)
        zC = torch.zeros_like(zL)
        if fov.any():
            zC[fov] = self.cam(cam).to(zC.dtype)
        if mask_C:
            zC = torch.where(fov[:, None], zC_fill.expand_as(zC), zC)
        g = torch.sigmoid(self.gate(torch.cat([zL, zC], 1)))
        zF = torch.where(fov[:, None], g * zL + (1 - g) * self.proj(zC), zL)
        return dict(zL=zL, zC=zC, zF=zF, g=g, L=self.head_L(zL), C=self.head_C(zC), F=self.head_F(zF))


# ---------------------------------------------------------------------------
# SalsaNext (Cortinhal, Tzelepis, Aksoy 2020), range-image segmentation
# ---------------------------------------------------------------------------
def _cbr(i, o, k, d=1):
    return nn.Sequential(nn.Conv2d(i, o, k, padding="same", dilation=d), nn.LeakyReLU(), nn.BatchNorm2d(o))


class ResContextBlock(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.c1 = nn.Sequential(nn.Conv2d(i, o, 1), nn.LeakyReLU())
        self.c2 = _cbr(o, o, 3)
        self.c3 = _cbr(o, o, 3, 2)

    def forward(self, x):
        s = self.c1(x)
        return s + self.c3(self.c2(s))


class ResBlock(nn.Module):
    def __init__(self, i, o, drop=0.2, pool=True):
        super().__init__()
        self.sc = nn.Sequential(nn.Conv2d(i, o, 1), nn.LeakyReLU())
        self.a1, self.a2, self.a3 = _cbr(i, o, 3), _cbr(o, o, 3, 2), _cbr(o, o, 2, 2)
        self.cat = _cbr(3 * o, o, 1)
        self.drop = nn.Dropout2d(drop)
        self.pool = nn.AvgPool2d(3, 2, 1) if pool else None

    def forward(self, x):
        a1 = self.a1(x)
        a2 = self.a2(a1)
        a3 = self.a3(a2)
        r = self.sc(x) + self.cat(torch.cat([a1, a2, a3], 1))
        if self.pool is None:
            return self.drop(r), r
        return self.pool(self.drop(r)), r


class UpBlock(nn.Module):
    def __init__(self, i, skip, o, drop=0.2):
        super().__init__()
        self.ps = nn.PixelShuffle(2)
        c = i // 4 + skip
        self.drop = nn.Dropout2d(drop)
        self.u1, self.u2, self.u3 = _cbr(c, o, 3), _cbr(o, o, 3, 2), _cbr(o, o, 2, 2)
        self.cat = _cbr(3 * o, o, 1)

    def forward(self, x, skip):
        x = torch.cat([self.ps(x), skip], 1)
        x = self.drop(x)
        u1 = self.u1(x)
        u2 = self.u2(u1)
        u3 = self.u3(u2)
        return self.drop(self.cat(torch.cat([u1, u2, u3], 1)))


class SalsaNext(nn.Module):
    def __init__(self, in_ch: int = 5, n_classes: int = N_CLASSES):
        super().__init__()
        self.ctx = nn.Sequential(ResContextBlock(in_ch, 32), ResContextBlock(32, 32), ResContextBlock(32, 32))
        self.r1, self.r2 = ResBlock(32, 64), ResBlock(64, 128)
        self.r3, self.r4 = ResBlock(128, 256), ResBlock(256, 256)
        self.r5 = ResBlock(256, 256, pool=False)
        self.u1, self.u2 = UpBlock(256, 256, 128), UpBlock(128, 256, 128)
        self.u3, self.u4 = UpBlock(128, 128, 64), UpBlock(64, 64, 32)
        self.logits = nn.Conv2d(32, n_classes, 1)

    def embed(self, x):
        x = self.ctx(x)
        d1, s1 = self.r1(x)
        d2, s2 = self.r2(d1)
        d3, s3 = self.r3(d2)
        d4, s4 = self.r4(d3)
        d5, _ = self.r5(d4)
        u = self.u1(d5, s4)
        u = self.u2(u, s3)
        u = self.u3(u, s2)
        return self.u4(u, s1)

    def forward(self, x):
        return self.logits(self.embed(x))


RANGE_H, RANGE_W, FOV_UP, FOV_DOWN = 64, 1024, 15.0, -25.0


def range_index(xyz: torch.Tensor):
    """Pixel (row, col) of every point in a 64 x 1024 spherical image."""
    r = xyz.norm(dim=1).clamp_min(1e-3)
    pitch = torch.asin((xyz[:, 2] / r).clamp(-1, 1))
    yaw = torch.atan2(xyz[:, 1], xyz[:, 0])
    up, down = math.radians(FOV_UP), math.radians(FOV_DOWN)
    row = ((1 - (pitch - down) / (up - down)) * RANGE_H).floor().clamp(0, RANGE_H - 1).long()
    col = (0.5 * (1 - yaw / math.pi) * RANGE_W).floor().clamp(0, RANGE_W - 1).long()
    return row, col, r


def range_images(feats5: torch.Tensor, xyz: torch.Tensor, batch: torch.Tensor, y=None):
    """Scatter points to (B, 5, H, W); nearest point wins. Returns image, labels, pixel index per point."""
    nb = int(batch.max()) + 1
    row, col, r = range_index(xyz)
    pix = (batch * RANGE_H + row) * RANGE_W + col
    order = torch.argsort(r, descending=True)  # far first, near overwrites
    img = torch.zeros(nb * RANGE_H * RANGE_W, feats5.shape[1], device=xyz.device)
    img[pix[order]] = feats5[order]
    img = img.view(nb, RANGE_H, RANGE_W, -1).permute(0, 3, 1, 2).contiguous()
    lab = None
    if y is not None:
        lab = torch.full((nb * RANGE_H * RANGE_W,), -100, dtype=torch.long, device=xyz.device)
        lab[pix[order]] = y[order]
        lab = lab.view(nb, RANGE_H, RANGE_W)
    return img, lab, pix


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
