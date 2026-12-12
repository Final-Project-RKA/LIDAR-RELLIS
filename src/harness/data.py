"""Data stage shared by all scenarios.

`prepare()` rebuilds the E002 point set (same frames, same filters, same voxel, same
train-only scaler) and additionally keeps the raw xyz and the projected pixel (u, v) of
every point, which spatial and camera models need. The cache is built once and reused by
every scenario, so all scenarios see exactly the same points and labels.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .. import features, rellis

CLASSES = features.ACTIVE_CLASSES
N_CLASSES = len(CLASSES)
FEATS = features.FEATURE_NAMES
LIDAR_COLS = list(range(11))
ALL_COLS = list(range(15))
FOV = 14
PERSON = CLASSES.index("person")
COLORS = rellis.CLASS_COLORS[1:]
ZIPS = dict(
    vel_bin="vel_bin.zip", vel_label="vel_label.zip", images="images.zip",
    image_label="image_label_id.zip", vel2os1="vel2os1.zip", transforms="transforms.zip",
    camera_info="camera_info.zip",
)
CACHE_VERSION = "scn_v1"


@dataclass
class Split:
    name: str
    X: np.ndarray  # standardized 15 features (E002 scaler)
    X_raw: np.ndarray  # raw 15 features (x, y, z, intensity, ... unscaled)
    y: np.ndarray  # 0..13
    uv: np.ndarray  # projected pixel coordinates (float32, valid where in_fov)
    ptr: np.ndarray  # frame_ptr, len = n_frames + 1
    keys: list  # (seq, frame) per frame
    seq_of_point: np.ndarray = field(default=None)

    @property
    def fov(self) -> np.ndarray:
        return self.X_raw[:, FOV] > 0.5

    @property
    def n_frames(self) -> int:
        return len(self.ptr) - 1

    def frame(self, i: int) -> slice:
        return slice(int(self.ptr[i]), int(self.ptr[i + 1]))

    def frame_id(self) -> np.ndarray:
        return np.repeat(np.arange(self.n_frames), np.diff(self.ptr))


@dataclass
class Data:
    splits: dict
    mean: np.ndarray
    std: np.ndarray
    root: Path
    cfg: dict

    def __getitem__(self, k) -> Split:
        return self.splits[k]


def _worker(arch, item):
    split, seq, frame = item
    pts = rellis.read_bin(arch.read("vel_bin", seq, frame))
    sem, _ = rellis.read_label(arch.read("vel_label", seq, frame))
    img = rellis.decode_image(arch.read("images", seq, frame))
    T, K = features._get_calib(arch, seq)
    X, y, _ = features.extract_frame_features(pts, sem, img, T, K)
    u, v, _, inf = rellis.project(X[:, :3].astype(np.float64), T, K)
    assert np.array_equal(inf, X[:, FOV] > 0.5)
    uv = np.column_stack([np.where(inf, u, -1), np.where(inf, v, -1)]).astype(np.float32)
    return split, seq, frame, X, y, uv


def prepare(cfg: dict, log=print) -> Data:
    """Build (once) or load the shared point cache. Debug mode keeps a few frames per split."""
    root = Path(cfg["root"])
    cache = root / "data/interim" / CACHE_VERSION
    items = features.load_selected_frames(root / "data/interim/selected_frames.txt")
    if cfg.get("debug"):
        items = [it for s in ("train", "val", "test") for it in [x for x in items if x[0] == s][:: 60]]
        cache = cache.with_name(CACHE_VERSION + "_debug")
    if not (cache / "test.npz").exists():
        t0 = time.time()
        buf = {s: [] for s in ("train", "val", "test")}
        for n, (split, seq, frame, X, y, uv) in enumerate(rellis.map_frames(
            _worker, items, root / "data/raw", ZIPS, workers=cfg.get("workers", 16)
        )):
            buf[split].append((seq, frame, X, y, uv))
            if n % 100 == 0:
                log(f"prepare {n}/{len(items)} frames ({time.time() - t0:.0f}s)")
        cache.mkdir(parents=True, exist_ok=True)
        for s, rows in buf.items():
            rows.sort(key=lambda r: (r[0], r[1]))
            X = np.concatenate([r[2] for r in rows])
            ptr = np.concatenate([[0], np.cumsum([len(r[3]) for r in rows])]).astype(np.int64)
            np.savez(cache / f"{s}.npz", X_raw=X, y=np.concatenate([r[3] for r in rows]),
                     uv=np.concatenate([r[4] for r in rows]), ptr=ptr,
                     keys=np.array([(r[0], r[1]) for r in rows], dtype=object))
        log(f"cache built in {time.time() - t0:.0f}s -> {cache}")
    raw = {s: np.load(cache / f"{s}.npz", allow_pickle=True) for s in ("train", "val", "test")}
    mean, std = features.fit_scaler(raw["train"]["X_raw"])
    splits = {}
    for s, z in raw.items():
        keys = [(str(a), int(b)) for a, b in z["keys"]]
        sp = Split(s, features.apply_scaler(z["X_raw"], mean, std), z["X_raw"], z["y"].astype(np.int64),
                   z["uv"], z["ptr"], keys)
        sp.seq_of_point = np.repeat(np.array([k[0] for k in keys]), np.diff(sp.ptr))
        splits[s] = sp
    return Data(splits, mean, std, root, cfg)


def summary(data: Data) -> dict:
    out = {}
    for s, sp in data.splits.items():
        out[s] = dict(frames=sp.n_frames, points=int(len(sp.y)), in_fov_pct=round(100 * float(sp.fov.mean()), 2),
                      class_counts=np.bincount(sp.y, minlength=N_CLASSES).tolist())
    return out


def rescale(data: Data, X_raw: np.ndarray) -> np.ndarray:
    return features.apply_scaler(X_raw, data.mean, data.std)


def rotate_raw(X_raw: np.ndarray, theta: float, flip: bool) -> np.ndarray:
    """Rigid TTA in the sensor frame: rotation about z (and optional y-flip); recompute xy-derived columns."""
    X = X_raw.copy()
    c, s = np.cos(theta), np.sin(theta)
    x, y = X[:, 0].copy(), X[:, 1].copy()
    X[:, 0], X[:, 1] = c * x - s * y, s * x + c * y
    if flip:
        X[:, 1] = -X[:, 1]
    az = np.arctan2(X[:, 1], X[:, 0])
    X[:, 5], X[:, 6] = np.sin(az), np.cos(az)
    return X


def sample_points(sp: Split, per_class: int, seed: int = 42, fov_only: bool = False) -> np.ndarray:
    """Deterministic stratified point sample shared by every scenario (latent / XAI comparisons)."""
    rng = np.random.default_rng(seed)
    mask = sp.fov if fov_only else np.ones(len(sp.y), bool)
    idx = []
    for c in range(N_CLASSES):
        cand = np.flatnonzero(mask & (sp.y == c))
        if len(cand):
            idx.append(rng.choice(cand, min(per_class, len(cand)), replace=False))
    return np.sort(np.concatenate(idx))


# ---------------------------------------------------------------------------
# Camera features: frozen ImageNet ResNet-34, sampled at each in-FOV point's pixel
# ---------------------------------------------------------------------------
IMG_SCALE = 0.5  # encoder runs on 960 x 600 images
CAM_DIM = 384  # layer2 (128) + layer3 (256)


def _img_worker(arch, key):
    from PIL import Image

    seq, frame = key
    img = Image.open(__import__("io").BytesIO(arch.read("images", seq, frame))).convert("RGB")
    img = img.resize((int(rellis.IMG_W * IMG_SCALE), int(rellis.IMG_H * IMG_SCALE)), Image.BILINEAR)
    return key, features.normalize_rgb_exposure(np.asarray(img)).astype(np.float16)


def load_images(data: Data, keys, workers=8):
    # forkserver: callers usually hold a CUDA context, and forking such a process is unsafe
    return dict(rellis.map_frames(_img_worker, list(keys), data.root / "data/raw", ZIPS, workers=workers,
                                  chunksize=2, ctx="forkserver"))


def camera_encoder(device="cuda"):
    import torch
    import torchvision

    net = torchvision.models.resnet34(weights="IMAGENET1K_V1").eval().to(device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def forward(img_hwc, keep_grad=False):
        x = torch.as_tensor(img_hwc, device=device).float().permute(2, 0, 1)[None]
        x = (x - mean) / std
        x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
        l2 = net.layer2(net.layer1(x))
        l3 = net.layer3(l2)
        return l2, l3

    return net, forward


def sample_feats(l2, l3, uv):
    import torch
    import torch.nn.functional as F

    W, H = rellis.IMG_W, rellis.IMG_H
    g = torch.stack([uv[:, 0] / W * 2 - 1, uv[:, 1] / H * 2 - 1], 1)[None, None]
    f2 = F.grid_sample(l2, g, align_corners=False)[0, :, 0].T
    f3 = F.grid_sample(l3, g, align_corners=False)[0, :, 0].T
    return torch.cat([f2, f3], 1)


def camera_cache(data: Data, log=print, device="cuda") -> dict:
    """Per split: float16 (n_fov, 384) features in the order of the split's in-FOV points."""
    import torch

    cache = data.root / "data/interim" / (CACHE_VERSION + ("_debug" if data.cfg.get("debug") else "")) / "cam"
    out = {}
    if all((cache / f"{s}.npy").exists() for s in data.splits):
        return {s: np.load(cache / f"{s}.npy", mmap_mode="r") for s in data.splits}
    cache.mkdir(parents=True, exist_ok=True)
    _, enc = camera_encoder(device)
    t0 = time.time()
    for s, sp in data.splits.items():
        fov = sp.fov
        feats = np.zeros((int(fov.sum()), CAM_DIM), np.float16)
        pos = np.cumsum(fov) - 1
        for i0 in range(0, sp.n_frames, 64):
            chunk = list(range(i0, min(sp.n_frames, i0 + 64)))
            imgs = load_images(data, [sp.keys[i] for i in chunk])
            for i in chunk:
                sl = sp.frame(i)
                m = fov[sl]
                if not m.any():
                    continue
                with torch.no_grad():
                    l2, l3 = enc(imgs[sp.keys[i]])
                    f = sample_feats(l2, l3, torch.as_tensor(sp.uv[sl][m], device=device))
                feats[pos[sl][m]] = f.half().cpu().numpy()
        np.save(cache / f"{s}.npy", feats)
        out[s] = feats
        log(f"camera features {s}: {feats.shape} ({time.time() - t0:.0f}s)")
    (cache / "meta.json").write_text(json.dumps(dict(encoder="resnet34 IMAGENET1K_V1", scale=IMG_SCALE,
                                                     layers=["layer2", "layer3"], dim=CAM_DIM)))
    return out
