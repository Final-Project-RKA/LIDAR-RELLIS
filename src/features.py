"""Feature extraction and zero-leakage preprocessing for RELLIS-3D (E002_features).

Implements the Red+Blue Team consensus modifications:
1. Labels mapped to 0..13 (y = learn_id - 1; void dropped).
2. Local context (0.5 m XY grid) computed on full voxelized cloud before any subsampling.
3. Validated calibration inv(T_cam_stored) @ T_vel with Brown-Conrady + r2 < 1.0 guard.
4. Per-frame 2nd-98th percentile RGB exposure normalization to damp cross-sequence color shift.
5. No point cap on val/test (or train by default); if train cap is set, rare+in_fov points are preserved.
6. Train-only z-score scaling: LiDAR features over all train points; RGB features over in_fov==1 train
   points only, with out-of-FOV RGB zeroed AFTER standardization.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import eda_pass, rellis

FEATURE_NAMES = [
    "x", "y", "z", "intensity", "range", "sin_az", "cos_az", "elevation",
    "z_rel_local", "z_std_local", "log_density_local",
    "r_norm", "g_norm", "b_norm", "in_fov",
]
ACTIVE_CLASSES = rellis.CLASS_NAMES[1:]  # 14 classes: grass (0) .. rubble (13)

_CALIB_CACHE: dict[str, tuple[np.ndarray, tuple[float, float, float, float]]] = {}


def _get_calib(arch: rellis.RellisArchive, seq: str):
    if seq not in _CALIB_CACHE:
        c = rellis.load_calib(arch, seq)
        _CALIB_CACHE[seq] = (eda_pass.cam_from_vel(c), c["K"])
    return _CALIB_CACHE[seq]


def normalize_rgb_exposure(img_u8: np.ndarray) -> np.ndarray:
    """Per-frame 2nd-98th percentile stretch per channel -> float32 in [0, 1]."""
    img = img_u8.astype(np.float32) / 255.0
    p_lo, p_hi = np.percentile(img, [2.0, 98.0], axis=(0, 1))
    scale = np.maximum(p_hi - p_lo, 1e-3)
    return np.clip((img - p_lo) / scale, 0.0, 1.0).astype(np.float32)


def extract_frame_features(
    pts: np.ndarray,
    cls_raw: np.ndarray,
    img_u8: np.ndarray | None,
    T_cam_from_vel: np.ndarray,
    K: tuple[float, float, float, float],
    *,
    r_min: float = 1.0,
    r_max: float = 50.0,
    voxel: float = 0.08,
    cell: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Extract raw (unstandardized) 15-dim features and 0..13 labels for one frame."""
    fin = np.isfinite(pts).all(1)
    r_raw = np.linalg.norm(pts[:, :3], axis=1)
    learn = rellis.RAW_TO_LEARN[cls_raw].astype(np.int64)
    keep = fin & (r_raw >= r_min) & (r_raw <= r_max) & (learn > 0) & (learn < 255)

    pts_k = pts[keep]
    y_k = (learn[keep] - 1).astype(np.uint8)  # 0..13

    first, _ = eda_pass.voxel_first(pts_k[:, :3], voxel)
    pts_v = pts_k[first]
    y_v = y_k[first]

    xyz = pts_v[:, :3].astype(np.float32)
    intensity = pts_v[:, 3].astype(np.float32)
    rng = np.linalg.norm(xyz, axis=1).astype(np.float32)
    az = np.arctan2(xyz[:, 1], xyz[:, 0])
    sin_az = np.sin(az).astype(np.float32)
    cos_az = np.cos(az).astype(np.float32)
    xy_r = np.hypot(xyz[:, 0], xyz[:, 1])
    elev = np.degrees(np.arctan2(xyz[:, 2], np.maximum(xy_r, 1e-6))).astype(np.float32)

    z_rel, z_std, log_dens = eda_pass.local_context(xyz, cell=cell)

    u, v, _, in_fov = rellis.project(xyz.astype(np.float64), T_cam_from_vel, K)
    rgb = np.zeros((len(xyz), 3), dtype=np.float32)
    if img_u8 is not None and np.any(in_fov):
        img_norm = normalize_rgb_exposure(img_u8)
        ui = u[in_fov].astype(np.int32)
        vi = v[in_fov].astype(np.int32)
        rgb[in_fov] = img_norm[vi, ui]

    X = np.column_stack([
        xyz[:, 0], xyz[:, 1], xyz[:, 2],
        intensity, rng, sin_az, cos_az, elev,
        z_rel.astype(np.float32), z_std.astype(np.float32), log_dens.astype(np.float32),
        rgb[:, 0], rgb[:, 1], rgb[:, 2],
        in_fov.astype(np.float32),
    ]).astype(np.float32)

    stats = {
        "n_raw": int(len(pts)),
        "n_after_filter": int(len(pts_k)),
        "n_after_voxel": int(len(pts_v)),
        "n_in_fov": int(in_fov.sum()),
    }
    return X, y_v, stats


def _worker_frame(arch: rellis.RellisArchive, item: tuple[str, str, int]):
    split, seq, frame = item
    pts = rellis.read_bin(arch.read("vel_bin", seq, frame))
    sem, _ = rellis.read_label(arch.read("vel_label", seq, frame))
    img_u8 = rellis.decode_image(arch.read("images", seq, frame))
    T_cam, K = _get_calib(arch, seq)
    X, y, stats = extract_frame_features(pts, sem, img_u8, T_cam, K)
    stats.update({"split": split, "seq": seq, "frame": frame})
    return split, X, y, stats


def load_selected_frames(path: str | Path) -> list[tuple[str, str, int]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln or ln.startswith("#"):
                continue
            parts = ln.split()
            rows.append((parts[0], parts[1], int(parts[2])))
    return rows


def fit_scaler(X_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit z-score mean/std on train only (RGB stats computed over in_fov==1 only)."""
    mean = np.zeros(14, dtype=np.float32)
    std = np.ones(14, dtype=np.float32)
    mean[:11] = X_train[:, :11].mean(axis=0)
    std[:11] = np.maximum(X_train[:, :11].std(axis=0), 1e-6)

    fov = X_train[:, 14] > 0.5
    if np.any(fov):
        mean[11:14] = X_train[fov, 11:14].mean(axis=0)
        std[11:14] = np.maximum(X_train[fov, 11:14].std(axis=0), 1e-6)
    return mean, std


def apply_scaler(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Apply z-score and zero-mask out-of-FOV RGB AFTER standardization."""
    Xs = X.copy()
    Xs[:, :11] = (Xs[:, :11] - mean[:11]) / std[:11]
    fov = Xs[:, 14] > 0.5
    Xs[fov, 11:14] = (Xs[fov, 11:14] - mean[11:14]) / std[11:14]
    Xs[~fov, 11:14] = 0.0
    return Xs.astype(np.float32)


def run_preprocessing(
    raw_dir: str | Path,
    selected_path: str | Path,
    out_interim_dir: str | Path,
    out_exp_dir: str | Path,
    *,
    workers: int = 4,
    zips: dict[str, str] | None = None,
) -> dict:
    t0 = time.time()
    if zips is None:
        zips = {
            "vel_bin": "vel_bin.zip",
            "vel_label": "vel_label.zip",
            "images": "images.zip",
            "vel2os1": "vel2os1.zip",
            "transforms": "transforms.zip",
            "camera_info": "camera_info.zip",
        }

    items = load_selected_frames(selected_path)
    by_split_X: dict[str, list[np.ndarray]] = {"train": [], "val": [], "test": []}
    by_split_y: dict[str, list[np.ndarray]] = {"train": [], "val": [], "test": []}
    by_split_ptr: dict[str, list[int]] = {"train": [0], "val": [0], "test": [0]}
    by_split_meta: dict[str, list[dict]] = {"train": [], "val": [], "test": []}

    for split, X, y, stats in rellis.map_frames(
        _worker_frame, items, raw_dir, zips, workers=workers, chunksize=8
    ):
        by_split_X[split].append(X)
        by_split_y[split].append(y)
        by_split_ptr[split].append(by_split_ptr[split][-1] + len(y))
        by_split_meta[split].append(stats)

    X_raw = {s: np.concatenate(by_split_X[s], axis=0) for s in ("train", "val", "test")}
    y_all = {s: np.concatenate(by_split_y[s], axis=0) for s in ("train", "val", "test")}

    mean, std = fit_scaler(X_raw["train"])

    out_interim = Path(out_interim_dir)
    out_interim.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_interim / "scaler.npz",
        mean=mean,
        std=std,
        feature_names=np.array(FEATURE_NAMES),
        class_names=np.array(ACTIVE_CLASSES),
    )

    summary = {"splits": {}, "elapsed_sec": 0.0}
    for s in ("train", "val", "test"):
        Xs = apply_scaler(X_raw[s], mean, std)
        ptr = np.asarray(by_split_ptr[s], dtype=np.int64)
        np.savez(
            out_interim / f"{s}_features.npz",
            X=Xs,
            y=y_all[s],
            frame_ptr=ptr,
        )
        counts = np.bincount(y_all[s], minlength=14).tolist()
        present = [ACTIVE_CLASSES[i] for i, c in enumerate(counts) if c > 0]
        summary["splits"][s] = {
            "frames": len(by_split_meta[s]),
            "points": int(len(y_all[s])),
            "in_fov_points": int((Xs[:, 14] > 0.5).sum()),
            "in_fov_pct": round(float((Xs[:, 14] > 0.5).mean() * 100.0), 2),
            "class_counts": dict(zip(ACTIVE_CLASSES, counts)),
            "present_classes": present,
        }

    summary["elapsed_sec"] = round(time.time() - t0, 2)
    out_exp = Path(out_exp_dir)
    out_exp.mkdir(parents=True, exist_ok=True)
    (out_exp / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_exp / "config.json").write_text(
        json.dumps(
            {
                "exp_id": "E002_features",
                "parent": "E001_eda",
                "r_min": 1.0,
                "r_max": 50.0,
                "voxel": 0.08,
                "local_cell": 0.5,
                "train_cap": None,
                "eval_cap": None,
                "rgb_norm": "per_frame_p2_p98",
                "zscore_fit": "train_only_masked_rgb",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return summary
