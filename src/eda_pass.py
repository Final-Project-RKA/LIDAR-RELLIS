"""One full pass over a RELLIS-3D frame for notebook 01_eda.

Lives in src/ only because ProcessPoolExecutor workers must be importable;
the notebook owns every interpretation of these numbers.
"""

from __future__ import annotations

import numpy as np

from . import rellis

NC = len(rellis.CLASS_NAMES)  # 15 incl. void (0)

# fixed histogram bins so per-frame results can be summed
BINS = dict(
    x=np.linspace(-60, 60, 121),
    y=np.linspace(-60, 60, 121),
    z=np.linspace(-5, 10, 76),
    intensity=np.linspace(0, 256, 65),
    range=np.linspace(0, 100, 101),
    elevation=np.linspace(-30, 20, 51),
    r=np.linspace(0, 1, 33),
    g=np.linspace(0, 1, 33),
    b=np.linspace(0, 1, 33),
    hue=np.linspace(0, 360, 37),
    sat=np.linspace(0, 1, 33),
    val=np.linspace(0, 1, 33),
    z_rel_local=np.linspace(0, 5, 51),
    z_std_local=np.linspace(0, 2, 41),
    log_density_local=np.linspace(0, 8, 41),
)
RANGE_EDGES = np.array([0, 1, 2, 3, 5, 7.5, 10, 15, 20, 30, 40, 50, 75, np.inf])
BEV_RES, BEV_HALF = 1.0, 50.0
BEV_N = int(2 * BEV_HALF / BEV_RES)
SAMPLE_COLS = [
    "x", "y", "z", "intensity", "range", "sin_az", "cos_az", "elevation",
    "z_rel_local", "z_std_local", "log_density_local", "r", "g", "b", "in_fov", "cls",
]

_CALIB: dict = {}


def cam_from_vel(calib: dict) -> np.ndarray:
    """Convention verified against image labels in 01_eda [6.1]: transforms.yaml stores os1<-cam."""
    return np.linalg.inv(calib["T_cam_stored"]) @ calib["T_vel"]


def _calib(arch, seq):
    if seq not in _CALIB:
        c = rellis.load_calib(arch, seq)
        _CALIB[seq] = (cam_from_vel(c), c["K"])
    return _CALIB[seq]


def _hist_by_class(values, cls, edges):
    """(NC, len(edges)-1) counts; values outside edges are clipped into the end bins."""
    k = len(edges) - 1
    idx = np.clip(np.searchsorted(edges, values, side="right") - 1, 0, k - 1)
    return np.bincount(cls * k + idx, minlength=NC * k).reshape(NC, k).astype(np.int32)


def _rgb_to_hsv(rgb):
    mx, mn = rgb.max(1), rgb.min(1)
    d = mx - mn
    r, g, b = rgb.T
    h = np.zeros(len(rgb))
    nz = d > 1e-9
    i = nz & (mx == r)
    h[i] = ((g - b)[i] / d[i]) % 6
    i = nz & (mx == g) & (mx != r)
    h[i] = (b - r)[i] / d[i] + 2
    i = nz & (mx == b) & (mx != r) & (mx != g)
    h[i] = (r - g)[i] / d[i] + 4
    return h * 60, np.where(mx > 0, d / np.maximum(mx, 1e-9), 0), mx


def local_context(xyz, cell=0.5):
    """z_rel, z_std, log(1+count) per XY grid cell (proposal Table 2)."""
    key = np.floor(xyz[:, :2] / cell).astype(np.int64)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    z = xyz[:, 2]
    zmin = np.full(len(cnt), np.inf)
    np.minimum.at(zmin, inv, z)
    s1 = np.bincount(inv, z, len(cnt))
    s2 = np.bincount(inv, z * z, len(cnt))
    mean = s1 / cnt
    std = np.sqrt(np.maximum(s2 / cnt - mean**2, 0))
    return z - zmin[inv], std[inv], np.log1p(cnt[inv])


def voxel_first(xyz, size):
    """Index of the first point in each voxel, plus per-voxel inverse map."""
    key = np.floor(xyz / size).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return first, inv.ravel()


def frame_pass(arch, key, *, rng_seed=0, n_per_class=30, n_uniform=150, voxel=0.08,
               r_min=1.0, r_max=50.0, max_points=8000, with_image=True):
    seq, frame = key
    rng = np.random.default_rng((rng_seed, int(seq), frame))
    pts = rellis.read_bin(arch.read("vel_bin", seq, frame))
    sem, _ = rellis.read_label(arch.read("vel_label", seq, frame))
    cls_all = rellis.RAW_TO_LEARN[sem].astype(np.int64)
    out: dict = {"seq": seq, "frame": frame}
    s = out["scalars"] = {}
    s["n_raw"] = len(pts)
    fin = np.isfinite(pts).all(1)
    s["n_nonfinite"] = int((~fin).sum())
    unk = cls_all == 255
    s["n_unknown_id"] = int(unk.sum())
    keep = fin & ~unk
    p, c = pts[keep].astype(np.float64), cls_all[keep]
    xyz, inten = p[:, :3], p[:, 3]
    rng_m = np.linalg.norm(xyz, axis=1)
    s["n_zero_range"] = int((rng_m < 1e-3).sum())
    s["n_dup_xyz"] = int(len(xyz) - len(np.unique(np.round(xyz, 4), axis=0)))
    s["intensity_max"] = float(inten.max())
    elev = np.degrees(np.arcsin(np.clip(xyz[:, 2] / np.maximum(rng_m, 1e-6), -1, 1)))

    # raw (pre-filter) distributions per class, void included
    h = out["hist_raw"] = {}
    for name, v in [("x", xyz[:, 0]), ("y", xyz[:, 1]), ("z", xyz[:, 2]), ("intensity", inten),
                    ("range", rng_m), ("elevation", elev)]:
        h[name] = _hist_by_class(v, c, BINS[name])
    rb = np.clip(np.searchsorted(RANGE_EDGES, rng_m, side="right") - 1, 0, len(RANGE_EDGES) - 2)
    out["class_range"] = np.bincount(c * (len(RANGE_EDGES) - 1) + rb,
                                     minlength=NC * (len(RANGE_EDGES) - 1)).reshape(NC, -1).astype(np.int32)
    inb = (np.abs(xyz[:, 0]) < BEV_HALF) & (np.abs(xyz[:, 1]) < BEV_HALF)
    gx = ((xyz[inb, 0] + BEV_HALF) / BEV_RES).astype(np.int64)
    gy = ((xyz[inb, 1] + BEV_HALF) / BEV_RES).astype(np.int64)
    code, cnt = np.unique(c[inb] * BEV_N * BEV_N + gx * BEV_N + gy, return_counts=True)
    out["bev"] = (code.astype(np.int32), cnt.astype(np.int32))

    # preprocessing chain from the proposal: range -> drop void -> voxel -> cap
    cnt_raw = np.bincount(c, minlength=NC)
    m_range = (rng_m >= r_min) & (rng_m <= r_max)
    cnt_range = np.bincount(c[m_range], minlength=NC)
    m_lab = m_range & (c > 0)
    xyz_l, c_l, i_l = xyz[m_lab], c[m_lab], inten[m_lab]
    first, inv = voxel_first(xyz_l, voxel)
    cmin = np.full(len(first), 99)
    cmax = np.full(len(first), -1)
    np.minimum.at(cmin, inv, c_l)
    np.maximum.at(cmax, inv, c_l)
    mixed = cmin != cmax
    vox_cls = c_l[first]
    s["n_range_kept"] = int(m_range.sum())
    s["n_labelled_kept"] = int(m_lab.sum())
    s["n_voxel"] = len(first)
    s["n_voxel_mixed"] = int(mixed.sum())
    s["n_voxel_multi_point"] = int((np.bincount(inv) > 1).sum())
    out["mixed_by_class"] = np.bincount(vox_cls[mixed], minlength=NC).astype(np.int32)
    out["counts"] = np.stack([cnt_raw, cnt_range, np.bincount(vox_cls, minlength=NC)]).astype(np.int32)

    vx, vi, vc = xyz_l[first], i_l[first], vox_cls
    z_rel, z_std, logd = local_context(vx)
    vr = np.linalg.norm(vx, axis=1)
    az = np.arctan2(vx[:, 1], vx[:, 0])
    vel = np.degrees(np.arcsin(np.clip(vx[:, 2] / np.maximum(vr, 1e-6), -1, 1)))
    h2 = out["hist_vox"] = {}
    for name, v in [("z_rel_local", z_rel), ("z_std_local", z_std), ("log_density_local", logd)]:
        h2[name] = _hist_by_class(v, vc, BINS[name])

    rgb = np.zeros((len(vx), 3))
    infov = np.zeros(len(vx), bool)
    if with_image:
        T, K = _calib(arch, seq)
        u, v, _, infov = rellis.project(vx, T, K)
        img = rellis.decode_image(arch.read("images", seq, frame))
        ilab = rellis.decode_label_image(arch.read("image_label", seq, frame))
        ui, vi_ = u[infov].astype(int), v[infov].astype(int)
        rgb[infov] = img[vi_, ui] / 255.0
        pix_cls = ilab[vi_, ui].astype(np.int64)
        pix_cls[pix_cls == 255] = 0
        cc = vc[infov]
        out["agree"] = np.stack([np.bincount(cc, minlength=NC),
                                 np.bincount(cc[pix_cls == cc], minlength=NC)]).astype(np.int32)
        out["confusion_img"] = np.bincount(cc * NC + pix_cls, minlength=NC * NC).reshape(NC, NC).astype(np.int32)
        s["img_mean_r"], s["img_mean_g"], s["img_mean_b"] = (img.reshape(-1, 3).mean(0) / 255).tolist()
        s["img_brightness"] = float(img.mean() / 255)
        s["img_h"], s["img_w"] = img.shape[:2]
        hh, ss, vv = _rgb_to_hsv(rgb[infov])
        h3 = out["hist_rgb"] = {}
        for name, val in [("r", rgb[infov, 0]), ("g", rgb[infov, 1]), ("b", rgb[infov, 2]),
                          ("hue", hh), ("sat", ss), ("val", vv)]:
            h3[name] = _hist_by_class(val, cc, BINS[name])
        out["counts_fov"] = np.bincount(cc, minlength=NC).astype(np.int32)
    s["n_infov"] = int(infov.sum())
    s["n_after_cap"] = min(len(vx), max_points)

    feats = np.column_stack([vx, vi, vr, np.sin(az), np.cos(az), vel, z_rel, z_std, logd, rgb, infov, vc])
    idx = []
    for k in np.unique(vc):
        w = np.flatnonzero(vc == k)
        idx.append(rng.choice(w, min(n_per_class, len(w)), replace=False))
    bal = np.concatenate(idx) if idx else np.empty(0, int)
    uni = rng.choice(len(vx), min(n_uniform, len(vx)), replace=False)
    out["sample_balanced"] = feats[bal].astype(np.float32)
    out["sample_uniform"] = feats[uni].astype(np.float32)
    return out


def _self_check():
    xyz = np.array([[0.1, 0.1, 0.0], [0.2, 0.2, 1.0], [5.0, 5.0, 2.0]])
    zr, zs, ld = local_context(xyz)
    assert np.allclose(zr, [0, 1, 0]) and np.allclose(zs, [0.5, 0.5, 0]) and np.allclose(ld, np.log1p([2, 2, 1]))
    first, inv = voxel_first(np.array([[0.01, 0, 0], [0.02, 0, 0], [1, 1, 1]]), 0.08)
    assert len(first) == 2 and inv[0] == inv[1]
    h, s_, v_ = _rgb_to_hsv(np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0], [0.5, 0.5, 0.5]]))
    assert np.allclose(h, [0, 120, 240, 0]) and np.allclose(s_, [1, 1, 1, 0])
    hc = _hist_by_class(np.array([-100.0, 0.5, 500]), np.array([1, 1, 2]), np.array([0.0, 1, 2]))
    assert hc[1].tolist() == [2, 0] and hc[2].tolist() == [0, 1]


if __name__ == "__main__":
    _self_check()
    print("eda_pass.py self-check OK")
