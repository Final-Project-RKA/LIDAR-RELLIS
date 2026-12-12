"""Cross-scenario analyses built on section 8 outputs (notebook 13, section 7).

Inputs per scenario (all written earlier, nothing is trained here):
  output/<NN_name>/preds/test_pred_s0.npy        seed-0 class per test point (viz.Viz)
  output/<NN_name>/preds/test_cm_fov_post_s*.npy per-frame in-FOV confusions (all seeds)
  output/<NN_name>/viz.json                      section 8 numbers
Shared: data/interim/scn_v1/test.npz, test_pixlabel.npy, test_dboundary.npy.

Majority vote and the oracle are descriptive (they look at test labels / combine test predictions);
they measure complementarity and are never reported as a model result.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram, leaves_list, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr

from . import data as D

OI = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#6B6B6B", "#000000"]
MARK = ["o", "s", "D", "^", "v", "P", "X", "*"]


def _miou(cm):
    tp = np.diag(cm).astype(float)
    den = cm.sum(0) + cm.sum(1) - tp
    present = cm.sum(1) > 0
    return float(np.mean(tp[present] / np.maximum(den[present], 1))) if present.any() else np.nan


def _cm(y, p):
    return np.bincount(y * D.N_CLASSES + p, minlength=D.N_CLASSES**2).reshape(D.N_CLASSES, D.N_CLASSES)


def _kappa(a, b):
    po = np.mean(a == b)
    pa = np.bincount(a, minlength=D.N_CLASSES) / len(a)
    pb = np.bincount(b, minlength=D.N_CLASSES) / len(b)
    pe = float(pa @ pb)
    return (po - pe) / (1 - pe)


def load(root, R, debug=False):
    root = Path(root)
    cache = root / "data/interim" / (D.CACHE_VERSION + ("_debug" if debug else ""))
    z = np.load(cache / "test.npz", allow_pickle=True)
    P = dict(y=z["y"].astype(np.int64), fov=z["X_raw"][:, D.FOV] > 0.5, ptr=z["ptr"],
             seq=np.array([str(k[0]) for k in z["keys"]]), pix=np.load(cache / "test_pixlabel.npy"),
             dbound=np.load(cache / "test_dboundary.npy"), pred={}, viz={}, cm_fov={})
    for i, r in R.items():
        d = r["dir"]
        if (d / "preds/test_pred_s0.npy").exists():
            P["pred"][i] = np.load(d / "preds/test_pred_s0.npy").astype(np.int64)
        if (d / "viz.json").exists():
            P["viz"][i] = json.loads((d / "viz.json").read_text())
        fs = sorted(d.glob("preds/test_cm_fov_post_s*.npy"))
        if fs:
            P["cm_fov"][i] = sum(np.load(f).astype(np.int64) for f in fs)
    return P


# ------------------------------------------------------------------ 7.1 agreement and complementarity
def fig_agreement(P, ref="S3"):
    ids = list(P["pred"])
    m = P["fov"]
    y = P["y"][m]
    preds = {i: P["pred"][i][m] for i in ids}
    K = np.array([[_kappa(preds[a], preds[b]) for b in ids] for a in ids])
    Z = linkage(squareform(1 - K, checks=False), "average")
    order = leaves_list(Z)
    Ko = K[np.ix_(order, order)]
    names = [ids[k] for k in order]

    # complementarity on in-FOV points (all scenarios predict them, including the camera-only S4)
    stack = np.stack([preds[i] for i in ids])  # (n_scn, n)
    votes = np.apply_along_axis(lambda c: np.bincount(c, minlength=D.N_CLASSES), 0, stack)  # (14, n)
    maj = votes.argmax(0)
    any_ok = (stack == y).any(0)
    oracle = np.where(any_ok, y, preds[ref])
    single = {i: _miou(_cm(y, preds[i])) for i in ids}
    best = max(single, key=single.get)
    res = dict(kappa=dict(ids=ids, K=K.tolist()), single_miou_fov=single, best_single=best,
               majority_miou_fov=_miou(_cm(y, maj)), oracle_miou_fov=_miou(_cm(y, oracle)),
               frac_any_correct=float(any_ok.mean()), frac_all_correct=float((stack == y).all(0).mean()),
               frac_none_correct=float((~any_ok).mean()))
    rec = lambda p: np.array([np.mean(p[y == c] == c) if (y == c).sum() >= 50 else np.nan for c in range(D.N_CLASSES)])  # noqa: E731
    r_best, r_maj, r_any = rec(preds[best]), rec(maj), np.array(
        [np.mean(any_ok[y == c]) if (y == c).sum() >= 50 else np.nan for c in range(D.N_CLASSES)])
    cls = [c for c in range(D.N_CLASSES) if np.isfinite(r_best[c])]

    fig = plt.figure(figsize=(13, 4.6), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[0.22, 1], width_ratios=[1, 1.45])
    axd = fig.add_subplot(gs[0, 0])
    dendrogram(Z, ax=axd, labels=ids, color_threshold=0, above_threshold_color=OI[7], no_labels=True)
    axd.set_axis_off()
    axd.set_title("(a) kesepakatan prediksi antar-skenario (κ Cohen, titik in-FOV, seed 0)", loc="left", fontsize=8)
    ax = fig.add_subplot(gs[1, 0])
    ax.imshow(Ko, cmap="viridis", vmin=0, vmax=1, aspect="auto")  # auto: columns line up with the dendrogram
    for a in range(len(names)):
        for b in range(len(names)):
            ax.text(b, a, f"{Ko[a, b]:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if Ko[a, b] < 0.6 else "black")
    ax.set_xticks(range(len(names)), names)
    ax.set_yticks(range(len(names)), names)
    axd.set_xlim(0, 10 * len(names))
    ax2 = fig.add_subplot(gs[:, 1])
    x = np.arange(len(cls))
    ax2.bar(x - 0.27, r_best[cls], 0.27, color=OI[0], label=f"skenario terbaik tunggal ({best})")
    ax2.bar(x, r_maj[cls], 0.27, color=OI[1], hatch="//", edgecolor="white", label="voting mayoritas 8 skenario")
    ax2.bar(x + 0.27, r_any[cls], 0.27, color=OI[2], hatch="..", edgecolor="white", label="≥ 1 skenario benar (oracle)")
    ax2.set_xticks(x, [D.CLASSES[c] for c in cls], rotation=40, ha="right")
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("recall per kelas (in-FOV)")
    ax2.legend(fontsize=7, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.2), frameon=False)
    ax2.set_title(f"(b) komplementaritas: mIoU in-FOV {best} {single[best]:.3f} · voting {res['majority_miou_fov']:.3f} · "
                  f"oracle {res['oracle_miou_fov']:.3f} (deskriptif, bukan hasil model)", loc="left", fontsize=8)
    return fig, res


# ------------------------------------------------------------------ 7.2 frame difficulty
def frame_table(P):
    ptr, n_f = P["ptr"], len(P["ptr"]) - 1
    fid = np.repeat(np.arange(n_f), np.diff(ptr))
    m = P["fov"] & (P["pix"] >= 0)
    agree = np.bincount(fid[m], weights=(P["pix"][m] == P["y"][m]), minlength=n_f) / np.maximum(np.bincount(fid[m], minlength=n_f), 1)
    bnd = np.bincount(fid[P["fov"]], weights=P["dbound"][P["fov"]] < 0.2, minlength=n_f) / np.maximum(
        np.bincount(fid[P["fov"]], minlength=n_f), 1)
    wet = np.isin(P["y"], [D.CLASSES.index(c) for c in ("puddle", "mud", "water") if c in D.CLASSES])
    wet = np.bincount(fid[P["fov"]], weights=wet[P["fov"]], minlength=n_f) / np.maximum(np.bincount(fid[P["fov"]], minlength=n_f), 1)
    M = np.array([[_miou(P["cm_fov"][i][f]) for f in range(n_f)] for i in P["cm_fov"]])
    return dict(ids=list(P["cm_fov"]), M=M, agree=agree, boundary=bnd, wet=wet, seq=P["seq"])


def fig_frame_difficulty(P):
    T = frame_table(P)
    ids, M, seq = T["ids"], T["M"], T["seq"]
    mean = np.nanmean(M, 0)
    fig = plt.figure(figsize=(13, 6.4), layout="constrained")
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05])
    ax = fig.add_subplot(gs[0, :])
    im = ax.imshow(M, aspect="auto", cmap="viridis", vmin=0, vmax=np.nanpercentile(M, 99), interpolation="nearest")
    cut = np.flatnonzero(seq[1:] != seq[:-1]) + 0.5
    for c in cut:
        ax.axvline(c, color="white", lw=1.2)
    starts = np.r_[0, cut + 0.5].astype(int)
    ends = np.r_[cut + 0.5, len(seq)].astype(int)
    for s, e in zip(starts, ends):
        ax.text((s + e) / 2, -0.75, f"sekuens {seq[s]}", ha="center", fontsize=7, va="bottom")
    ax.set_yticks(range(len(ids)), ids)
    ax.set_xlabel("frame uji (urutan waktu dalam sekuens)")
    ax.set_ylim(len(ids) - 0.5, -1.4)
    fig.colorbar(im, ax=ax, fraction=0.02, label="mIoU frame (in-FOV, 3 seed)")
    ax.set_title("(a) kesulitan per frame: frame yang sulit bagi satu skenario umumnya sulit bagi semua", loc="left", fontsize=8)
    rho = spearmanr(M, axis=1, nan_policy="omit").statistic
    rho = np.atleast_2d(rho)
    off = rho[~np.eye(len(ids), dtype=bool)] if rho.shape[0] == len(ids) else np.array([np.nan])
    res = dict(rho_between_scenarios_median=float(np.nanmedian(off)))
    us = list(dict.fromkeys(seq))
    for k, (key, lab) in enumerate((("agree", "kecocokan label LiDAR–piksel pada frame"),
                                    ("boundary", "porsi titik batas (< 0,2 m) pada frame"),
                                    ("wet", "porsi titik puddle/mud/water pada frame"))):
        a = fig.add_subplot(gs[1, k])
        for j, s in enumerate(us):
            mk = seq == s
            a.scatter(T[key][mk], mean[mk], s=9, color=OI[j % len(OI)], marker=MARK[j % len(MARK)], alpha=0.7, label=f"seq {s}")
        r = spearmanr(T[key], mean, nan_policy="omit").statistic
        res[f"rho_{key}"] = float(r)
        a.set_xlabel(lab, fontsize=8)
        a.set_ylabel("mIoU frame, rerata skenario" if k == 0 else "")
        a.set_title(f"({'bcd'[k]}) Spearman ρ = {r:+.2f}", loc="left", fontsize=8)
        a.grid(alpha=0.3)
        if k == 0:
            a.legend(fontsize=6.5, markerscale=1.5, frameon=False)
    res["frames_hardest"] = [int(f) for f in np.argsort(mean)[:5]]
    return fig, res


# ------------------------------------------------------------------ 7.3 section-8 numbers side by side
def fig_viz_summary(P):
    V = P["viz"]
    ids = list(V)
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.9), layout="constrained", gridspec_kw={"width_ratios": [1, 1.3, 1.2, 1]})
    ax = axs[0]
    for j, i in enumerate(ids):
        b = V[i]["boundary"]
        ax.plot([b["miou_boundary"], b["miou_interior"]], [j, j], color=OI[7], lw=1, zorder=1)
        ax.scatter(b["miou_boundary"], j, color=OI[3], marker="o", zorder=2, label="batas < 0,2 m" if j == 0 else None)
        ax.scatter(b["miou_interior"], j, color=OI[0], marker="s", zorder=2, label="interior ≥ 0,8 m" if j == 0 else None)
    ax.set_yticks(range(len(ids)), ids)
    ax.invert_yaxis()
    ax.set_xlabel("mIoU (seed 0, 360°/in-FOV sesuai skenario)")
    ax.legend(fontsize=7, loc="upper right", frameon=False)
    ax.set_title("(a) galat batas vs interior", loc="left", fontsize=8)
    ax.grid(axis="x", alpha=0.3)
    ax = axs[1]
    for j, i in enumerate(ids):
        rows = V[i]["boundary"]["by_distance"]
        ax.plot(range(len(rows)), [r["acc"] for r in rows], marker=MARK[j % len(MARK)], color=OI[j % len(OI)], lw=1.2,
                ms=4, label=i)
    rows = V[ids[0]]["boundary"]["by_distance"]
    ax.set_xticks(range(len(rows)), [f"{r['lo']:g}–{r['hi']:g}" if r["hi"] < 50 else f">{r['lo']:g}" for r in rows],
                  fontsize=7, rotation=30)
    ax.set_xlabel("jarak ke titik kelas lain terdekat (m)")
    ax.set_ylabel("akurasi titik")
    ax.legend(fontsize=6.5, ncol=2, frameon=False)
    ax.set_title("(b) akurasi menurut jarak ke batas kelas", loc="left", fontsize=8)
    ax.grid(alpha=0.3)
    ax = axs[2]
    fl = np.array([V[i]["label_noise"]["overall"]["follows_lidar"] for i in ids])
    fc = np.array([V[i]["label_noise"]["overall"]["follows_camera"] for i in ids])
    ot = np.array([V[i]["label_noise"]["overall"]["other"] for i in ids])
    x = np.arange(len(ids))
    ax.bar(x, fl, color=OI[0], label="= label LiDAR")
    ax.bar(x, fc, bottom=fl, color=OI[1], hatch="//", edgecolor="white", label="= label piksel kamera")
    ax.bar(x, ot, bottom=fl + fc, color="#B3B3B3", label="kelas lain")
    ax.set_xticks(x, ids)
    ax.set_ylim(0, 1)
    ax.set_ylabel("proporsi titik LiDAR ≠ piksel")
    ax.legend(fontsize=7, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.08), frameon=False)
    ax.set_title("(c) label yang diikuti model", loc="left", fontsize=8)
    ax = axs[3]
    au = [V[i]["entropy_auroc_seed"] for i in ids]
    nmi = [V[i]["clustering"]["nmi"][V[i]["clustering"]["ks"].index(14)] for i in ids]
    ax.scatter(au, range(len(ids)), color=OI[2], marker="o", label="AUROC entropi → galat")
    ax.scatter(nmi, range(len(ids)), color=OI[4], marker="D", label="NMI klaster laten (k=14)")
    ax.set_yticks(range(len(ids)), ids)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.axvline(0.5, color=OI[7], ls=":", lw=1)
    ax.legend(fontsize=7, loc="lower left", frameon=False)
    ax.set_title("(d) ketidakpastian dan struktur laten", loc="left", fontsize=8)
    ax.grid(axis="x", alpha=0.3)
    res = {i: dict(miou_boundary=V[i]["boundary"]["miou_boundary"], miou_interior=V[i]["boundary"]["miou_interior"],
                   follows_camera=V[i]["label_noise"]["overall"]["follows_camera"], auroc=V[i]["entropy_auroc_seed"],
                   nmi14=V[i]["clustering"]["nmi"][V[i]["clustering"]["ks"].index(14)]) for i in ids}
    return fig, res
