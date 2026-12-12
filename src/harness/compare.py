"""Cross-scenario comparison (notebook 13). Reads only what every scenario wrote to
output/<NN_name>/: metrics.json, preds/test_cm_*_post_s*.npy, latent/*.npy."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from . import data as D
from . import evaluate as E

OI = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#6B6B6B", "#000000"]
# published RELLIS-3D LiDAR numbers (Jiang et al., ICRA 2021; Ouster 64-ch, full split) -- context only
PUBLISHED = [("KPConv [Jiang 2021]", 0.1997), ("SalsaNext [Jiang 2021]", 0.4307)]


def load(root, scenarios, debug=False):
    out = {}
    for s in scenarios:
        d = Path(root) / "output" / (s["out"] + ("_smoke" if debug else ""))
        if (d / "metrics.json").exists():
            out[s["id"]] = dict(meta=s, dir=d, m=json.loads((d / "metrics.json").read_text()))
    return out


def scope_of(r):
    return "fov" if r["m"].get("camera") and r["meta"]["model"] == "mlp" else "all"


def fig_overview(R):
    ids = list(R)
    fig, axs = plt.subplots(1, 2, figsize=(11, 0.55 * len(ids) + 1.4), sharey=True)
    for ax, sc, title in ((axs[0], "all", "360° (semua titik)"), (axs[1], "fov", "in-FOV (titik terlihat kamera)")):
        for j, i in enumerate(ids):
            m = R[i]["m"]
            if sc == "all" and scope_of(R[i]) == "fov":
                ax.text(0.5, j, "n/a: model kamera hanya memprediksi titik in-FOV", va="center", ha="center",
                        fontsize=7, color="grey", transform=ax.get_yaxis_transform())
                continue
            a, b = m["test"][sc]["miou"], m["post"]["test"][sc]["miou"]
            ax.errorbar(a[0], j - 0.15, xerr=a[1], fmt="o", color=OI[0], capsize=2, label="tanpa post-proc" if j == 0 else None)
            ax.errorbar(b[0], j + 0.15, xerr=b[1], fmt="D", color=OI[3], capsize=2, label="post-proc terpilih" if j == 0 else None)
        ax.set_title(title, loc="left")
        ax.set_xlabel("mIoU uji (rerata ± SD 3 seed)")
        ax.grid(axis="x", alpha=0.3)
    axs[0].set_yticks(range(len(ids)), [f"{i}: " + textwrap.fill(R[i]['meta']['title'], 34) for i in ids], fontsize=7)
    axs[0].invert_yaxis()
    axs[0].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    return fig


def fig_per_class(R):
    ids = list(R)
    M = np.array([[np.nan if v is None else v for v in R[i]["m"]["post"]["test"]["fov"]["iou_mean"]] for i in ids])
    sup = np.array(next(iter(R.values()))["m"]["post"]["test"]["fov"]["support"])
    fig, ax = plt.subplots(figsize=(10, 0.45 * len(ids) + 1.6))
    im = ax.imshow(M, cmap="viridis", vmin=0, vmax=max(0.01, np.nanmax(M)), aspect="auto")
    for a in range(M.shape[0]):
        for b in range(M.shape[1]):
            if np.isfinite(M[a, b]):
                best = M[a, b] == np.nanmax(M[:, b])
                ax.text(b, a, f"{100 * M[a, b]:.0f}", ha="center", va="center", fontsize=6.5,
                        color="white" if M[a, b] < 0.5 * np.nanmax(M) else "black", fontweight="bold" if best else None)
    ax.set_xticks(range(D.N_CLASSES), [f"{c}\n(n={s})" for c, s in zip(D.CLASSES, sup)], fontsize=6, rotation=45, ha="right")
    ax.set_yticks(range(len(ids)), ids)
    plt.colorbar(im, ax=ax, label="IoU uji in-FOV (setelah post-proc, rerata seed)")
    ax.set_title("IoU per kelas × skenario (angka = IoU %, tebal = terbaik per kelas)", loc="left")
    return fig


def test_blocks(root, debug=False):
    z = np.load(Path(root) / "data/interim" / (D.CACHE_VERSION + ("_debug" if debug else "")) / "test.npz", allow_pickle=True)
    return np.array([str(k[0]) for k in z["keys"]])


def paired_tests(R, ref, scope="all", n_boot=2000, blocks=None, seed=0):
    """Delta mIoU (scenario - ref) on seed-pooled per-frame confusions. Block bootstrap over
    `blocks` (e.g. test sequence of each frame) or frames; two-sided bootstrap p; Holm."""
    cms = {}
    for i, r in R.items():
        if scope == "all" and scope_of(r) == "fov":
            continue
        fs = sorted(r["dir"].glob(f"preds/test_cm_{scope}_post_s*.npy"))
        if fs:
            cms[i] = sum(np.load(f).astype(np.int64) for f in fs)
    if ref not in cms:
        return {}
    n = len(cms[ref])
    units = np.arange(n) if blocks is None else np.asarray(blocks)
    groups = [np.flatnonzero(units == u) for u in np.unique(units)]
    rng = np.random.default_rng(seed)
    picks = [np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))]) for _ in range(n_boot)]
    out = {}
    for i, cm in cms.items():
        if i == ref or len(cm) != n:
            continue
        d = np.array([E.miou_from_cms(cm[p]) - E.miou_from_cms(cms[ref][p]) for p in picks])
        lo, hi = np.percentile(d, [2.5, 97.5])
        out[i] = dict(delta=E.miou_from_cms(cm) - E.miou_from_cms(cms[ref]), lo=float(lo), hi=float(hi),
                      p=float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))))
    order = sorted(out, key=lambda i: out[i]["p"])
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(order) - k) * out[i]["p"]))
        out[i]["p_holm"] = run
    return out


def fig_paired(tests, ref, R, scope, kind="frame"):
    ids = list(tests)
    fig, ax = plt.subplots(figsize=(6.5, 0.45 * len(ids) + 1.4))
    for j, i in enumerate(ids):
        t = tests[i]
        sd = np.hypot(R[i]["m"]["post"]["test"][scope]["miou"][1], R[ref]["m"]["post"]["test"][scope]["miou"][1])
        meaningful = (t["lo"] > 0 or t["hi"] < 0) and abs(t["delta"]) > 2 * sd
        col = OI[2] if meaningful and t["delta"] > 0 else OI[3] if meaningful else OI[7]
        ax.errorbar(t["delta"], j, xerr=[[t["delta"] - t["lo"]], [t["hi"] - t["delta"]]], fmt="o", color=col, capsize=3)
        ax.text(max(t["hi"], t["delta"]) + 0.002, j, f"p_Holm={t['p_holm']:.3f}", va="center", fontsize=6.5)
    ax.axvline(0, color="grey", ls="--")
    ax.set_yticks(range(len(ids)), ids)
    ax.invert_yaxis()
    ax.set_xlabel(f"Δ mIoU uji vs {ref} ({'360°' if scope == 'all' else 'in-FOV'}), CI-95% bootstrap {kind}")
    ax.set_title("Uji berpasangan (hijau/merah = bermakna: CI ∌ 0 dan |Δ| > 2 SD seed)", loc="left", fontsize=8)
    return fig


def fig_pareto(R):
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for j, (i, r) in enumerate(R.items()):
        m = r["m"]
        sc = "fov"
        y = m["post"]["test"][sc]["miou"][0]
        x = m.get("latency_ms") or np.nan
        p = m.get("n_params") or 1e4
        ax.scatter(x, y, s=20 + 300 * np.sqrt(p / 3e6), color=OI[j % len(OI)], edgecolor="black", alpha=0.8)
        ax.annotate(i, (x, y), xytext=(5, 4), textcoords="offset points", fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("latensi inferensi (ms per scan, log)")
    ax.set_ylabel("mIoU uji in-FOV (post-proc)")
    ax.set_title("Akurasi vs biaya (ukuran titik ∝ √parameter)", loc="left")
    return fig


def _final_latent(r):
    d = r["dir"] / "latent"
    for k in ("zF", "zL", "zC", "zX"):
        if (d / f"{k}.npy").exists():
            return np.load(d / f"{k}.npy").astype(np.float32)
    return None


def fig_cka(R):
    from .latent import linear_cka

    Z = {i: _final_latent(r) for i, r in R.items()}
    Z = {i: np.nan_to_num(z) for i, z in Z.items() if z is not None}
    ids = list(Z)
    M = np.array([[linear_cka(Z[a], Z[b]) for b in ids] for a in ids])
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    im = ax.imshow(M, vmin=0, vmax=1, cmap="viridis")
    for a in range(len(ids)):
        for b in range(len(ids)):
            ax.text(b, a, f"{M[a, b]:.2f}", ha="center", va="center", fontsize=6.5, color="white" if M[a, b] < 0.6 else "black")
    ax.set_xticks(range(len(ids)), ids)
    ax.set_yticks(range(len(ids)), ids)
    plt.colorbar(im, ax=ax, label="CKA linear")
    ax.set_title("Kemiripan representasi akhir antar-skenario\n(titik uji yang sama)", loc="left", fontsize=8)
    return fig, M, ids


def fig_latent_summary(R):
    rows = []
    for i, r in R.items():
        for k, v in r["m"].get("latent", {}).items():
            if isinstance(v, dict) and "knn_purity_mean" in v:
                rows.append((f"{i}:{k}", v))
    mets = [("knn_purity_mean", "kNN purity"), ("linear_probe_bal_acc", "probe linear"), ("gmm_nmi", "NMI GMM"),
            ("seq_probe_bal_acc", "probe sekuens (↓ lebih baik)")]
    fig, axs = plt.subplots(1, len(mets), figsize=(12, 0.32 * len(rows) + 1.6), sharey=True)
    for ax, (k, lab) in zip(axs, mets):
        ax.barh(range(len(rows)), [r[1].get(k) or 0 for r in rows], color=[OI[3] if "zF" in r[0] else OI[0] for r in rows])
        ax.set_title(lab, loc="left", fontsize=8)
    axs[0].set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=7)
    axs[0].invert_yaxis()
    fig.tight_layout()
    return fig


def fig_xai_agreement(R):
    groups = ["posisi xyz", "intensitas", "range", "sudut", "konteks lokal", "warna RGB", "in_fov", "kamera (ResNet)",
              "kamera layer2", "kamera layer3"]
    ids, M = [], []
    for i, r in R.items():
        g = r["m"].get("xai", {}).get("attribution_global")
        if g:
            ids.append(i)
            M.append([g.get(k, np.nan) for k in groups])
    if not ids:
        return None
    M = np.array(M, dtype=float)
    fig, axs = plt.subplots(1, 2, figsize=(11, 0.4 * len(ids) + 1.8), gridspec_kw=dict(width_ratios=[1.4, 1]))
    left = np.zeros(len(ids))
    cm = mpl.colormaps["tab10"]
    for k, g in enumerate(groups):
        v = np.nan_to_num(M[:, k])
        axs[0].barh(range(len(ids)), v, left=left, color=cm(k), label=g)
        left += v
    axs[0].set_yticks(range(len(ids)), ids)
    axs[0].invert_yaxis()
    axs[0].set_xlabel("porsi atribusi global")
    axs[0].legend(fontsize=6, ncol=5, bbox_to_anchor=(0, 1.02), loc="lower left")
    sh = {i: r["m"]["xai"]["modality_shapley"] for i, r in R.items() if "modality_shapley" in r["m"].get("xai", {})}
    if sh:
        x = np.arange(len(sh))
        axs[1].bar(x - 0.2, [v["phi_L"] for v in sh.values()], 0.4, color=OI[0], label="φ LiDAR")
        axs[1].bar(x + 0.2, [v["phi_C"] for v in sh.values()], 0.4, color=OI[1], label="φ kamera")
        axs[1].set_xticks(x, list(sh))
        axs[1].set_ylabel("Shapley (mIoU in-FOV)")
        axs[1].legend(fontsize=7)
        axs[1].set_title("Kontribusi modalitas pada model fusi", loc="left")
    else:
        axs[1].axis("off")
    fig.tight_layout()
    return fig


def fig_sota(R):
    fig, ax = plt.subplots(figsize=(7, 0.35 * (len(R) + 3) + 1.2))
    labels, y = [], 0
    for n, v in PUBLISHED:
        ax.barh(y, 100 * v, color="white", edgecolor="grey", hatch="////")
        ax.text(100 * v + 0.5, y, f"{100 * v:.1f}", va="center", fontsize=7)
        labels.append(n)
        y += 1
    for i, r in R.items():
        if scope_of(r) == "fov":
            continue
        m = r["m"]["post"]["test"]["all"]["miou"]
        ax.barh(y, 100 * m[0], xerr=100 * m[1], color=OI[1], edgecolor="black", lw=0.3)
        ax.text(100 * (m[0] + m[1]) + 0.8, y, f"{100 * m[0]:.1f}", va="center", fontsize=7)
        labels.append(f"{i} (kami)")
        y += 1
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    ax.invert_yaxis()
    ax.axhline(len(PUBLISHED) - 0.5, color="grey", ls=":")
    ax.set_xlabel("mIoU uji 360° (%) — bukan perbandingan setara: sensor (Ouster 64 vs Velodyne 32) dan split berbeda")
    ax.set_title("Posisi terhadap angka yang dipublikasikan", loc="left")
    return fig
