"""Section 8 of every scenario notebook: what the sensors and the model see.

Runs on the saved seed-0 weights of a finished scenario (output/<name>/models), so it never
retrains. Writes figures 8_1..8_8 to output/<name>/figures, numbers to output/<name>/viz.json
(metrics.json is left untouched), and the seed-0 test predictions to
output/<name>/preds/test_pred_s0.npy (+ max-probability and entropy) for the comparison notebook.

Shared, scenario-independent arrays are computed once and cached next to the point cache:
  test_pixlabel.npy   camera pixel label (0..13, -1 = no label / outside FOV) at every test point
  test_dboundary.npy  3D distance (m) from every test point to the nearest point of another class
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from .. import rellis
from . import data as D

OI = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#6B6B6B", "#000000"]
CC = D.COLORS
IMG_DS = 2  # display images at 960 x 600


# ---------------------------------------------------------------------------- shared caches
def _cache_dir(S) -> Path:
    c = Path(S.cfg["root"]) / "data/interim" / (D.CACHE_VERSION + ("_debug" if S.cfg.get("debug") else ""))
    return c


_UV = {}


def _pix_worker(arch, item):
    """Camera pixel label at the projected pixel of every in-FOV point of one test frame.
    item = (seq, frame, cache_npz); the path travels with the item because a forkserver that was
    started earlier in the kernel does not see later environment changes."""
    seq, frame, cache = item
    key = (seq, frame)
    if not _UV:
        z = np.load(cache, allow_pickle=True)
        keys = [(str(a), int(b)) for a, b in z["keys"]]
        _UV.update(uv=z["uv"], ptr=z["ptr"], X=z["X_raw"][:, D.FOV], pos={k: i for i, k in enumerate(keys)})
    i = _UV["pos"][key]
    sl = slice(int(_UV["ptr"][i]), int(_UV["ptr"][i + 1]))
    uv, fov = _UV["uv"][sl], _UV["X"][sl] > 0.5
    lab = rellis.decode_label_image(arch.read("image_label", *key)).astype(np.int16)
    out = np.full(len(uv), -1, np.int8)
    u = np.clip(np.round(uv[fov, 0]).astype(int), 0, lab.shape[1] - 1)
    v = np.clip(np.round(uv[fov, 1]).astype(int), 0, lab.shape[0] - 1)
    li = lab[v, u]
    out[fov] = np.where((li >= 1) & (li <= 14), li - 1, -1)
    return key, out


def pixel_labels(S) -> np.ndarray:
    f = _cache_dir(S) / "test_pixlabel.npy"
    if f.exists():
        return np.load(f)
    st = S.data["test"]
    cache = str(_cache_dir(S) / "test.npz")
    got = dict(rellis.map_frames(_pix_worker, [(k[0], k[1], cache) for k in st.keys], S.data.root / "data/raw",
                                 D.ZIPS, workers=8, chunksize=2, ctx="forkserver"))
    out = np.concatenate([got[k] for k in st.keys])
    np.save(f, out)
    return out


@torch.no_grad()
def boundary_distance(S) -> np.ndarray:
    f = _cache_dir(S) / "test_dboundary.npy"
    if f.exists():
        return np.load(f)
    st = S.data["test"]
    out = np.empty(len(st.y), np.float32)
    for i in range(st.n_frames):
        sl = st.frame(i)
        xyz = torch.as_tensor(st.X_raw[sl, :3], device="cuda")
        y = torch.as_tensor(st.y[sl], device="cuda")
        d = torch.empty(len(y), device="cuda")
        for j in range(0, len(y), 4096):
            dist = torch.cdist(xyz[j : j + 4096], xyz)
            dist[y[j : j + 4096, None] == y[None, :]] = float("inf")
            d[j : j + 4096] = dist.min(1).values
        out[sl] = d.clamp_max(50).cpu().numpy()
    np.save(f, out)
    return out


# ---------------------------------------------------------------------------- helpers
def _miou(cm):
    tp = np.diag(cm).astype(float)
    den = cm.sum(0) + cm.sum(1) - tp
    present = cm.sum(1) > 0
    iou = np.where(den > 0, tp / np.maximum(den, 1), np.nan)
    return float(np.nanmean(iou[present])) if present.any() else np.nan


def _load_model(S, seed=0):
    d = S.out / "models"
    if S.cfg["model"] == "gbdt":
        import xgboost as xgb

        m = xgb.XGBClassifier()
        m.load_model(str(d / f"seed{seed}.json"))
        return m
    m = S.runner.build().to(S.runner.dev)
    m.load_state_dict(torch.load(d / f"seed{seed}.pt", map_location=S.runner.dev))
    return m.eval()


def _bev(ax, xyz, c, s=0.25, title=None, lim=30):
    ax.scatter(xyz[:, 0], xyz[:, 1], c=c, s=s, linewidths=0, rasterized=True)
    ax.plot(0, 0, marker=(3, 0, -90), ms=6, color="black")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, loc="left", fontsize=8)


def _img(ax, img, uv=None, c=None, s=1.2, title=None, alpha=1.0, cmap=None, vmin=None, vmax=None):
    ax.imshow(img)
    if uv is not None:
        ax.scatter(uv[:, 0] / IMG_DS, uv[:, 1] / IMG_DS, c=c, s=s, linewidths=0, alpha=alpha, rasterized=True,
                   cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xlim(0, img.shape[1])
    ax.set_ylim(img.shape[0], 0)
    ax.axis("off")
    if title:
        ax.set_title(title, loc="left", fontsize=8)


def _class_legend(fig, classes, loc="lower center", ncol=None, y=-0.01):
    from matplotlib.patches import Patch

    h = [Patch(facecolor=CC[c], edgecolor="black", lw=0.3, label=D.CLASSES[c]) for c in classes]
    fig.legend(handles=h, loc=loc, ncol=ncol or min(len(h), 14), fontsize=7, bbox_to_anchor=(0.5, y), frameon=False)


def _pca_rgb(Z):
    Z = Z - np.nanmean(Z, 0)
    Z = np.nan_to_num(Z)
    _, _, vt = np.linalg.svd(Z[:: max(1, len(Z) // 20000)], full_matrices=False)
    P = Z @ vt[:3].T
    lo, hi = np.percentile(P, 2, 0), np.percentile(P, 98, 0)
    return np.clip((P - lo) / np.maximum(hi - lo, 1e-9), 0, 1)


def _boot_ci(hits, fid, n_boot=1000, seed=0):
    """95% CI of the pooled proportion mean(hits), resampling whole frames (cluster bootstrap):
    every replicate is sum(hits)/count over the drawn frames, so the pooled estimate sits inside the CI."""
    hits, fid = np.asarray(hits, float), np.asarray(fid)
    if len(hits) == 0:
        return np.nan, np.nan
    _, inv = np.unique(fid, return_inverse=True)
    k = np.bincount(inv, weights=hits)
    n = np.bincount(inv).astype(float)
    if len(n) < 3:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, len(n), (n_boot, len(n)))
    b = k[draw].sum(1) / n[draw].sum(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def pick_frames(st) -> dict:
    """Two test frames chosen from the data alone, so every scenario notebook shows the same frames:
    'beragam' = most classes with >= 200 in-FOV points (ties: more in-FOV points);
    'permukaan basah' = most in-FOV points of puddle + mud + water."""
    fid = st.frame_id()
    fov = st.fov
    n = st.n_frames
    cnt = np.zeros((n, D.N_CLASSES), np.int64)
    np.add.at(cnt, (fid[fov], st.y[fov]), 1)
    nfov = cnt.sum(1)
    div = (cnt >= 200).sum(1) * 1e7 + nfov
    wet = cnt[:, [D.CLASSES.index(c) for c in ("puddle", "mud", "water")]].sum(1)
    a = int(np.argmax(div))
    wet[a] = -1
    return {"beragam": a, "permukaan basah": int(np.argmax(wet))}


# ---------------------------------------------------------------------------- main object
class Viz:
    """One object per notebook; each method returns a figure and records its numbers."""

    def __init__(self, S, seed: int = 0, log=print):
        self.S, self.seed, self.log = S, seed, log
        self.st = S.data["test"]
        self.res = {"seed": seed, "weights": str((S.out / "models").relative_to(Path(S.cfg["root"])))}
        t0 = time.time()
        self.model = _load_model(S, seed)
        self.frames = pick_frames(self.st)
        cms = np.load(S.out / "preds" / f"test_cm_all_s{seed}.npy")
        want = np.unique(np.concatenate([np.arange(self.st.ptr[f], self.st.ptr[f + 1]) for f in self.frames.values()]))
        self.want = want
        self.probs, self.lat = S.runner.predict(self.model, "test", want=want)
        self.pred = self.probs.argmax(1).astype(np.int8)
        p = np.clip(self.probs, 1e-8, 1)
        self.ent = (-(p * np.log(p)).sum(1) / np.log(D.N_CLASSES)).astype(np.float32)
        self.conf = self.probs.max(1)
        if S.cfg.get("camera_only"):
            self.ent[~self.st.fov] = np.nan
        pdir = S.out / "preds"
        np.save(pdir / f"test_pred_s{seed}.npy", self.pred)
        np.save(pdir / f"test_conf_s{seed}.npy", self.conf.astype(np.float16))
        np.save(pdir / f"test_entropy_s{seed}.npy", self.ent.astype(np.float16))
        # sanity: these predictions must reproduce the saved per-frame confusions of this seed
        from .. import model as base

        cm_now = base.confusion(self.st.y, self.pred)
        self.res["reproduces_saved_cm"] = bool(np.array_equal(cm_now, cms.sum(0)))
        self.res["test_miou_seed"] = float(base.metrics_from_cm(cm_now)["miou"])
        self.res["test_miou_saved_seed"] = float(base.metrics_from_cm(cms.sum(0))["miou"])
        valid = self.st.fov if S.cfg.get("camera_only") else np.ones(len(self.st.y), bool)
        self.frame_miou = {}
        for f in self.frames.values():
            sl = self.st.frame(f)
            self.frame_miou[f] = _miou(base.confusion(self.st.y[sl][valid[sl]], self.pred[sl][valid[sl]]))
        self.res["frames"] = {k: dict(index=v, key=list(self.st.keys[v]), miou=self.frame_miou[v])
                              for k, v in self.frames.items()}
        self.pix = pixel_labels(S)
        self.dbd = boundary_distance(S)
        self.imgs = D.load_images(S.data, [self.st.keys[f] for f in self.frames.values()], workers=2)
        arch = rellis.RellisArchive(S.data.root / "data/raw", {"images": D.ZIPS["images"], "image_label": D.ZIPS["image_label"]})
        self.raw = {}
        for f in self.frames.values():
            k = self.st.keys[f]
            im = rellis.decode_image(arch.read("images", *k))[::IMG_DS, ::IMG_DS]
            lab = rellis.decode_label_image(arch.read("image_label", *k))[::IMG_DS, ::IMG_DS]
            self.raw[f] = (im, lab)
        self.log(f"[viz] ready in {time.time() - t0:.0f}s; seed-{seed} test mIoU {self.res['test_miou_seed']:.4f}; "
                 f"reproduces saved confusions: {self.res['reproduces_saved_cm']}")
        self.dump()

    # ------------------------------------------------------------------ io
    def fig(self, fig, name):
        fig.savefig(self.S.out / "figures" / f"{name}.png", bbox_inches="tight", dpi=170)
        return fig

    def dump(self):
        from .stages import _jsonable

        (self.S.out / "viz.json").write_text(json.dumps(_jsonable(self.res), indent=2))

    def _frame(self, f):
        sl = self.st.frame(f)
        return sl, self.st.X_raw[sl, :3], self.st.y[sl], self.pred[sl], self.st.fov[sl], self.st.uv[sl]

    def _lat_of_frame(self, f):
        """Final latent of every point of frame f (rows aligned with the frame slice)."""
        sl = self.st.frame(f)
        key = next((k for k in ("zF", "zL", "zC", "zX") if k in self.lat), None)
        if key is None:
            return None, None
        rows = np.searchsorted(self.want, np.arange(sl.start, sl.stop))
        return self.lat[key][rows], key

    # ------------------------------------------------------------------ 8.1 calibration: images
    def calibration_view(self):
        f = self.frames["beragam"]
        sl, xyz, y, _, fov, uv = self._frame(f)
        raw, lab = self.raw[f]
        img_m = np.clip(np.asarray(self.imgs[self.st.keys[f]], np.float32), 0, 1)
        depth = np.linalg.norm(xyz, axis=1)
        pix = self.pix[sl]
        fig, axs = plt.subplots(2, 2, figsize=(12, 7.6))
        _img(axs[0, 0], raw, title="(a) citra kamera mentah (Basler)")
        _img(axs[0, 1], img_m, uv[fov], c=depth[fov], s=1.5, cmap="viridis",
             title="(b) citra yang dilihat model (eksposur dinormalisasi) + titik LiDAR menurut jarak")
        fig.colorbar(axs[0, 1].collections[0], ax=axs[0, 1], fraction=0.03, pad=0.01, label="jarak (m)")
        lab_rgb = np.ones(lab.shape + (3,))
        okl = (lab >= 1) & (lab <= 14)
        lab_rgb[okl] = CC[lab[okl].astype(int) - 1]
        axs[1, 0].imshow(raw)
        axs[1, 0].imshow(lab_rgb, alpha=0.45)
        axs[1, 0].axis("off")
        axs[1, 0].scatter(uv[fov, 0] / IMG_DS, uv[fov, 1] / IMG_DS, c=CC[y[fov]], s=2.0, linewidths=0.15,
                          edgecolors="black", rasterized=True)
        axs[1, 0].set_title("(c) label piksel kamera (latar) vs label LiDAR (titik)", loc="left", fontsize=8)
        both = fov & (pix >= 0)
        agree = both & (pix == y)
        gray = raw.mean(2, keepdims=True).repeat(3, 2) / 255.0
        _img(axs[1, 1], gray * 0.8 + 0.2)
        axs[1, 1].scatter(uv[agree, 0] / IMG_DS, uv[agree, 1] / IMG_DS, c=OI[2], s=1.5, linewidths=0, rasterized=True, label="label sama")
        dis = both & ~agree
        axs[1, 1].scatter(uv[dis, 0] / IMG_DS, uv[dis, 1] / IMG_DS, c=OI[3], s=2.5, marker="x", linewidths=0.5, rasterized=True, label="label berbeda")
        axs[1, 1].legend(loc="lower right", fontsize=7, markerscale=4)
        axs[1, 1].set_title(f"(d) kecocokan label LiDAR vs piksel pada frame ini: {agree.sum() / max(both.sum(), 1):.1%}", loc="left", fontsize=8)
        _class_legend(fig, sorted(set(np.unique(y[fov])) | set((lab[okl] - 1).astype(int).ravel()[:: 50].tolist())), y=-0.03)
        fig.tight_layout()
        return self.fig(fig, "8_1_calibration_view")

    # ------------------------------------------------------------------ 8.2 calibration: statistics
    def calibration_stats(self):
        st, pix = self.st, self.pix
        both = st.fov & (pix >= 0)
        y, p = st.y[both], pix[both]
        depth = np.linalg.norm(st.X_raw[both, :3], axis=1)
        fid = st.frame_id()[both]
        edges = np.array([0, 5, 10, 15, 20, 30, 50])
        rows = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (depth >= lo) & (depth < hi)
            lo_ci, hi_ci = _boot_ci(y[m] == p[m], fid[m])
            rows.append(dict(lo=float(lo), hi=float(hi), agree=float(np.mean(y[m] == p[m])) if m.any() else np.nan,
                             ci=[lo_ci, hi_ci], n=int(m.sum())))
        C = np.zeros((D.N_CLASSES, D.N_CLASSES))
        np.add.at(C, (y, p), 1)
        per_class = {D.CLASSES[c]: float(C[c, c] / C[c].sum()) for c in range(D.N_CLASSES) if C[c].sum() >= 50}
        self.res["calibration"] = dict(overall_agreement=float(np.mean(y == p)), n_points=int(both.sum()),
                                       by_depth=rows, per_class=per_class)
        fig, axs = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw=dict(width_ratios=[1, 1.35]))
        ax = axs[0]
        x = [(r["lo"] + r["hi"]) / 2 for r in rows]
        a = [r["agree"] for r in rows]
        ax.errorbar(x, a, yerr=np.clip([[r["agree"] - r["ci"][0] for r in rows], [r["ci"][1] - r["agree"] for r in rows]], 0, None),
                    fmt="o-", color=OI[0], capsize=3)
        for xi, r in zip(x, rows):
            ax.annotate(f"n={r['n'] / 1e3:.0f}k", (xi, r["agree"]), textcoords="offset points", xytext=(0, 7),
                        ha="center", fontsize=6.5, color=OI[7])
        ax.axhline(np.mean(y == p), color=OI[7], ls=":", lw=1)
        ax.set_xlabel("jarak titik (m)")
        ax.set_ylabel("kecocokan label LiDAR = label piksel")
        ax.set_ylim(0, 1)
        ax.set_title(f"(a) Kecocokan menurut jarak (seluruh uji, CI-95% bootstrap frame); total {np.mean(y == p):.1%}", loc="left", fontsize=8)
        ax = axs[1]
        keep = [c for c in range(D.N_CLASSES) if C[c].sum() >= 50]
        Cn = C[keep] / C[keep].sum(1, keepdims=True)
        im = ax.imshow(Cn, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for i in range(len(keep)):
            for j in range(D.N_CLASSES):
                if Cn[i, j] >= 0.05:
                    ax.text(j, i, f"{Cn[i, j]:.2f}", ha="center", va="center", fontsize=6,
                            color="white" if Cn[i, j] > 0.6 else "black")
        ax.set_yticks(range(len(keep)), [f"{D.CLASSES[c]} (n={int(C[c].sum())})" for c in keep], fontsize=7)
        ax.set_xticks(range(D.N_CLASSES), D.CLASSES, rotation=45, ha="right", fontsize=7)
        ax.set_ylabel("label LiDAR")
        ax.set_xlabel("label piksel kamera di titik proyeksi")
        plt.colorbar(im, ax=ax, fraction=0.03, label="proporsi baris")
        ax.set_title("(b) Ke mana label LiDAR jatuh di citra (baris = 1)", loc="left", fontsize=8)
        fig.tight_layout()
        self.dump()
        return self.fig(fig, "8_2_calibration_stats")

    # ------------------------------------------------------------------ 8.3 what the model sees
    def model_view(self):
        names = list(self.frames)
        fig, axs = plt.subplots(len(names), 5, figsize=(17, 3.6 * len(names)),
                                gridspec_kw=dict(width_ratios=[1.6, 1.6, 1, 1, 1]))
        shown = set()
        for r, name in enumerate(names):
            f = self.frames[name]
            sl, xyz, y, pr, fov, uv = self._frame(f)
            raw, _ = self.raw[f]
            dim = raw / 255.0 * 0.55 + 0.45
            valid = fov if self.S.cfg.get("camera_only") else np.ones(len(y), bool)
            _img(axs[r, 0], dim, uv[fov], c=CC[y[fov]], s=1.6, title=f"frame {name}: label (in-FOV)")
            _img(axs[r, 1], dim, uv[fov], c=CC[pr[fov]], s=1.6, title="prediksi model (in-FOV)")
            _bev(axs[r, 2], xyz, CC[y], title="label 360° (BEV)")
            if self.S.cfg.get("camera_only"):
                c = np.where(valid[:, None], CC[pr], np.array([[0.85, 0.85, 0.85]]))
                _bev(axs[r, 3], xyz, c, title="prediksi (abu = di luar FOV)")
            else:
                _bev(axs[r, 3], xyz, CC[pr], title="prediksi 360°")
            err = valid & (pr != y)
            c = np.where(err[:, None], np.array([[0.84, 0.37, 0.0]]), np.array([[0.8, 0.8, 0.8]]))
            _bev(axs[r, 4], xyz, c, s=np.where(err, 0.6, 0.2),
                 title=f"salah = oranye (mIoU frame {self.frame_miou[f]:.2f})")
            shown |= set(np.unique(y).tolist()) | set(np.unique(pr[valid]).tolist())
        _class_legend(fig, sorted(shown), y=-0.04)
        fig.suptitle(f"{self.S.cfg['scenario']}: apa yang dilihat model pada dua frame uji yang sama di semua skenario (seed {self.seed})",
                     x=0.01, ha="left", fontsize=9)
        fig.tight_layout()
        return self.fig(fig, "8_3_model_view")

    # ------------------------------------------------------------------ 8.4 uncertainty
    def uncertainty_view(self):
        f = self.frames["beragam"]
        sl, xyz, y, pr, fov, uv = self._frame(f)
        ent = self.ent[sl]
        raw, _ = self.raw[f]
        valid = np.isfinite(self.ent)
        wrong = valid & (self.pred != self.st.y)
        fig, axs = plt.subplots(1, 3, figsize=(15, 3.9), gridspec_kw=dict(width_ratios=[1, 1.6, 1.1]))
        ok = np.isfinite(ent)
        axs[0].scatter(xyz[~ok, 0], xyz[~ok, 1], c="0.85", s=0.2, linewidths=0, rasterized=True)
        sc = axs[0].scatter(xyz[ok, 0], xyz[ok, 1], c=ent[ok], cmap="magma", vmin=0, vmax=1, s=0.3, linewidths=0, rasterized=True)
        _bev(axs[0], np.zeros((0, 3)), [], title="(a) entropi prediksi (BEV)")
        fig.colorbar(sc, ax=axs[0], fraction=0.04, label="entropi ternormalisasi")
        _img(axs[1], raw / 255.0 * 0.5 + 0.5, uv[fov & ok], c=ent[fov & ok], s=1.8, title="(b) entropi di citra",
             cmap="magma", vmin=0, vmax=1)
        bins = np.linspace(0, 1, 41)
        axs[2].hist(self.ent[valid & ~wrong], bins, density=True, color=OI[0], alpha=0.6, label="benar")
        axs[2].hist(self.ent[wrong], bins, density=True, color=OI[3], alpha=0.6, hatch="//", label="salah")
        axs[2].set_xlabel("entropi ternormalisasi")
        axs[2].set_ylabel("densitas")
        axs[2].legend(fontsize=7)
        from sklearn.metrics import roc_auc_score

        auroc = float(roc_auc_score(wrong[valid], self.ent[valid]))
        self.res["entropy_auroc_seed"] = auroc
        axs[2].set_title(f"(c) seluruh uji: entropi titik salah vs benar (AUROC {auroc:.2f})", loc="left", fontsize=8)
        fig.tight_layout()
        self.dump()
        return self.fig(fig, "8_4_uncertainty")

    # ------------------------------------------------------------------ 8.5 inside the model
    def inside_view(self):
        f = self.frames["beragam"]
        sl, xyz, y, pr, fov, uv = self._frame(f)
        raw, _ = self.raw[f]
        Z, key = self._lat_of_frame(f)
        kind = self.S.cfg["model"]
        extra = 2 if kind in ("fusion", "salsanext") else 0
        fig, axs = plt.subplots(1, 2 + extra, figsize=(6.2 * (2 + extra) * 0.85, 4.2),
                                gridspec_kw=dict(width_ratios=[1, 1.6] + [1.6] * extra))
        valid = np.isfinite(Z).all(1) if Z is not None else np.zeros(len(y), bool)
        rgb = np.full((len(y), 3), 0.85)
        if valid.sum() > 10:
            rgb[valid] = _pca_rgb(Z[valid])
        _bev(axs[0], xyz, rgb, s=0.35, title=f"(a) laten {key} → PCA 3 komponen sebagai RGB")
        _img(axs[1], raw / 255.0 * 0.35 + 0.65, uv[fov & valid], c=rgb[fov & valid], s=2.0,
             title="(b) laten yang sama di citra: warna mirip = representasi mirip")
        if kind == "fusion" and "g" in self.lat:
            g = self.lat["g"][np.searchsorted(self.want, np.arange(sl.start, sl.stop))].mean(1)
            m = fov & np.isfinite(g)
            # symmetric range around 0.5 at the 99th percentile of |g - 0.5|, so small preferences stay visible;
            # the colour-bar limits show the actual range (0.5 = no preference)
            half = max(float(np.nanpercentile(np.abs(g[m] - 0.5), 99)), 1e-3)
            _img(axs[2], raw / 255.0 * 0.5 + 0.5, uv[m], c=g[m], s=2.0, cmap="coolwarm", vmin=0.5 - half,
                 vmax=0.5 + half, title="(c) gerbang g: >0,5 condong LiDAR, <0,5 condong kamera")
            fig.colorbar(axs[2].collections[0], ax=axs[2], fraction=0.03,
                         label=f"rerata g (skala ±{half:.3f} di sekitar 0,5)")
            cls = [c for c in np.unique(y[m]) if (y[m] == c).sum() > 50]
            axs[3].boxplot([g[m][y[m] == c] for c in cls], positions=range(len(cls)), showfliers=False,
                           patch_artist=True, boxprops=dict(facecolor=OI[5], alpha=0.6))
            axs[3].set_xticks(range(len(cls)), [D.CLASSES[c] for c in cls])
            axs[3].axhline(0.5, color=OI[7], ls=":")
            axs[3].set_ylabel("rerata g per titik")
            axs[3].tick_params(axis="x", rotation=40)
            axs[3].set_title("(d) gerbang per kelas pada frame ini", loc="left", fontsize=8)
            self.res["gate_frame_mean"] = float(np.nanmean(g[m]))
        if kind == "salsanext":
            R = self.S.runner
            b = R.batch("test", [f])
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                out = R.forward(self.model, b)
            from . import models as M

            X = b["X15"]
            f5 = torch.stack([X[:, 4], X[:, 0], X[:, 1], X[:, 2], X[:, 3]], 1)
            img, lab, _ = M.range_images(f5, b["xyz"], b["batch"], b["y"])
            rng_img = img[0, 0].float().cpu().numpy()
            rng_img[img[0].abs().sum(0).cpu().numpy() == 0] = np.nan
            axs[2].imshow(rng_img, cmap="viridis", aspect="auto", interpolation="nearest")
            axs[2].set_title("(c) masukan SalsaNext: kanal jarak citra range 64×1024", loc="left", fontsize=8)
            axs[2].axis("off")
            pl = out["pix_logits"][0].float().argmax(0).cpu().numpy()
            lb = lab.view(img.shape[0], img.shape[2], img.shape[3])[0].cpu().numpy()
            pim = CC[pl].copy()
            pim[lb < 0] = 1.0
            axs[3].imshow(pim, aspect="auto", interpolation="nearest")
            axs[3].set_title("(d) keluaran per piksel (putih = piksel kosong)", loc="left", fontsize=8)
            axs[3].axis("off")
        fig.tight_layout()
        self.dump()
        return self.fig(fig, "8_5_inside_model")

    # ------------------------------------------------------------------ 8.6 unsupervised clustering
    def clustering(self, k_frame=14):
        from scipy.optimize import linear_sum_assignment
        from sklearn.cluster import KMeans
        from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

        f = self.frames["beragam"]
        sl, xyz, y, pr, fov, uv = self._frame(f)
        Z, key = self._lat_of_frame(f)
        valid = np.isfinite(Z).all(1)
        km = KMeans(k_frame, n_init=4, random_state=0).fit(Z[valid])
        cl = np.full(len(y), -1)
        cl[valid] = km.labels_
        # map each cluster to its majority class colour so the BEV is comparable with the labels
        C = np.zeros((k_frame, D.N_CLASSES))
        np.add.at(C, (cl[valid], y[valid]), 1)
        maj = C.argmax(1)
        col = np.full((len(y), 3), 0.85)
        col[valid] = CC[maj[cl[valid]]]
        purity_frame = float(C.max(1).sum() / C.sum())
        # global: shared latent sample written by the latent stage
        ldir = self.S.out / "latent"
        zf = next((ldir / f"{k}.npy" for k in ("zF", "zL", "zC", "zX") if (ldir / f"{k}.npy").exists()), None)
        Zg = np.load(zf)
        idx = np.load(ldir / "idx.npy")
        yg = self.st.y[idx]
        ok = np.isfinite(Zg).all(1)
        Zg, yg = Zg[ok], yg[ok]
        ks = [4, 6, 8, 10, 14, 20, 28]
        nmi, ari = [], []
        for k in ks:
            lab = KMeans(k, n_init=3, random_state=0).fit_predict(Zg)
            nmi.append(normalized_mutual_info_score(yg, lab))
            ari.append(adjusted_rand_score(yg, lab))
        lab14 = KMeans(14, n_init=4, random_state=0).fit_predict(Zg)
        present = np.unique(yg)
        Cg = np.zeros((14, len(present)))
        np.add.at(Cg, (lab14, np.searchsorted(present, yg)), 1)
        r, c = linear_sum_assignment(-Cg)  # 14 clusters x present classes: best one-to-one match first
        order = list(r[np.argsort(c)]) + [i for i in range(14) if i not in set(r)]
        Cg = Cg[order]
        self.res["clustering"] = dict(latent=zf.stem, frame_k=k_frame, frame_purity=purity_frame,
                                      ks=ks, nmi=nmi, ari=ari)
        fig, axs = plt.subplots(1, 4, figsize=(18, 4.1), gridspec_kw=dict(width_ratios=[1, 1, 1.5, 1.05]))
        _bev(axs[0], xyz, CC[y], title="(a) label (BEV)")
        _bev(axs[1], xyz, col, title=f"(b) k-means k={k_frame} pada laten {key}, warna = kelas mayoritas klaster")
        Cn = Cg / np.maximum(Cg.sum(1, keepdims=True), 1)
        im = axs[2].imshow(Cn, cmap="Greens", vmin=0, vmax=1, aspect="auto")
        axs[2].set_xticks(range(len(present)), [D.CLASSES[i] for i in present], rotation=45, ha="right", fontsize=7)
        axs[2].set_yticks(range(14), [f"klaster {i + 1} (n={int(Cg[i].sum())})" for i in range(14)], fontsize=6.5)
        plt.colorbar(im, ax=axs[2], fraction=0.03, label="proporsi baris")
        axs[2].set_title("(c) sampel bersama (400/kelas, in-FOV): komposisi kelas tiap klaster", loc="left", fontsize=8)
        axs[3].plot(ks, nmi, "o-", color=OI[0], label="NMI")
        axs[3].plot(ks, ari, "s--", color=OI[3], label="ARI")
        axs[3].set_xlabel("jumlah klaster k")
        axs[3].set_ylim(0, 1)
        axs[3].legend(fontsize=7)
        axs[3].set_title("(d) kesesuaian klaster dengan label", loc="left", fontsize=8)
        fig.tight_layout()
        self.dump()
        return self.fig(fig, "8_6_clustering")

    # ------------------------------------------------------------------ 8.7 class boundaries
    def boundary(self):
        st = self.st
        valid = st.fov if self.S.cfg.get("camera_only") else np.ones(len(st.y), bool)
        d = self.dbd
        correct = self.pred == st.y
        fid = st.frame_id()
        edges = np.array([0, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 50])
        rows = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = valid & (d >= lo) & (d < hi)
            ci = _boot_ci(correct[m], fid[m])
            rows.append(dict(lo=float(lo), hi=float(hi), acc=float(correct[m].mean()) if m.any() else np.nan, ci=list(ci),
                             n=int(m.sum())))
        bnd = valid & (d < 0.2)
        inner = valid & (d >= 0.8)
        from .. import model as base

        iou_b = base.metrics_from_cm(base.confusion(st.y[bnd], self.pred[bnd]))
        iou_i = base.metrics_from_cm(base.confusion(st.y[inner], self.pred[inner]))
        self.res["boundary"] = dict(by_distance=rows, frac_boundary=float(bnd[valid].mean()),
                                    miou_boundary=float(iou_b["miou"]), miou_interior=float(iou_i["miou"]))
        fig, axs = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw=dict(width_ratios=[1, 1.3]))
        x = np.arange(len(rows))
        acc = [r["acc"] for r in rows]
        axs[0].errorbar(x, acc, yerr=np.clip([[r["acc"] - r["ci"][0] for r in rows], [r["ci"][1] - r["acc"] for r in rows]], 0, None),
                        fmt="o-", color=OI[0], capsize=3)
        axs[0].set_xticks(x, [f"{r['lo']:g}–{r['hi']:g}" if r["hi"] < 50 else f">{r['lo']:g}" for r in rows], fontsize=7)
        for xi, r in zip(x, rows):
            axs[0].annotate(f"{r['n'] / 1e3:.0f}k", (xi, r["acc"]), textcoords="offset points", xytext=(0, 7), ha="center",
                            fontsize=6.5, color=OI[7])
        axs[0].set_xlabel("jarak ke titik kelas lain terdekat (m)")
        axs[0].set_ylabel("akurasi titik")
        axs[0].set_ylim(0, 1)
        axs[0].set_title("(a) Akurasi menurut jarak ke batas kelas (CI-95% bootstrap frame)", loc="left", fontsize=8)
        ib, ii = np.array(iou_b["iou"], float), np.array(iou_i["iou"], float)
        cls = [c for c in range(D.N_CLASSES) if np.isfinite(ib[c]) and np.isfinite(ii[c])
               and (st.y[bnd] == c).sum() >= 200 and (st.y[inner] == c).sum() >= 200]
        yy = np.arange(len(cls))
        for j, c in enumerate(cls):
            axs[1].plot([ib[c], ii[c]], [j, j], color=OI[7], lw=1)
        axs[1].plot(ib[cls], yy, "o", color=OI[3], label="batas (< 0,2 m)")
        axs[1].plot(ii[cls], yy, "D", color=OI[0], label="interior (≥ 0,8 m)")
        axs[1].set_yticks(yy, [D.CLASSES[c] for c in cls], fontsize=7)
        axs[1].invert_yaxis()
        axs[1].set_xlabel("IoU uji")
        axs[1].legend(fontsize=7, loc="lower right")
        axs[1].set_title(f"(b) IoU per kelas: mIoU batas {iou_b['miou']:.2f} vs interior {iou_i['miou']:.2f}", loc="left", fontsize=8)
        fig.tight_layout()
        self.dump()
        return self.fig(fig, "8_7_boundary")

    # ------------------------------------------------------------------ 8.8 label noise
    def label_noise(self):
        st, pix = self.st, self.pix
        dis = st.fov & (pix >= 0) & (pix != st.y)
        y, p, pr = st.y[dis], pix[dis], self.pred[dis]
        cls = [c for c in range(D.N_CLASSES) if (y == c).sum() >= 300]
        fr = {}
        for c in cls:
            m = y == c
            fr[D.CLASSES[c]] = dict(n=int(m.sum()), follows_lidar=float(np.mean(pr[m] == y[m])),
                                    follows_camera=float(np.mean(pr[m] == p[m])),
                                    other=float(np.mean((pr[m] != y[m]) & (pr[m] != p[m]))))
        tot = dict(n=int(dis.sum()), follows_lidar=float(np.mean(pr == y)), follows_camera=float(np.mean(pr == p)),
                   other=float(np.mean((pr != y) & (pr != p))))
        agree = st.fov & (pix >= 0) & (pix == st.y)
        acc_agree = float(np.mean(self.pred[agree] == st.y[agree]))
        self.res["label_noise"] = dict(overall=tot, per_class=fr, acc_where_labels_agree=acc_agree)
        fig, ax = plt.subplots(figsize=(10, 3.6))
        names = ["SEMUA"] + [D.CLASSES[c] for c in cls]
        vals = [tot] + [fr[n] for n in names[1:]]
        x = np.arange(len(names))
        a = np.array([v["follows_lidar"] for v in vals])
        b = np.array([v["follows_camera"] for v in vals])
        c = np.array([v["other"] for v in vals])
        ax.bar(x, a, color=OI[0], label="prediksi = label LiDAR")
        ax.bar(x, b, bottom=a, color=OI[1], hatch="//", edgecolor="white", label="prediksi = label piksel kamera")
        ax.bar(x, c, bottom=a + b, color=OI[7], alpha=0.5, label="kelas lain")
        for xi, v in zip(x, vals):
            ax.text(xi, 1.01, f"n={v['n'] / 1e3:.0f}k", ha="center", fontsize=6.5)
        ax.set_xticks(x, names, rotation=30, ha="right")
        ax.set_ylim(0, 1.1)
        ax.set_ylabel("proporsi titik")
        ax.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.32))
        ax.set_title(f"Titik in-FOV dengan label LiDAR ≠ label piksel ({dis.sum() / max((st.fov & (pix >= 0)).sum(), 1):.0%}): "
                     f"label mana yang diikuti model? (akurasi di titik yang labelnya cocok: {acc_agree:.2f})", loc="left", fontsize=8)
        fig.tight_layout()
        self.dump()
        return self.fig(fig, "8_8_label_noise")
