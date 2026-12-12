"""Notebook stages. Every scenario notebook calls these in the same order; the only thing
that differs between scenarios is CFG (model + method). All figures go to
output/<NN_name>/figures and all numbers to output/<NN_name>/metrics.json."""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch

from .. import model as base
from . import data as D
from . import evaluate as E
from .train import Runner

OI = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#6B6B6B", "#000000"]
CC = D.COLORS
GROUPS = {
    "posisi xyz": [0, 1, 2], "intensitas": [3], "range": [4], "sudut": [5, 6, 7],
    "konteks lokal": [8, 9, 10], "warna RGB": [11, 12, 13], "in_fov": [14],
}


def style():
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "axes.prop_cycle": mpl.cycler(color=OI), "figure.facecolor": "white",
    })


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


class Scenario:
    def __init__(self, cfg: dict, log=print):
        style()
        self.cfg = cfg
        self.out = Path(cfg["root"]) / "output" / cfg["out_name"]
        (self.out / "figures").mkdir(parents=True, exist_ok=True)
        logf = self.out / "log.txt"

        def _log(msg):
            log(msg)
            with open(logf, "a") as f:
                f.write(time.strftime("%H:%M:%S ") + str(msg) + "\n")

        self.log = _log
        (self.out / "preds").mkdir(exist_ok=True)
        self.res = dict(scenario=cfg["scenario"], title=cfg["title"], model=cfg["model"], method=cfg["method"],
                        use_rgb=bool(cfg.get("use_rgb")), camera=cfg.get("camera", False))
        (self.out / "config.json").write_text(json.dumps(_jsonable(cfg), indent=2))
        self.t0 = time.time()

    # ------------------------------------------------------------------ io
    def fig(self, fig, name):
        fig.savefig(self.out / "figures" / f"{name}.png", bbox_inches="tight")
        return fig

    def dump(self):
        self.res["elapsed_min"] = round((time.time() - self.t0) / 60, 1)
        (self.out / "metrics.json").write_text(json.dumps(_jsonable(self.res), indent=2))

    @property
    def scope(self):
        return "fov" if self.cfg.get("camera_only") else "all"

    # ================================================================== 1. preprocessing
    def prepare(self):
        self.data = D.prepare(self.cfg, self.log)
        self.cams = D.camera_cache(self.data, self.log) if self.cfg.get("camera") else None
        self.runner = Runner(self.data, self.cfg, self.cams, self.log)
        self.res["data"] = D.summary(self.data)
        self.dump()
        return self.res["data"]

    def view_report(self):
        """Preprocessing / data-mining diagnostics of exactly the view this model consumes."""
        d = self.data
        figs = {}
        # 1.1 class distribution in the evaluation scope
        fig, ax = plt.subplots(figsize=(7.2, 2.6))
        w = 0.27
        for j, s in enumerate(("train", "val", "test")):
            sp = d[s]
            m = sp.fov if self.scope == "fov" else np.ones(len(sp.y), bool)
            cnt = np.bincount(sp.y[m], minlength=D.N_CLASSES)
            ax.bar(np.arange(D.N_CLASSES) + (j - 1) * w, np.maximum(cnt, 0.8), w, label=s, color=OI[j],
                   hatch=[None, "///", ".."][j], edgecolor="black", lw=0.3)
        ax.set_yscale("log")
        ax.set_xticks(range(D.N_CLASSES), D.CLASSES, rotation=40, ha="right")
        ax.set_ylabel("jumlah titik (log)")
        ax.set_title(f"Distribusi kelas pada cakupan model ({'in-FOV' if self.scope == 'fov' else '360°'})", loc="left")
        ax.legend(ncol=3)
        figs["1_1_class_distribution"] = self.fig(fig, "1_1_class_distribution")

        # 1.2 what the model sees on one test frame
        figs["1_2_input_view"] = self.fig(self._input_view(), "1_2_input_view")

        # 1.3 separability of the input space: Fisher ratio + Bhattacharyya heatmap
        Xs, ys, names = self._input_matrix("train", per_class=3000)
        fisher = _fisher(Xs, ys)
        bh = _bhattacharyya(Xs, ys)
        fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.6), gridspec_kw=dict(width_ratios=[1, 1.25]))
        o = np.argsort(fisher)[::-1][:20]
        axs[0].barh(np.arange(len(o)), fisher[o], color=OI[0])
        axs[0].set_yticks(range(len(o)), [names[i] for i in o])
        axs[0].invert_yaxis()
        axs[0].set_xlabel("rasio Fisher  σ²antar / σ²dalam")
        axs[0].set_title("Separabilitas per fitur masukan", loc="left")
        im = axs[1].imshow(bh, cmap="viridis")
        axs[1].set_xticks(range(D.N_CLASSES), D.CLASSES, rotation=60, ha="right", fontsize=6)
        axs[1].set_yticks(range(D.N_CLASSES), D.CLASSES, fontsize=6)
        plt.colorbar(im, ax=axs[1], label="jarak Bhattacharyya (makin besar = makin terpisah)")
        axs[1].set_title("Separabilitas antarkelas (Gaussian, PCA-10)", loc="left")
        fig.tight_layout()
        figs["1_3_separability"] = self.fig(fig, "1_3_separability")

        # 1.4 drift of every input feature, train vs val/test (KS statistic)
        from scipy.stats import ks_2samp

        ks = {}
        for s in ("val", "test"):
            Xo, _, _ = self._input_matrix(s, per_class=None, n=200_000)
            Xt, _, _ = self._input_matrix("train", per_class=None, n=200_000)
            ks[s] = [ks_2samp(Xt[:, j], Xo[:, j]).statistic for j in range(Xt.shape[1])]
        fig, ax = plt.subplots(figsize=(7.2, 2.6))
        jj = np.arange(len(names))
        for k, (s, mk) in enumerate((("val", "o"), ("test", "s"))):
            ax.plot(jj, ks[s], mk, color=OI[k], label=f"train vs {s}")
        ax.set_xticks(jj, names, rotation=60, ha="right", fontsize=6)
        ax.set_ylabel("statistik KS")
        ax.set_title("Pergeseran distribusi fitur masukan", loc="left")
        ax.legend()
        figs["1_4_drift"] = self.fig(fig, "1_4_drift")
        self.res["view"] = dict(fisher=dict(zip(names, fisher.round(4))), ks={s: dict(zip(names, np.round(v, 4)))
                                                                                for s, v in ks.items()})
        self.dump()
        return figs

    def _input_matrix(self, split, per_class=None, n=None, seed=0):
        sp = self.data[split]
        rng = np.random.default_rng(seed)
        if self.cfg.get("camera"):
            m = np.flatnonzero(sp.fov)
            cam = np.asarray(self.cams[split])
            if per_class:
                idx = np.concatenate([rng.choice(m[sp.y[m] == c], min(per_class, (sp.y[m] == c).sum()), replace=False)
                                      for c in range(D.N_CLASSES) if (sp.y[m] == c).any()])
            else:
                idx = rng.choice(m, min(n, len(m)), replace=False)
            pos = np.searchsorted(m, idx)
            from sklearn.decomposition import PCA

            Z = PCA(16, random_state=0).fit_transform(cam[pos].astype(np.float32))
            if self.cfg["model"] == "fusion":
                Z = np.concatenate([sp.X[idx][:, D.LIDAR_COLS], Z], 1)
                names = [D.FEATS[c] for c in D.LIDAR_COLS] + [f"cam_pc{i + 1}" for i in range(16)]
            else:
                names = [f"cam_pc{i + 1}" for i in range(16)]
            return Z, sp.y[idx], names
        cols = self.runner.cols
        if per_class:
            idx = D.sample_points(sp, per_class, seed)
        else:
            idx = rng.choice(len(sp.y), min(n, len(sp.y)), replace=False)
        return sp.X[idx][:, cols], sp.y[idx], [D.FEATS[c] for c in cols]

    def _input_view(self):
        sp = self.data["test"]
        i = int(np.argmax([(sp.fov[sp.frame(k)].sum()) for k in range(min(sp.n_frames, 60))]))
        sl = sp.frame(i)
        xyz, y = sp.X_raw[sl, :3], sp.y[sl]
        kind = self.cfg["model"]
        fig, axs = plt.subplots(1, 3, figsize=(10, 3.4))
        axs[0].scatter(xyz[:, 0], xyz[:, 1], s=0.3, c=CC[y], rasterized=True)
        axs[0].set_title(f"label (BEV) · frame {sp.keys[i][0]}/{sp.keys[i][1]}", loc="left")
        axs[0].set_aspect("equal")
        if kind == "salsanext":
            Xr = torch.as_tensor(sp.X_raw[sl], device="cuda")
            b = torch.zeros(len(Xr), dtype=torch.long, device="cuda")
            f5 = torch.stack([Xr[:, 4], Xr[:, 0], Xr[:, 1], Xr[:, 2], Xr[:, 3]], 1)
            from . import models as M

            img, lab, _ = M.range_images(f5, Xr[:, :3], b, torch.as_tensor(y, device="cuda"))
            axs[1].imshow(img[0, 0].cpu().numpy(), aspect="auto", cmap="magma")
            axs[1].set_title("masukan: citra range (kanal jarak)", loc="left")
            lab = lab[0].cpu().numpy()
            rgb = np.where(lab[..., None] >= 0, CC[np.clip(lab, 0, None)], 1.0)
            axs[2].imshow(rgb, aspect="auto")
            axs[2].set_title("label per piksel (putih = kosong)", loc="left")
        elif self.cfg.get("camera"):
            img = D.load_images(self.data, [sp.keys[i]], workers=1)[sp.keys[i]].astype(np.float32)
            m = sp.fov[sl]
            uv = sp.uv[sl][m] * D.IMG_SCALE
            axs[1].imshow(img)
            axs[1].scatter(uv[:, 0], uv[:, 1], s=0.5, c=CC[y[m]])
            axs[1].set_title("titik in-FOV terproyeksi (warna = label)", loc="left")
            cam = np.asarray(self.cams["test"])
            pos = (np.cumsum(sp.fov) - 1)[sl][m]
            from sklearn.decomposition import PCA

            pc = PCA(3, random_state=0).fit_transform(cam[pos].astype(np.float32))
            pc = (pc - pc.min(0)) / np.ptp(pc, 0).clip(1e-6)
            axs[2].imshow(img * 0.35)
            axs[2].scatter(uv[:, 0], uv[:, 1], s=0.5, c=pc)
            axs[2].set_title("fitur ResNet-34 di titik (PCA-3 sebagai RGB)", loc="left")
            for a in axs[1:]:
                a.axis("off")
        else:
            cols = self.runner.cols
            show = [9, 11] if 11 in cols else [9, 3]
            for a, c in zip(axs[1:], show):
                v = sp.X[sl, c]
                m = sp.fov[sl] if c >= 11 else np.ones(len(v), bool)
                a.scatter(xyz[m, 0], xyz[m, 1], s=0.3, c=v[m], cmap="viridis", rasterized=True)
                a.set_title(f"masukan: {D.FEATS[c]} (terstandar)", loc="left")
                a.set_aspect("equal")
        fig.tight_layout()
        return fig

    # ================================================================== 2. training
    def train(self):
        self.runs = []
        from .models import n_params

        for s in self.cfg["seeds"]:
            r = self.runner.fit(s)
            self.runner.save(r, self.out / "models")
            self.runs.append(r)
        m0 = self.runs[0]["model"]
        self.res["n_params"] = None if self.cfg["model"] == "gbdt" else n_params(m0)
        self.res["latency_ms"] = self.runner.latency(m0)
        self.res["train"] = [dict(seed=r["seed"], sec=r["sec"], hist=r["hist"]) for r in self.runs]
        fig, ax = plt.subplots(figsize=(5.2, 3))
        key = "val_logloss" if self.cfg["model"] == "gbdt" else "val_miou"
        for r, ls in zip(self.runs, ["-", "--", ":"]):
            ep = [h["epoch"] for h in r["hist"]]
            v = [h[key] for h in r["hist"]]
            ax.plot(ep, v, ls, color=OI[0], label=f"seed {r['seed']}")
            b = int(np.argmin(v) if key == "val_logloss" else np.argmax(v))
            ax.plot(ep[b], v[b], "o", color=OI[3])
        ax.set_xlabel("iterasi boosting" if key == "val_logloss" else "epoch")
        ax.set_ylabel("log-loss val" if key == "val_logloss" else "mIoU val (10 kelas)")
        ax.set_title(f"{self.cfg['scenario']}: kurva latih (titik merah = checkpoint terpilih)", loc="left")
        ax.legend()
        self.dump()
        return self.fig(fig, "2_1_training_curves")

    # ================================================================== 3. evaluation
    def evaluate(self):
        self.probs = {"val": [], "test": []}
        for r in self.runs:
            for s in ("val", "test"):
                p, _ = self.runner.predict(r["model"], s)
                self.probs[s].append(p)
        rows = []
        sp = self.data["test"]
        for k, p in enumerate(self.probs["test"]):
            pred = p.argmax(1)
            m = E.metrics(sp.y, pred, sp.fov)
            rows.append(m)
            np.save(self.out / "preds" / f"test_cm_all_s{k}.npy", E.frame_confusions(sp, pred))
            np.save(self.out / "preds" / f"test_cm_fov_s{k}.npy", E.frame_confusions(sp, pred, fov_only=True))
        vrows = [E.metrics(self.data["val"].y, p.argmax(1), self.data["val"].fov) for p in self.probs["val"]]
        self.res["test"] = _agg(rows)
        self.res["val"] = _agg(vrows)
        # per-class IoU dot plot with seeds
        sc = self.scope
        iou = np.array([r[sc]["iou"] for r in rows], dtype=float)
        sup = np.array(rows[0][sc]["support"])
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw=dict(width_ratios=[1, 1.1]))
        o = np.argsort(np.nan_to_num(np.nanmean(iou, 0), nan=-1))
        for k in range(len(rows)):
            axs[0].plot(iou[k, o], np.arange(D.N_CLASSES), "o", ms=3, color=OI[0], alpha=0.5)
        axs[0].plot(np.nanmean(iou, 0)[o], np.arange(D.N_CLASSES), "D", ms=5, color=OI[3], label="rerata seed")
        axs[0].set_yticks(range(D.N_CLASSES), [f"{D.CLASSES[c]} (n={sup[c]})" for c in o], fontsize=6.5)
        axs[0].set_xlabel(f"IoU uji ({'in-FOV' if sc == 'fov' else '360°'})")
        axs[0].set_title(f"IoU per kelas · mIoU {self.res['test'][sc]['miou'][0]:.3f} ± {self.res['test'][sc]['miou'][1]:.3f}",
                         loc="left")
        axs[0].legend(loc="lower right")
        cm = base.confusion(sp.y[sp.fov] if sc == "fov" else sp.y, self.probs["test"][0].argmax(1)[sp.fov] if sc == "fov"
                            else self.probs["test"][0].argmax(1)).astype(float)
        cmn = cm / cm.sum(1, keepdims=True).clip(1)
        im = axs[1].imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        axs[1].set_xticks(range(D.N_CLASSES), D.CLASSES, rotation=60, ha="right", fontsize=6)
        axs[1].set_yticks(range(D.N_CLASSES), D.CLASSES, fontsize=6)
        axs[1].set_xlabel("prediksi")
        axs[1].set_ylabel("label")
        plt.colorbar(im, ax=axs[1], label="proporsi baris (recall)")
        axs[1].set_title("Confusion matrix ternormalisasi (seed 0)", loc="left")
        fig.tight_layout()
        self.dump()
        return self.fig(fig, "3_1_per_class_iou_confusion")

    # ================================================================== 4. post-processing
    def postprocess(self):
        """Candidates are scored on val (mIoU); the best is applied once to test."""
        sv, st = self.data["val"], self.data["test"]
        cand = {}
        tta = None
        if self.cfg["model"] != "gbdt" and not self.cfg.get("camera_only"):
            tta = ((0.0, False), (np.pi / 2, False), (np.pi, False), (3 * np.pi / 2, False), (0.0, True))
        mask_v = sv.fov if self.cfg.get("camera_only") else None

        def score(split, probs_list):
            sp = self.data[split]
            m = sp.fov if self.scope == "fov" else np.ones(len(sp.y), bool)
            return [base.metrics_from_cm(base.confusion(sp.y[m], p.argmax(1)[m]))["miou"] for p in probs_list]

        def knn_list(split, plist, k):
            sp = self.data[split]
            out = []
            for p in plist:
                q = E.knn_vote(sp, p, k=k)
                if self.cfg.get("camera_only"):
                    q[~sp.fov] = p[~sp.fov]
                out.append(q)
            return out

        cand["asli"] = (self.probs["val"], self.probs["test"])
        cand["kNN-5"] = (knn_list("val", self.probs["val"], 5), knn_list("test", self.probs["test"], 5))
        cand["kNN-9"] = (knn_list("val", self.probs["val"], 9), knn_list("test", self.probs["test"], 9))
        if tta is not None:
            tv = [self.runner.predict(r["model"], "val", tta=tta)[0] for r in self.runs]
            tt = [self.runner.predict(r["model"], "test", tta=tta)[0] for r in self.runs]
            cand["TTA"] = (tv, tt)
            cand["TTA + kNN-5"] = (knn_list("val", tv, 5), knn_list("test", tt, 5))
        del mask_v
        sc = {k: (score("val", v[0]), score("test", v[1])) for k, v in cand.items()}
        best = max(sc, key=lambda k: np.mean(sc[k][0]))
        self.final = cand[best][1]
        self.final_val = cand[best][0]
        # ECE before / after temperature scaling. T is fitted on the SAME post-processed val probabilities and
        # scope mask it is later applied to (fitting on raw probs and applying after kNN smoothing over-softens).
        m_v = sv.fov if self.scope == "fov" else np.ones(len(sv.y), bool)
        Ts = [E.fit_temperature(p[m_v], sv.y[m_v]) for p in self.final_val]
        m_t = st.fov if self.scope == "fov" else np.ones(len(st.y), bool)
        e0, rel0 = E.ece(self.final[0][m_t], st.y[m_t])
        pT = E.apply_temperature(self.final[0], Ts[0])
        e1, rel1 = E.ece(pT[m_t], st.y[m_t])
        rows = []
        for k, p in enumerate(self.final):
            pred = p.argmax(1)
            rows.append(E.metrics(st.y, pred, st.fov))
            np.save(self.out / "preds" / f"test_cm_all_post_s{k}.npy", E.frame_confusions(st, pred))
            np.save(self.out / "preds" / f"test_cm_fov_post_s{k}.npy", E.frame_confusions(st, pred, fov_only=True))
        self.res["post"] = dict(candidates={k: dict(val=v[0], test=v[1]) for k, v in sc.items()}, chosen=best,
                                temperature=Ts, ece_before=e0, ece_after=e1, test=_agg(rows))
        fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.2))
        names = list(sc)
        base_v, base_t = np.mean(sc["asli"][0]), np.mean(sc["asli"][1])
        for j, (lab, which, b0, mk) in enumerate((("val (dipakai memilih)", 0, base_v, "o"), ("uji (dilaporkan)", 1, base_t, "s"))):
            vals = np.array([sc[k][which] for k in names]) - b0
            axs[0].errorbar(vals.mean(1), np.arange(len(names)) + (j - 0.5) * 0.25, xerr=vals.std(1), fmt=mk,
                            color=OI[j], label=lab, capsize=2)
        axs[0].axvline(0, color="grey", ls="--", lw=0.8)
        axs[0].set_yticks(range(len(names)), [n + (" ★" if n == best else "") for n in names])
        axs[0].set_xlabel("Δ mIoU terhadap tanpa pasca-proses (±1 SD seed)")
        axs[0].set_title("Pasca-pemrosesan dipilih di val (★)", loc="left")
        axs[0].legend(fontsize=7)
        for rel, lab, col in ((rel0, f"sebelum (ECE {e0:.3f})", OI[3]), (rel1, f"T = {Ts[0]:.2f} (ECE {e1:.3f})", OI[2])):
            c, a, _ = zip(*rel)
            axs[1].plot(c, a, "o-", color=col, label=lab, ms=3)
        axs[1].plot([0, 1], [0, 1], ":", color="grey")
        axs[1].set_xlabel("kepercayaan")
        axs[1].set_ylabel("akurasi")
        axs[1].set_title("Diagram reliabilitas (uji, seed 0)", loc="left")
        axs[1].legend(fontsize=7)
        fig.tight_layout()
        self.dump()
        return self.fig(fig, "4_1_postprocessing")

    # ================================================================== 5. post-analysis
    def post_analysis(self):
        st = self.data["test"]
        p = self.final[0]
        pred, y = p.argmax(1), st.y
        scope = st.fov if self.scope == "fov" else np.ones(len(y), bool)
        fid = st.frame_id()
        rng_ = st.X_raw[:, 4]
        dens = st.X_raw[:, 10]
        out = {}
        fig, axs = plt.subplots(2, 3, figsize=(12, 6.6))

        def binned(ax, v, edges, label, xlabel):
            mids, mi, lo, hi = [], [], [], []
            r = np.random.default_rng(0)
            for a, b in zip(edges[:-1], edges[1:]):
                m = scope & (v >= a) & (v < b)
                if m.sum() < 500:
                    continue
                cms = np.zeros((st.n_frames, D.N_CLASSES, D.N_CLASSES))
                np.add.at(cms, (fid[m], y[m], pred[m]), 1)
                boots = [E.miou_from_cms(cms[r.integers(0, st.n_frames, st.n_frames)]) for _ in range(200)]
                mids.append((a + b) / 2)
                mi.append(E.miou_from_cms(cms))
                lo.append(np.percentile(boots, 2.5))
                hi.append(np.percentile(boots, 97.5))
            ax.plot(mids, mi, "o-", color=OI[0], label=label)
            ax.fill_between(mids, lo, hi, color=OI[0], alpha=0.2, label="CI-95% (bootstrap frame)")
            ax.set_xlabel(xlabel)
            ax.set_ylabel("mIoU")
            return dict(x=mids, miou=mi, lo=lo, hi=hi)

        out["range"] = binned(axs[0, 0], rng_, np.array([1, 5, 10, 15, 20, 30, 50]), "mIoU", "jarak (m)")
        axs[0, 0].set_title("mIoU vs jarak", loc="left")
        axs[0, 0].legend(fontsize=6.5)
        q = np.quantile(dens[scope], np.linspace(0, 1, 7))
        out["density"] = binned(axs[0, 1], dens, q, "mIoU", "log-kerapatan lokal (kuantil)")
        axs[0, 1].set_title("mIoU vs kerapatan lokal", loc="left")
        # FOV vs outside, per sequence
        ax = axs[0, 2]
        labels, vals = [], []
        if self.scope != "fov":
            for nm, m in (("in-FOV", st.fov), ("luar FOV", ~st.fov)):
                labels.append(nm)
                vals.append(base.metrics_from_cm(base.confusion(y[m], pred[m]))["miou"])
        for sq in np.unique(st.seq_of_point):
            m = scope & (st.seq_of_point == sq)
            labels.append(f"seq {sq}")
            vals.append(base.metrics_from_cm(base.confusion(y[m], pred[m]))["miou"])
        ax.barh(range(len(vals)), vals, color=[OI[1]] * (len(vals) - len(np.unique(st.seq_of_point))) +
                [OI[0]] * len(np.unique(st.seq_of_point)))
        ax.set_yticks(range(len(vals)), labels)
        ax.invert_yaxis()
        ax.set_xlabel("mIoU")
        ax.set_title("Cakupan FOV dan sekuens", loc="left")
        out["fov_seq"] = dict(zip(labels, vals))
        # confusion graph
        ax = axs[1, 0]
        cm = base.confusion(y[scope], pred[scope]).astype(float)
        rate = cm / cm.sum(1, keepdims=True).clip(1)
        np.fill_diagonal(rate, 0)
        ang = np.linspace(0, 2 * np.pi, D.N_CLASSES, endpoint=False)
        px, py = np.cos(ang), np.sin(ang)
        edges = [(i, j, rate[i, j]) for i in range(D.N_CLASSES) for j in range(D.N_CLASSES) if rate[i, j] > 0.05]
        for i, j, r in sorted(edges, key=lambda e: e[2]):
            ax.annotate("", (px[j], py[j]), (px[i], py[i]),
                        arrowprops=dict(arrowstyle="-|>", lw=0.5 + 6 * r, color=mpl.cm.Reds(0.3 + 0.7 * r), alpha=0.8,
                                        connectionstyle="arc3,rad=0.15", shrinkA=8, shrinkB=8))
        sup = cm.sum(1)
        ax.scatter(px, py, s=30 + 300 * np.sqrt(sup / sup.max()), c=CC, edgecolor="black", zorder=3)
        for c in range(D.N_CLASSES):
            ax.text(1.22 * px[c], 1.22 * py[c], D.CLASSES[c], ha="center", va="center", fontsize=6.5)
        ax.set_xlim(-1.5, 1.5)
        ax.set_ylim(-1.4, 1.4)
        ax.axis("off")
        ax.set_title("Graf kebingungan (panah label→prediksi, >5%)", loc="left")
        out["top_confusions"] = [dict(label=D.CLASSES[i], pred=D.CLASSES[j], rate=r) for i, j, r in
                                 sorted(edges, key=lambda e: -e[2])[:10]]
        # risk-coverage
        ax = axs[1, 1]
        conf = p[scope].max(1)
        ent = -(p[scope] * np.log(p[scope].clip(1e-8))).sum(1)
        err = pred[scope] != y[scope]
        from sklearn.metrics import roc_auc_score

        for sc_, lab, col in ((conf, "kepercayaan maks", OI[0]), (-ent, "−entropi", OI[1])):
            o = np.argsort(-sc_)
            cov = np.arange(1, len(o) + 1) / len(o)
            risk = np.cumsum(err[o]) / np.arange(1, len(o) + 1)
            k = np.linspace(0, len(o) - 1, 200).astype(int)
            ax.plot(cov[k], risk[k], color=col, label=lab)
        auroc = roc_auc_score(err, ent) if err.any() and (~err).any() else float("nan")
        ax.set_xlabel("cakupan (fraksi titik dipertahankan)")
        ax.set_ylabel("risiko (laju galat)")
        ax.set_title(f"Risk–coverage · AUROC entropi→galat {auroc:.3f}", loc="left")
        ax.legend(fontsize=7)
        out["auroc_entropy_error"] = auroc
        # label-noise overlap (flags from S0 confident learning)
        ax = axs[1, 2]
        flag_path = Path(self.cfg["root"]) / "data/interim" / (D.CACHE_VERSION + ("_debug" if self.cfg.get("debug") else "")) / "noise_flags_test.npy"
        if flag_path.exists():
            flag = np.load(flag_path)
            er = []
            for c in range(D.N_CLASSES):
                m = scope & (y == c)
                er.append((err_rate(pred, y, m & flag), err_rate(pred, y, m & ~flag), int((m & flag).sum())))
            er = np.array(er, dtype=float)
            xx = np.arange(D.N_CLASSES)
            ax.bar(xx - 0.2, er[:, 0], 0.4, label="ditandai noise (S0)", color=OI[3])
            ax.bar(xx + 0.2, er[:, 1], 0.4, label="tidak ditandai", color=OI[0], hatch="///", edgecolor="white")
            ax.set_xticks(xx, D.CLASSES, rotation=60, ha="right", fontsize=6)
            ax.set_ylabel("laju galat")
            ax.legend(fontsize=6.5)
            out["noise_overlap"] = {D.CLASSES[c]: dict(err_flagged=er[c, 0], err_clean=er[c, 1], n_flagged=er[c, 2])
                                    for c in range(D.N_CLASSES)}
        else:
            ax.text(0.5, 0.5, "noise_flags_test.npy belum ada\n(dibuat oleh S0)", ha="center", va="center")
            ax.axis("off")
        ax.set_title("Galat pada titik terduga noise label", loc="left")
        fig.tight_layout()
        self.res["post_analysis"] = out
        self.dump()
        return self.fig(fig, "5_1_post_analysis")

    # ================================================================== 6. XAI
    def xai(self):
        from . import xai as X

        figs = X.run(self)
        self.dump()
        return figs

    # ================================================================== 7. latent space
    def latent(self):
        from . import latent as LT

        figs = LT.run(self)
        self.dump()
        return figs


def err_rate(pred, y, m):
    return float((pred[m] != y[m]).mean()) if m.any() else np.nan


def _agg(rows):
    out = {}
    for sc in rows[0]:
        out[sc] = {}
        for k in ("miou", "miou13", "oa", "macro_f1", "weighted_f1"):
            v = np.array([r[sc][k] for r in rows])
            out[sc][k] = [float(v.mean()), float(v.std())]
        iou = np.array([r[sc]["iou"] for r in rows], dtype=float)
        out[sc]["iou_mean"] = np.nanmean(iou, 0).tolist() if np.isfinite(iou).any() else None
        out[sc]["support"] = rows[0][sc]["support"]
    return out


def _fisher(X, y):
    mu = X.mean(0)
    sb = np.zeros(X.shape[1])
    sw = np.zeros(X.shape[1])
    for c in np.unique(y):
        Xc = X[y == c]
        sb += len(Xc) * (Xc.mean(0) - mu) ** 2
        sw += ((Xc - Xc.mean(0)) ** 2).sum(0)
    return sb / np.maximum(sw, 1e-9)


def _bhattacharyya(X, y, dim=10):
    from sklearn.decomposition import PCA

    Z = PCA(min(dim, X.shape[1]), random_state=0).fit_transform(X)
    stats = {}
    for c in range(D.N_CLASSES):
        Zc = Z[y == c]
        if len(Zc) > Z.shape[1] + 2:
            stats[c] = (Zc.mean(0), np.cov(Zc.T) + 1e-3 * np.eye(Z.shape[1]))
    B = np.full((D.N_CLASSES, D.N_CLASSES), np.nan)
    for a in stats:
        for b in stats:
            m1, S1 = stats[a]
            m2, S2 = stats[b]
            S = (S1 + S2) / 2
            dm = m1 - m2
            _, ld = np.linalg.slogdet(S)
            _, l1 = np.linalg.slogdet(S1)
            _, l2 = np.linalg.slogdet(S2)
            B[a, b] = dm @ np.linalg.solve(S, dm) / 8 + 0.5 * (ld - 0.5 * (l1 + l2))
    return B
