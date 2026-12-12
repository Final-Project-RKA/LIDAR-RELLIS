"""Explainable AI stage. Same protocol for every scenario; which methods apply depends on
what the model consumes (feature table, point cloud, range image, camera features).

Methods
  * permutation importance per feature group (all models; val frames)
  * attribution per class x group: TreeSHAP (GBDT) or Integrated Gradients (neural)
  * deletion / insertion curves driven by the attribution ranking vs random order
  * sanity check (Adebayo 2018): attribution of trained vs randomly initialised weights
  * fusion only: two-player modality Shapley (LiDAR vs camera) and gate g per class
  * RGB models: colour counterfactual (swap the colour of class a with mean colour of class b)
  * camera models: Grad-CAM++ on the frozen ResNet layer3 + pointing game vs projected labels
  * point models: BEV saliency map of |IG| on one test frame
"""

from __future__ import annotations

import traceback

import matplotlib.pyplot as plt
import numpy as np
import torch

from .. import model as base
from . import data as D

OI = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#6B6B6B", "#000000"]


def _safe(S, name, fn, figs):
    try:
        out = fn()
        if out is not None:
            figs[name] = S.fig(out, name)
    except Exception as e:  # keep the notebook going; record the failure honestly
        S.log(f"[xai] {name} FAILED: {e!r}")
        S.res.setdefault("xai_failures", {})[name] = traceback.format_exc()[-1500:]


# ---------------------------------------------------------------------------- groups
def groups(S):
    """Feature groups in the model's own input coordinates."""
    cfg = S.cfg
    if cfg["model"] == "salsanext":
        return {"range": [0], "posisi xyz": [1, 2, 3], "intensitas": [4]}
    if cfg.get("camera_only"):
        return {"kamera layer2": list(range(128)), "kamera layer3": list(range(128, 384))}
    cols = S.runner.cols
    g = {}
    for name, cc in S_GROUPS.items():
        j = [cols.index(c) for c in cc if c in cols]
        if j:
            g[name] = j
    if cfg["model"] == "fusion":
        g["kamera (ResNet)"] = "cam"
    return g


S_GROUPS = {"posisi xyz": [0, 1, 2], "intensitas": [3], "range": [4], "sudut": [5, 6, 7],
            "konteks lokal": [8, 9, 10], "warna RGB": [11, 12, 13], "in_fov": [14]}


# ---------------------------------------------------------------------------- evaluation with a modified input
def _frames(S, split, n):
    sp = S.data[split]
    return list(np.linspace(0, sp.n_frames - 1, min(n, sp.n_frames)).astype(int))


@torch.no_grad()
def eval_mod(S, model, split, frames, mod=None, seed=0):
    """mIoU over `frames` of `split` when `mod(inputs, rng)` alters the model input in place."""
    R, kind = S.runner, S.cfg["model"]
    sp = S.data[split]
    rng = np.random.default_rng(seed)
    idx = np.concatenate([np.arange(sp.ptr[i], sp.ptr[i + 1]) for i in frames])
    y = sp.y[idx]
    if kind == "gbdt":
        X = sp.X[idx][:, R.cols].copy()
        if mod:
            mod(X, rng)
        pred = model.predict_proba(X).argmax(1)
    elif kind == "mlp":
        if S.cfg.get("camera_only"):
            fov = sp.fov[idx]
            pos = (np.cumsum(sp.fov) - 1)[idx][fov]
            X = torch.as_tensor(np.asarray(S.cams[split])[pos], device=R.dev).float()
            y = y[fov]
        else:
            X = R.scale(R.g[split]["Xr"][torch.as_tensor(idx, device=R.dev)])[:, R.cols]
        if mod:
            mod(X, rng)
        pred = base.predict(model.eval(), X).cpu().numpy()
    else:
        model.eval()
        preds = []
        B = S.cfg.get("batch_frames", 4)
        for i in range(0, len(frames), B):
            b = R.batch(split, frames[i : i + B])
            if mod:
                mod(b, rng)
                b["feats"] = b["X15"][:, R.cols]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = R.forward(model, b)
            preds.append(out["F"].argmax(1).cpu().numpy())
        pred = np.concatenate(preds)
    return base.metrics_from_cm(base.confusion(y, pred))["miou"]


def _perm_mod(S, cols, mode="perm"):
    """Return a modifier that permutes (or zeroes = train mean) the given input columns."""
    kind = S.cfg["model"]

    def mod(inp, rng):
        if kind in ("gbdt",):
            if mode == "perm":
                inp[:, cols] = inp[rng.permutation(len(inp))][:, cols]
            else:
                inp[:, cols] = 0.0
            return
        if kind == "mlp":
            if mode == "perm":
                p = torch.as_tensor(rng.permutation(len(inp)), device=inp.device)
                inp[:, cols] = inp[p][:, cols]
            else:
                inp[:, cols] = 0.0
            return
        if cols == "cam":
            if "cam" in inp and len(inp["cam"]):
                if mode == "perm":
                    inp["cam"] = inp["cam"][torch.as_tensor(rng.permutation(len(inp["cam"])), device=inp["cam"].device)]
                else:
                    inp["cam"] = torch.zeros_like(inp["cam"])
            return
        X = inp["X15"]
        if kind == "salsanext":
            src = [[4], [0, 1, 2], [3]][[[0], [1, 2, 3], [4]].index(cols)]
        else:
            src = [S.runner.cols[c] for c in cols]
        if mode == "perm":
            p = torch.as_tensor(rng.permutation(len(X)), device=X.device)
            X[:, src] = X[p][:, src]
        else:
            X[:, src] = 0.0

    return mod


# ---------------------------------------------------------------------------- attributions
def _ig_frame_models(S, model, split, frames, steps=16, need_cam=False):
    """Integrated gradients wrt the model input of the true-class logit (baseline = 0 = train mean).
    Returns per-point attribution |IG| summed per group, the labels, and the point indices."""
    R, kind = S.runner, S.cfg["model"]
    G = groups(S)
    model.eval()
    rows, ys, idxs = [], [], []
    for f in frames:
        b = R.batch(split, [f])
        y = b["y"]
        if kind == "salsanext":
            X = b["X15"]
            from . import models as M

            f5 = torch.stack([X[:, 4], X[:, 0], X[:, 1], X[:, 2], X[:, 3]], 1)
            img, _, pix = M.range_images(f5, b["xyz"], b["batch"], y)
            base_in = [img]
        else:
            base_in = [b["feats"]] + ([b["cam"]] if kind == "fusion" else [])
        grads = [torch.zeros_like(t) for t in base_in]
        for a in (np.arange(steps) + 0.5) / steps:
            xs = [(t * a).detach().requires_grad_(True) for t in base_in]
            if kind == "salsanext":
                lg = model.logits(model.embed(xs[0])).permute(0, 2, 3, 1).reshape(-1, D.N_CLASSES)[pix]
            elif kind == "point_unet":
                lg = model.head(model.embed(xs[0], b["xyz"], b["batch"]))
            else:
                lg = model(xs[0], b["xyz"], b["batch"], xs[1], b["fov"])["F"]
            tgt = lg.gather(1, y[:, None]).sum()
            gr = torch.autograd.grad(tgt, xs)
            for k in range(len(grads)):
                grads[k] += gr[k] / steps
        att = [(g * t).detach() for g, t in zip(grads, base_in)]
        if kind == "salsanext":
            per_ch = att[0][0].permute(1, 2, 0).reshape(-1, 5)[pix].abs()
            cols = per_ch
        else:
            cols = att[0].abs()
        out = torch.zeros((len(y), len(G)), device=y.device)
        for j, (name, cc) in enumerate(G.items()):
            if cc == "cam":
                v = torch.zeros(len(y), device=y.device)
                if b["fov"].any():
                    v[b["fov"]] = att[1].abs().sum(1).float()
                out[:, j] = v
            else:
                out[:, j] = cols[:, cc].sum(1)
        rows.append(out.cpu().numpy())
        ys.append(y.cpu().numpy())
        idxs.append(b["idx"].cpu().numpy())
    return np.concatenate(rows), np.concatenate(ys), np.concatenate(idxs)


def _ig_mlp(S, model, X, y, steps=32):
    model.eval()
    Xt = X.detach()
    yt = torch.as_tensor(y, device=Xt.device)
    grad = torch.zeros_like(Xt)
    for a in (np.arange(steps) + 0.5) / steps:
        x = (Xt * a).requires_grad_(True)
        g, = torch.autograd.grad(model(x).gather(1, yt[:, None]).sum(), x)
        grad += g / steps
    att = (grad * Xt).abs()
    G = groups(S)
    return np.stack([att[:, cc].sum(1).cpu().numpy() for cc in G.values()], 1)


def attributions(S, model, n_per_class=300, n_frames=6):
    """Per-point group attributions on a stratified test sample (tables) or a few test frames."""
    kind, R = S.cfg["model"], S.runner
    st = S.data["test"]
    if kind == "gbdt":
        import xgboost as xgb

        idx = D.sample_points(st, n_per_class)
        X = st.X[idx][:, R.cols]
        contrib = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)  # (n, C, F+1)
        a = np.abs(contrib[np.arange(len(idx)), st.y[idx], :-1])
        G = groups(S)
        return np.stack([a[:, cc].sum(1) for cc in G.values()], 1), st.y[idx], idx, contrib
    if kind == "mlp":
        if S.cfg.get("camera_only"):
            idx = D.sample_points(st, n_per_class, fov_only=True)
            pos = (np.cumsum(st.fov) - 1)[idx]
            X = torch.as_tensor(np.asarray(S.cams["test"])[pos], device=R.dev).float()
        else:
            idx = D.sample_points(st, n_per_class)
            X = R.scale(R.g["test"]["Xr"][torch.as_tensor(idx, device=R.dev)])[:, R.cols]
        return _ig_mlp(S, model, X, st.y[idx]), st.y[idx], idx, None
    a, y, idx = _ig_frame_models(S, model, "test", _frames(S, "test", n_frames))
    return a, y, idx, None


# ---------------------------------------------------------------------------- main
def run(S):
    figs = {}
    model = S.runs[0]["model"]
    G = groups(S)
    names = list(G)
    out = S.res.setdefault("xai", {})
    vframes = _frames(S, "val", 40)
    state = {}

    def perm_importance():
        base_m = eval_mod(S, model, "val", vframes)
        imp = {}
        for n, cc in G.items():
            d = [base_m - eval_mod(S, model, "val", vframes, _perm_mod(S, cc), seed=r) for r in range(2)]
            imp[n] = (float(np.mean(d)), float(np.std(d)))
        out["permutation"] = dict(base=base_m, drop=imp)
        o = sorted(imp, key=lambda k: imp[k][0])
        fig, ax = plt.subplots(figsize=(5.2, 0.4 * len(o) + 1))
        ax.barh(range(len(o)), [imp[k][0] for k in o], xerr=[imp[k][1] for k in o], color=OI[0], capsize=2)
        ax.set_yticks(range(len(o)), o)
        ax.set_xlabel("penurunan mIoU val saat grup dipermutasi")
        ax.axvline(0, color="grey", lw=0.8)
        ax.set_title(f"Permutation importance (mIoU dasar {base_m:.3f})", loc="left")
        return fig

    def attribution_map():
        a, y, idx, contrib = attributions(S, model)
        state["a"], state["y"] = a, y
        share = a / a.sum(1, keepdims=True).clip(1e-12)
        M = np.full((D.N_CLASSES, len(names)), np.nan)
        for c in range(D.N_CLASSES):
            if (y == c).sum() >= 20:
                M[c] = share[y == c].mean(0)
        out["attribution_share"] = {D.CLASSES[c]: dict(zip(names, M[c])) for c in range(D.N_CLASSES)}
        out["attribution_global"] = dict(zip(names, np.nanmean(M, 0)))
        method = "TreeSHAP" if S.cfg["model"] == "gbdt" else "Integrated Gradients"
        ncols = 2 if contrib is not None else 1
        fig, axs = plt.subplots(1, ncols, figsize=(5 + 4.5 * (ncols - 1), 4.2), squeeze=False)
        ax = axs[0, 0]
        im = ax.imshow(M, cmap="magma", aspect="auto", vmin=0)
        ax.set_xticks(range(len(names)), names, rotation=40, ha="right")
        ax.set_yticks(range(D.N_CLASSES), D.CLASSES)
        plt.colorbar(im, ax=ax, label="porsi atribusi |·| (baris = 1)")
        ax.set_title(f"{method}: kelas × grup fitur", loc="left")
        if contrib is not None:  # signed SHAP of the two most important features for 4 classes
            ax = axs[0, 1]
            cols = [D.FEATS[c] for c in S.runner.cols]
            mean_abs = np.abs(contrib[np.arange(len(y)), y, :-1]).mean(0)
            top = np.argsort(mean_abs)[::-1][:8]
            Xv = S.data["test"].X[idx][:, S.runner.cols]
            sv = contrib[np.arange(len(y)), y, :-1]
            for r, j in enumerate(top):
                v = Xv[:, j]
                q = (v - np.percentile(v, 2)) / max(np.ptp(np.percentile(v, [2, 98])), 1e-9)
                jit = np.random.default_rng(r).normal(0, 0.08, len(v))
                ax.scatter(sv[:, j], r + jit, c=np.clip(q, 0, 1), cmap="coolwarm", s=1.5, rasterized=True)
            ax.set_yticks(range(len(top)), [cols[j] for j in top])
            ax.invert_yaxis()
            ax.axvline(0, color="grey", lw=0.8)
            ax.set_xlabel("nilai SHAP untuk kelas benar (warna = nilai fitur, biru rendah → merah tinggi)")
            ax.set_title("Beeswarm TreeSHAP (8 fitur teratas)", loc="left")
        fig.tight_layout()
        return fig

    def deletion_curves():
        if "attribution_global" not in out:
            return None
        rank = sorted(names, key=lambda k: -out["attribution_global"][k])
        rng = np.random.default_rng(0)
        orders = {"atribusi teratas dulu (deletion)": rank, "atribusi terendah dulu": rank[::-1],
                  "acak": list(rng.permutation(rank))}
        res = {}
        for lab, order in orders.items():
            vals = [eval_mod(S, model, "val", vframes)]
            removed = []
            for n in order:
                removed.append(n)
                cc = [G[k] for k in removed]

                def mod(inp, r, cc=cc):
                    for c in cc:
                        _perm_mod(S, c, mode="zero")(inp, r)

                vals.append(eval_mod(S, model, "val", vframes, mod))
            res[lab] = vals
        out["deletion"] = dict(order=rank, curves=res)
        fig, ax = plt.subplots(figsize=(5.2, 3.2))
        for (lab, v), col, mk in zip(res.items(), OI, "osD"):
            ax.plot(range(len(v)), v, mk + "-", color=col, label=lab, ms=4)
        aopc = {k: float(np.mean(v[0] - np.array(v))) for k, v in res.items()}
        out["deletion"]["aopc"] = aopc
        ax.set_xlabel("jumlah grup fitur dihapus (diganti rerata latih)")
        ax.set_ylabel("mIoU val")
        ax.set_title(f"Kurva deletion · AOPC atribusi {list(aopc.values())[0]:.3f} vs acak {aopc['acak']:.3f}",
                     loc="left")
        ax.legend(fontsize=7)
        return fig

    def sanity():
        if S.cfg["model"] == "gbdt" or "a" not in state:
            return None
        torch.manual_seed(123)
        rnd = S.runner.build().to(S.runner.dev)
        if S.cfg["model"] == "mlp":
            st = S.data["test"]
            if S.cfg.get("camera_only"):
                idx = D.sample_points(st, 300, fov_only=True)
                pos = (np.cumsum(st.fov) - 1)[idx]
                X = torch.as_tensor(np.asarray(S.cams["test"])[pos], device=S.runner.dev).float()
            else:
                idx = D.sample_points(st, 300)
                X = S.runner.scale(S.runner.g["test"]["Xr"][torch.as_tensor(idx, device=S.runner.dev)])[:, S.runner.cols]
            a_r = _ig_mlp(S, rnd, X, st.y[idx])
        else:
            a_r, _, _ = _ig_frame_models(S, rnd, "test", _frames(S, "test", 6))
        from scipy.stats import spearmanr

        a_t = state["a"]
        rho_point = np.array([spearmanr(a_t[i], a_r[i]).statistic for i in range(0, len(a_t), max(1, len(a_t) // 3000))])
        g_t, g_r = a_t.mean(0) / a_t.mean(0).sum(), a_r.mean(0) / a_r.mean(0).sum()
        out["sanity"] = dict(rank_corr_point_median=float(np.nanmedian(rho_point)),
                             global_share_trained=dict(zip(names, g_t)), global_share_random=dict(zip(names, g_r)))
        fig, axs = plt.subplots(1, 2, figsize=(9, 3))
        axs[0].hist(rho_point[np.isfinite(rho_point)], bins=30, color=OI[0])
        axs[0].axvline(np.nanmedian(rho_point), color=OI[3], ls="--", label=f"median {np.nanmedian(rho_point):.2f}")
        axs[0].set_xlabel("Spearman ρ atribusi per titik (latih vs acak)")
        axs[0].set_ylabel("jumlah titik")
        axs[0].set_title("Sanity check: ρ mendekati 1 = atribusi tak bergantung bobot", loc="left", fontsize=8)
        axs[0].legend()
        x = np.arange(len(names))
        axs[1].bar(x - 0.2, g_t, 0.4, label="model terlatih", color=OI[0])
        axs[1].bar(x + 0.2, g_r, 0.4, label="bobot acak", color=OI[7], hatch="///", edgecolor="white")
        axs[1].set_xticks(x, names, rotation=40, ha="right")
        axs[1].set_ylabel("porsi atribusi global")
        axs[1].legend(fontsize=7)
        fig.tight_layout()
        return fig

    def modality_shapley():
        if S.cfg["model"] != "fusion":
            return None
        R = S.runner
        st = S.data["test"]
        frames = _frames(S, "test", 40)
        # fills = mean embeddings on a few train frames (the "absent player" value)
        with torch.no_grad():
            b = R.batch("train", list(range(0, S.data["train"].n_frames, max(1, S.data["train"].n_frames // 8))))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = model(b["feats"], b["xyz"], b["batch"], b["cam"], b["fov"])
            zL_fill = o["zL"].float().mean(0, keepdim=True)
            zC_fill = o["zC"][b["fov"]].float().mean(0, keepdim=True)
        v = {}
        per_class = {}
        for key, (mL, mC) in {"∅": (True, True), "L": (False, True), "C": (True, False), "LC": (False, False)}.items():
            ys, ps = [], []
            for i in range(0, len(frames), 4):
                with torch.no_grad():
                    b = R.batch("test", frames[i : i + 4])
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        o = model(b["feats"], b["xyz"], b["batch"], b["cam"], b["fov"], mask_L=mL, mask_C=mC,
                                  zL_fill=zL_fill.to(torch.bfloat16), zC_fill=zC_fill.to(torch.bfloat16))
                    f = b["fov"]
                    ys.append(b["y"][f].cpu().numpy())
                    ps.append(o["F"][f].argmax(1).cpu().numpy())
            yy, pp = np.concatenate(ys), np.concatenate(ps)
            m = base.metrics_from_cm(base.confusion(yy, pp))
            v[key] = m["miou"]
            per_class[key] = np.array(m["iou"], dtype=float)
        phiL = 0.5 * ((v["L"] - v["∅"]) + (v["LC"] - v["C"]))
        phiC = 0.5 * ((v["C"] - v["∅"]) + (v["LC"] - v["L"]))
        pcL = 0.5 * ((per_class["L"] - per_class["∅"]) + (per_class["LC"] - per_class["C"]))
        pcC = 0.5 * ((per_class["C"] - per_class["∅"]) + (per_class["LC"] - per_class["L"]))
        out["modality_shapley"] = dict(v=v, phi_L=phiL, phi_C=phiC,
                                       per_class={D.CLASSES[c]: (pcL[c], pcC[c]) for c in range(D.N_CLASSES)})
        del st
        fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.4), gridspec_kw=dict(width_ratios=[0.8, 1.4]))
        axs[0].bar(["∅", "L saja", "C saja", "L + C"], [v["∅"], v["L"], v["C"], v["LC"]], color=[OI[7], OI[0], OI[1], OI[2]])
        axs[0].set_ylabel("mIoU in-FOV (uji)")
        axs[0].set_title(f"Koalisi modalitas · φ_L={phiL:.3f}, φ_C={phiC:.3f}", loc="left")
        ok = np.isfinite(pcL) & np.isfinite(pcC)
        cc = np.flatnonzero(ok)
        axs[1].barh(np.arange(len(cc)) - 0.2, pcL[cc], 0.4, color=OI[0], label="φ LiDAR")
        axs[1].barh(np.arange(len(cc)) + 0.2, pcC[cc], 0.4, color=OI[1], label="φ kamera", hatch="///", edgecolor="white")
        axs[1].set_yticks(range(len(cc)), [D.CLASSES[c] for c in cc])
        axs[1].axvline(0, color="grey", lw=0.8)
        axs[1].set_xlabel("nilai Shapley pada IoU kelas")
        axs[1].set_title("Kontribusi modalitas per kelas (2-pemain Shapley)", loc="left")
        axs[1].legend(fontsize=7)
        fig.tight_layout()
        return fig

    def gate_violin():
        if S.cfg["model"] != "fusion":
            return None
        st = S.data["test"]
        idx = D.sample_points(st, 400, fov_only=True)
        _, lat = S.runner.predict(model, "test", want=idx)
        g = lat["g"].mean(1)
        y = st.y[idx]
        cls = [c for c in range(D.N_CLASSES) if (y == c).sum() >= 20]
        out["gate"] = {D.CLASSES[c]: dict(mean=float(g[y == c].mean()), sd=float(g[y == c].std())) for c in cls}
        fig, ax = plt.subplots(figsize=(7.5, 3.2))
        parts = ax.violinplot([g[y == c] for c in cls], showmedians=True)
        for b_, c in zip(parts["bodies"], cls):
            b_.set_facecolor(D.COLORS[c])
            b_.set_alpha(0.7)
        ax.set_xticks(range(1, len(cls) + 1), [D.CLASSES[c] for c in cls], rotation=40, ha="right")
        ax.set_ylabel("rerata gerbang g (1 = LiDAR, 0 = kamera)")
        ax.axhline(0.5, color="grey", ls=":")
        ax.set_title("Seberapa besar model memercayai LiDAR vs kamera per kelas (in-FOV, uji)", loc="left")
        return fig

    def colour_counterfactual():
        if 11 not in S.runner.cols or S.cfg["model"] not in ("gbdt", "mlp"):
            return None
        st = S.data["test"]
        R = S.runner
        cls = [c for c in range(D.N_CLASSES) if (st.y[st.fov] == c).sum() > 2000]
        trn = S.data["train"]
        mean_rgb = {c: trn.X_raw[trn.fov & (trn.y == c)][:, 11:14].mean(0) for c in cls}
        F = np.full((len(cls), len(cls)), np.nan)
        rng = np.random.default_rng(0)
        for i, a in enumerate(cls):
            pts = np.flatnonzero(st.fov & (st.y == a))
            pts = rng.choice(pts, min(3000, len(pts)), replace=False)
            for j, bcls in enumerate(cls):
                Xr = st.X_raw[pts].copy()
                Xr[:, 11:14] = mean_rgb[bcls]
                X = D.rescale(S.data, Xr)[:, R.cols]
                if S.cfg["model"] == "gbdt":
                    pred = model.predict_proba(X).argmax(1)
                else:
                    pred = base.predict(model.eval(), torch.as_tensor(X, device=R.dev).float()).cpu().numpy()
                F[i, j] = (pred == bcls).mean() if a != bcls else (pred == a).mean()
        out["colour_counterfactual"] = dict(classes=[D.CLASSES[c] for c in cls], rate=F)
        fig, ax = plt.subplots(figsize=(5.2, 4.4))
        im = ax.imshow(F, cmap="viridis", vmin=0, vmax=1)
        ax.set_xticks(range(len(cls)), [D.CLASSES[c] for c in cls], rotation=45, ha="right")
        ax.set_yticks(range(len(cls)), [D.CLASSES[c] for c in cls])
        ax.set_xlabel("warna diganti dengan rerata warna kelas …")
        ax.set_ylabel("kelas asli titik")
        plt.colorbar(im, ax=ax, label="fraksi prediksi berpindah ke kelas kolom\n(diagonal = tetap benar)")
        ax.set_title("Counterfactual warna: seberapa mudah label 'dibeli' oleh RGB", loc="left")
        return fig

    def bev_saliency():
        if S.cfg["model"] not in ("point_unet", "fusion", "salsanext"):
            return None
        st = S.data["test"]
        f = _frames(S, "test", 6)[2]
        a, y, idx = _ig_frame_models(S, model, "test", [f])
        xyz = st.X_raw[idx, :3]
        tot = a.sum(1)
        fig, axs = plt.subplots(1, 3, figsize=(11, 3.6))
        axs[0].scatter(xyz[:, 0], xyz[:, 1], s=0.3, c=D.COLORS[y], rasterized=True)
        axs[0].set_title("label", loc="left")
        sc = axs[1].scatter(xyz[:, 0], xyz[:, 1], s=0.3, c=np.log10(tot + 1e-6), cmap="inferno", rasterized=True)
        plt.colorbar(sc, ax=axs[1], label="log10 |IG| total")
        axs[1].set_title("saliensi titik (IG, kelas benar)", loc="left")
        dom = a.argmax(1)
        cmap = plt.get_cmap("tab10")
        axs[2].scatter(xyz[:, 0], xyz[:, 1], s=0.3, c=cmap(dom), rasterized=True)
        for j, n in enumerate(names):
            axs[2].plot([], [], "o", color=cmap(j), label=n)
        axs[2].legend(fontsize=6, markerscale=1.5, loc="lower left")
        axs[2].set_title("grup fitur dominan per titik", loc="left")
        for ax in axs:
            ax.set_aspect("equal")
            ax.set_xlim(-30, 30)
            ax.set_ylim(-30, 30)
        fig.tight_layout()
        return fig

    def gradcam_camera():
        if not S.cfg.get("camera"):
            return None
        return _gradcam(S, model, out)

    for name, fn in [("6_1_permutation", perm_importance), ("6_2_attribution", attribution_map),
                     ("6_3_deletion", deletion_curves), ("6_4_sanity", sanity), ("6_5_modality_shapley", modality_shapley),
                     ("6_6_gate", gate_violin), ("6_7_colour_cf", colour_counterfactual), ("6_8_bev_saliency", bev_saliency),
                     ("6_9_gradcam", gradcam_camera)]:
        S.log(f"[xai] {name}")
        _safe(S, name, fn, figs)
        S.dump()
    return figs


def _gradcam(S, model, out, n_frames=3):
    """Grad-CAM++ on ResNet layer3 for the camera branch; target = sum of true-class logits of
    the in-FOV points of one class. Pointing game: is the CAM peak within 20 px (full-res) of a
    projected point of that class?"""
    st = S.data["test"]
    R = S.runner
    net, enc = D.camera_encoder(R.dev)
    frames = _frames(S, "test", 12)
    frames = sorted(frames, key=lambda i: -st.fov[st.frame(i)].sum())[:n_frames]
    imgs = D.load_images(S.data, [st.keys[i] for i in frames], workers=4)
    hits, tries = {}, {}
    panels = []
    for f in frames:
        sl = st.frame(f)
        m = st.fov[sl]
        uv = torch.as_tensor(st.uv[sl][m], device=R.dev)
        y = st.y[sl][m]
        img = imgs[st.keys[f]]
        x = torch.as_tensor(img, device=R.dev).float().permute(2, 0, 1)[None]
        mean = torch.tensor([0.485, 0.456, 0.406], device=R.dev).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=R.dev).view(1, 3, 1, 1)
        h = net.maxpool(net.relu(net.bn1(net.conv1((x - mean) / std))))
        l2 = net.layer2(net.layer1(h)).detach()
        l3 = net.layer3(l2).detach().requires_grad_(True)
        feat = D.sample_feats(l2, l3, uv)
        if S.cfg["model"] == "fusion":
            logits = model.head_C(model.cam(feat))
        else:
            logits = model(feat)
        cls = [c for c in np.unique(y) if (y == c).sum() > 300][:3]
        for c in cls:
            sel = torch.as_tensor(y == c, device=R.dev)
            g, = torch.autograd.grad(logits[sel, c].sum(), l3, retain_graph=True)
            g2, g3 = g ** 2, g ** 3
            alpha = g2 / (2 * g2 + (l3 * g3).sum((2, 3), keepdim=True)).clamp_min(1e-12)
            w = (alpha * torch.relu(g)).sum((2, 3), keepdim=True)
            cam = torch.relu((w * l3).sum(1))[0].detach()
            cam = torch.nn.functional.interpolate(cam[None, None], size=img.shape[:2], mode="bilinear")[0, 0]
            cam = (cam / cam.max().clamp_min(1e-12)).cpu().numpy()
            # the peak search skips a one-cell (16 px) border: zero-padding makes the ResNet corners the
            # global maximum of every CAM, which made the pointing game fail on every image
            b = 16
            inner = cam[b:-b, b:-b]
            pk = np.unravel_index(inner.argmax(), inner.shape)
            pk = (pk[0] + b, pk[1] + b)
            pts = st.uv[sl][m][y == c] * D.IMG_SCALE
            d = np.sqrt(((pts - np.array([pk[1], pk[0]])) ** 2).sum(1)).min()
            hit = d < 20 * D.IMG_SCALE
            hits[c] = hits.get(c, 0) + int(hit)
            tries[c] = tries.get(c, 0) + 1
            if len(panels) < 6:
                panels.append((img, cam, pts, c, hit))
    out["gradcam_pointing"] = {D.CLASSES[c]: hits[c] / tries[c] for c in tries}
    n = len(panels)
    fig, axs = plt.subplots((n + 2) // 3, 3, figsize=(12, 2.8 * ((n + 2) // 3)), squeeze=False)
    for ax, (img, cam, pts, c, hit) in zip(axs.flat, panels):
        ax.imshow(img.astype(np.float32))
        ax.imshow(cam, cmap="jet", alpha=0.45)
        ax.scatter(pts[:, 0], pts[:, 1], s=0.3, c="white", alpha=0.4)
        ax.set_title(f"Grad-CAM++ '{D.CLASSES[c]}' · pointing {'✓' if hit else '✗'}", loc="left")
    for ax in axs.flat:
        ax.axis("off")
    fig.tight_layout()
    return fig
