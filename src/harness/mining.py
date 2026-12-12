"""S0 global data mining (dataset-level, model-agnostic; run once in the S0 notebook).

  * unique information per feature group: I(Y; G | rest) estimated as the drop in val
    cross-entropy (nats) when G is added to a GBDT that already sees the other groups
  * confident learning (Northcutt 2021): out-of-fold probabilities on train (GroupKFold by
    frame) -> per-class thresholds -> label-issue flags, estimated noise matrix; flags for
    test are written for every scenario's post-analysis
  * adversarial validation: can a classifier tell train points from val / test points?
  * per-sequence class composition (domain shift between sequences)
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from . import data as D

OI = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#6B6B6B", "#000000"]
GROUPS = {"posisi xyz": [0, 1, 2], "intensitas": [3], "range": [4], "sudut": [5, 6, 7],
          "konteks lokal": [8, 9, 10], "warna RGB": [11, 12, 13]}


def _xgb(n=300, seed=0, **kw):
    import xgboost as xgb

    return xgb.XGBClassifier(n_estimators=n, learning_rate=0.15, max_depth=8, subsample=0.8, colsample_bytree=0.9,
                             tree_method="hist", device="cuda", random_state=seed, **kw)


def _sub(sp, n, mask=None, seed=0):
    rng = np.random.default_rng(seed)
    m = np.flatnonzero(mask if mask is not None else np.ones(len(sp.y), bool))
    return np.sort(rng.choice(m, min(n, len(m)), replace=False))


def unique_information(S, n=600_000):
    from sklearn.metrics import log_loss

    tr, va = S.data["train"], S.data["val"]
    it, iv = _sub(tr, n, tr.fov), _sub(va, n // 3, va.fov)
    present = np.unique(tr.y[it])
    iv = iv[np.isin(va.y[iv], present)]
    yt, yv = tr.y[it], va.y[iv]
    labels = np.arange(D.N_CLASSES)
    enc = np.searchsorted(present, yt)
    enc_v = np.searchsorted(present, yv)

    def ce(cols):
        m = _xgb(early_stopping_rounds=20)
        m.fit(tr.X[it][:, cols], enc, eval_set=[(va.X[iv][:, cols], enc_v)], verbose=False)
        p = np.full((len(iv), D.N_CLASSES), 1e-9)
        p[:, present] = m.predict_proba(va.X[iv][:, cols])
        return log_loss(yv, p / p.sum(1, keepdims=True), labels=labels)

    all_cols = sum(GROUPS.values(), [])
    full = ce(all_cols)
    prior = np.bincount(yt, minlength=D.N_CLASSES) / len(yt)
    h_y = float(-(np.bincount(yv, minlength=D.N_CLASSES) / len(yv) * np.log(prior.clip(1e-9))).sum())
    out = {}
    for g, cc in GROUPS.items():
        rest = [c for c in all_cols if c not in cc]
        out[g] = dict(unique=ce(rest) - full, alone=h_y - ce(cc))
    return dict(full_ce=full, h_y=h_y, groups=out)


def confident_learning(S, n_folds=3, max_pts=1_500_000):
    from sklearn.model_selection import GroupKFold

    tr, te = S.data["train"], S.data["test"]
    it = _sub(tr, max_pts)
    X, y, grp = tr.X[it][:, D.ALL_COLS], tr.y[it], tr.frame_id()[it]
    P = np.zeros((len(it), D.N_CLASSES), np.float32)
    present = np.unique(y)
    for k, (a, b) in enumerate(GroupKFold(n_folds).split(X, y, grp)):
        pk = np.unique(y[a])
        m = _xgb(seed=k)
        m.fit(X[a], np.searchsorted(pk, y[a]), verbose=False)
        P[np.ix_(b, pk)] = m.predict_proba(X[b])
        S.log(f"[S0] confident learning fold {k + 1}/{n_folds}")
    t = np.array([P[y == c, c].mean() if (y == c).any() else 1.0 for c in range(D.N_CLASSES)])

    def flags(P, y):
        above = P >= t[None]
        cand = np.where(above, P, -1)
        best = cand.argmax(1)
        has = above.any(1)
        return has & (best != y), np.where(has, best, y)

    f_tr, guess_tr = flags(P, y)
    C = np.zeros((D.N_CLASSES, D.N_CLASSES))
    np.add.at(C, (y, guess_tr), 1)
    m = _xgb(seed=9)
    m.fit(X, np.searchsorted(present, y), verbose=False)
    Pt = np.zeros((len(te.y), D.N_CLASSES), np.float32)
    for i in range(0, len(te.y), 1_000_000):
        Pt[i : i + 1_000_000][:, present] = m.predict_proba(te.X[i : i + 1_000_000][:, D.ALL_COLS])
    f_te, guess_te = flags(Pt, te.y)
    cache = S.data.root / "data/interim" / (D.CACHE_VERSION + ("_debug" if S.cfg.get("debug") else ""))
    np.save(cache / "noise_flags_test.npy", f_te)
    return dict(thresholds=t, flag_rate_train=float(f_tr.mean()), flag_rate_test=float(f_te.mean()), C=C,
                per_class_train={D.CLASSES[c]: float(f_tr[y == c].mean()) if (y == c).any() else None
                                 for c in range(D.N_CLASSES)},
                f_te=f_te, guess_te=guess_te)


def adversarial(S, n=300_000):
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    tr = S.data["train"]
    out = {}
    for other in ("val", "test"):
        ot = S.data[other]
        a, b = _sub(tr, n), _sub(ot, n)
        X = np.concatenate([tr.X[a], ot.X[b]])[:, D.ALL_COLS]
        lab = np.r_[np.zeros(len(a)), np.ones(len(b))]
        grp = np.r_[tr.frame_id()[a], 100_000 + ot.frame_id()[b]]
        p = np.zeros(len(lab))
        imp = np.zeros(len(D.ALL_COLS))
        for k, (i, j) in enumerate(GroupKFold(3).split(X, lab, grp)):
            m = _xgb(200, seed=k)
            m.fit(X[i], lab[i], verbose=False)
            p[j] = m.predict_proba(X[j])[:, 1]
            imp += m.feature_importances_ / 3
        out[other] = dict(auc=float(roc_auc_score(lab, p)), importance=dict(zip(D.FEATS, imp)))
    return out


def run(S):
    figs = {}
    res = S.res.setdefault("mining", {})
    S.log("[S0] unique information")
    ui = unique_information(S)
    res["unique_information"] = ui
    S.log("[S0] confident learning")
    cl = confident_learning(S)
    res["confident_learning"] = {k: v for k, v in cl.items() if k not in ("f_te", "guess_te")}
    S.log("[S0] adversarial validation")
    adv = adversarial(S)
    res["adversarial"] = adv
    S.dump()

    # M1 information
    g = list(GROUPS)
    fig, ax = plt.subplots(figsize=(6.5, 3))
    yy = np.arange(len(g))
    ax.barh(yy - 0.2, [ui["groups"][k]["alone"] for k in g], 0.4, color=OI[0], label="I(Y; G) — grup sendirian")
    ax.barh(yy + 0.2, [ui["groups"][k]["unique"] for k in g], 0.4, color=OI[3], label="I(Y; G | grup lain) — informasi unik",
            hatch="///", edgecolor="white")
    ax.set_yticks(yy, g)
    ax.invert_yaxis()
    ax.set_xlabel(f"nats (estimasi via selisih cross-entropy val; H(Y) ≈ {ui['h_y']:.2f})")
    ax.set_title("Berapa banyak informasi label yang dibawa tiap grup fitur (in-FOV)", loc="left")
    ax.legend(fontsize=7)
    figs["0_1_information"] = S.fig(fig, "0_1_information")

    # M2 confident learning
    C = cl["C"]
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), gridspec_kw=dict(width_ratios=[1, 1.2, 1.1]))
    pc = cl["per_class_train"]
    ok = [c for c in D.CLASSES if pc[c] is not None]
    axs[0].barh(range(len(ok)), [pc[c] for c in ok], color=OI[3])
    axs[0].set_yticks(range(len(ok)), ok)
    axs[0].invert_yaxis()
    axs[0].set_xlabel("fraksi titik ditandai isu label")
    axs[0].set_title(f"Confident learning (latih) · total {100 * cl['flag_rate_train']:.1f}%", loc="left")
    Cn = C / C.sum(1, keepdims=True).clip(1)
    np.fill_diagonal(Cn, np.nan)
    im = axs[1].imshow(Cn, cmap="Reds", vmin=0)
    axs[1].set_xticks(range(D.N_CLASSES), D.CLASSES, rotation=60, ha="right", fontsize=6)
    axs[1].set_yticks(range(D.N_CLASSES), D.CLASSES, fontsize=6)
    axs[1].set_xlabel("label yang lebih mungkin (ŷ)")
    axs[1].set_ylabel("label tercatat")
    plt.colorbar(im, ax=axs[1], label="fraksi baris")
    axs[1].set_title("Matriks dugaan noise (diagonal disembunyikan)", loc="left")
    te = S.data["test"]
    fi = int(np.argmax([cl["f_te"][te.frame(i)].sum() for i in range(te.n_frames)]))
    sl = te.frame(fi)
    xyz = te.X_raw[sl, :3]
    f = cl["f_te"][sl]
    axs[2].scatter(xyz[~f, 0], xyz[~f, 1], s=0.2, c=D.COLORS[te.y[sl][~f]], alpha=0.35, rasterized=True)
    axs[2].scatter(xyz[f, 0], xyz[f, 1], s=2, c="black", label="ditandai", rasterized=True)
    axs[2].set_aspect("equal")
    axs[2].set_xlim(-30, 30)
    axs[2].set_ylim(-30, 30)
    axs[2].legend(fontsize=7)
    axs[2].set_title(f"Lokasi isu label · uji frame {te.keys[fi][0]}/{te.keys[fi][1]}", loc="left")
    fig.tight_layout()
    figs["0_2_confident_learning"] = S.fig(fig, "0_2_confident_learning")

    # M3 adversarial validation + sequence composition
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
    for j, (o, mk) in enumerate((("val", "o"), ("test", "s"))):
        imp = adv[o]["importance"]
        axs[0].plot(range(len(D.FEATS)), [imp[k] for k in D.FEATS], mk + "-", color=OI[j],
                    label=f"latih vs {o}: AUC {adv[o]['auc']:.3f}")
    axs[0].set_xticks(range(len(D.FEATS)), D.FEATS, rotation=60, ha="right", fontsize=6)
    axs[0].set_ylabel("gain importance")
    axs[0].set_title("Validasi adversarial (AUC 0.5 = tak terbedakan)", loc="left")
    axs[0].legend(fontsize=7)
    rows, labs = [], []
    for s in ("train", "val", "test"):
        sp = S.data[s]
        for q in np.unique(sp.seq_of_point):
            cnt = np.bincount(sp.y[sp.seq_of_point == q], minlength=D.N_CLASSES)
            rows.append(cnt / cnt.sum())
            labs.append(f"{s}·{q}")
    rows = np.array(rows)
    left = np.zeros(len(rows))
    for c in range(D.N_CLASSES):
        axs[1].barh(range(len(rows)), rows[:, c], left=left, color=D.COLORS[c], label=D.CLASSES[c])
        left += rows[:, c]
    axs[1].set_yticks(range(len(rows)), labs, fontsize=7)
    axs[1].invert_yaxis()
    axs[1].set_xlabel("komposisi kelas")
    axs[1].set_title("Komposisi kelas per split × sekuens", loc="left")
    axs[1].legend(fontsize=5.5, ncol=2, bbox_to_anchor=(1.0, 1.0), loc="upper left")
    fig.tight_layout()
    figs["0_3_adversarial_sequences"] = S.fig(fig, "0_3_adversarial_sequences")
    S.dump()
    return figs
