"""Latent-space analysis on one shared, stratified in-FOV test sample (same points in every
scenario, so the 13_comparison notebook can compute CKA between scenarios).

Per latent (input space for GBDT; z_L / z_C / z_F for neural models):
  UMAP coloured by class and by sequence, kNN purity per class, silhouette, linear probe
  (GroupKFold by frame), sequence probe (domain information), TwoNN intrinsic dimension,
  effective rank, GMM clustering vs labels (NMI/ARI), class-centroid dendrogram.
Fusion only: linear CKA between z_L, z_C, z_F; modality gap; z_L-z_C alignment of matched
vs random pairs.
"""

from __future__ import annotations

import traceback

import matplotlib.pyplot as plt
import numpy as np

from . import data as D

OI = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#6B6B6B", "#000000"]
PER_CLASS = 400


def shared_sample(data):
    return D.sample_points(data["test"], PER_CLASS, seed=42, fov_only=True)


def linear_cka(X, Y):
    X = X - X.mean(0)
    Y = Y - Y.mean(0)
    hsic = np.linalg.norm(X.T @ Y) ** 2
    return float(hsic / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)))


def twonn(X, n=3000, seed=0):
    from sklearn.neighbors import NearestNeighbors

    rng = np.random.default_rng(seed)
    X = X[rng.choice(len(X), min(n, len(X)), replace=False)]
    d, _ = NearestNeighbors(n_neighbors=3).fit(X).kneighbors(X)
    mu = d[:, 2] / np.maximum(d[:, 1], 1e-12)
    mu = mu[np.isfinite(mu) & (mu > 1)]
    return float(len(mu) / np.log(mu).sum())


def effective_rank(X):
    s = np.linalg.svd(X - X.mean(0), compute_uv=False)
    p = s / s.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def knn_purity(Z, y, k=10):
    from sklearn.neighbors import NearestNeighbors

    _, nb = NearestNeighbors(n_neighbors=k + 1).fit(Z).kneighbors(Z)
    same = (y[nb[:, 1:]] == y[:, None]).mean(1)
    return np.array([same[y == c].mean() if (y == c).any() else np.nan for c in range(D.N_CLASSES)])


def probe(Z, y, groups, n_splits=4):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler

    accs = []
    for tr, te in GroupKFold(n_splits).split(Z, y, groups):
        sc = StandardScaler().fit(Z[tr])
        clf = LogisticRegression(max_iter=300).fit(sc.transform(Z[tr]), y[tr])
        p = clf.predict(sc.transform(Z[te]))
        cls = np.unique(y[te])
        accs.append(np.mean([(p[y[te] == c] == c).mean() for c in cls]))
    return float(np.mean(accs))


def embed2d(Z, seed=0):
    try:
        import umap

        return umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=seed).fit_transform(Z), "UMAP"
    except Exception:
        from sklearn.manifold import TSNE

        return TSNE(random_state=seed, init="pca").fit_transform(Z), "t-SNE"


def run(S):
    figs = {}
    st = S.data["test"]
    idx = shared_sample(S.data)
    y = st.y[idx]
    frame = st.frame_id()[idx]
    seq = st.seq_of_point[idx]
    seqs, seq_i = np.unique(seq, return_inverse=True)
    model = S.runs[0]["model"]
    _, lat = S.runner.predict(model, "test", want=idx)
    if not lat:
        lat = {"zX": st.X[idx][:, S.runner.cols]}
    lat = {k: v for k, v in lat.items() if k != "g"}
    if S.cfg["model"] == "fusion":
        lat = {k: lat[k] for k in ("zL", "zC", "zF") if k in lat}
    ldir = S.out / "latent"
    ldir.mkdir(exist_ok=True)
    np.save(ldir / "idx.npy", idx)
    for k, v in lat.items():
        np.save(ldir / f"{k}.npy", v.astype(np.float16))
    label = {"zX": "ruang masukan", "zL": "z_L (LiDAR)", "zC": "z_C (kamera)", "zF": "z_F (fusi)"}
    if S.cfg.get("use_rgb") and S.cfg["model"] != "fusion":
        label["zL"] = "z (LiDAR + RGB)"
    res = S.res.setdefault("latent", {})
    keys = list(lat)
    emb = {}

    for k in keys:
        try:
            Z = np.nan_to_num(lat[k].astype(np.float32))
            from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
            from sklearn.mixture import GaussianMixture
            from sklearn.decomposition import PCA

            Zp = PCA(min(32, Z.shape[1]), random_state=0).fit_transform(Z) if Z.shape[1] > 32 else Z
            pur = knn_purity(Zp, y)
            gm = GaussianMixture(len(np.unique(y)), covariance_type="diag", random_state=0).fit(Zp)
            cl = gm.predict(Zp)
            res[k] = dict(
                knn_purity=dict(zip(D.CLASSES, pur)), knn_purity_mean=float(np.nanmean(pur)),
                silhouette=float(silhouette_score(Zp, y, sample_size=min(4000, len(y)), random_state=0)),
                linear_probe_bal_acc=probe(Z, y, frame), seq_probe_bal_acc=probe(Z, seq_i, frame) if len(seqs) > 1 else None,
                seq_chance=1 / len(seqs), twonn_id=twonn(Z), eff_rank=effective_rank(Z), dim=int(Z.shape[1]),
                gmm_nmi=float(normalized_mutual_info_score(y, cl)), gmm_ari=float(adjusted_rand_score(y, cl)),
            )
            emb[k] = embed2d(Zp)
        except Exception:
            S.res.setdefault("latent_failures", {})[k] = traceback.format_exc()[-1500:]
            S.log(f"[latent] {k} failed")
    keys = [k for k in keys if k in emb]
    S.dump()
    if not keys:
        return figs

    # 7.1 UMAP by class and by sequence
    fig, axs = plt.subplots(2, len(keys), figsize=(4.2 * len(keys), 7.6), squeeze=False)
    for j, k in enumerate(keys):
        E, how = emb[k]
        axs[0, j].scatter(E[:, 0], E[:, 1], s=1, c=D.COLORS[y], rasterized=True)
        axs[0, j].set_title(f"{label[k]} · {how} (warna = kelas)\nkNN-purity {res[k]['knn_purity_mean']:.2f}, "
                            f"silhouette {res[k]['silhouette']:.2f}", loc="left", fontsize=8)
        for s_, col in zip(range(len(seqs)), OI):
            m = seq_i == s_
            axs[1, j].scatter(E[m, 0], E[m, 1], s=1, color=col, label=f"seq {seqs[s_]}", rasterized=True)
        sp = res[k]["seq_probe_bal_acc"]
        axs[1, j].set_title(f"warna = sekuens · probe sekuens {sp if sp is None else round(sp, 2)} "
                            f"(peluang {res[k]['seq_chance']:.2f})", loc="left", fontsize=8)
        axs[1, j].legend(markerscale=6, fontsize=6)
        for a in axs[:, j]:
            a.set_xticks([])
            a.set_yticks([])
    for c in range(D.N_CLASSES):
        if (y == c).any():
            axs[0, 0].plot([], [], "o", color=D.COLORS[c], label=D.CLASSES[c])
    axs[0, 0].legend(fontsize=5.5, ncol=2, markerscale=1.2, loc="best")
    fig.tight_layout()
    figs["7_1_umap"] = S.fig(fig, "7_1_umap")

    # 7.2 geometry: per-class kNN purity + summary dot plot
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw=dict(width_ratios=[1.3, 1]))
    present = [c for c in range(D.N_CLASSES) if (y == c).any()]
    for j, (k, mk) in enumerate(zip(keys, "osD^")):
        axs[0].plot([res[k]["knn_purity"][D.CLASSES[c]] for c in present], range(len(present)), mk, color=OI[j],
                    label=label[k])
    axs[0].set_yticks(range(len(present)), [D.CLASSES[c] for c in present])
    axs[0].set_xlabel("kNN purity (k=10)")
    axs[0].set_title("Kemurnian tetangga per kelas", loc="left")
    axs[0].legend(fontsize=7)
    mets = [("linear_probe_bal_acc", "probe linear (bal-acc)"), ("knn_purity_mean", "kNN purity"),
            ("gmm_nmi", "NMI klaster GMM"), ("silhouette", "silhouette")]
    for j, k in enumerate(keys):
        axs[1].plot([res[k][m] for m, _ in mets], np.arange(len(mets)) + 0.12 * j, "osD^"[j], color=OI[j], label=label[k])
    axs[1].set_yticks(range(len(mets)), [n for _, n in mets])
    axs[1].set_xlabel("nilai (lebih tinggi = struktur kelas lebih jelas)")
    txt = "  ".join(f"{label[k]}: ID={res[k]['twonn_id']:.1f}, erank={res[k]['eff_rank']:.1f}/{res[k]['dim']}" for k in keys)
    axs[1].set_title("Ringkasan geometri", loc="left")
    fig.text(0.01, -0.03, "Dimensi intrinsik (TwoNN) & rank efektif — " + txt, fontsize=7)
    axs[1].legend(fontsize=7)
    fig.tight_layout()
    figs["7_2_geometry"] = S.fig(fig, "7_2_geometry")

    # 7.3 centroid dendrogram for the last (deepest / fused) latent
    from scipy.cluster.hierarchy import dendrogram, linkage

    k = keys[-1]
    Z = np.nan_to_num(lat[k].astype(np.float32))
    cent = np.stack([Z[y == c].mean(0) for c in present])
    cent = cent / np.linalg.norm(cent, axis=1, keepdims=True).clip(1e-9)
    fig, ax = plt.subplots(figsize=(6.5, 3))
    dendrogram(linkage(cent, "average", metric="cosine"), labels=[D.CLASSES[c] for c in present], ax=ax,
               leaf_rotation=40, color_threshold=0.5)
    ax.set_ylabel("jarak kosinus antarcentroid")
    ax.set_title(f"Taksonomi kelas yang dipelajari ({label[k]})", loc="left")
    figs["7_3_dendrogram"] = S.fig(fig, "7_3_dendrogram")

    # 7.4 fusion: CKA, modality gap, alignment
    if S.cfg["model"] == "fusion" and {"zL", "zC", "zF"} <= set(lat):
        zL, zC, zF = (np.nan_to_num(lat[k].astype(np.float32)) for k in ("zL", "zC", "zF"))
        names = ["zL", "zC", "zF"]
        M = np.array([[linear_cka(a, b) for b in (zL, zC, zF)] for a in (zL, zC, zF)])
        nL = zL / np.linalg.norm(zL, axis=1, keepdims=True).clip(1e-9)
        nC = zC / np.linalg.norm(zC, axis=1, keepdims=True).clip(1e-9)
        gap = float(np.linalg.norm(nL.mean(0) - nC.mean(0)))
        matched = (nL * nC).sum(1)
        rnd = (nL * nC[np.random.default_rng(0).permutation(len(nC))]).sum(1)
        same_cls = []
        for c in present:
            m = np.flatnonzero(y == c)
            same_cls.append((nL[m] * nC[np.random.default_rng(1).permutation(m)]).sum(1))
        same_cls = np.concatenate(same_cls)
        res["fusion"] = dict(cka=M, modality_gap=gap, cos_matched=float(matched.mean()), cos_same_class=float(same_cls.mean()),
                             cos_random=float(rnd.mean()))
        fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.4), gridspec_kw=dict(width_ratios=[0.8, 1.3]))
        im = axs[0].imshow(M, vmin=0, vmax=1, cmap="viridis")
        for i in range(3):
            for j in range(3):
                axs[0].text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", color="white" if M[i, j] < 0.6 else "black")
        axs[0].set_xticks(range(3), [label[n] for n in names], rotation=20)
        axs[0].set_yticks(range(3), [label[n] for n in names])
        plt.colorbar(im, ax=axs[0], label="CKA linear")
        axs[0].set_title("Kemiripan representasi antar-cabang", loc="left")
        bins = np.linspace(-1, 1, 60)
        for v, lab_, col in ((matched, "titik yang sama", OI[2]), (same_cls, "kelas sama, titik lain", OI[1]),
                             (rnd, "pasangan acak", OI[7])):
            axs[1].hist(v, bins, histtype="step", lw=1.5, color=col, density=True, label=f"{lab_} (μ={v.mean():.2f})")
        axs[1].set_xlabel("cos(z_L, z_C)")
        axs[1].set_ylabel("densitas")
        axs[1].set_title(f"Keselarasan LiDAR–kamera · modality gap {gap:.2f}", loc="left")
        axs[1].legend(fontsize=7)
        fig.tight_layout()
        figs["7_4_fusion_alignment"] = S.fig(fig, "7_4_fusion_alignment")
    S.dump()
    return figs
