"""Menghitung ulang angka laporan dari confusion matrix per frame dan menggambar semua grafik.
Jalankan dari akar repositori: .venv/bin/python report/build_data_figures.py
Hanya membaca output/ dan webui/data/points/, hanya menulis ke report/."""
import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import rellis  # noqa: E402

OUT, FIG = ROOT / "report/data", ROOT / "report/figures"
DIRS = dict(S0="05_s0_gbdt", S1="06_s1_mlp_lidar", S2="07_s2_mlp_fusion", S3="08_s3_pointunet_lidar",
            S4="09_s4_camera", S5="10_s5_gated_fusion", S6="11_s6_gated_fcm", S7="12_s7_salsanext")
REP = "10_s5_gated_fusion_rerun"
CLS = "grass tree pole water vehicle log person fence bush concrete barrier puddle mud rubble".split()
IDS = list(DIRS)
# warna menurut keluarga model: per titik (abu), LiDAR berkonteks (biru), kamera (oranye), fusi (hijau)
COL = dict(S0="#A3ABB3", S1="#7B858F", S2="#4F5963", S3="#0B4F8A", S7="#5FA3D9", S4="#D9822B", S5="#12795B", S6="#6FBF9F")
MK = dict(S0="o", S1="s", S2="D", S3="o", S4="^", S5="s", S6="D", S7="v")
mpl.rcParams.update({
    "font.family": "Liberation Sans", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "lines.linewidth": 1.1, "grid.linewidth": 0.4, "grid.color": "#DDDDDD",
    "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42, "axes.titlelocation": "left",
    "axes.formatter.use_locale": False})
W = 6.5  # lebar kolom teks (inci)


def idn(v, d=2):
    return f"{v:.{d}f}".replace(".", ",").replace("-", "\u2212")


def comma(ax, which="x", d=1):
    f = mpl.ticker.FuncFormatter(lambda v, _: idn(v, d))
    (ax.xaxis if which == "x" else ax.yaxis).set_major_formatter(f)


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02, dpi=300)
    plt.close(fig)


def iou(cm):
    cm = cm.astype(float)
    tp, s = np.diag(cm), cm.sum(1)
    out = np.full(14, np.nan)
    ok = s > 0
    out[ok] = tp[ok] / (s + cm.sum(0) - tp)[ok]
    return out


def load(d):
    return {(sc, p): np.stack([np.load(ROOT / f"output/{d}/preds/test_cm_{sc}{p}_s{k}.npy") for k in range(3)])
            for sc in ("all", "fov") for p in ("", "_post")}


CM = {i: load(d) for i, d in DIRS.items()} | {"S5r": load(REP)}
M = {i: json.loads((ROOT / f"output/{d}/metrics.json").read_text()) for i, d in DIRS.items()}
V = {i: json.loads((ROOT / f"output/{d}/viz.json").read_text()) for i, d in DIRS.items()}
CMP = json.loads((ROOT / "output/13_comparison/metrics.json").read_text())
VC = json.loads((ROOT / "output/13_comparison/viz_compare.json").read_text())
SUP = CM["S3"]["all", ""][0].sum((0, 2))
SUPF = CM["S3"]["fov", ""][0].sum((0, 2))
D = {}

# ---------------------------------------------------------------- tabel utama
main = {}
for i in IDS:
    r = {}
    for sc in ("all", "fov"):
        for p in ("", "_post"):
            c = CM[i][sc, p].sum(1)
            mi = np.array([np.nanmean(iou(x)) for x in c])
            oa = np.array([np.trace(x) / x.sum() for x in c])
            r[sc + p] = dict(miou=[mi.mean(), mi.std()], oa=[oa.mean(), oa.std()],
                             iou=[None if np.isnan(v) else float(v) for v in np.mean([iou(x) for x in c], 0)], seeds=mi.tolist())
            if p == "":  # silang dengan metrics.json
                assert abs(mi.mean() - M[i]["test"][sc]["miou"][0]) < 1e-6, (i, sc)
    m = M[i]
    r |= dict(val=m["val"]["all"]["miou"], valfov=m["val"]["fov"]["miou"], f1=m["test"]["all"]["macro_f1"],
              f1fov=m["test"]["fov"]["macro_f1"], n_params=m["n_params"], ms=m["latency_ms"], menit=m["elapsed_min"],
              chosen=m["post"]["chosen"], cal=[m["post"]["calibration_fixed"][k] for k in ("temperature", "ece_before", "ece_after")],
              auroc=V[i]["entropy_auroc_seed"], bnd=[V[i]["boundary"]["miou_boundary"], V[i]["boundary"]["miou_interior"]],
              followcam=V[i]["label_noise"]["overall"]["follows_camera"])
    lat = {k: v for k, v in m["latent"].items() if isinstance(v, dict) and "knn_purity_mean" in v}
    k = next(z for z in ("zF", "zL", "zC", "zX") if z in lat)
    r["lat"] = [lat[k][q] for q in ("knn_purity_mean", "linear_probe_bal_acc", "seq_probe_bal_acc")]
    main[i] = r
D["main"] = main
D["support"] = SUP.tolist()
D["support_fov"] = SUPF.tolist()
D["classes"] = CLS
D["counts"] = {s: M["S3"]["data"][s]["class_counts"] for s in ("train", "val", "test")}

# mIoU uji pada 10 kelas yang juga ada di validasi
v10 = np.array(D["counts"]["val"]) > 0
D["test10"] = {i: float(np.mean([np.nanmean(iou(x)[v10]) for x in CM[i]["all", ""].sum(1)])) for i in IDS}

# ---------------------------------------------------------------- per sekuens
fr = [x.split() for x in (ROOT / "data/interim/selected_frames.txt").read_text().splitlines() if x.strip() and x[0] != "#"]
sq = np.array([f[1] for f in fr if f[0] == "test"])
D["seq"] = {i: {q: [float(np.mean([np.nanmean(iou(c[sq == q].sum(0))) for c in CM[i][sc, ""]])) for sc in ("all", "fov")]
               for q in np.unique(sq)} for i in IDS}

# ---------------------------------------------------------------- bootstrap kepekaan terhadap kelas
rng = np.random.default_rng(0)
Wb = np.stack([np.bincount(p, minlength=375) for p in rng.integers(0, 375, (2000, 375))])
BOOT = {(i, sc): np.tensordot(Wb, CM[i][sc, "_post"].sum(0).reshape(375, -1), 1).reshape(-1, 14, 14)
        for i in ("S3", "S5", "S5r", "S6") for sc in ("all", "fov")}


def boot(a, sc, keep):
    f = lambda c: np.nanmean(iou(c)[keep])  # noqa: E731
    d = np.array([f(x) - f(y) for x, y in zip(BOOT[a, sc], BOOT["S3", sc])])
    pt = f(CM[a][sc, "_post"].sum((0, 1))) - f(CM["S3"][sc, "_post"].sum((0, 1)))
    seeds = [f(CM[a][sc, "_post"][k].sum(0)) - f(CM["S3"][sc, "_post"][k].sum(0)) for k in range(3)]
    return dict(d=float(pt), lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)), seeds=[float(s) for s in seeds])


THR = [1, 1000, 5000, 10000, 50000]
D["sens"] = {sc: {a: [dict(thr=t, k=int((s >= t).sum()), **boot(a, sc, s >= t)) for t in THR] for a in ("S5", "S5r", "S6")}
             for sc, s in (("all", SUP), ("fov", SUPF))}
D["common"] = {sc: {i: [float(x) for x in (lambda q: (q.mean(), q.std()))(np.array([np.nanmean(iou(c)[s >= 5000]) for c in CM[i][sc, ""].sum(1)]))]
                    for i in IDS + ["S5r"]} for sc, s in (("all", SUP), ("fov", SUPF))}
oab = {}
for sc in ("all", "fov"):
    oa = lambda i: (lambda x: (np.trace(x, axis1=1, axis2=2) / x.sum((1, 2))))(BOOT[i, sc])  # noqa: E731
    for a in ("S5", "S5r"):
        d = oa(a) - oa("S3")
        oab[f"{sc}_{a}"] = [float(d.mean()), *map(float, np.percentile(d, [2.5, 97.5]))]
D["oa_boot"] = oab
D["rare"] = {i: {w: np.round(np.mean([iou(x)[[10, 13, 5, 2]] for x in c], 0), 3).tolist() for w, c in
             (("all", CM[i]["all", ""].sum(1)), ("in", CM[i]["fov", ""].sum(1)), ("out", (CM[i]["all", ""] - CM[i]["fov", ""]).sum(1)))}
             for i in ("S3", "S5", "S5r", "S6")}
D["out_miou"] = {i: float(np.mean([np.nanmean(iou(x)) for x in (CM[i]["all", ""] - CM[i]["fov", ""]).sum(1)])) for i in ("S3", "S5", "S6")}
D["cmp"] = {k: CMP[k] for k in ("T_all", "T_fov", "T_blk")}
D["agreement"] = VC["agreement"] | {"kappa": None}
D["shap"] = {i: M[i]["xai"]["modality_shapley"] for i in ("S5", "S6")}
D["gate"] = {i: M[i]["xai"]["gate"] for i in ("S5", "S6")}

# ================================================================ grafik
# distribusi kelas
o = np.argsort(D["counts"]["train"])
fig, ax = plt.subplots(figsize=(W, 3.3))
for k, (s, lab, c) in enumerate((("train", "latih", "#0B4F8A"), ("val", "validasi", "#D9822B"), ("test", "uji", "#8A949E"))):
    v = np.array(D["counts"][s])[o]
    ax.bar(np.arange(14) + (k - 1) * 0.27, np.maximum(v, 0.8), 0.25, color=c, label=lab)
    for j, x in enumerate(v):
        if x == 0:
            ax.text(j + (k - 1) * 0.27, 1.25, "0", ha="center", fontsize=6, color=c)
ax.set_yscale("log"); ax.set_ylim(1, 3e7)
ax.set_xticks(range(14), [CLS[j] for j in o], style="italic", fontsize=6.6); ax.set_ylabel("jumlah titik (skala log)")
ax.grid(axis="y"); ax.legend(ncol=3, loc="upper left"); save(fig, "dist_kelas")

# kurva validasi
fig, axs = plt.subplots(1, 5, figsize=(W, 2.15), sharey=True)
for ax, i in zip(axs, ("S1", "S7", "S3", "S5", "S6")):
    for t in M[i]["train"]:
        h = [e["val_miou"] for e in t["hist"]]
        ax.plot(range(1, len(h) + 1), h, color=COL[i], lw=0.9, alpha=0.85)
        b = int(np.argmax(h)); ax.plot(b + 1, h[b], "o", ms=3.5, mfc="white", mec=COL[i], mew=1)
    ax.set_title(i); ax.grid(axis="y"); ax.set_xlabel("epoch"); ax.set_ylim(0.1, 0.5); comma(ax, "y", 1)
axs[0].set_ylabel("mIoU validasi"); fig.tight_layout(w_pad=0.6); save(fig, "kurva_val")

# ikhtisar
fig, axs = plt.subplots(1, 2, figsize=(W, 2.9), sharey=True)
LAB = dict(S0="S0  XGBoost", S1="S1  MLP, LiDAR", S2="S2  MLP, LiDAR + RGB", S3="S3  Point U-Net, LiDAR", S4="S4  ResNet-34 + MLP, kamera",
           S5="S5  Fusi bergerbang", S6="S6  Fusi + loss multimodal", S7="S7  SalsaNext, LiDAR")
for ax, sc, t in zip(axs, ("all", "fov"), ("(a) 360°, 14 kelas", "(b) di dalam FOV kamera, 13 kelas")):
    for j, i in enumerate(IDS):
        if sc == "all" and i == "S4":
            ax.text(0.02, j, "tidak berlaku: hanya memprediksi titik di dalam FOV", va="center", fontsize=6.3, color="#777")
            continue
        m, s = main[i][sc]["miou"]
        ax.barh(j, m, 0.62, color=COL[i]); ax.errorbar(m, j, xerr=s, color="black", lw=0.8, capsize=2)
        ax.plot(main[i][sc]["seeds"], [j] * 3, "o", ms=2, mfc="white", mec="black", mew=0.5, zorder=5)
        ax.text(max(main[i][sc]["seeds"]) + 0.012, j, idn(m, 3), va="center", fontsize=6.8, fontweight="bold" if m > 0.327 and not (sc == "all" and i != "S3") else None)
    ax.set_title(t); ax.set_xlim(0, 0.43); ax.set_xlabel("mIoU uji"); ax.grid(axis="x"); comma(ax)
axs[0].set_yticks(range(8), [LAB[i] for i in IDS]); axs[0].invert_yaxis(); axs[0].tick_params(axis="y", length=0)
fig.tight_layout(w_pad=1); save(fig, "ikhtisar")

# IoU per kelas
oc = np.argsort(-SUP)
fig, axs = plt.subplots(2, 1, figsize=(W, 4.6))
for ax, sc, sup, t in zip(axs, ("all", "fov"), (SUP, SUPF), ("(a) 360°", "(b) di dalam FOV kamera")):
    ids = [i for i in IDS if not (sc == "all" and i == "S4")]
    A = np.array([[np.nan if v is None else v for v in main[i][sc]["iou"]] for i in ids])[:, oc]
    ax.imshow(A, cmap="Blues", vmin=0, vmax=0.95, aspect="auto")
    for a in range(len(ids)):
        for b in range(14):
            if np.isnan(A[a, b]):
                ax.text(b, a, "n/a", ha="center", va="center", fontsize=6, color="#888"); continue
            best = A[a, b] == np.nanmax(A[:, b]) and A[a, b] >= 0.01
            ax.text(b, a, idn(A[a, b]), ha="center", va="center", fontsize=6.8, fontweight="bold" if best else None, color="white" if A[a, b] > 0.55 else "black")
            if best:
                ax.add_patch(plt.Rectangle((b - 0.48, a - 0.46), 0.96, 0.92, fill=False, ec="#D9822B", lw=1))
    f = lambda n: f"{n / 1e6:.1f} jt".replace(".", ",") if n >= 1e6 else (f"{n / 1e3:.0f} rb" if n >= 1e4 else (f"{n / 1e3:.1f} rb".replace(".", ",") if n >= 1000 else str(n)))  # noqa: E731
    ax.set_xticks(range(14), [f"{CLS[c]}\n{f(sup[c])}" for c in oc], fontsize=6.4)
    ax.set_yticks(range(len(ids)), ids); ax.set_title(t); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
fig.tight_layout(h_pad=1); save(fig, "iou_kelas")

# selisih berpasangan
fig, axs = plt.subplots(1, 2, figsize=(W, 2.6), sharex=True)
for ax, keys, t in ((axs[0], (("T_all", -0.16, "#0B4F8A", "bootstrap frame"), ("T_blk", 0.16, "#D9822B", "bootstrap blok sekuens")), "(a) 360°"),
                    (axs[1], (("T_fov", 0, "#0B4F8A", ""),), "(b) di dalam FOV kamera")):
    ids = [i for i in IDS if i in CMP[keys[0][0]]]
    for k, off, c, lab in keys:
        for j, i in enumerate(ids):
            r = CMP[k][i]
            ax.errorbar(r["delta"], j + off, xerr=[[r["delta"] - r["lo"]], [r["hi"] - r["delta"]]], fmt="o", ms=3.2, color=c, capsize=2, lw=1, label=lab if j == 0 and lab else None)
    ax.axvline(0, color="black", lw=0.7); ax.set_yticks(range(len(ids)), ids); ax.invert_yaxis(); ax.grid(axis="x")
    ax.set_title(t); ax.set_xlabel("selisih mIoU terhadap S3"); ax.set_xlim(-0.3, 0.05); ax.set_xticks([-0.3, -0.2, -0.1, 0]); comma(ax, "x", 1)
fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.06)); fig.tight_layout(w_pad=1.2); save(fig, "selisih")

# kepekaan terhadap kelas langka
fig, axs = plt.subplots(1, 2, figsize=(W, 3.3), gridspec_kw=dict(width_ratios=[1.12, 1]))
ax = axs[0]
d = np.mean([iou(x) for x in CM["S5"]["all", ""].sum(1)], 0) - np.mean([iou(x) for x in CM["S3"]["all", ""].sum(1)], 0)
dr = np.mean([iou(x) for x in CM["S5r"]["all", ""].sum(1)], 0) - np.mean([iou(x) for x in CM["S3"]["all", ""].sum(1)], 0)
D["contrib"] = (d / 14).tolist()
D["contrib_rep"] = (dr / 14).tolist()
for j, c in enumerate(oc):
    ax.barh(j, d[c] / 14, 0.62, color="#B5443A" if d[c] < 0 else "#12795B"); ax.plot(dr[c] / 14, j, "D", ms=2.8, mfc="white", mec="black", mew=0.7)
ax.axvline(0, color="black", lw=0.7); ax.axhline(8.5, color="#777", lw=0.7, ls=(0, (3, 2)))
ax.text(-0.0225, 8.4, "≥ 5.000 titik uji", fontsize=6.3, color="#555", va="bottom")
ax.set_yticks(range(14), [CLS[c] for c in oc], style="italic"); ax.invert_yaxis(); ax.grid(axis="x"); ax.set_xlim(-0.024, 0.007); ax.set_xticks([-0.02, -0.01, 0]); comma(ax, "x", 2)
ax.set_xlabel("sumbangan ke selisih mIoU 360° (S5 dikurangi S3)"); ax.set_title("(a) asal selisih per kelas")
ax.legend(handles=[Patch(color="#12795B", label="S5 lebih tinggi"), Patch(color="#B5443A", label="S5 lebih rendah"), Line2D([], [], marker="D", ls="", ms=3, mfc="white", mec="black", label="replikasi S5")], fontsize=6.3, loc="upper left", bbox_to_anchor=(0.0, 0.97))
ax = axs[1]
for sc, c, lab in (("all", "#0B4F8A", "360°"), ("fov", "#D9822B", "di dalam FOV")):
    for a, ls, off in (("S5", "-", -0.06), ("S5r", "--", 0.06)):
        r = D["sens"][sc][a]; y = [q["d"] for q in r]; x = np.arange(5) + off
        ax.errorbar(x, y, yerr=[[q["d"] - q["lo"] for q in r], [q["hi"] - q["d"] for q in r]], color=c, ls=ls, marker="o" if a == "S5" else "D", ms=3.2, mfc=c if a == "S5" else "white", capsize=1.8, lw=1, label=f"{lab}, {'S5' if a == 'S5' else 'replikasi'}")
ax.axhline(0, color="black", lw=0.7); ax.grid(axis="y"); comma(ax, "y", 2)
ax.set_xticks(range(5), [f"≥{str(t) if t < 1000 else str(t // 1000) + '.000'}\n{a['k']} | {b['k']}" for t, a, b in zip(THR, D["sens"]["all"]["S5"], D["sens"]["fov"]["S5"])])
ax.set_xlabel("ambang titik uji per kelas\n(jumlah kelas 360° | di dalam FOV)"); ax.set_ylabel("selisih mIoU (S5 dikurangi S3)"); ax.set_title("(b) selisih menurut ambang kelas")
ax.legend(fontsize=6.3, loc="lower right"); fig.tight_layout(w_pad=1); save(fig, "kepekaan")

# matriks kebingungan
fig, axs = plt.subplots(1, 2, figsize=(W, 3.7), sharey=True)
for ax, i in zip(axs, ("S3", "S5")):
    c = CM[i]["all", ""].sum((0, 1))[np.ix_(oc, oc)].astype(float); c /= c.sum(1, keepdims=True)
    ax.imshow(c, cmap="Blues", vmin=0, vmax=1)
    for a in range(14):
        for b in range(14):
            if c[a, b] >= 0.05: ax.text(b, a, f"{100 * c[a, b]:.0f}", ha="center", va="center", fontsize=5.8, color="white" if c[a, b] > 0.55 else "black")
    ax.set_xticks(range(14), [CLS[k] for k in oc], rotation=60, ha="right", rotation_mode="anchor", style="italic"); ax.set_yticks(range(14), [CLS[k] for k in oc], style="italic")
    ax.set_title(f"({'a' if i == 'S3' else 'b'}) {i}"); ax.set_xlabel("kelas prediksi"); ax.tick_params(length=0)
axs[0].set_ylabel("kelas label"); fig.tight_layout(w_pad=1); save(fig, "konfusi")

# jarak dan batas kelas
fig, axs = plt.subplots(1, 2, figsize=(W, 2.9))
for i in ("S0", "S1", "S2", "S7", "S3", "S5", "S6"):
    r = M[i]["post_analysis"]["range"]; axs[0].plot(r["x"], r["miou"], color=COL[i], marker=MK[i], ms=3, label=i)
    b = V[i]["boundary"]["by_distance"]; axs[1].plot(range(7), [q["acc"] for q in b], color=COL[i], marker=MK[i], ms=3)
axs[0].set_xlabel("jarak dari sensor (m)"); axs[0].set_ylabel("mIoU uji 360°"); axs[0].set_title("(a) menurut jarak sensor"); axs[0].set_ylim(0, 0.42); axs[0].set_yticks([0, 0.1, 0.2, 0.3, 0.4]); comma(axs[0], "y")
axs[1].set_xticks(range(7), ["<0,1", "0,1 s.d.\n0,2", "0,2 s.d.\n0,4", "0,4 s.d.\n0,8", "0,8 s.d.\n1,6", "1,6 s.d.\n3,2", ">3,2"], fontsize=6.3)
axs[1].set_xlabel("jarak ke titik kelas lain terdekat (m)"); axs[1].set_ylabel("akurasi titik"); axs[1].set_title("(b) menurut jarak ke batas kelas"); axs[1].set_ylim(0.4, 0.95); comma(axs[1], "y")
for ax in axs: ax.grid(axis="y")
fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=7, bbox_to_anchor=(0.5, 1.05)); fig.tight_layout(w_pad=1.2); save(fig, "jarak_batas")

# kesepakatan label
cal, ln = V["S3"]["calibration"], {i: V[i]["label_noise"]["per_class"] for i in ("S3", "S5")}
fig, axs = plt.subplots(1, 2, figsize=(W, 3.0), gridspec_kw=dict(width_ratios=[1, 1.35]))
b = cal["by_depth"]; y = [q["agree"] for q in b]
axs[0].bar(range(6), y, 0.65, color="#0B4F8A"); axs[0].errorbar(range(6), y, yerr=[[q["agree"] - q["ci"][0] for q in b], [q["ci"][1] - q["agree"] for q in b]], fmt="none", color="black", lw=0.8, capsize=2)
for j, v in enumerate(y): axs[0].text(j, 0.05, idn(v), ha="center", color="white", fontsize=6.8)
axs[0].axhline(cal["overall_agreement"], color="#D9822B", lw=1, ls="--"); axs[0].text(5.45, cal["overall_agreement"] + 0.012, "rerata 0,81", ha="right", color="#A85F14", fontsize=6.5)
axs[0].set_xticks(range(6), ["<5", "5-10", "10-15", "15-20", "20-30", "30-50"]); axs[0].set_xlabel("kedalaman (m)"); axs[0].set_ylabel("kesepakatan label"); axs[0].set_title("(a) menurut kedalaman"); axs[0].set_ylim(0, 1); comma(axs[0], "y")
pc = sorted(cal["per_class"].items(), key=lambda q: -q[1])
axs[1].bar(range(len(pc)), [q[1] for q in pc], 0.65, color=["#0B4F8A" if q[1] > 0.5 else "#B5443A" for q in pc])
for j, q in enumerate(pc): axs[1].text(j, q[1] + 0.015, idn(q[1]), ha="center", fontsize=6.5)
axs[1].set_xticks(range(len(pc)), [q[0] for q in pc], rotation=40, ha="right", rotation_mode="anchor", style="italic"); axs[1].set_ylim(0, 1); comma(axs[1], "y"); axs[1].set_title("(b) menurut kelas label LiDAR")
for ax in axs: ax.grid(axis="y")
fig.tight_layout(w_pad=1); save(fig, "label")

# permutasi
G = ["konteks lokal", "posisi xyz", "intensitas", "sudut", "range", "warna RGB", "kamera (ResNet)"]
GL = ["konteks lokal", "posisi xyz", "intensitas", "sudut", "jarak", "warna RGB", "fitur ResNet"]
ids = ["S0", "S1", "S2", "S3", "S5", "S6", "S7"]
A = np.array([[M[i]["xai"]["permutation"]["drop"].get(g, [np.nan])[0] / M[i]["xai"]["permutation"]["base"] for g in G] for i in ids])
D["perm"] = {i: {g: (None if np.isnan(v) else float(v)) for g, v in zip(GL, r)} for i, r in zip(ids, A)}
fig, ax = plt.subplots(figsize=(W * 0.78, 2.5)); ax.imshow(100 * np.nan_to_num(A), cmap="Blues", vmin=0, vmax=75, aspect="auto")
for a in range(len(ids)):
    for b in range(len(G)):
        ax.text(b, a, "n/a" if np.isnan(A[a, b]) else f"{100 * A[a, b]:.0f}%", ha="center", va="center", fontsize=6.8, color="#888" if np.isnan(A[a, b]) else ("white" if A[a, b] > 0.42 else "black"))
ax.set_xticks(range(len(G)), GL); ax.set_yticks(range(len(ids)), ids); ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
save(fig, "permutasi")

# biaya
fig, ax = plt.subplots(figsize=(W * 0.72, 2.8))
for i in IDS:
    for sc, fill in (("all", True), ("fov", False)):
        if sc == "all" and i == "S4": continue
        ax.plot(main[i]["ms"], main[i][sc]["miou"][0], MK[i], ms=6, color=COL[i], mfc=COL[i] if fill else "white", mew=1.3)
    yy = max(main[i]["fov"]["miou"][0], main[i]["all"]["miou"][0] if i != "S4" else 0)
    dx, dy = dict(S1=(1.17, -0.022), S2=(0.86, -0.012), S0=(1.16, -0.012), S6=(1.0, -0.034), S5=(1.0, 0.016)).get(i, (1.0, 0.018))
    ax.text(main[i]["ms"] * dx, yy + dy, i, ha="center", fontsize=7.5)
ax.set_xscale("log"); ax.set_xticks([3, 5, 10, 20, 50, 100], ["3", "5", "10", "20", "50", "100"]); ax.minorticks_off(); ax.set_ylim(0.13, 0.42)
ax.set_xlabel("latensi inferensi jaringan (ms per scan, skala log)"); ax.set_ylabel("mIoU uji"); ax.grid(); comma(ax, "y", 2)
ax.legend(handles=[Line2D([], [], marker="o", ls="", color="#444", label="360°"), Line2D([], [], marker="o", ls="", color="#444", mfc="white", label="di dalam FOV")], loc="lower right"); save(fig, "biaya")

# kemiripan skenario
fig, axs = plt.subplots(1, 2, figsize=(W * 0.92, 2.85))
for ax, A, t in zip(axs, (np.array(VC["agreement"]["kappa"]["K"]), np.array(CMP["cka"])), ("(a) kesepakatan prediksi (Cohen κ)", "(b) kemiripan representasi (CKA linear)")):
    ax.imshow(A, cmap="Blues", vmin=0.2, vmax=1)
    for a in range(8):
        for b in range(8):
            if a != b: ax.text(b, a, idn(A[a, b]), ha="center", va="center", fontsize=6.3, color="white" if A[a, b] > 0.68 else "black")
    ax.set_xticks(range(8), IDS); ax.set_yticks(range(8), IDS); ax.set_title(t); ax.tick_params(length=0)
fig.tight_layout(w_pad=1.2); save(fig, "kemiripan")

# contoh kualitatif (seed 0)
z = np.load(ROOT / "webui/data/points/test_points.npz", allow_pickle=True)
ptr, y, uv, fov, xyz = z["ptr"], z["y"], z["uv"], z["fov"], z["xyz"].astype(np.float32)
pred = {i: np.load(ROOT / f"output/{DIRS[i]}/preds/test_pred_s0.npy") for i in ("S1", "S3", "S5")}
C = rellis.CLASS_COLORS[1:]
for i, p in pred.items():
    c = np.bincount(y.astype(np.int64) * 14 + p, minlength=196).reshape(14, 14)
    for ref in (i, "S5r") if i == "S5" else (i,):
        r = CM[ref]["all", ""][0].sum(0); print("cek prediksi", i, "lawan", ref, np.nanmean(iou(c)).round(4), np.nanmean(iou(r)).round(4), "beda maks sel", np.abs(c - r).max())
fig, axs = plt.subplots(5, 3, figsize=(W, 6.15), gridspec_kw=dict(height_ratios=[1, 1, 0.12, 1, 1], hspace=0.05, wspace=0.03))
for ax in axs[2]: ax.axis("off")
used = set()
for b, f in enumerate((19, 15)):
    sl = slice(ptr[f], ptr[f + 1]); m = fov[sl]; im = Image.open(ROOT / f"webui/data/points/images/{z['seq'][f]}_{z['scan'][f]:06d}.jpg")
    g = np.asarray(im.convert("RGB"), float); g = 0.55 * g + 0.45 * 255
    for k, (lab, v) in enumerate((("label", y), ("prediksi S3", pred["S3"]), ("prediksi S5", pred["S5"]))):
        ax = axs[3 * b, k]; ax.imshow(g.astype(np.uint8)); u = uv[sl][m]; vv = v[sl]
        ax.scatter(u[:, 0], u[:, 1], s=1.1, c=C[vv[m]], lw=0, rasterized=True); ax.set_xlim(0, im.width); ax.set_ylim(im.height, 0); ax.axis("off")
        ax.set_title(("(a) " if b == 0 else "(b) ") * (k == 0) + lab, fontsize=7.5, pad=2); used |= set(np.unique(vv))
        ax = axs[3 * b + 1, k]; q = xyz[sl]
        ax.scatter(q[:, 0], q[:, 1], s=0.55, c=C[vv], lw=0, rasterized=True); ax.plot(0, 0, "k^", ms=4); ax.set_xlim(-30, 30); ax.set_ylim(-18.75, 18.75); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_visible(True); s.set_color("#AAA")
        if k: ax.text(0.98, 0.03, "mIoU scan " + idn(np.nanmean(iou(np.bincount(y[sl].astype(np.int64) * 14 + vv, minlength=196).reshape(14, 14)))), transform=ax.transAxes, ha="right", fontsize=6.5, bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
fig.legend(handles=[Patch(color=C[c], label=CLS[c]) for c in sorted(used)], ncol=7, loc="lower center", bbox_to_anchor=(0.5, 0.035), prop=dict(style="italic", size=7)); save(fig, "kualitatif")
D["qual"] = [[str(z["seq"][f]), int(z["scan"][f])] for f in (19, 15)]


def bersih(o):
    if isinstance(o, dict): return {str(k): bersih(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [bersih(v) for v in o]
    if isinstance(o, (float, np.floating)): return None if np.isnan(o) else float(o)
    return o


(OUT / "numbers.json").write_text(json.dumps(bersih(D), indent=1, allow_nan=False))
print("selesai"); print(D["test10"], D["common"], D["oa_boot"], D["rare"], D["out_miou"], D["qual"], D["contrib"], D["contrib_rep"], D["perm"], sep="\n")
