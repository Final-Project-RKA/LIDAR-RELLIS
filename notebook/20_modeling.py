import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <div align="center">
      <div style="display: flex; justify-content: center; align-items: center; gap: 40px;">
        <img src="https://www.its.ac.id/wp-content/uploads/2020/06/Lambang-ITS.png" width="150"/>
      </div>

      <h3>Final Project Data Mining - Preprocessing, Baseline, Ablation Study &amp; xAI</h3>

      <h2>
        Segmentasi Semantik Point Cloud LiDAR Velodyne<br>
        Berbasis Fusi Multimodal Warna RGB Kamera Basler (RELLIS-3D)
      </h2>

      <p><strong>Departemen Teknik Informatika, Institut Teknologi Sepuluh Nopember</strong></p>
    </div>

    ---

    ### **Anggota Tim**

    - **Rasya Arya Ramadhan**
    - **Benedictus Ryu Gunawan**
    - **Hilal Tsabituls Azmi**
    - **Firdaus Mangkona**
    - **Irzam Hafis Febiansyah**

    ---

    ### **Deskripsi Singkat**

    Notebook ini memeriksa hasil *preprocessing* `E002_features` (15 fitur per titik pada 1.500 frame terstratifikasi),
    melatih *baseline* **Model A** (*LiDAR-only*, 11 fitur) dan **Model B** (LiDAR+RGB, 15 fitur) dengan arsitektur
    PointMLPNet yang identik, menjalankan *ablation study* atas Model B, lalu menganalisis kedua model dengan
    *explainable AI* (xAI).

    ---

    ### **Tujuan**

    (1) Memastikan fitur hasil *preprocessing* bebas kebocoran, terstandarisasi benar, dan memahami pergeseran distribusinya.
    (2) Mengukur kontribusi fitur warna RGB secara terkontrol: Model A vs Model B, masing-masing 3 *seed*, pada seluruh
    titik 360° dan khusus titik *in-FOV*. (3) Mengukur kontribusi tiap komponen Model B dengan menghapusnya satu per satu.
    (4) Menjelaskan fitur yang dipakai model, menguji *faithfulness* atribusi dengan *ablation testing*, dan mengukur
    ketergantungan Model B pada warna. Metrik utama **mIoU** pada kelas yang ada di *ground truth*; pemilihan *checkpoint*
    hanya memakai *validation split*. Eksperimen `E003_baseline` (*parent* `E002_features`), `E004_ablation` dan
    `E005_xai` (keduanya *parent* `E003_baseline`).

    ---

    Sumber: [P. Jiang, P. Osteen, M. Wigness, S. Saripalli, RELLIS-3D Dataset: Data, Benchmarks and Analysis](https://github.com/unmannedlab/RELLIS-3D), IEEE ICRA, 2021 (CC BY-NC-SA 3.0).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Import

    Dijalankan di molab dari `/marimo/rellis/` dengan GPU. Model, *training loop*, dan metrik ada di `src/model.py`
    agar dapat dipakai ulang oleh notebook lain. Integrated Gradients dan Gradient×Input diimplementasikan langsung
    dengan `torch.autograd` agar *baseline* dan targetnya eksplisit.
    """)
    return


@app.cell
def _():
    import json
    import sys
    import time
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import torch
    from scipy.stats import ks_2samp, spearmanr
    from sklearn.decomposition import PCA
    from sklearn.feature_selection import mutual_info_classif
    from sklearn.metrics import silhouette_score
    from sklearn.model_selection import cross_val_score
    from sklearn.neighbors import KNeighborsClassifier

    ROOT = Path(mo.notebook_dir()).parent
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from src import eda_pass, features, model, rellis

    plt.rcParams.update({"figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.3, "font.size": 9})
    pd.set_option("display.max_rows", 200)
    pd.set_option("display.min_rows", 200)
    return (
        KNeighborsClassifier, PCA, Path, ROOT, cross_val_score, eda_pass, features, json, ks_2samp, mo, model,
        mutual_info_classif, np, pd, plt, rellis, silhouette_score, spearmanr, time, torch,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Setup

    ### [1.2] Konfigurasi

    Hiperparameter mengikuti proposal: AdamW (*learning rate* $10^{-3}$, *weight decay* $10^{-4}$), *cosine annealing*,
    30 *epoch*, *batch* 8.192 titik, *class-weighted cross-entropy* dengan bobot ENet. `--debug 1` melatih 2 *epoch*
    pada 300 ribu titik dengan satu *seed*, dan memperkecil sampel xAI, sebagai *smoke test*. Hasil tiap bagian
    disimpan ke folder eksperimennya sendiri (`output/E003_baseline`, `output/E004_ablation`, `output/E005_xai`).
    """)
    return


@app.cell
def _(ROOT, json, mo):
    _cli = {k.replace("-", "_"): v for k, v in mo.cli_args().items()}
    CFG = dict(
        exp_baseline="E003_baseline",
        exp_ablation="E004_ablation",
        exp_xai="E005_xai",
        parent="E002_features",
        raw_dir=str(ROOT / "data/raw"),
        interim_dir=str(ROOT / "data/interim"),
        selected_file=str(ROOT / "data/interim/selected_frames.txt"),
        seeds="0,1,2",
        epochs=30,
        batch=8192,
        lr=1e-3,
        weight_decay=1e-4,
        sample_per_split=200000,
        rgb_frames_per_split=40,
        n_boot=2000,
        per_class=400,
        ig_steps=64,
        perm_repeats=3,
        n_random_orders=5,
        calib_points=1000000,
        seed=42,
        debug=0,
        run=0,
    )
    for _k, _v in _cli.items():
        if _k in CFG and _v is not None:
            CFG[_k] = type(CFG[_k])(_v)
    if CFG["debug"]:
        CFG.update(seeds="0", epochs=2, per_class=50, ig_steps=16, perm_repeats=1, calib_points=100000,
                   **{k: CFG[k] + "_smoke" for k in ("exp_baseline", "exp_ablation", "exp_xai")})
    cfg_seeds = [int(s) for s in CFG["seeds"].split(",")]
    cfg_out_bl, cfg_out_ab, cfg_out_xai = (ROOT / "output" / CFG[k] for k in ("exp_baseline", "exp_ablation", "exp_xai"))
    for _o in (cfg_out_bl, cfg_out_ab, cfg_out_xai):
        for _d in ("figures", "runs", "models"):
            (_o / _d).mkdir(parents=True, exist_ok=True)
        (_o / "config.json").write_text(json.dumps(CFG, indent=2), encoding="utf-8")
    cfg_gate_auto = mo.app_meta().mode == "script" or bool(CFG["run"])
    cfg_run_btn = mo.ui.run_button(label="Jalankan training, ablasi, dan xAI")
    cfg_run_btn
    return CFG, cfg_gate_auto, cfg_out_ab, cfg_out_bl, cfg_out_xai, cfg_run_btn, cfg_seeds


@app.cell
def _(cfg_out_bl, features, model, plt):
    BL_FEATS = list(features.FEATURE_NAMES)
    BL_CLASSES = list(features.ACTIVE_CLASSES)
    BL_SPLITS = ("train", "val", "test")
    BL_MODELS = {"A": list(range(11)), "B": list(range(15))}
    BL_FOV = model.FOV_COL

    def bl_save(fig, name):
        fig.tight_layout()
        fig.savefig(cfg_out_bl / "figures" / f"{name}.png", dpi=110)
        plt.close(fig)
        return fig

    return BL_CLASSES, BL_FEATS, BL_FOV, BL_MODELS, BL_SPLITS, bl_save


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Load Data

    ## [1] Fitur hasil `E002_features`

    Setiap *split* berisi `X` (15 fitur, sudah distandarisasi dengan statistik *train*), `y` (label 0..13), dan
    `frame_ptr` (batas titik per frame, urutannya sama dengan `selected_frames.txt`). `scaler.npz` menyimpan
    *mean*/*std* yang dipakai, sehingga nilai fitur asli dapat direkonstruksi.
    """)
    return


@app.cell
def _(BL_SPLITS, CFG, Path, features, np):
    _dir = Path(CFG["interim_dir"])
    _missing = [p for p in [_dir / f"{s}_features.npz" for s in BL_SPLITS] + [_dir / "scaler.npz"] if not p.exists()]
    if _missing:
        raise FileNotFoundError(f"run notebook/10_features.py first; missing {_missing}")
    bl_data = {}
    for _s in BL_SPLITS:
        _z = np.load(_dir / f"{_s}_features.npz")
        bl_data[_s] = dict(X=_z["X"], y=_z["y"].astype(np.int64), ptr=_z["frame_ptr"])
        assert np.isfinite(bl_data[_s]["X"]).all(), f"non-finite features in {_s}"
        assert len(bl_data[_s]["ptr"]) - 1 == sum(1 for r in features.load_selected_frames(CFG["selected_file"]) if r[0] == _s)
    _sc = np.load(_dir / "scaler.npz")
    bl_scaler = dict(mean=_sc["mean"], std=_sc["std"])
    bl_frames = {
        _s: [(seq, fr) for sp, seq, fr in features.load_selected_frames(CFG["selected_file"]) if sp == _s] for _s in BL_SPLITS
    }
    {s: bl_data[s]["X"].shape for s in BL_SPLITS}
    return bl_data, bl_frames, bl_scaler


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # EDA

    ## [1] Analisis hasil *preprocessing*

    ### [1.1] Ringkasan per *split*

    Jumlah frame, titik, titik per frame, proporsi titik *in-FOV*, dan jumlah kelas yang hadir. Karena tidak ada
    *point cap*, jumlah titik per frame mengikuti hasil *voxel downsampling* 0,08 m.
    """)
    return


@app.cell
def _(BL_CLASSES, BL_FOV, BL_SPLITS, bl_data, np, pd):
    _rows = {}
    for _s in BL_SPLITS:
        _d = bl_data[_s]
        _ppf = np.diff(_d["ptr"])
        _rows[_s] = {
            "frames": len(_ppf), "points": len(_d["y"]), "points_per_frame_mean": round(_ppf.mean(), 1),
            "points_per_frame_min": int(_ppf.min()), "points_per_frame_max": int(_ppf.max()),
            "in_fov_%": round(100 * (_d["X"][:, BL_FOV] > 0.5).mean(), 2),
            "classes_present": int((np.bincount(_d["y"], minlength=len(BL_CLASSES)) > 0).sum()),
        }
    bl_split_table = pd.DataFrame(_rows).T
    bl_split_table
    return (bl_split_table,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### [1.2] Distribusi kelas dan bobot *loss*

    Jumlah titik per kelas setelah *preprocessing* (skala log) dan bobot ENet $w_c = [\ln(1{,}02 + f_c)]^{-1}$ yang
    dihitung hanya dari *train split*. Kolom `weight_x_freq` menunjukkan kontribusi relatif tiap kelas terhadap *loss*
    setelah pembobotan; nilai yang masih timpang berarti kelas mayoritas tetap mendominasi gradien.
    """)
    return


@app.cell
def _(BL_CLASSES, BL_SPLITS, bl_data, bl_save, model, np, pd, plt):
    _cnt = pd.DataFrame({s: np.bincount(bl_data[s]["y"], minlength=len(BL_CLASSES)) for s in BL_SPLITS}, index=BL_CLASSES)
    bl_weights = model.enet_weights(bl_data["train"]["y"])
    _f = _cnt["train"] / _cnt["train"].sum()
    bl_class_table = _cnt.assign(
        train_freq_pct=100 * _f, enet_weight=bl_weights, weight_x_freq_pct=100 * bl_weights * _f / (bl_weights * _f).sum()
    )
    _fig, _ax = plt.subplots(figsize=(12, 3.8))
    _cnt.replace(0, np.nan).plot.bar(ax=_ax, logy=True, width=0.8)
    _ax.set(ylabel="jumlah titik (log)", title="Distribusi kelas setelah preprocessing per split (E002)")
    bl_save(_fig, "1_2_class_counts")
    bl_class_table.round(3)
    return bl_class_table, bl_weights


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### [1.3] Pemeriksaan standarisasi dan *masking*

    Fitur LiDAR di *train* seharusnya bermean 0 dan bersimpangan baku 1. Fitur RGB distandarisasi hanya pada titik
    *in-FOV*, dan titik di luar FOV harus bernilai tepat 0 setelah standarisasi. Statistik *val*/*test* boleh menyimpang
    dari 0/1 karena memakai statistik *train*; besarnya simpangan adalah ukuran pergeseran distribusi.
    """)
    return


@app.cell
def _(BL_FEATS, BL_FOV, BL_SPLITS, bl_data, np, pd):
    _rows = []
    for _s in BL_SPLITS:
        _X = bl_data[_s]["X"]
        _fov = _X[:, BL_FOV] > 0.5
        for _j, _n in enumerate(BL_FEATS[:BL_FOV]):
            _v = _X[_fov, _j] if _j >= 11 else _X[:, _j]
            _rows.append(dict(split=_s, feature=_n, mean=_v.mean(), std=_v.std()))
        _rows.append(dict(split=_s, feature="rgb_out_of_fov_max_abs", mean=np.abs(_X[~_fov, 11:14]).max(), std=np.nan))
    bl_scale_check = pd.DataFrame(_rows).pivot(index="feature", columns="split", values=["mean", "std"])
    _tr = bl_scale_check[("mean", "train")].drop("rgb_out_of_fov_max_abs")
    # E002 fit_scaler accumulates mean/std in float32 over 17.8 M rows, so train means are not exactly 0
    assert np.abs(_tr).max() < 0.1, "train features are badly centred"
    bl_scale_dev = dict(max_abs_train_mean=float(np.abs(_tr).max()), worst=str(np.abs(_tr).idxmax()))
    assert bl_scale_check.loc["rgb_out_of_fov_max_abs", ("mean", "train")] == 0
    bl_scale_check.round(3)
    return bl_scale_check, bl_scale_dev


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### [1.4] Sebaran fitur per *split*

    Histogram tiap fitur terstandarisasi pada sampel acak per *split* (RGB hanya titik *in-FOV*). Sumbu x dipotong pada
    persentil 0,5–99,5 agar ekor panjang tidak menyembunyikan bentuk distribusi.
    """)
    return


@app.cell
def _(BL_FEATS, BL_FOV, BL_SPLITS, CFG, bl_data, np):
    _rng = np.random.default_rng(CFG["seed"])
    bl_sample = {}
    for _s in BL_SPLITS:
        _n = len(bl_data[_s]["y"])
        _idx = np.sort(_rng.choice(_n, min(CFG["sample_per_split"], _n), replace=False))
        bl_sample[_s] = dict(X=bl_data[_s]["X"][_idx], y=bl_data[_s]["y"][_idx])
    bl_sample_fov = {s: bl_sample[s]["X"][:, BL_FOV] > 0.5 for s in BL_SPLITS}
    len(BL_FEATS)
    return bl_sample, bl_sample_fov


@app.cell
def _(BL_FEATS, BL_FOV, BL_SPLITS, bl_sample, bl_sample_fov, bl_save, np, plt):
    _fig, _axes = plt.subplots(3, 5, figsize=(16, 8.5))
    for _j, _ax in enumerate(_axes.ravel()):
        _name = BL_FEATS[_j]
        _vals = {s: (bl_sample[s]["X"][bl_sample_fov[s], _j] if 11 <= _j < BL_FOV else bl_sample[s]["X"][:, _j]) for s in BL_SPLITS}
        _lo, _hi = np.percentile(np.concatenate(list(_vals.values())), [0.5, 99.5])
        _bins = np.linspace(_lo, _hi + 1e-6, 50)
        for _s in BL_SPLITS:
            _ax.hist(_vals[_s], bins=_bins, density=True, histtype="step", label=_s)
        _ax.set_title(_name)
    _axes[0, 0].legend(fontsize=7)
    _fig.suptitle(f"Sebaran fitur terstandarisasi per split (sampel {len(bl_sample['train']['y']):,} titik/split)")
    bl_save(_fig, "1_4_feature_hist")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### [1.5] Pergeseran distribusi antar-*split* setelah *preprocessing*

    Statistik Kolmogorov–Smirnov (KS) antara *train* dan *val*/*test* untuk tiap fitur (RGB hanya *in-FOV*). Pada sampel
    sebesar ini p-value hampir selalu kecil, sehingga yang dibaca adalah besar statistik KS. Pada EDA (`E001_eda`) KS
    warna mentah *train* vs *val* adalah 0,37–0,38.
    """)
    return


@app.cell
def _(BL_FEATS, BL_FOV, bl_sample, bl_sample_fov, ks_2samp, pd):
    _rows = {}
    for _o in ("val", "test"):
        _rows[f"train vs {_o}"] = {
            n: ks_2samp(
                bl_sample["train"]["X"][bl_sample_fov["train"], j] if 11 <= j < BL_FOV else bl_sample["train"]["X"][:, j],
                bl_sample[_o]["X"][bl_sample_fov[_o], j] if 11 <= j < BL_FOV else bl_sample[_o]["X"][:, j],
            ).statistic
            for j, n in enumerate(BL_FEATS)
        }
    bl_ks = pd.DataFrame(_rows)
    bl_ks.round(4)
    return (bl_ks,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### [1.6] Efek normalisasi eksposur RGB

    E002 menormalisasi warna per frame dengan *percentile stretch* p2–p98 per kanal. Untuk menilai efeknya, sejumlah frame
    per *split* dibaca ulang dari arsip mentah: warna piksel di posisi proyeksi titik diambil sebelum (RGB mentah /255)
    dan sesudah normalisasi. Bila normalisasi berhasil, statistik KS *train* vs *val*/*test* turun.
    """)
    return


@app.cell
def _(BL_SPLITS, CFG, bl_frames, features, ks_2samp, np, pd, rellis):
    from src import eda_pass as _eda_pass

    _zips = dict(vel_bin="vel_bin.zip", vel_label="vel_label.zip", images="images.zip", vel2os1="vel2os1.zip",
                 transforms="transforms.zip", camera_info="camera_info.zip")
    bl_arch = rellis.RellisArchive(CFG["raw_dir"], _zips)
    _rng = np.random.default_rng(CFG["seed"])
    _calib = {}
    _rgb = {s: {"raw": [], "norm": [], "seq": []} for s in BL_SPLITS}
    for _s in BL_SPLITS:
        _pick = _rng.choice(len(bl_frames[_s]), min(CFG["rgb_frames_per_split"], len(bl_frames[_s])), replace=False)
        for _i in _pick:
            _seq, _fr = bl_frames[_s][_i]
            if _seq not in _calib:
                _c = rellis.load_calib(bl_arch, _seq)
                _calib[_seq] = (_eda_pass.cam_from_vel(_c), _c["K"])
            _pts = rellis.read_bin(bl_arch.read("vel_bin", _seq, _fr))
            _u, _v, _, _m = rellis.project(_pts[:, :3].astype(np.float64), *_calib[_seq])
            _img = rellis.decode_image(bl_arch.read("images", _seq, _fr))
            _ui, _vi = _u[_m].astype(int), _v[_m].astype(int)
            _sel = _rng.choice(len(_ui), min(3000, len(_ui)), replace=False)
            _rgb[_s]["raw"].append(_img[_vi[_sel], _ui[_sel]] / 255.0)
            _rgb[_s]["norm"].append(features.normalize_rgb_exposure(_img)[_vi[_sel], _ui[_sel]])
            _rgb[_s]["seq"].append(np.full(len(_sel), _seq))
    bl_rgb = {s: {k: np.concatenate(v) for k, v in d.items()} for s, d in _rgb.items()}
    _rows = []
    for _kind in ("raw", "norm"):
        for _o in ("val", "test"):
            for _c, _ch in enumerate("rgb"):
                _rows.append(dict(rgb=_kind, pair=f"train vs {_o}", channel=_ch,
                                  ks=ks_2samp(bl_rgb["train"][_kind][:, _c], bl_rgb[_o][_kind][:, _c]).statistic))
    bl_rgb_ks = pd.DataFrame(_rows).pivot(index=["pair", "channel"], columns="rgb", values="ks")
    bl_rgb_ks["reduction_%"] = 100 * (1 - bl_rgb_ks["norm"] / bl_rgb_ks["raw"])
    bl_rgb_ks.round(4)
    return bl_rgb, bl_rgb_ks


@app.cell
def _(BL_SPLITS, bl_rgb, bl_save, np, pd, plt):
    _rows = []
    for _s in BL_SPLITS:
        for _seq in np.unique(bl_rgb[_s]["seq"]):
            _m = bl_rgb[_s]["seq"] == _seq
            for _kind in ("raw", "norm"):
                _rows.append(dict(split=_s, seq=_seq, rgb=_kind, **dict(zip("rgb", bl_rgb[_s][_kind][_m].mean(0)))))
    bl_seq_color = pd.DataFrame(_rows)
    _fig, _axes = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True)
    for _ax, _kind in zip(_axes, ("raw", "norm")):
        _d = bl_seq_color[bl_seq_color.rgb == _kind]
        _lab = _d.split + "/" + _d.seq
        _x = np.arange(len(_d))
        for _k, (_ch, _col) in enumerate(zip("rgb", ("tab:red", "tab:green", "tab:blue"))):
            _ax.bar(_x + (_k - 1) * 0.27, _d[_ch], width=0.27, color=_col, label=_ch)
        _ax.set_xticks(_x, _lab, rotation=45, ha="right")
        _ax.set(title=f"Rerata warna titik in-FOV per split/sekuens — {_kind}", ylabel="nilai kanal [0–1]")
    _axes[0].legend()
    bl_save(_fig, "1_6_color_by_sequence")
    bl_seq_color.round(3)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### [1.7] Korelasi antarfitur

    Korelasi Spearman pada sampel *train* (RGB pada titik *in-FOV*). Fitur yang sangat berkorelasi (mis. `range` dengan
    posisi) membawa informasi yang tumpang tindih; ini penting untuk membaca hasil ablasi dan *permutation importance*
    nanti, karena menghapus satu fitur dapat ditutupi oleh fitur pasangannya.
    """)
    return


@app.cell
def _(BL_FEATS, BL_FOV, bl_sample, bl_sample_fov, bl_save, np, plt, spearmanr):
    _X = bl_sample["train"]["X"][bl_sample_fov["train"]][:, :BL_FOV]
    bl_corr = spearmanr(_X).statistic
    _fig, _ax = plt.subplots(figsize=(7.5, 6.5))
    _im = _ax.imshow(bl_corr, cmap="RdBu_r", vmin=-1, vmax=1)
    _ax.set_xticks(range(BL_FOV), BL_FEATS[:BL_FOV], rotation=60, ha="right")
    _ax.set_yticks(range(BL_FOV), BL_FEATS[:BL_FOV])
    for (_i, _j), _v in np.ndenumerate(bl_corr):
        if abs(_v) >= 0.5 and _i != _j:
            _ax.text(_j, _i, f"{_v:.2f}", ha="center", va="center", fontsize=6)
    _ax.grid(False)
    _fig.colorbar(_im, ax=_ax, label="Spearman ρ")
    _ax.set_title(f"Korelasi Spearman fitur (train in-FOV, n={len(_X):,})")
    bl_save(_fig, "1_7_feature_corr")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### [1.8] Profil fitur per kelas dan *mutual information*

    Kiri: rerata fitur terstandarisasi per kelas (*train*, RGB pada *in-FOV*). Kanan: *mutual information* (MI) tiap
    fitur dengan label pada sampel seimbang titik *in-FOV* (maksimal 3.000 titik per kelas), untuk semua kelas dan untuk
    empat kelas permukaan datar (`grass`, `concrete`, `puddle`, `mud`).
    """)
    return


@app.cell
def _(BL_CLASSES, BL_FEATS, BL_FOV, CFG, bl_data, bl_save, mutual_info_classif, np, pd, plt):
    _X, _y = bl_data["train"]["X"], bl_data["train"]["y"]
    _fov = _X[:, BL_FOV] > 0.5
    _prof = np.stack([
        np.r_[_X[_y == c, :11].mean(0), _X[(_y == c) & _fov, 11:14].mean(0) if ((_y == c) & _fov).any() else np.full(3, np.nan)]
        for c in range(len(BL_CLASSES))
    ])
    _rng = np.random.default_rng(CFG["seed"])
    _idx = np.concatenate([_rng.choice(np.flatnonzero((_y == c) & _fov), min(3000, ((_y == c) & _fov).sum()), replace=False)
                           for c in range(len(BL_CLASSES)) if ((_y == c) & _fov).sum() > 0])
    _flat = [BL_CLASSES.index(n) for n in ("grass", "concrete", "puddle", "mud")]
    _iflat = _idx[np.isin(_y[_idx], _flat)]
    bl_mi = pd.DataFrame({
        "14 kelas": mutual_info_classif(_X[_idx, :BL_FOV], _y[_idx], random_state=CFG["seed"]),
        "kelas datar": mutual_info_classif(_X[_iflat, :BL_FOV], _y[_iflat], random_state=CFG["seed"]),
    }, index=BL_FEATS[:BL_FOV])
    _fig, _axes = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw=dict(width_ratios=[1.6, 1]))
    _im = _axes[0].imshow(_prof, cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
    _axes[0].set_xticks(range(BL_FOV), BL_FEATS[:BL_FOV], rotation=60, ha="right")
    _axes[0].set_yticks(range(len(BL_CLASSES)), BL_CLASSES)
    _axes[0].grid(False)
    _fig.colorbar(_im, ax=_axes[0], label="rerata z-score")
    _axes[0].set_title("Profil fitur per kelas (train)")
    bl_mi.sort_values("14 kelas").plot.barh(ax=_axes[1])
    _axes[1].set(xlabel="mutual information [nats]", title=f"MI fitur vs kelas (in-FOV, n={len(_idx):,})")
    bl_save(_fig, "1_8_class_profile_mi")
    bl_mi.round(3)
    return (bl_mi,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Approach 1: Baseline PointMLPNet — Model A vs Model B

    ## 4. Modeling

    ### [4.1] Pelatihan

    Kedua model memakai arsitektur, *loss*, *optimizer*, *seed*, dan urutan *batch* yang sama; satu-satunya perbedaan
    adalah 4 kolom input RGB/FOV. *Checkpoint* dipilih dari *epoch* dengan val mIoU tertinggi (10 kelas yang hadir di
    *val*). Hasil tiap *run* disimpan di `output/E003_baseline/runs/` dan dimuat ulang bila sudah ada.
    """)
    return


@app.cell
def _(BL_FOV, BL_MODELS, CFG, bl_data, bl_weights, cfg_gate_auto, cfg_out_bl, cfg_run_btn, cfg_seeds, json, mo, model, np, time, torch):
    mo.stop(not (cfg_gate_auto or cfg_run_btn.value), mo.md("Klik **Jalankan training, ablasi, dan xAI** untuk mulai."))
    _dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    _tr = bl_data["train"]
    if CFG["debug"]:
        _sub = np.sort(np.random.default_rng(0).choice(len(_tr["y"]), 300000, replace=False))
        _tr = dict(X=_tr["X"][_sub], y=_tr["y"][_sub])
    _Xtr = torch.from_numpy(_tr["X"]).to(_dev)
    _ytr = torch.from_numpy(_tr["y"]).to(_dev)
    _Xva = torch.from_numpy(bl_data["val"]["X"]).to(_dev)
    _Xte = torch.from_numpy(bl_data["test"]["X"]).to(_dev)
    _yva, _yte = bl_data["val"]["y"], bl_data["test"]["y"]
    _fva, _fte = bl_data["val"]["X"][:, BL_FOV] > 0.5, bl_data["test"]["X"][:, BL_FOV] > 0.5
    bl_runs = {}
    for _m, _cols in BL_MODELS.items():
        _c = torch.as_tensor(_cols, device=_dev)
        for _seed in cfg_seeds:
            _key = f"{_m}_s{_seed}"
            _jf = cfg_out_bl / "runs" / f"{_key}.json"
            if _jf.exists() and not CFG["debug"]:
                bl_runs[_key] = json.loads(_jf.read_text())
                continue
            _t0 = time.time()
            _net, _hist = model.train_model(
                _Xtr[:, _c], _ytr, _Xva[:, _c], _yva, seed=_seed, class_weights=bl_weights, epochs=CFG["epochs"],
                batch=CFG["batch"], lr=CFG["lr"], weight_decay=CFG["weight_decay"],
                log=lambda s, k=_key: print(k, s, flush=True),
            )
            _val, _ = model.evaluate(_net, _Xva[:, _c], _yva, _fva)
            _test, _pred = model.evaluate(_net, _Xte[:, _c], _yte, _fte)
            bl_runs[_key] = dict(model=_m, seed=_seed, cols=_cols, hist=_hist, val=_val, test=_test, sec=time.time() - _t0)
            torch.save(_net.state_dict(), cfg_out_bl / "models" / f"{_key}.pt")
            np.savez_compressed(cfg_out_bl / "models" / f"{_key}_test_pred.npz", pred=_pred.astype(np.uint8))
            _jf.write_text(json.dumps(bl_runs[_key]))
            print(f"RUN_DONE {_key} test mIoU {_test['all']['miou']:.4f} in {time.time() - _t0:.0f}s", flush=True)
    print("TRAIN_DONE", flush=True)
    return (bl_runs,)


@app.cell
def _(bl_runs, bl_save, plt):
    _fig, _axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for _k, _r in bl_runs.items():
        _ls = "-" if _r["model"] == "A" else "--"
        _ep = [h["epoch"] for h in _r["hist"]]
        _axes[0].plot(_ep, [h["train_loss"] for h in _r["hist"]], _ls, label=_k)
        _axes[1].plot(_ep, [h["val_miou"] for h in _r["hist"]], _ls, label=_k)
    _axes[0].set(xlabel="epoch", ylabel="weighted CE", title="Training loss")
    _axes[1].set(xlabel="epoch", ylabel="val mIoU (10 kelas)", title="Validation mIoU per epoch")
    _axes[1].legend(fontsize=7, ncol=2)
    bl_save(_fig, "4_1_training_curves")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Evaluation

    ### [5.1] Ringkasan metrik

    Rerata ± simpangan baku antar-*seed*. mIoU dan *macro F1* dirata-ratakan pada kelas yang memiliki *support* di
    *ground truth* *split* tersebut (10 kelas di *val*, 14 di *test*). Cakupan `all` = seluruh titik 360°, `fov` =
    titik *in-FOV*.
    """)
    return


@app.cell
def _(bl_runs, pd):
    _rows = []
    for _k, _r in bl_runs.items():
        for _split in ("val", "test"):
            for _scope in ("all", "fov"):
                _m = _r[_split][_scope]
                _rows.append(dict(model=_r["model"], seed=_r["seed"], split=_split, scope=_scope, oa=_m["oa"], miou=_m["miou"],
                                  macro_f1=_m["macro_f1"], weighted_f1=_m["weighted_f1"]))
    bl_metrics_long = pd.DataFrame(_rows)
    bl_summary = bl_metrics_long.groupby(["split", "scope", "model"])[["oa", "miou", "macro_f1", "weighted_f1"]].agg(["mean", "std"])
    bl_summary.round(4)
    return bl_metrics_long, bl_summary


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### [5.2] IoU per kelas: Model A vs Model B

    IoU *test* per kelas (rerata antar-*seed*) dan selisih $\Delta\text{IoU} = \text{IoU}_B - \text{IoU}_A$ dengan
    simpangan baku selisih per *seed* berpasangan. Selisih yang lebih kecil dari simpangan bakunya tidak dianggap nyata.
    """)
    return


@app.cell
def _(BL_CLASSES, bl_runs, bl_save, cfg_seeds, np, pd, plt):
    _rows = []
    for _scope in ("all", "fov"):
        _ia = np.array([bl_runs[f"A_s{s}"]["test"][_scope]["iou"] for s in cfg_seeds], float)
        _ib = np.array([bl_runs[f"B_s{s}"]["test"][_scope]["iou"] for s in cfg_seeds], float)
        _sup = bl_runs[f"A_s{cfg_seeds[0]}"]["test"][_scope]["support"]
        for _c, _n in enumerate(BL_CLASSES):
            _d = _ib[:, _c] - _ia[:, _c]
            _rows.append(dict(scope=_scope, cls=_n, support=_sup[_c], iou_A=_ia[:, _c].mean(), iou_B=_ib[:, _c].mean(),
                              delta=_d.mean(), delta_std=_d.std(ddof=1) if len(_d) > 1 else np.nan))
    bl_per_class = pd.DataFrame(_rows)
    _fig, _axes = plt.subplots(1, 2, figsize=(14, 4), sharey=True)
    for _ax, _scope in zip(_axes, ("all", "fov")):
        _d = bl_per_class[bl_per_class.scope == _scope]
        _x = np.arange(len(_d))
        _ax.bar(_x - 0.2, _d.iou_A, 0.4, label="Model A (LiDAR-only)", color="0.55")
        _ax.bar(_x + 0.2, _d.iou_B, 0.4, label="Model B (LiDAR+RGB)", color="tab:orange", hatch="//", edgecolor="k", lw=0.3)
        _ax.set_xticks(_x, _d.cls, rotation=60)
        _ax.set(title=f"IoU per kelas, test ({_scope})", ylabel="IoU")
    _axes[0].legend()
    bl_save(_fig, "5_2_per_class_iou")
    bl_per_class.round(4)
    return (bl_per_class,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### [5.3] *Confusion matrix* titik *in-FOV*

    *Confusion matrix* ternormalisasi per baris (*recall*) pada titik *in-FOV* *test*, dijumlahkan dari semua *seed*.
    Panel kanan adalah selisih B − A: merah berarti Model B lebih sering memprediksi kolom tersebut.
    """)
    return


@app.cell
def _(BL_CLASSES, BL_FOV, bl_data, bl_save, cfg_out_bl, cfg_seeds, model, np, plt):
    _y = bl_data["test"]["y"]
    _fov = bl_data["test"]["X"][:, BL_FOV] > 0.5
    bl_test_pred = {f"{m}_s{s}": np.load(cfg_out_bl / "models" / f"{m}_s{s}_test_pred.npz")["pred"].astype(np.int64)
                    for m in ("A", "B") for s in cfg_seeds}
    _cm = {m: sum(model.confusion(_y[_fov], bl_test_pred[f"{m}_s{s}"][_fov]) for s in cfg_seeds) for m in ("A", "B")}
    _norm = {m: _cm[m] / np.maximum(_cm[m].sum(1, keepdims=True), 1) for m in _cm}
    _fig, _axes = plt.subplots(1, 3, figsize=(19, 5.8))
    for _ax, (_t, _mat, _cmap, _lim) in zip(_axes, [("Model A", _norm["A"], "Blues", (0, 1)), ("Model B", _norm["B"], "Blues", (0, 1)),
                                                   ("B − A", _norm["B"] - _norm["A"], "RdBu_r", (-0.3, 0.3))]):
        _ax.imshow(_mat, cmap=_cmap, vmin=_lim[0], vmax=_lim[1])
        _ax.set_xticks(range(14), BL_CLASSES, rotation=70)
        _ax.set_yticks(range(14), BL_CLASSES)
        for (_i, _j), _v in np.ndenumerate(_mat):
            if abs(_v) >= 0.05:
                _ax.text(_j, _i, f"{_v:.2f}", ha="center", va="center", fontsize=5.5)
        _ax.set(title=f"{_t} — test in-FOV", xlabel="prediksi", ylabel="ground truth")
        _ax.grid(False)
    bl_save(_fig, "5_3_confusion_fov")
    return (bl_test_pred,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### [5.4] Uji berpasangan per frame

    Untuk tiap frame *test* dihitung mIoU (kelas yang hadir di frame itu) untuk A dan B, dirata-ratakan antar-*seed*,
    lalu selisih B − A di-*bootstrap* atas frame (2.000 ulangan). Frame adalah unit yang lebih independen daripada titik,
    sehingga interval ini lebih jujur daripada interval berbasis titik.
    """)
    return


@app.cell
def _(BL_FOV, CFG, bl_data, bl_save, bl_test_pred, cfg_seeds, model, np, pd, plt):
    _y, _ptr = bl_data["test"]["y"], bl_data["test"]["ptr"]
    _fov = bl_data["test"]["X"][:, BL_FOV] > 0.5
    _rows = []
    for _f in range(len(_ptr) - 1):
        _sl = slice(_ptr[_f], _ptr[_f + 1])
        _r = dict(frame=_f)
        for _scope, _mask in (("all", np.ones(_ptr[_f + 1] - _ptr[_f], bool)), ("fov", _fov[_sl])):
            if _mask.sum() == 0:
                continue
            for _m in ("A", "B"):
                _r[f"{_m}_{_scope}"] = np.mean([model.metrics_from_cm(model.confusion(_y[_sl][_mask], bl_test_pred[f"{_m}_s{s}"][_sl][_mask]))["miou"]
                                               for s in cfg_seeds])
        _rows.append(_r)
    bl_frame = pd.DataFrame(_rows)
    _rng = np.random.default_rng(CFG["seed"])
    _res = {}
    for _scope in ("all", "fov"):
        _d = (bl_frame[f"B_{_scope}"] - bl_frame[f"A_{_scope}"]).dropna().to_numpy()
        _boot = np.array([_rng.choice(_d, len(_d)).mean() for _ in range(CFG["n_boot"])])
        _res[_scope] = dict(n_frames=len(_d), mean_delta=_d.mean(), ci_low=np.percentile(_boot, 2.5), ci_high=np.percentile(_boot, 97.5),
                            frac_frames_B_better=(_d > 0).mean())
    bl_paired = pd.DataFrame(_res).T
    _fig, _ax = plt.subplots(figsize=(7, 3.5))
    for _scope in ("all", "fov"):
        _ax.hist((bl_frame[f"B_{_scope}"] - bl_frame[f"A_{_scope}"]).dropna(), bins=40, histtype="step", label=_scope)
    _ax.axvline(0, color="k", lw=0.8)
    _ax.set(xlabel="Δ mIoU per frame (B − A)", ylabel="jumlah frame", title=f"Selisih per frame, test (n={len(bl_frame)} frame)")
    _ax.legend()
    bl_save(_fig, "5_4_paired_frames")
    bl_paired.round(4)
    return (bl_paired,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Ringkasan hasil

    ### [6.1] Ringkasan terhitung
    """)
    return


@app.cell
def _(bl_ks, bl_paired, bl_per_class, bl_rgb_ks, bl_scale_dev, bl_summary, cfg_out_bl, json, mo):
    _s = bl_summary
    _get = lambda split, scope, m: (_s.loc[(split, scope, m), ("miou", "mean")], _s.loc[(split, scope, m), ("miou", "std")])
    bl_result = {
        f"{split}_{scope}_miou_{m}": list(_get(split, scope, m)) for split in ("val", "test") for scope in ("all", "fov") for m in ("A", "B")
    }
    bl_result.update(paired=bl_paired.to_dict(), top_gain=bl_per_class[bl_per_class.scope == "fov"].nlargest(3, "delta")[["cls", "delta"]].to_dict("records"),
                     top_loss=bl_per_class[bl_per_class.scope == "fov"].nsmallest(3, "delta")[["cls", "delta"]].to_dict("records"),
                     ks_after_preprocessing=bl_ks.round(4).to_dict(), scale_deviation=bl_scale_dev,
                     rgb_ks=[dict(pair=k[0], channel=k[1], **v) for k, v in bl_rgb_ks.round(4).to_dict(orient="index").items()])
    (cfg_out_bl / "metrics.json").write_text(json.dumps(bl_result, indent=2, default=float))
    print("E003_BASELINE_DONE", flush=True)
    mo.md("\n".join(f"- `{k}`: {v[0]:.4f} ± {v[1]:.4f}" for k, v in bl_result.items() if k.endswith(("_A", "_B"))))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### [6.2] Catatan

    Angka berasal dari run penuh `E003_baseline` (3 *seed* per model, ±2 menit per *run* di GPU molab).

    **Preprocessing (`E002_features`).**

    1. Tidak ada NaN/Inf, dan warna titik di luar FOV tepat 0 setelah standarisasi ([1.3]). Statistik *scaler* hanya
       di-*fit* pada *train*, jadi tidak ada kebocoran dari *val*/*test*.
    2. **Temuan bug kecil:** *mean* fitur *train* setelah *z-score* tidak tepat 0 (terburuk `log_density_local`
       −0,069; `intensity` +0,054), dan simpangan baku menyimpang hingga 3,5%. Penyebabnya, `features.fit_scaler`
       menghitung *mean*/*std* dalam `float32` sepanjang *axis* 0 atas 17,8 juta baris. Dampaknya kecil karena setiap
       `Linear` langsung diikuti `BatchNorm1d`, tetapi perbaikan (`dtype=np.float64`) perlu dijadikan eksperimen
       *preprocessing* baru, bukan ditimpa ke `E002_features`.
    3. **Normalisasi eksposur p2–p98 bekerja** ([1.6]). Statistik KS warna *train* vs *val* turun dari 0,34–0,38
       (mentah) ke 0,07–0,17, dan *train* vs *test* dari 0,22–0,26 ke 0,04–0,12 (penurunan 52–82% per kanal).
       Setelah *preprocessing*, KS terbesar justru ada pada `r_norm` *train* vs *val* (0,172) dan `z_std_local` (0,108).
    4. Bobot ENet berkisar 2,8 (`bush`) sampai 50,4 (`pole`), rasio ±18×. Setelah dikalikan frekuensi, `bush`,
       `grass`, dan `tree` tetap menyumbang ±59% *loss*, sedangkan `pole`, `water`, dan `vehicle` masing-masing
       ≤ 0,2% ([1.2]). Pembobotan ini belum cukup untuk kelas yang sangat langka.

    **Baseline Model A vs B.**

    5. **mIoU absolut rendah untuk kedua model.** *Test* 360°: A 0,158 ± 0,003, B 0,159 ± 0,002; *in-FOV*: A 0,149 ±
       0,003, B 0,154 ± 0,004. *Overall accuracy* 360° ±0,565 dan *weighted F1* ±0,60. Kelas `pole`, `water`,
       `vehicle`, `fence`, `barrier`, dan `rubble` hampir tidak pernah benar (IoU < 0,02). Model *point-wise* tanpa
       konteks tetangga, label transfer yang ber-*noise*, dan kelas yang sangat jarang membatasi performa.
    6. **Fitur warna membantu kelas yang diprediksi proposal, tetapi juga merugikan kelas lain.** Pada titik *in-FOV*,
       IoU B − A: `concrete` +0,134 ± 0,015, `grass` +0,063 ± 0,008, `mud` +0,028 ± 0,005, `puddle` +0,015 ± 0,020;
       sebaliknya `bush` −0,086 ± 0,012 dan `tree` −0,063 ± 0,008. Warna memisahkan permukaan datar, tetapi membuat
       vegetasi tinggi lebih sering tertukar ([5.3]).
    7. **Secara keseluruhan selisih A vs B tidak signifikan per frame** ([5.4]). Rerata Δ mIoU per frame B − A adalah
       +0,0001 (CI 95% −0,0012 s.d. +0,0014) untuk 360° dan −0,0036 (CI 95% −0,0100 s.d. +0,0025) untuk *in-FOV*.
       Keunggulan B pada mIoU *in-FOV* gabungan (+0,005) muncul dari beberapa kelas pada frame tertentu, bukan
       perbaikan merata.
    8. ***Checkpoint* terbaik jatuh di *epoch* 2–10 dari 30**, karena val mIoU memuncak lebih awal daripada *train loss*.
       *Val split* hanya memuat 10 kelas dan berasal dari sekuens 00000/00001, sehingga pemilihan *checkpoint* bisa tidak
       mewakili *test*.

    **Batas interpretasi.** Hanya 3 *seed*; mIoU dirata-ratakan pada kelas yang memiliki *support* (10 kelas di *val*,
    14 di *test*, dengan `water` hanya 4 titik di *test* sehingga IoU-nya tidak bermakna). Label `person` diduga artefak
    transfer (`E001_eda`), jadi IoU `person` yang relatif tinggi (±0,37) tidak berarti model mengenali manusia.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Approach 2: Ablation Study

    *Ablation study* terhadap Model B (LiDAR+RGB, 15 fitur): setiap varian menghapus **satu** komponen (satu kelompok fitur,
    pembobotan kelas pada *loss*, atau *residual block*) sementara semua hal lain tetap sama, dengan 3 *seed* per varian.
    Varian `full` dan `no_rgb_fov` identik dengan Model B dan Model A di Approach 1, sehingga hasilnya dipakai ulang.

    ## 1. Setup

    ### [1.1] Daftar varian

    Setiap varian ditulis sebagai satu perubahan terhadap Model B. Indeks kolom mengikuti `features.FEATURE_NAMES`.
    """)
    return


@app.cell
def _(features, pd):
    AB_FEATS = list(features.FEATURE_NAMES)
    AB_CLASSES = list(features.ACTIVE_CLASSES)
    _all = list(range(15))
    _drop = lambda *names: [i for i in _all if AB_FEATS[i] not in names]
    # name -> (columns, class-weighted loss, residual blocks, what is removed); "reuse" maps to an E003 run
    AB_VARIANTS = {
        "full": (_all, True, 3, "— (Model B)"),
        "no_rgb": (_drop("r_norm", "g_norm", "b_norm"), True, 3, "warna r, g, b"),
        "no_fov_flag": (_drop("in_fov"), True, 3, "penanda in_fov"),
        "no_rgb_fov": (_drop("r_norm", "g_norm", "b_norm", "in_fov"), True, 3, "seluruh fitur kamera (= Model A)"),
        "no_local": (_drop("z_rel_local", "z_std_local", "log_density_local"), True, 3, "konteks lokal"),
        "no_intensity": (_drop("intensity"), True, 3, "intensity"),
        "no_xyz": (_drop("x", "y", "z"), True, 3, "posisi x, y, z"),
        "no_range": (_drop("range"), True, 3, "range"),
        "no_angles": (_drop("sin_az", "cos_az", "elevation"), True, 3, "sudut azimuth dan elevation"),
        "unweighted_ce": (_all, False, 3, "pembobotan kelas pada loss"),
        "no_resblocks": (_all, True, 0, "ketiga residual block"),
    }
    AB_REUSE = {"full": "B", "no_rgb_fov": "A"}
    pd.DataFrame({k: dict(n_features=len(v[0]), weighted_loss=v[1], res_blocks=v[2], removed=v[3]) for k, v in AB_VARIANTS.items()}).T
    return AB_CLASSES, AB_REUSE, AB_VARIANTS


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Modeling

    ### [4.1] Pelatihan semua varian

    Hasil tiap *run* disimpan di `output/E004_ablation/runs/` dan dimuat ulang bila sudah ada. *Checkpoint* dipilih
    dengan val mIoU, sama seperti *baseline*.
    """)
    return


@app.cell
def _(AB_REUSE, AB_VARIANTS, CFG, bl_data, bl_runs, cfg_gate_auto, cfg_out_ab, cfg_out_bl, cfg_run_btn, cfg_seeds, json, mo, model, np, time, torch):
    mo.stop(not (cfg_gate_auto or cfg_run_btn.value), mo.md("Klik **Jalankan training, ablasi, dan xAI** untuk mulai."))
    assert bl_runs, "baseline runs must exist before the ablation reuses them"
    _dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    _tr = bl_data["train"]
    if CFG["debug"]:
        _sub = np.sort(np.random.default_rng(0).choice(len(_tr["y"]), 300000, replace=False))
        _tr = dict(X=_tr["X"][_sub], y=_tr["y"][_sub])
    _Xtr, _ytr = torch.from_numpy(_tr["X"]).to(_dev), torch.from_numpy(_tr["y"]).to(_dev)
    _Xva, _Xte = torch.from_numpy(bl_data["val"]["X"]).to(_dev), torch.from_numpy(bl_data["test"]["X"]).to(_dev)
    _yva, _yte = bl_data["val"]["y"], bl_data["test"]["y"]
    _fva, _fte = bl_data["val"]["X"][:, model.FOV_COL] > 0.5, bl_data["test"]["X"][:, model.FOV_COL] > 0.5
    _w = model.enet_weights(bl_data["train"]["y"])
    ab_runs = {}
    for _name, (_cols, _weighted, _blocks, _) in AB_VARIANTS.items():
        _c = torch.as_tensor(_cols, device=_dev)
        for _seed in cfg_seeds:
            _key = f"{_name}_s{_seed}"
            _jf = cfg_out_ab / "runs" / f"{_key}.json"
            _reuse = cfg_out_bl / "runs" / f"{AB_REUSE.get(_name, '')}_s{_seed}.json"
            if not CFG["debug"] and _name in AB_REUSE and _reuse.exists():
                ab_runs[_key] = dict(json.loads(_reuse.read_text()), variant=_name, reused=True)
                continue
            if _jf.exists() and not CFG["debug"]:
                ab_runs[_key] = json.loads(_jf.read_text())
                continue
            _t0 = time.time()
            _net, _hist = model.train_model(
                _Xtr[:, _c], _ytr, _Xva[:, _c], _yva, seed=_seed, class_weights=_w if _weighted else None,
                epochs=CFG["epochs"], batch=CFG["batch"], lr=CFG["lr"], weight_decay=CFG["weight_decay"], n_blocks=_blocks,
                log=lambda s, k=_key: print(k, s, flush=True),
            )
            _val, _ = model.evaluate(_net, _Xva[:, _c], _yva, _fva)
            _test, _ = model.evaluate(_net, _Xte[:, _c], _yte, _fte)
            ab_runs[_key] = dict(variant=_name, seed=_seed, cols=_cols, hist=_hist, val=_val, test=_test, sec=time.time() - _t0)
            torch.save(_net.state_dict(), cfg_out_ab / "models" / f"{_key}.pt")
            _jf.write_text(json.dumps(ab_runs[_key]))
            print(f"RUN_DONE {_key} test mIoU {_test['all']['miou']:.4f} in {time.time() - _t0:.0f}s", flush=True)
    print("ABLATION_TRAIN_DONE", flush=True)
    return (ab_runs,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Evaluation

    ### [5.1] Tabel ablasi

    mIoU rerata ± simpangan baku antar-*seed*, dan selisih terhadap `full` yang dihitung berpasangan per *seed*
    ($\Delta = \text{varian} - \text{full}$ dengan *seed* yang sama). Nilai Δ negatif berarti komponen yang dihapus
    membantu; |Δ| di bawah simpangan bakunya dibaca sebagai tidak berbeda.
    """)
    return


@app.cell
def _(AB_VARIANTS, ab_runs, cfg_seeds, np, pd):
    _rows = []
    for _name, (_cols, _, _, _removed) in AB_VARIANTS.items():
        _r = dict(variant=_name, removed=_removed, n_features=len(_cols))
        for _split in ("val", "test"):
            for _scope in ("all", "fov"):
                _v = np.array([ab_runs[f"{_name}_s{s}"][_split][_scope]["miou"] for s in cfg_seeds])
                _f = np.array([ab_runs[f"full_s{s}"][_split][_scope]["miou"] for s in cfg_seeds])
                _d = _v - _f
                _r[f"{_split}_{_scope}"] = _v.mean()
                _r[f"{_split}_{_scope}_std"] = _v.std(ddof=1) if len(_v) > 1 else np.nan
                _r[f"d_{_split}_{_scope}"] = _d.mean()
                _r[f"d_{_split}_{_scope}_std"] = _d.std(ddof=1) if len(_d) > 1 else np.nan
        _rows.append(_r)
    ab_table = pd.DataFrame(_rows).set_index("variant")
    ab_table.round(4)
    return (ab_table,)


@app.cell
def _(ab_table, cfg_out_ab, np, plt):
    _fig, _axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    _d = ab_table.drop(index="full")
    _y = np.arange(len(_d))
    for _ax, _scope in zip(_axes, ("all", "fov")):
        for _k, (_split, _col, _hatch) in enumerate((("val", "0.55", ""), ("test", "tab:orange", "//"))):
            _ax.barh(_y + (_k - 0.5) * 0.38, _d[f"d_{_split}_{_scope}"], 0.38, xerr=_d[f"d_{_split}_{_scope}_std"],
                     color=_col, hatch=_hatch, edgecolor="k", lw=0.3, label=_split, capsize=2)
        _ax.axvline(0, color="k", lw=0.8)
        _ax.set_yticks(_y, _d.index)
        _ax.set(xlabel="Δ mIoU terhadap full (± std seed)", title=f"Ablasi Model B — {_scope}")
    _axes[0].legend()
    _fig.tight_layout()
    _fig.savefig(cfg_out_ab / "figures" / "5_1_ablation_delta.png", dpi=110)
    plt.close(_fig)
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### [5.2] Dampak ablasi per kelas

    $\Delta\text{IoU}$ per kelas (*test*, titik *in-FOV*, rerata antar-*seed*) untuk tiap varian terhadap `full`. Baris
    menunjukkan kelas yang paling bergantung pada komponen tertentu; misalnya kolom `no_rgb` mengukur kelas yang
    memanfaatkan warna.
    """)
    return


@app.cell
def _(AB_CLASSES, AB_VARIANTS, ab_runs, cfg_out_ab, cfg_seeds, np, pd, plt):
    _full = np.array([ab_runs[f"full_s{s}"]["test"]["fov"]["iou"] for s in cfg_seeds], float)
    ab_class_delta = pd.DataFrame({
        _name: (np.array([ab_runs[f"{_name}_s{s}"]["test"]["fov"]["iou"] for s in cfg_seeds], float) - _full).mean(0)
        for _name in AB_VARIANTS if _name != "full"
    }, index=AB_CLASSES)
    _fig, _ax = plt.subplots(figsize=(11, 6))
    _im = _ax.imshow(ab_class_delta, cmap="RdBu", vmin=-0.3, vmax=0.3, aspect="auto")
    _ax.set_xticks(range(ab_class_delta.shape[1]), ab_class_delta.columns, rotation=45, ha="right")
    _ax.set_yticks(range(len(AB_CLASSES)), AB_CLASSES)
    for (_i, _j), _v in np.ndenumerate(ab_class_delta.to_numpy()):
        if np.isfinite(_v) and abs(_v) >= 0.02:
            _ax.text(_j, _i, f"{_v:+.2f}", ha="center", va="center", fontsize=6)
    _ax.grid(False)
    _fig.colorbar(_im, ax=_ax, label="Δ IoU terhadap full (biru = turun)")
    _ax.set_title("Δ IoU per kelas akibat ablasi — test in-FOV")
    _fig.tight_layout()
    _fig.savefig(cfg_out_ab / "figures" / "5_2_class_delta.png", dpi=110)
    plt.close(_fig)
    _fig
    return (ab_class_delta,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Ringkasan hasil

    ### [6.1] Ringkasan terhitung
    """)
    return


@app.cell
def _(ab_class_delta, ab_table, cfg_out_ab, json, mo):
    _res = dict(
        table=ab_table.round(5).to_dict(orient="index"),
        class_delta_test_fov=ab_class_delta.round(5).to_dict(),
    )
    (cfg_out_ab / "metrics.json").write_text(json.dumps(_res, indent=2, default=float))
    print("E004_ABLATION_DONE", flush=True)
    _t = ab_table.drop(index="full").sort_values("d_test_all")
    mo.md("\n".join(f"- `{k}`: Δ test mIoU 360° {r.d_test_all:+.4f} ± {r.d_test_all_std:.4f}; in-FOV {r.d_test_fov:+.4f} ± {r.d_test_fov_std:.4f}"
                    for k, r in _t.iterrows()))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### [6.2] Catatan

    Angka berasal dari run penuh `E004_ablation` (11 varian × 3 *seed*; 27 *run* baru, 6 dipakai ulang dari
    `E003_baseline`). Δ adalah selisih berpasangan per *seed* terhadap `full` (Model B), ditulis sebagai rerata ± std.

    1. **Pembobotan kelas ENet merugikan mIoU.** `unweighted_ce` menaikkan mIoU di semua cakupan: *val* +0,023 ± 0,001,
       *test* 360° +0,026 ± 0,004 (0,159 → 0,185), *test* *in-FOV* +0,021 ± 0,004. Per kelas *in-FOV*, `bush` +0,126,
       `person` +0,082, `puddle` +0,053, `rubble` +0,049 naik, sedangkan `concrete` −0,081 dan `mud` −0,032 turun.
       Bobot yang besar pada kelas yang hampir tidak bisa dikenali (`pole`, `water`, `vehicle`) menggeser prediksi
       kelas mayoritas tanpa menaikkan IoU kelas langka. Ini adalah perbaikan terbesar yang ditemukan, dan menjadi
       kandidat utama eksperimen berikutnya.
    2. **Konteks geometri lokal adalah komponen terpenting.** `no_local` menurunkan mIoU *val* −0,047 ± 0,001 dan
       *test* −0,035 ± 0,002 (`tree` −0,112 dan `concrete` −0,125 IoU *in-FOV*). Hasil ini konsisten dengan
       *permutation importance* di Approach 3.
    3. **`intensity` membantu**, terutama pada *val* (−0,020 ± 0,001 bila dihapus; *test* −0,006 ± 0,000).
    4. **Warna r, g, b membantu titik *in-FOV*, tetapi penanda `in_fov` tidak.** Menghapus RGB menurunkan mIoU *test*
       *in-FOV* −0,011 ± 0,001 (*val* −0,007 ± 0,001); per kelas, `concrete` −0,143 dan `grass` −0,079, sedangkan
       `bush` +0,083 dan `tree` +0,058. Sebaliknya, menghapus penanda `in_fov` justru menaikkan *test* *in-FOV*
       +0,007 ± 0,004 (*val* +0,001 ± 0,001, tidak berbeda). Penanda ini tampaknya dipakai model sebagai jalan pintas
       lokasi (titik di depan kendaraan), bukan sebagai informasi yang berguna.
    5. **Posisi, `range`, dan sudut saling menggantikan.** Menghapus `x, y, z`, `range`, atau sudut *azimuth*/
       *elevation* satu per satu tidak menurunkan mIoU (semua |Δ| ≤ std). Ini sesuai dengan korelasi tinggi antarfitur
       tersebut (EDA [1.7]): informasinya tetap tersedia lewat fitur lain.
    6. **Kedalaman jaringan bukan pembatas.** `no_resblocks` (hanya proyeksi input dan klasifikasi) setara pada *val*
       (−0,001 ± 0,001) dan sedikit lebih baik pada *test* 360° (+0,005 ± 0,002). Performa dibatasi oleh fitur
       *point-wise* dan label, bukan kapasitas MLP.

    **Batas interpretasi.** Setiap varian menghapus satu komponen dari Model B; interaksi antarkomponen (mis. tanpa
    *class weight* dan tanpa `in_fov` sekaligus) belum diuji. Kesimpulan ablasi dibaca dari *val* dan *test* bersama;
    tidak ada varian yang dipilih berdasarkan *test*. Dengan 3 *seed*, selisih di bawah ±0,003 tidak dapat dibedakan
    dari *noise*.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Approach 3: Explainable AI (xAI)

    Analisis Model A dan Model B dari Approach 1, tanpa melatih model baru. Tiga pertanyaan: (1) fitur dan kelompok fitur
    mana yang menentukan prediksi, secara global dan per kelas; (2) apakah metode atribusi (*Integrated Gradients*,
    *Gradient×Input*) benar-benar *faithful*, diuji dengan *ablation testing* (*deletion*/*insertion*) terhadap urutan acak;
    (3) apakah Model B memakai warna secara bermakna dan seberapa *robust* terhadap perubahan warna.

    ## 1. Setup

    ### [1.1] Konstanta dan model terlatih

    Metode per titik (IG, *deletion test*, *embedding*) memakai sampel seimbang titik *test* *in-FOV* (maksimal
    `per_class` titik per kelas) agar fitur warna relevan dan kelas langka terwakili. *Permutation importance*,
    *counterfactual*, dan kalibrasi memakai seluruh titik *test*.
    """)
    return


@app.cell
def _(cfg_out_xai, features, plt):
    XAI_FEATS = list(features.FEATURE_NAMES)
    XAI_CLASSES = list(features.ACTIVE_CLASSES)
    XAI_COLS = {"A": list(range(11)), "B": list(range(15))}
    XAI_GROUPS = {
        "position (x,y,z)": [0, 1, 2], "intensity": [3], "range": [4], "angles (az, elev)": [5, 6, 7],
        "local context": [8, 9, 10], "rgb": [11, 12, 13], "fov flag": [14],
    }
    XAI_FLAT = [XAI_CLASSES.index(n) for n in ("grass", "concrete", "puddle", "mud")]

    def xai_save(fig, name):
        fig.tight_layout()
        fig.savefig(cfg_out_xai / "figures" / f"{name}.png", dpi=110)
        plt.close(fig)
        return fig

    return XAI_CLASSES, XAI_COLS, XAI_FEATS, XAI_FLAT, XAI_GROUPS, xai_save


@app.cell
def _(BL_FOV, CFG, XAI_COLS, bl_data, bl_frames, bl_runs, bl_scaler, cfg_gate_auto, cfg_out_bl, cfg_run_btn, cfg_seeds, mo, model, np, torch):
    mo.stop(not (cfg_gate_auto or cfg_run_btn.value), mo.md("Klik **Jalankan training, ablasi, dan xAI** untuk mulai."))
    assert bl_runs, "baseline models must exist before the xAI analysis"
    xai_dev = "cuda" if torch.cuda.is_available() else "cpu"
    xai_X, xai_y, xai_ptr = bl_data["test"]["X"], bl_data["test"]["y"], bl_data["test"]["ptr"]
    xai_fov = xai_X[:, BL_FOV] > 0.5
    xai_scaler = bl_scaler
    xai_frames = bl_frames["test"]
    assert len(xai_frames) == len(xai_ptr) - 1
    xai_Xt = torch.from_numpy(xai_X).to(xai_dev)
    xai_models = {}
    for _m, _cols in XAI_COLS.items():
        for _s in cfg_seeds:
            _net = model.PointMLPNet(len(_cols)).to(xai_dev)
            _net.load_state_dict(torch.load(cfg_out_bl / "models" / f"{_m}_s{_s}.pt", map_location=xai_dev))
            xai_models[(_m, _s)] = _net.eval()
    _rng = np.random.default_rng(CFG["seed"])
    xai_idx = np.sort(np.concatenate([
        _rng.choice(np.flatnonzero(xai_fov & (xai_y == c)), min(CFG["per_class"], int((xai_fov & (xai_y == c)).sum())), replace=False)
        for c in range(model.NUM_CLASSES) if (xai_fov & (xai_y == c)).any()
    ]))
    print(f"test points {len(xai_y):,}, in-FOV {xai_fov.sum():,}, analysis sample {len(xai_idx):,}, models {len(xai_models)}")
    return xai_Xt, xai_X, xai_fov, xai_frames, xai_idx, xai_models, xai_ptr, xai_scaler, xai_y


@app.cell
def _(XAI_COLS, model, np, torch):
    def xai_logits(net, X, cols, batch=1 << 18):
        with torch.no_grad():
            c = torch.as_tensor(cols, device=X.device)
            return torch.cat([net(X[i : i + batch][:, c]) for i in range(0, len(X), batch)])

    def xai_scores(net, X, cols, y, fov):
        pred = xai_logits(net, X, cols).argmax(1).cpu().numpy()
        return {
            "all": model.metrics_from_cm(model.confusion(y, pred)),
            "fov": model.metrics_from_cm(model.confusion(y[fov], pred[fov])),
        }, pred

    def xai_ig(net, x, baseline, target, steps):
        """Integrated Gradients (Riemann midpoint) for the target logit; returns (attr, completeness gap)."""
        alphas = (torch.arange(steps, device=x.device, dtype=x.dtype) + 0.5) / steps
        total = torch.zeros_like(x)
        for a in alphas:
            xi = (baseline + a * (x - baseline)).requires_grad_(True)
            out = net(xi).gather(1, target[:, None]).sum()
            total += torch.autograd.grad(out, xi)[0]
        attr = (x - baseline) * total / steps
        with torch.no_grad():
            delta = net(x).gather(1, target[:, None])[:, 0] - net(baseline).gather(1, target[:, None])[:, 0]
        return attr, (attr.sum(1) - delta).abs() / delta.abs().clamp_min(1e-6)

    def xai_gxi(net, x, target):
        xi = x.clone().requires_grad_(True)
        out = net(xi).gather(1, target[:, None]).sum()
        return xi * torch.autograd.grad(out, xi)[0]

    assert set(XAI_COLS) == {"A", "B"}
    return xai_gxi, xai_ig, xai_logits, xai_scores


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## [1] *Permutation importance*

    ### [1.1] Per fitur dan per kelompok fitur

    Setiap kolom (atau kelompok kolom) diacak antar-titik di seluruh *test split*, lalu penurunan mIoU diukur
    ($\Delta = \text{mIoU}_\text{asli} - \text{mIoU}_\text{acak}$; besar berarti penting). Fitur RGB hanya diacak di
    antara titik *in-FOV* agar tetap konsisten dengan *mask*; kelompok *fov flag* mengacak penanda beserta warnanya
    sebagai satu baris. Diulang `perm_repeats` kali untuk tiap *seed*.
    """)
    return


@app.cell
def _(CFG, XAI_COLS, XAI_FEATS, XAI_GROUPS, cfg_seeds, np, pd, torch, xai_Xt, xai_fov, xai_models, xai_scores, xai_y):
    _gen = torch.Generator(device=xai_Xt.device).manual_seed(CFG["seed"])
    _fov_t = torch.as_tensor(xai_fov, device=xai_Xt.device)
    _fov_idx = torch.nonzero(_fov_t)[:, 0]

    def _permute(cols):
        Xp = xai_Xt.clone()
        if set(cols) <= {11, 12, 13}:  # colour only among in-FOV points
            p = _fov_idx[torch.randperm(len(_fov_idx), device=Xp.device, generator=_gen)]
            Xp[_fov_idx[:, None], torch.as_tensor(cols, device=Xp.device)] = xai_Xt[p][:, cols]
        else:
            if 14 in cols:  # flag travels with its colour so rows stay consistent
                cols = sorted(set(cols) | {11, 12, 13})
            p = torch.randperm(len(Xp), device=Xp.device, generator=_gen)
            Xp[:, cols] = xai_Xt[p][:, cols]
        return Xp

    _units = {f: [j] for j, f in enumerate(XAI_FEATS)} | {f"[group] {g}": c for g, c in XAI_GROUPS.items()}
    _rows, _cls_rows = [], []
    for (_m, _s), _net in xai_models.items():
        _cols = XAI_COLS[_m]
        _base, _ = xai_scores(_net, xai_Xt, _cols, xai_y, xai_fov)
        for _u, _uc in _units.items():
            if not set(_uc) <= set(_cols):
                continue
            for _r in range(CFG["perm_repeats"]):
                _sc, _ = xai_scores(_net, _permute(_uc), _cols, xai_y, xai_fov)
                _rows.append(dict(model=_m, seed=_s, unit=_u, rep=_r, d_all=_base["all"]["miou"] - _sc["all"]["miou"],
                                  d_fov=_base["fov"]["miou"] - _sc["fov"]["miou"]))
                if _u.startswith("[group]") and _r == 0:
                    _cls_rows.append(dict(model=_m, seed=_s, unit=_u, **{
                        f"c{c}": _base["fov"]["iou"][c] - _sc["fov"]["iou"][c] for c in range(14)}))
    xai_perm = pd.DataFrame(_rows).groupby(["model", "unit"])[["d_all", "d_fov"]].agg(["mean", "std"])
    xai_perm_cls = pd.DataFrame(_cls_rows).groupby(["model", "unit"]).mean(numeric_only=True).drop(columns="seed")
    assert len(cfg_seeds) >= 1
    xai_perm.round(4)
    return xai_perm, xai_perm_cls


@app.cell
def _(XAI_CLASSES, np, plt, xai_perm, xai_perm_cls, xai_save):
    _fig, _axes = plt.subplots(1, 3, figsize=(19, 6), gridspec_kw=dict(width_ratios=[1, 1, 1.3]))
    for _ax, _scope in zip(_axes[:2], ("d_all", "d_fov")):
        _p = xai_perm[(_scope, "mean")].unstack("model").sort_values("B")
        _e = xai_perm[(_scope, "std")].unstack("model").reindex(_p.index)
        _yy = np.arange(len(_p))
        _ax.barh(_yy - 0.2, _p["A"], 0.4, xerr=_e["A"], color="0.55", label="Model A", capsize=2)
        _ax.barh(_yy + 0.2, _p["B"], 0.4, xerr=_e["B"], color="tab:orange", hatch="//", edgecolor="k", lw=0.3, label="Model B", capsize=2)
        _ax.set_yticks(_yy, _p.index)
        _ax.set(xlabel="Δ mIoU saat diacak", title=f"Permutation importance — {'360°' if _scope == 'd_all' else 'in-FOV'}")
    _axes[0].legend()
    _h = xai_perm_cls.loc["B"]
    _h.columns = XAI_CLASSES
    _im = _axes[2].imshow(_h.to_numpy(), cmap="Reds", aspect="auto", vmin=0)
    _axes[2].set_xticks(range(14), XAI_CLASSES, rotation=60)
    _axes[2].set_yticks(range(len(_h)), [u.replace("[group] ", "") for u in _h.index])
    _axes[2].grid(False)
    _fig.colorbar(_im, ax=_axes[2], label="Δ IoU in-FOV")
    _axes[2].set_title("Model B: Δ IoU per kelas saat kelompok diacak")
    xai_save(_fig, "1_1_permutation_importance")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## [2] Atribusi per titik

    ### [2.1] Integrated Gradients dan Gradient×Input

    Atribusi dihitung untuk *logit* kelas yang diprediksi. *Baseline* IG adalah vektor nol: untuk fitur LiDAR berarti
    rerata *train* (setelah *z-score*), untuk RGB dan penanda FOV berarti kondisi "di luar FOV". *Completeness gap*
    $|\sum_i a_i - (f(\mathbf{x}) - f(\mathbf{x}_0))| / |f(\mathbf{x}) - f(\mathbf{x}_0)|$ menunjukkan akurasi
    aproksimasi integral; nilai kecil berarti jumlah langkah cukup.
    """)
    return


@app.cell
def _(CFG, XAI_COLS, cfg_seeds, np, pd, spearmanr, torch, xai_Xt, xai_gxi, xai_idx, xai_ig, xai_models):
    _xs = xai_Xt[torch.as_tensor(xai_idx, device=xai_Xt.device)]
    xai_attr = {}
    _rows = []
    for (_m, _s), _net in xai_models.items():
        _x = _xs[:, XAI_COLS[_m]].contiguous()
        with torch.no_grad():
            _pred = _net(_x).argmax(1)
        _ig, _gap = xai_ig(_net, _x, torch.zeros_like(_x), _pred, CFG["ig_steps"])
        _gx = xai_gxi(_net, _x, _pred)
        _ig, _gx = _ig.detach().cpu().numpy(), _gx.detach().cpu().numpy()
        xai_attr[(_m, _s)] = dict(ig=_ig, gxi=_gx, pred=_pred.cpu().numpy())
        _rho = np.nanmean([spearmanr(np.abs(a), np.abs(b)).statistic for a, b in zip(_ig[:2000], _gx[:2000])])
        _rows.append(dict(model=_m, seed=_s, ig_gap_median=float(_gap.median()), ig_gap_p95=float(_gap.quantile(0.95)),
                          spearman_ig_vs_gxi=_rho))
    xai_attr_check = pd.DataFrame(_rows)
    assert len(cfg_seeds) >= 1
    xai_attr_check.round(4)
    return xai_attr, xai_attr_check


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### [2.2] Pola atribusi per kelas

    Rerata |IG| per fitur untuk tiap kelas *ground truth* (Model B, dirata-ratakan antar-*seed*, dinormalisasi per baris
    sehingga tiap baris berjumlah 1), serta pangsa atribusi per kelompok fitur untuk Model A dan B.
    """)
    return


@app.cell
def _(XAI_CLASSES, XAI_FEATS, XAI_GROUPS, cfg_seeds, np, pd, plt, xai_attr, xai_idx, xai_save, xai_y):
    _yy = xai_y[xai_idx]
    _ab = np.mean([np.abs(xai_attr[("B", s)]["ig"]) for s in cfg_seeds], axis=0)
    _cls = np.stack([_ab[_yy == c].mean(0) if (_yy == c).any() else np.full(15, np.nan) for c in range(14)])
    _cls = _cls / np.nansum(_cls, 1, keepdims=True)
    _share = {}
    for _m, _nf in (("A", 11), ("B", 15)):
        _a = np.mean([np.abs(xai_attr[(_m, s)]["ig"]) for s in cfg_seeds], axis=0)
        _tot = _a.sum(1, keepdims=True)
        _share[_m] = {g: float((_a[:, [c for c in cols if c < _nf]].sum(1, keepdims=True) / _tot).mean()) if any(c < _nf for c in cols) else 0.0
                      for g, cols in XAI_GROUPS.items()}
    xai_group_share = pd.DataFrame(_share)
    _fig, _axes = plt.subplots(1, 2, figsize=(17, 5.5), gridspec_kw=dict(width_ratios=[1.6, 1]))
    _im = _axes[0].imshow(_cls, cmap="viridis", aspect="auto")
    _axes[0].set_xticks(range(15), XAI_FEATS, rotation=60, ha="right")
    _axes[0].set_yticks(range(14), XAI_CLASSES)
    _axes[0].grid(False)
    _fig.colorbar(_im, ax=_axes[0], label="pangsa |IG|")
    _axes[0].set_title(f"Model B: pangsa |IG| per fitur per kelas (n={len(_yy):,} titik in-FOV)")
    xai_group_share.plot.barh(ax=_axes[1], color=["0.55", "tab:orange"])
    _axes[1].set(xlabel="rerata pangsa |IG| per titik", title="Pangsa atribusi per kelompok fitur")
    xai_save(_fig, "2_2_ig_by_class")
    xai_group_share.round(4)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## [3] *Ablation testing* atas atribusi (*faithfulness*)

    ### [3.1] Kurva *deletion* dan *insertion*

    Untuk setiap titik, fitur diurutkan dari |atribusi| terbesar. *Deletion*: $k$ fitur teratas diganti dengan nilai
    *baseline* (0) dan probabilitas kelas yang semula diprediksi diukur; atribusi yang *faithful* membuat probabilitas
    turun cepat (AUC kecil). *Insertion*: mulai dari *baseline*, $k$ fitur teratas dikembalikan; atribusi yang
    *faithful* membuat probabilitas naik cepat (AUC besar). Pembanding: urutan acak (rerata beberapa permutasi) dan
    urutan global dari *permutation importance* (sama untuk semua titik).
    """)
    return


@app.cell
def _(CFG, XAI_COLS, XAI_FEATS, cfg_seeds, np, pd, torch, xai_Xt, xai_attr, xai_idx, xai_models, xai_perm):
    def _curve(net, x, order, pred, insert):
        F = x.shape[1]
        rank = np.empty_like(order)
        np.put_along_axis(rank, order, np.arange(F)[None, :].repeat(len(order), 0), axis=1)
        rank_t = torch.as_tensor(rank, device=x.device)
        pr, acc = [], []
        with torch.no_grad():
            for k in range(F + 1):
                keep = rank_t < k if insert else rank_t >= k
                xk = torch.where(keep, x, torch.zeros_like(x))
                p = torch.softmax(net(xk), 1)
                pr.append(p.gather(1, pred[:, None]).mean().item())
                acc.append((p.argmax(1) == pred).float().mean().item())
        return np.array(pr), np.array(acc)

    _xs = xai_Xt[torch.as_tensor(xai_idx, device=xai_Xt.device)]
    _rng = np.random.default_rng(CFG["seed"])
    xai_curves, _rows = {}, []
    for (_m, _s), _net in xai_models.items():
        _x = _xs[:, XAI_COLS[_m]].contiguous()
        _a = xai_attr[(_m, _s)]
        _pred = torch.as_tensor(_a["pred"], device=_x.device)
        _F = _x.shape[1]
        _pi = xai_perm[("d_all", "mean")].loc[_m].reindex(XAI_FEATS[:_F]).fillna(0).to_numpy()
        _orders = {
            "IG": np.argsort(-np.abs(_a["ig"]), 1),
            "Grad×Input": np.argsort(-np.abs(_a["gxi"]), 1),
            "permutation (global)": np.tile(np.argsort(-_pi), (len(_x), 1)),
        }
        for _mode in ("deletion", "insertion"):
            for _name, _o in _orders.items():
                _p, _ = _curve(_net, _x, _o, _pred, _mode == "insertion")
                xai_curves[(_m, _s, _mode, _name)] = _p
            _rand = np.mean([_curve(_net, _x, np.argsort(_rng.random((len(_x), _F)), 1), _pred, _mode == "insertion")[0]
                             for _ in range(CFG["n_random_orders"])], axis=0)
            xai_curves[(_m, _s, _mode, "random")] = _rand
        for (_mm, _ss, _mode, _name), _p in list(xai_curves.items()):
            if (_mm, _ss) == (_m, _s):
                _rows.append(dict(model=_m, seed=_s, test=_mode, order=_name, auc=np.trapezoid(_p, dx=1 / (len(_p) - 1))))
    xai_faith = pd.DataFrame(_rows).groupby(["model", "test", "order"])["auc"].agg(["mean", "std"])
    assert len(cfg_seeds) >= 1
    xai_faith.round(4)
    return xai_curves, xai_faith


@app.cell
def _(cfg_seeds, np, plt, xai_curves, xai_save):
    _fig, _axes = plt.subplots(2, 2, figsize=(12, 7.5), sharey=True)
    _styles = {"IG": ("tab:orange", "-"), "Grad×Input": ("tab:blue", "--"), "permutation (global)": ("tab:green", "-."), "random": ("0.4", ":")}
    for _i, _mode in enumerate(("deletion", "insertion")):
        for _j, _m in enumerate(("A", "B")):
            _ax = _axes[_i, _j]
            for _name, (_c, _ls) in _styles.items():
                _p = np.mean([xai_curves[(_m, s, _mode, _name)] for s in cfg_seeds], axis=0)
                _ax.plot(np.arange(len(_p)), _p, _ls, color=_c, label=_name, marker="o", ms=3)
            _ax.set(xlabel=f"jumlah fitur {'dihapus' if _mode == 'deletion' else 'dikembalikan'} (k)",
                    ylabel="p(kelas prediksi awal)", title=f"Model {_m} — {_mode}")
    _axes[0, 0].legend(fontsize=7)
    xai_save(_fig, "3_1_deletion_insertion")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## [4] Uji *counterfactual* warna pada Model B

    ### [4.1] Ketergantungan dan *robustness* terhadap warna

    Pada seluruh titik *test* *in-FOV*, input warna Model B dimodifikasi lalu mIoU dan *flip rate* (proporsi prediksi
    yang berubah) diukur:
    `camera_off` (RGB = 0 dan penanda FOV = 0, setara titik di luar FOV), `shuffle_in_frame` (warna diacak antartitik
    *in-FOV* dalam frame yang sama), `grayscale` (ketiga kanal diganti luminans), dan `exposure ×s` (warna ternormalisasi
    dikali faktor $s$, di-*clip* ke [0, 1], lalu distandarisasi ulang). Model A ditampilkan sebagai acuan karena tidak
    melihat warna.
    """)
    return


@app.cell
def _(CFG, XAI_CLASSES, XAI_COLS, XAI_FLAT, cfg_seeds, np, pd, torch, xai_Xt, xai_fov, xai_logits, xai_models, xai_ptr, xai_scaler, xai_y, model):
    _dev = xai_Xt.device
    _fov_idx = torch.as_tensor(np.flatnonzero(xai_fov), device=_dev)
    _mu = torch.as_tensor(xai_scaler["mean"][11:14], device=_dev)
    _sd = torch.as_tensor(xai_scaler["std"][11:14], device=_dev)
    _rgb01 = xai_Xt[_fov_idx, 11:14] * _sd + _mu  # back to normalised [0, 1] colour

    def _with_rgb(rgb01=None, off=False):
        Xc = xai_Xt.clone()
        if off:
            Xc[_fov_idx, 11:15] = 0.0
        else:
            Xc[_fov_idx, 11:14] = (rgb01.clamp(0, 1) - _mu) / _sd
        return Xc

    _rng = np.random.default_rng(CFG["seed"])
    _frame_of = np.repeat(np.arange(len(xai_ptr) - 1), np.diff(xai_ptr))[np.flatnonzero(xai_fov)]
    _shuf = np.arange(len(_frame_of))
    for _f in np.unique(_frame_of):
        _w = np.flatnonzero(_frame_of == _f)
        _shuf[_w] = _rng.permutation(_w)
    _lum = (_rgb01 * torch.tensor([0.299, 0.587, 0.114], device=_dev)).sum(1, keepdim=True).repeat(1, 3)
    xai_conditions = {"original": _with_rgb(_rgb01), "camera_off": _with_rgb(off=True),
                      "shuffle_in_frame": _with_rgb(_rgb01[torch.as_tensor(_shuf, device=_dev)]), "grayscale": _with_rgb(_lum)}
    for _f in (0.6, 0.8, 1.2, 1.4):
        xai_conditions[f"exposure ×{_f}"] = _with_rgb(_rgb01 * _f)
    _rows = []
    _yf = xai_y[xai_fov]
    for (_m, _s), _net in xai_models.items():
        _ref = xai_logits(_net, xai_conditions["original"][_fov_idx], XAI_COLS[_m]).argmax(1).cpu().numpy()
        for _cond, _Xc in xai_conditions.items():
            if _m == "A" and _cond != "original":
                continue
            _p = xai_logits(_net, _Xc[_fov_idx], XAI_COLS[_m]).argmax(1).cpu().numpy()
            _met = model.metrics_from_cm(model.confusion(_yf, _p))
            _rows.append(dict(model=_m, seed=_s, condition=_cond, miou_fov=_met["miou"], flip_rate=(_p != _ref).mean(),
                              **{f"iou_{XAI_CLASSES[c]}": _met["iou"][c] for c in XAI_FLAT}))
    xai_cf = pd.DataFrame(_rows).groupby(["model", "condition"]).agg(["mean", "std"]).drop(columns="seed", level=0)
    assert len(cfg_seeds) >= 1
    xai_cf.round(4)
    return (xai_cf,)


@app.cell
def _(plt, xai_cf, xai_save):
    _b = xai_cf.loc["B"]
    _a = xai_cf.loc[("A", "original"), ("miou_fov", "mean")]
    _order = ["original", "camera_off", "shuffle_in_frame", "grayscale", "exposure ×0.6", "exposure ×0.8", "exposure ×1.2", "exposure ×1.4"]
    _b = _b.reindex(_order)
    _fig, _axes = plt.subplots(1, 2, figsize=(13, 4))
    _axes[0].bar(range(len(_b)), _b[("miou_fov", "mean")], yerr=_b[("miou_fov", "std")], color="tab:orange", hatch="//", edgecolor="k", lw=0.3, capsize=2)
    _axes[0].axhline(_a, color="0.3", ls="--", label=f"Model A (tanpa warna) = {_a:.3f}")
    _axes[0].set_xticks(range(len(_b)), _order, rotation=35, ha="right")
    _axes[0].set(ylabel="mIoU in-FOV", title="Model B pada kondisi warna counterfactual")
    _axes[0].legend()
    _axes[1].bar(range(len(_b)), _b[("flip_rate", "mean")], color="0.5")
    _axes[1].set_xticks(range(len(_b)), _order, rotation=35, ha="right")
    _axes[1].set(ylabel="flip rate", title="Proporsi prediksi yang berubah vs original")
    xai_save(_fig, "4_1_color_counterfactual")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## [5] Representasi internal

    ### [5.1] *Embedding* 128 dimensi untuk kelas datar

    *Embedding* setelah *residual block* terakhir untuk titik *in-FOV* empat kelas datar. Keterpisahan diukur dengan
    *silhouette score* (metrik kosinus) dan akurasi 5-NN (*5-fold cross-validation*); PCA 2D hanya untuk visualisasi.
    Bila RGB membantu memisahkan kelas datar, kedua angka lebih tinggi pada Model B.
    """)
    return


@app.cell
def _(KNeighborsClassifier, PCA, XAI_CLASSES, XAI_COLS, XAI_FLAT, cfg_seeds, cross_val_score, np, pd, plt, silhouette_score, torch, xai_Xt, xai_idx, xai_models, xai_save, xai_y):
    _yy = xai_y[xai_idx]
    _sel = np.isin(_yy, XAI_FLAT)
    _xs = xai_Xt[torch.as_tensor(xai_idx[_sel], device=xai_Xt.device)]
    _rows, _emb = [], {}
    for (_m, _s), _net in xai_models.items():
        with torch.no_grad():
            _e = _net.embed(_xs[:, XAI_COLS[_m]].contiguous()).cpu().numpy()
        _emb[(_m, _s)] = _e
        _rows.append(dict(model=_m, seed=_s, silhouette=silhouette_score(_e, _yy[_sel], metric="cosine"),
                          knn5_acc=cross_val_score(KNeighborsClassifier(5), _e, _yy[_sel], cv=5).mean()))
    xai_embed = pd.DataFrame(_rows).groupby("model")[["silhouette", "knn5_acc"]].agg(["mean", "std"])
    _fig, _axes = plt.subplots(1, 2, figsize=(12, 5))
    for _ax, _m in zip(_axes, ("A", "B")):
        _p = PCA(2, random_state=0).fit_transform(_emb[(_m, cfg_seeds[0])])
        for _c, _mk in zip(XAI_FLAT, "osD^"):
            _w = _yy[_sel] == _c
            _ax.scatter(_p[_w, 0], _p[_w, 1], s=6, alpha=0.5, marker=_mk, label=f"{XAI_CLASSES[_c]} (n={_w.sum()})")
        _ax.set(title=f"Model {_m}: PCA embedding kelas datar (seed {cfg_seeds[0]})", xlabel="PC1", ylabel="PC2")
    _axes[0].legend(markerscale=3, fontsize=7)
    xai_save(_fig, "5_1_embedding_flat")
    xai_embed.round(4)
    return (xai_embed,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## [6] Kalibrasi

    ### [6.1] *Reliability diagram* dan ECE

    *Expected calibration error* (ECE, 15 *bin* berdasarkan *confidence* maksimum) pada sampel titik *test*. Model yang
    terkalibrasi baik memiliki *confidence* sebanding dengan akurasi; *class weighting* cenderung membuat model kurang
    terkalibrasi pada kelas mayoritas.
    """)
    return


@app.cell
def _(CFG, XAI_COLS, np, pd, plt, torch, xai_Xt, xai_fov, xai_models, xai_save, xai_y):
    _rng = np.random.default_rng(CFG["seed"])
    _idx = np.sort(_rng.choice(len(xai_y), min(CFG["calib_points"], len(xai_y)), replace=False))
    _bins = np.linspace(0, 1, 16)
    _rows, _rel = [], {}
    for (_m, _s), _net in xai_models.items():
        with torch.no_grad():
            _p = torch.softmax(_net(xai_Xt[torch.as_tensor(_idx, device=xai_Xt.device)][:, XAI_COLS[_m]]), 1).cpu().numpy()
        _conf, _pred = _p.max(1), _p.argmax(1)
        for _scope, _mask in (("all", np.ones(len(_idx), bool)), ("fov", xai_fov[_idx])):
            _b = np.clip(np.digitize(_conf[_mask], _bins) - 1, 0, 14)
            _acc = np.bincount(_b, (_pred[_mask] == xai_y[_idx][_mask]), 15) / np.maximum(np.bincount(_b, minlength=15), 1)
            _cf = np.bincount(_b, _conf[_mask], 15) / np.maximum(np.bincount(_b, minlength=15), 1)
            _w = np.bincount(_b, minlength=15) / _mask.sum()
            _rows.append(dict(model=_m, seed=_s, scope=_scope, ece=float((_w * np.abs(_acc - _cf)).sum())))
            _rel[(_m, _s, _scope)] = (_cf, _acc, _w)
    xai_ece = pd.DataFrame(_rows).groupby(["scope", "model"])["ece"].agg(["mean", "std"])
    _fig, _axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for _ax, _scope in zip(_axes, ("all", "fov")):
        _ax.plot([0, 1], [0, 1], "k:", lw=0.8)
        for _m, _c, _mk in (("A", "0.4", "o"), ("B", "tab:orange", "s")):
            _cf, _acc, _w = _rel[(_m, min(s for (mm, s, sc) in _rel if mm == _m), _scope)]
            _ok = _w > 0
            _ax.plot(_cf[_ok], _acc[_ok], marker=_mk, color=_c, label=f"Model {_m}")
        _ax.set(xlabel="confidence", ylabel="akurasi", title=f"Reliability diagram — {_scope}")
        _ax.legend()
    xai_save(_fig, "6_1_reliability")
    xai_ece.round(4)
    return (xai_ece,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## [7] Analisis kualitatif

    ### [7.1] Prediksi Model A vs B di atas citra

    Dua frame *test* dengan titik `mud`/`puddle` *in-FOV* terbanyak. Titik diproyeksikan kembali ke citra Basler
    memakai kalibrasi yang sama dengan *preprocessing*. Kolom: *ground truth*, Model A, Model B (*seed* pertama), dan peta
    galat (hijau = hanya B benar, merah = hanya A benar, abu = keduanya salah).
    """)
    return


@app.cell
def _(CFG, XAI_COLS, cfg_seeds, eda_pass, np, plt, rellis, torch, xai_Xt, xai_X, xai_fov, xai_frames, xai_logits, xai_models, xai_ptr, xai_save, xai_scaler, xai_y):
    _zips = dict(images="images.zip", vel2os1="vel2os1.zip", transforms="transforms.zip", camera_info="camera_info.zip")
    _arch = rellis.RellisArchive(CFG["raw_dir"], _zips)
    _score = [((xai_y[a:b] == 12) | (xai_y[a:b] == 11))[xai_fov[a:b]].sum() for a, b in zip(xai_ptr[:-1], xai_ptr[1:])]
    _pick = np.argsort(_score)[::-1][:2]
    _colors = np.vstack([rellis.CLASS_COLORS[1:]])
    _fig, _axes = plt.subplots(len(_pick), 4, figsize=(20, 3.6 * len(_pick)), squeeze=False)
    for _r, _f in enumerate(_pick):
        _a, _b = xai_ptr[_f], xai_ptr[_f + 1]
        _seq, _fr = xai_frames[_f]
        _c = rellis.load_calib(_arch, _seq)
        _xyz = (xai_X[_a:_b, :3] * xai_scaler["std"][:3] + xai_scaler["mean"][:3]).astype(np.float64)
        _u, _v, _, _m = rellis.project(_xyz, eda_pass.cam_from_vel(_c), _c["K"])
        _img = rellis.decode_image(_arch.read("images", _seq, _fr))
        _gt = xai_y[_a:_b]
        _pa = xai_logits(xai_models[("A", cfg_seeds[0])], xai_Xt[_a:_b], XAI_COLS["A"]).argmax(1).cpu().numpy()
        _pb = xai_logits(xai_models[("B", cfg_seeds[0])], xai_Xt[_a:_b], XAI_COLS["B"]).argmax(1).cpu().numpy()
        _err = np.where((_pb == _gt) & (_pa != _gt), 0, np.where((_pa == _gt) & (_pb != _gt), 1, np.where((_pa != _gt) & (_pb != _gt), 2, 3)))
        _ecol = np.array([[0.1, 0.7, 0.2], [0.85, 0.1, 0.1], [0.45, 0.45, 0.45], [1, 1, 1]])
        for _k, (_t, _col) in enumerate((("ground truth", _colors[_gt]), ("Model A", _colors[_pa]), ("Model B", _colors[_pb]),
                                         ("galat: hijau=hanya B benar, merah=hanya A benar", _ecol[_err]))):
            _ax = _axes[_r, _k]
            _ax.imshow(_img)
            _keep = _m if _k < 3 else _m & (_err < 3)
            _ax.scatter(_u[_keep], _v[_keep], c=_col[_keep], s=1.2)
            _ax.set_title(f"{_seq}/{_fr:06d} — {_t}", fontsize=8)
            _ax.axis("off")
    xai_save(_fig, "7_1_overlay_predictions")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## [8] Ringkasan hasil

    ### [8.1] Ringkasan terhitung
    """)
    return


@app.cell
def _(cfg_out_xai, json, mo, xai_attr_check, xai_cf, xai_ece, xai_embed, xai_faith, xai_perm):
    def _records(df):
        d = df.round(5).reset_index()
        d.columns = ["_".join(map(str, c)).strip("_") if isinstance(c, tuple) else c for c in d.columns]
        return d.to_dict(orient="records")

    _res = dict(perm=_records(xai_perm), attr_check=_records(xai_attr_check), faithfulness=_records(xai_faith),
                counterfactual=_records(xai_cf), embedding=_records(xai_embed), ece=_records(xai_ece))
    (cfg_out_xai / "metrics.json").write_text(json.dumps(_res, indent=2, default=str))
    print("E005_XAI_DONE", flush=True)
    mo.md("Hasil numerik lengkap disimpan di `output/E005_xai/metrics.json`.")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### [8.2] Catatan

    Angka berikut berasal dari run penuh `E005_xai` (3 *seed* per model, 6.800.445 titik *test*, sampel atribusi
    4.406 titik *in-FOV* seimbang).

    1. **Fitur terpenting adalah konteks geometri lokal, bukan warna** ([1.1]). Pada kedua model, mengacak kelompok
       *local context* menurunkan mIoU 360° paling besar (A 0,078; B 0,077), terutama `z_std_local` (A 0,069; B 0,071),
       disusul sudut *azimuth*/*elevation* dan posisi. Kelompok RGB hampir tidak berpengaruh pada metrik 360°
       (Δ 0,007) karena hanya ±16% titik berada di FOV, tetapi menjadi kelompok penting ke-3 pada titik *in-FOV*
       (Δ 0,037; kanal biru 0,052 secara individu).
    2. **Atribusi IG *faithful*, dan lebih *faithful* daripada Grad×Input** ([3.1]). Pada *deletion test*, AUC IG
       (A 0,164; B 0,179) jauh di bawah urutan acak (A 0,284; B 0,299); pada *insertion test* AUC IG (A 0,420;
       B 0,437) jauh di atas acak (A 0,283; B 0,299). Grad×Input dan urutan global *permutation importance* juga lebih
       baik daripada acak, tetapi selalu di bawah IG. *Completeness gap* IG ≤ 0,13% (p95), jadi 64 langkah cukup.
       Korelasi peringkat |IG| dan |Grad×Input| per titik hanya 0,59–0,67: kedua metode tidak bisa dipertukarkan.
    3. **Model B memakai warna secara bermakna, tetapi warna tidak menaikkan mIoU *in-FOV* secara keseluruhan** ([4.1]).
       Mengacak warna antartitik dalam frame yang sama menurunkan mIoU *in-FOV* dari 0,154 ke 0,127 dan mengubah 28%
       prediksi; jadi model membaca warna per titik, bukan statistik frame. Namun `camera_off` (warna dan penanda FOV
       dimatikan) justru menghasilkan 0,158, sedikit di atas kondisi *original*. Per kelas, warna sangat membantu
       `concrete` (IoU 0,289 vs 0,197 tanpa kamera) dan `mud` (0,055 vs 0,019), tetapi merugikan `puddle`
       (0,098 vs 0,140) dan `grass` (0,655 vs 0,667). Efek positif dan negatif ini saling meniadakan pada mIoU.
    4. **Model B tanpa kamera (0,158) lebih baik daripada Model A (0,150)** pada titik *in-FOV* yang sama. Melatih
       dengan warna tampaknya membuat jalur LiDAR Model B belajar representasi yang berbeda; ini hipotesis yang perlu
       diuji dengan *seed* lebih banyak, bukan kesimpulan.
    5. **Kecerahan lebih penting daripada kroma, dan model cukup *robust* terhadap eksposur.** `grayscale` hampir tidak
       mengubah mIoU (0,154) walau 22% prediksi berubah; `concrete` tetap 0,271. Faktor eksposur ×0,6–×1,2 hanya
       menurunkan mIoU 0,002–0,003; ×1,4 menurunkan 0,011.
    6. **Warna memperjelas *embedding* kelas datar dan memperbaiki kalibrasi** ([5.1], [6.1]). Akurasi 5-NN pada
       *embedding* empat kelas datar naik dari 0,615 (A) ke 0,656 (B), *silhouette* dari 0,070 ke 0,096. ECE *in-FOV*
       turun dari 0,116 (A) ke 0,056 (B).

    **Batas interpretasi.** *Baseline* IG (vektor nol) menyamakan "tanpa warna" dengan "di luar FOV"; *baseline* lain
    dapat memberi atribusi berbeda. *Permutation importance* meremehkan fitur yang berkorelasi kuat (mis. `range`
    dengan posisi, EDA [1.7]), karena informasi yang diacak masih tersedia di fitur pasangannya. Uji
    *exposure* dilakukan pada warna yang sudah dinormalisasi p2–p98, bukan pada citra mentah. Semua analisis berlaku
    untuk model *point-wise* tanpa konteks tetangga; label Velodyne adalah hasil transfer dari Ouster (kecocokan
    dengan label piksel 71,8% di `E001_eda`), sehingga sebagian "galat" model adalah galat label.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Kesimpulan dan batas interpretasi

    1. ***Preprocessing* `E002_features` layak dipakai**, dengan satu bug kecil: tidak ada kebocoran, normalisasi eksposur
       p2–p98 menurunkan pergeseran warna antar-*split* 52–82%, tetapi `fit_scaler` menghitung statistik dalam `float32`
       sehingga *mean* fitur *train* meleset hingga 0,069. Perbaikannya perlu menjadi eksperimen *preprocessing* baru.
    2. **Fusi warna tidak menaikkan mIoU secara keseluruhan.** *Test* 360°: Model A 0,158, Model B 0,159; *in-FOV*: 0,149 vs
       0,154; selisih per frame tidak signifikan. Warna jelas membantu `concrete`, `grass`, dan `mud`, tetapi merugikan
       `bush` dan `tree`, sehingga efeknya saling meniadakan.
    3. **Model B memang membaca warna per titik** (mengacak warna dalam frame menurunkan mIoU *in-FOV* 0,154 → 0,127),
       memisahkan kelas datar lebih baik di ruang *embedding*, dan lebih terkalibrasi (ECE *in-FOV* 0,116 → 0,056).
    4. **Konteks geometri lokal adalah komponen terpenting** menurut ablasi (−0,035 mIoU *test* bila dihapus) dan menurut
       *permutation importance*. Posisi, `range`, dan sudut saling menggantikan; *residual block* tidak dibutuhkan.
    5. **Perbaikan terbesar adalah menghapus pembobotan kelas ENet** (+0,026 mIoU *test*, 0,159 → 0,185). Penanda `in_fov`
       juga tampak sebagai jalan pintas yang merugikan titik *in-FOV*. Keduanya menjadi kandidat eksperimen berikutnya.
    6. **Atribusi IG *faithful*:** *deletion*/*insertion test* jauh lebih baik daripada urutan acak, dan lebih baik daripada
       Grad×Input.

    **Batas interpretasi.** Hanya 3 *seed* per konfigurasi; *val split* hanya memuat 10 kelas dan *checkpoint* terbaik jatuh
    di *epoch* awal; label Velodyne adalah hasil transfer dari Ouster (kecocokan 71,8% dengan label piksel) dan label
    `person` diduga artefak; model *point-wise* tidak memakai konteks tetangga. Kesimpulan tentang warna berlaku untuk
    fusi tingkat fitur dengan PointMLPNet, bukan untuk semua arsitektur fusi.
    """)
    return


if __name__ == "__main__":
    app.run()
