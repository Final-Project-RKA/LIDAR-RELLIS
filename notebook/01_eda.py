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

      <h3>Final Project Data Mining - Exploratory Data Analysis</h3>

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

    Proyek ini melakukan segmentasi semantik per titik pada *scan* LiDAR Velodyne VLP-32C dari dataset RELLIS-3D di lingkungan *off-road*. Model LiDAR-*only* dibandingkan dengan model yang ditambah warna RGB kamera Basler hasil proyeksi kalibrasi. Terdapat **14 kelas aktif** dan kelas `void` yang diabaikan.

    ---

    ### **Tujuan**

    Mengaudit dan memprofilkan **seluruh 5.950 frame** berpasangan sebelum pemodelan: integritas berkas, ketidakseimbangan kelas, sebaran spasial, dampak *preprocessing*, validitas kalibrasi LiDAR→kamera, informasi warna per kelas, keterpisahan fitur, kebocoran antar-*split*, dan representativitas subset 1.500 frame. Metrik utama tahap pemodelan nanti adalah **mIoU 14 kelas** (360° dan in-FOV). Notebook ini belum melatih model (eksperimen `E001_eda`, *parent* `E000_data`).

    ---

    Sumber: [P. Jiang, P. Osteen, M. Wigness, S. Saripalli, RELLIS-3D Dataset: Data, Benchmarks and Analysis](https://github.com/unmannedlab/RELLIS-3D), IEEE ICRA, 2021 (CC BY-NC-SA 3.0).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Import

    Dijalankan di molab dari `/marimo/rellis/`. Satu *pass* paralel atas semua frame ada di `src/eda_pass.py`
    (harus berupa modul agar bisa dipakai *worker* `multiprocessing`); seluruh agregasi, uji, dan grafik ada di notebook ini.
    """)
    return


@app.cell
def _():
    import json
    import pickle
    import sys
    import time
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from matplotlib.colors import LogNorm
    from scipy.spatial.distance import jensenshannon
    from scipy.stats import ks_2samp
    from sklearn.feature_selection import mutual_info_classif

    ROOT = Path(mo.notebook_dir()).parent
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from src import eda_pass, rellis

    plt.rcParams.update({"figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.3, "font.size": 9})
    return (
        LogNorm,
        Path,
        ROOT,
        eda_pass,
        jensenshannon,
        json,
        ks_2samp,
        mo,
        mutual_info_classif,
        np,
        pd,
        pickle,
        plt,
        rellis,
        time,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Setup

    ### [1.2] Konfigurasi

    Parameter *preprocessing* sama dengan proposal (jarak 1–50 m, voxel 0,08 m, batas 8.000 titik, grid lokal 0,5 m)
    agar dampaknya bisa diukur di sini. `--debug 1` hanya memproses ±150 frame.
    """)
    return


@app.cell
def _(ROOT, json, mo):
    _cli = {k.replace("-", "_"): v for k, v in mo.cli_args().items()}
    CFG = dict(
        exp_id="E001_eda",
        parent="E000_data",
        seed=42,
        raw_dir=str(ROOT / "data/raw"),
        interim_dir=str(ROOT / "data/interim"),
        frames_file=str(ROOT / "output/E000_data/frames.parquet"),
        zips=dict(
            vel_bin="vel_bin.zip",
            vel_label="vel_label.zip",
            images="images.zip",
            image_label="image_label_id.zip",
            vel2os1="vel2os1.zip",
            transforms="transforms.zip",
            camera_info="camera_info.zip",
        ),
        r_min=1.0,
        r_max=50.0,
        voxel=0.08,
        max_points=8000,
        n_per_class=30,
        n_uniform=150,
        calib_check_frames=80,
        flat_classes=["grass", "concrete", "puddle", "mud"],
        workers=16,
        debug=0,
        run=0,
    )
    CFG.update({k: type(CFG[k])(v) if k in CFG and CFG[k] is not None else v for k, v in _cli.items()})
    cfg_out = ROOT / "output" / CFG["exp_id"]
    (cfg_out / "figures").mkdir(parents=True, exist_ok=True)
    (cfg_out / "config.json").write_text(json.dumps(CFG, indent=2))
    cfg_gate_auto = mo.app_meta().mode == "script" or bool(CFG["run"])
    cfg_run_btn = mo.ui.run_button(label="Jalankan EDA pass")
    cfg_run_btn
    return CFG, cfg_gate_auto, cfg_out, cfg_run_btn


@app.cell
def _(cfg_out, np, plt, rellis):
    EDA_NAMES = rellis.CLASS_NAMES
    EDA_ACTIVE = list(range(1, len(EDA_NAMES)))
    EDA_COLORS = rellis.CLASS_COLORS.copy()
    EDA_COLORS[0] = (0.6, 0.6, 0.6)

    def eda_save(fig, name):
        fig.tight_layout()
        fig.savefig(cfg_out / "figures" / f"{name}.png", dpi=110)
        plt.close(fig)
        return fig

    def eda_rownorm(a):
        a = np.asarray(a, float)
        return a / np.maximum(a.sum(axis=-1, keepdims=True), 1)

    return EDA_ACTIVE, EDA_COLORS, EDA_NAMES, eda_rownorm, eda_save


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Load Data

    ## [1] Tabel frame dari E000

    `frames.parquet` (keluaran `00_data.py`) memuat semua frame berpasangan yang lolos audit E000, *split* resmi,
    *timestamp* citra, jumlah titik per kelas mentah, dan penanda `selected` untuk subset 1.500 frame.
    """)
    return


@app.cell
def _(CFG, Path, pd, rellis):
    if not Path(CFG["frames_file"]).exists():
        raise FileNotFoundError(f"{CFG['frames_file']} missing: run notebook/00_data.py first")
    eda_frames_in = pd.read_parquet(CFG["frames_file"])
    if CFG["debug"]:
        eda_frames_in = eda_frames_in.sample(frac=1, random_state=CFG["seed"]).groupby("split").head(50).sort_values(["seq", "frame"]).reset_index(drop=True)
    eda_arch = rellis.RellisArchive(CFG["raw_dir"], CFG["zips"])
    eda_frames_in.groupby(["split", "selected"]).size().unstack().assign(total=lambda d: d.sum(axis=1))
    return eda_arch, eda_frames_in


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## [2] Satu *pass* atas seluruh frame

    Untuk setiap frame: baca `.bin`, `.label`, citra, dan label citra; hitung statistik integritas; histogram
    per kelas (x, y, z, intensity, jarak, elevasi); peta BEV; jalankan rantai *preprocessing* proposal
    (jarak → buang `void` → voxel); proyeksikan titik ke citra; ambil warna dan cocokkan label titik dengan label
    piksel; lalu simpan dua sampel titik (30 titik per kelas per frame, dan 150 titik acak per frame).
    Hasil di-*cache* di `data/interim/eda_pass.pkl`.
    """)
    return


@app.cell
def _(
    CFG,
    Path,
    cfg_gate_auto,
    cfg_run_btn,
    eda_frames_in,
    eda_pass,
    mo,
    np,
    pickle,
    rellis,
    time,
):
    mo.stop(not (cfg_gate_auto or cfg_run_btn.value), mo.md("Klik **Jalankan EDA pass** untuk mulai."))
    from functools import partial as _partial

    _cache = Path(CFG["interim_dir"]) / ("eda_pass_debug.pkl" if CFG["debug"] else "eda_pass.pkl")
    if _cache.exists():
        eda_raw = pickle.loads(_cache.read_bytes())
    else:
        _t0 = time.time()
        _fn = _partial(
            eda_pass.frame_pass, rng_seed=CFG["seed"], n_per_class=CFG["n_per_class"], n_uniform=CFG["n_uniform"],
            voxel=CFG["voxel"], r_min=CFG["r_min"], r_max=CFG["r_max"], max_points=CFG["max_points"],
        )
        _keys = list(eda_frames_in[["seq", "frame"]].itertuples(index=False, name=None))
        _res = list(mo.status.progress_bar(
            rellis.map_frames(_fn, _keys, CFG["raw_dir"], CFG["zips"], CFG["workers"], chunksize=4),
            total=len(_keys), title="EDA pass",
        ))
        _F = len(_res)
        eda_raw = dict(
            scalars=[r["scalars"] for r in _res],
            counts=np.stack([r["counts"] for r in _res]),
            counts_fov=np.stack([r["counts_fov"] for r in _res]),
            agree=np.stack([r["agree"] for r in _res]),
            mixed=np.stack([r["mixed_by_class"] for r in _res]),
            class_range=np.stack([r["class_range"] for r in _res]),
            confusion_img=sum(r["confusion_img"].astype(np.int64) for r in _res),
            hist_raw={k: np.stack([r["hist_raw"][k] for r in _res]) for k in _res[0]["hist_raw"]},
            hist_vox={k: np.stack([r["hist_vox"][k] for r in _res]) for k in _res[0]["hist_vox"]},
            hist_rgb={k: np.stack([r["hist_rgb"][k] for r in _res]) for k in _res[0]["hist_rgb"]},
            sample_balanced=np.concatenate(
                [np.column_stack([r["sample_balanced"], np.full(len(r["sample_balanced"]), i)]) for i, r in enumerate(_res)]
            ),
            sample_uniform=np.concatenate(
                [np.column_stack([r["sample_uniform"], np.full(len(r["sample_uniform"]), i)]) for i, r in enumerate(_res)]
            ),
            seconds=time.time() - _t0,
        )
        _bev = np.zeros(eda_pass.NC * eda_pass.BEV_N * eda_pass.BEV_N, np.int64)
        for _r in _res:
            np.add.at(_bev, _r["bev"][0], _r["bev"][1])
        eda_raw["bev"] = _bev.reshape(eda_pass.NC, eda_pass.BEV_N, eda_pass.BEV_N)
        assert _F == len(_keys)
        _cache.parent.mkdir(parents=True, exist_ok=True)
        _cache.write_bytes(pickle.dumps(eda_raw, protocol=5))
    print(f"EDA pass: {len(eda_raw['scalars'])} frames, {eda_raw['seconds']:.0f}s compute")
    return (eda_raw,)


@app.cell
def _(eda_frames_in, eda_pass, eda_raw, pd):
    _sc = pd.DataFrame(eda_raw["scalars"])
    # E000 already holds n_nonfinite / n_unknown_id from the same files; keep E000's copy
    eda_frames = pd.concat([eda_frames_in.reset_index(drop=True), _sc.drop(columns=[c for c in _sc if c in eda_frames_in])], axis=1)
    eda_frames["fov_frac"] = eda_frames.n_infov / eda_frames.n_voxel.clip(lower=1)
    _cols = eda_pass.SAMPLE_COLS + ["frame_idx"]
    eda_bal = pd.DataFrame(eda_raw["sample_balanced"], columns=_cols)
    eda_uni = pd.DataFrame(eda_raw["sample_uniform"], columns=_cols)
    for _d in (eda_bal, eda_uni):
        _d["cls"] = _d["cls"].astype(int)
        _d["frame_idx"] = _d["frame_idx"].astype(int)
        _d["split"] = eda_frames.split.to_numpy()[_d.frame_idx]
        _d["seq"] = eda_frames.seq.to_numpy()[_d.frame_idx]
        _d["selected"] = eda_frames.selected.to_numpy()[_d.frame_idx]
    print(f"frames {len(eda_frames)} | balanced sample {len(eda_bal):,} | uniform sample {len(eda_uni):,}")
    return eda_bal, eda_frames, eda_uni


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # EDA

    ## [1] Audit integritas data mentah

    ### [1.1] Kelengkapan dan nilai tak valid

    Tabel merangkum, untuk seluruh frame, titik NaN/Inf, titik berjarak nol, koordinat duplikat (dibulatkan 0,1 mm),
    dan ID label di luar `rellis.yaml`. Angka ini menentukan apakah langkah pembersihan proposal memang diperlukan.
    """)
    return


@app.cell
def _(eda_frames, pd):
    _s = eda_frames
    eda_audit = pd.DataFrame(
        {
            "frames": [len(_s)],
            "points_raw": [int(_s.n_raw.sum())],
            "points_per_scan_mean": [round(_s.n_raw.mean(), 1)],
            "points_per_scan_min": [int(_s.n_raw.min())],
            "points_per_scan_max": [int(_s.n_raw.max())],
            "nonfinite_points": [int(_s.n_nonfinite.sum())],
            "zero_range_points": [int(_s.n_zero_range.sum())],
            "duplicate_xyz_points": [int(_s.n_dup_xyz.sum())],
            "duplicate_xyz_pct": [round(100 * _s.n_dup_xyz.sum() / _s.n_raw.sum(), 3)],
            "unknown_label_points": [int(_s.n_unknown_id.sum())],
            "intensity_max": [float(_s.intensity_max.max())],
        }
    ).T.rename(columns={0: "value"})
    eda_audit
    return (eda_audit,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### [1.2] Jumlah titik per *scan* dan kecerahan citra per sekuens

    Variasi jumlah titik antar-*scan* memengaruhi bobot frame saat titik digabung; kecerahan citra yang berbeda
    antarsekuens berarti fitur warna dapat bergeser antar-lokasi.
    """)
    return


@app.cell
def _(eda_frames, eda_save, plt):
    _fig, _ax = plt.subplots(1, 2, figsize=(11, 3.6))
    for _seq, _d in eda_frames.groupby("seq"):
        _ax[0].hist(_d.n_raw, bins=40, histtype="step", label=f"{_seq} (n={len(_d)})")
        _ax[1].hist(_d.img_brightness, bins=40, histtype="step", label=_seq)
    _ax[0].set(xlabel="titik per scan", ylabel="jumlah frame", title=f"Titik Velodyne per scan, semua split (n={len(eda_frames)})")
    _ax[1].set(xlabel="rerata kecerahan citra [0–1]", ylabel="jumlah frame", title="Kecerahan citra Basler per sekuens")
    _ax[0].legend(fontsize=7)
    eda_save(_fig, "1_2_points_brightness")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## [2] Distribusi kelas

    ### [2.1] Jumlah titik per kelas dan rasio ketidakseimbangan

    Dihitung dari titik mentah seluruh frame (sebelum filter). Sumbu log diperlukan karena selisih antarkelas
    mencapai beberapa orde besaran. Rasio ketidakseimbangan = kelas aktif terbanyak ÷ kelas aktif tersedikit.
    """)
    return


@app.cell
def _(EDA_ACTIVE, EDA_NAMES, eda_frames, eda_raw, np, pd):
    _c = eda_raw["counts"]  # (F, stage, class): 0 raw, 1 after range, 2 after voxel
    _frames_with = (_c[:, 0, :] > 0).sum(0)
    eda_class_table = pd.DataFrame(
        {
            "points_raw": _c[:, 0].sum(0),
            "share_raw_%": 100 * _c[:, 0].sum(0) / _c[:, 0].sum(),
            "share_active_%": np.r_[np.nan, 100 * _c[:, 0, 1:].sum(0) / _c[:, 0, 1:].sum()],
            "frames_with_class": _frames_with,
            "frames_with_class_%": 100 * _frames_with / len(eda_frames),
            "points_after_range": _c[:, 1].sum(0),
            "points_after_voxel": _c[:, 2].sum(0),
        },
        index=EDA_NAMES,
    )
    _act = eda_class_table.loc[[EDA_NAMES[i] for i in EDA_ACTIVE], "points_raw"]
    eda_imbalance = float(_act.max() / max(_act.min(), 1))
    eda_class_table.round(3)
    return eda_class_table, eda_imbalance


@app.cell
def _(EDA_COLORS, EDA_NAMES, eda_class_table, eda_imbalance, eda_save, plt):
    _t = eda_class_table.sort_values("points_raw", ascending=False)
    _fig, _ax = plt.subplots(1, 2, figsize=(12, 4))
    _ax[0].bar(_t.index, _t.points_raw, color=[EDA_COLORS[EDA_NAMES.index(n)] for n in _t.index], edgecolor="k", lw=0.3)
    _ax[0].set_yscale("log")
    _ax[0].set(ylabel="jumlah titik (log)", title=f"Titik per kelas, semua frame — rasio imbalance aktif {eda_imbalance:,.0f}×")
    _ax[0].tick_params(axis="x", rotation=60)
    _ax[1].bar(_t.index, _t["frames_with_class_%"], color=[EDA_COLORS[EDA_NAMES.index(n)] for n in _t.index], edgecolor="k", lw=0.3)
    _ax[1].set(ylabel="% frame yang memuat kelas", title="Frekuensi kemunculan kelas per frame")
    _ax[1].tick_params(axis="x", rotation=60)
    eda_save(_fig, "2_1_class_counts")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### [2.2] Komposisi kelas per *split* dan per sekuens

    Proporsi titik aktif (tanpa `void`) per *split* resmi dan per sekuens. Perbedaan komposisi menunjukkan
    seberapa jauh distribusi *test* berbeda dari *train* dan sekuens mana yang menyumbang kelas langka.
    """)
    return


@app.cell
def _(
    EDA_ACTIVE,
    EDA_NAMES,
    LogNorm,
    eda_frames,
    eda_raw,
    eda_rownorm,
    eda_save,
    np,
    plt,
):
    _c = eda_raw["counts"][:, 0, :]
    _fig, _ax = plt.subplots(1, 2, figsize=(13, 4.2))
    for _a, _col in zip(_ax, ["split", "seq"]):
        _groups = sorted(eda_frames[_col].unique(), key=lambda g: ["train", "val", "test"].index(g) if g in ("train", "val", "test") else g)
        _m = np.stack([_c[(eda_frames[_col] == g).to_numpy()][:, EDA_ACTIVE].sum(0) for g in _groups])
        _p = 100 * eda_rownorm(_m)
        _im = _a.imshow(_p, aspect="auto", cmap="viridis", norm=LogNorm(1e-3, 100))
        _a.set_xticks(range(len(EDA_ACTIVE)), [EDA_NAMES[i] for i in EDA_ACTIVE], rotation=60)
        _a.set_yticks(range(len(_groups)), _groups)
        for (_i, _j), _v in np.ndenumerate(_p):
            _a.text(_j, _i, f"{_v:.2g}", ha="center", va="center", fontsize=6, color="w" if _v < 5 else "k")
        _a.set_title(f"% titik aktif per {_col} (n frame={len(eda_frames)})")
        _fig.colorbar(_im, ax=_a, label="% (log)")
    eda_save(_fig, "2_2_class_by_split_seq")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### [2.3] Velodyne vs Ouster

    Label Velodyne adalah hasil transfer dari Ouster. Proporsi kelas Velodyne dibandingkan dengan jumlah titik Ouster
    di `rellis.yaml` (`content`, seluruh dataset Ouster). Selisih besar pada satu kelas mengindikasikan kelas itu
    paling terdampak transfer label atau perbedaan pola pemindaian 32 vs 64 kanal.
    """)
    return


@app.cell
def _(EDA_ACTIVE, EDA_NAMES, eda_class_table, pd, rellis):
    # rellis.yaml `content` (Ouster point counts per raw id)
    _ouster_raw = {0: 447156890, 1: 0, 3: 261005182, 4: 107172982, 5: 22852, 6: 224173, 7: 0, 8: 111345, 9: 2,
                   10: 479, 12: 10, 15: 554091, 17: 10626325, 18: 1588416, 19: 168764964, 23: 10944799,
                   27: 3502156, 31: 1493276, 33: 5798200, 34: 3395458}
    _ouster = pd.Series(0.0, index=EDA_NAMES)
    for _raw, _n in _ouster_raw.items():
        _ouster[EDA_NAMES[rellis.LEARNING_MAP[_raw]]] += _n
    _act = [EDA_NAMES[i] for i in EDA_ACTIVE]
    eda_vel_vs_os = pd.DataFrame(
        {
            "velodyne_%": 100 * eda_class_table.loc[_act, "points_raw"] / eda_class_table.loc[_act, "points_raw"].sum(),
            "ouster_%": 100 * _ouster[_act] / _ouster[_act].sum(),
        }
    )
    eda_vel_vs_os["ratio_vel/os"] = eda_vel_vs_os["velodyne_%"] / eda_vel_vs_os["ouster_%"]
    eda_vel_vs_os.round(4)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## [3] Statistik atribut titik

    ### [3.1] Statistik deskriptif

    Dari sampel acak seragam (150 titik/frame, setelah filter jarak, `void` dibuang, dan voxel), per *split*.
    Nilai min/max global dari data mentah ada di [1.1].
    """)
    return


@app.cell
def _(eda_uni):
    eda_uni.groupby("split")[["x", "y", "z", "intensity", "range", "elevation"]].describe().T.round(2)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### [3.2] Sebaran x, y, z, intensity, jarak, elevasi (data mentah, per *split*)

    Histogram dijumlahkan dari seluruh titik mentah tiap *split* dan dinormalisasi menjadi kepadatan,
    sehingga *split* dengan jumlah frame berbeda bisa dibandingkan langsung.
    """)
    return


@app.cell
def _(eda_frames, eda_pass, eda_raw, eda_save, np, plt):
    _units = dict(x="x [m]", y="y [m]", z="z [m]", intensity="intensity [0–255]", range="jarak [m]", elevation="elevasi [°]")
    _fig, _axes = plt.subplots(2, 3, figsize=(13, 6))
    for _ax, (_k, _lab) in zip(_axes.ravel(), _units.items()):
        _e = eda_pass.BINS[_k]
        _ctr = (_e[:-1] + _e[1:]) / 2
        for _split in ["train", "val", "test"]:
            _h = eda_raw["hist_raw"][_k][(eda_frames.split == _split).to_numpy()].sum((0, 1)).astype(float)
            _ax.plot(_ctr, _h / _h.sum() / np.diff(_e), label=_split)
        _ax.set(xlabel=_lab, ylabel="kepadatan")
        if _k in ("range", "intensity"):
            _ax.set_yscale("log")
    _axes[0, 0].legend()
    _fig.suptitle(f"Sebaran atribut titik mentah per split (n frame={len(eda_frames)})")
    eda_save(_fig, "3_2_attr_by_split")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### [3.3] Profil atribut per kelas

    Setiap baris adalah satu kelas; warna menunjukkan proporsi titik kelas itu di tiap *bin* (baris dinormalisasi).
    Kelas yang barisnya mirip sulit dipisahkan oleh atribut tersebut saja.
    """)
    return


@app.cell
def _(EDA_NAMES, eda_frames, eda_pass, eda_raw, eda_rownorm, eda_save, plt):
    _keys = ["z", "intensity", "range", "elevation"]
    _fig, _axes = plt.subplots(1, 4, figsize=(15, 4.5), sharey=True)
    for _ax, _k in zip(_axes, _keys):
        _e = eda_pass.BINS[_k]
        _h = eda_rownorm(eda_raw["hist_raw"][_k].sum(0))
        _ax.imshow(_h, aspect="auto", cmap="magma", extent=[_e[0], _e[-1], len(EDA_NAMES) - 0.5, -0.5], interpolation="nearest")
        _ax.set(xlabel=_k, title=f"{_k} per kelas")
        _ax.grid(False)
    _axes[0].set_yticks(range(len(EDA_NAMES)), EDA_NAMES)
    _fig.suptitle(f"Distribusi atribut per kelas, baris dinormalisasi (titik mentah, n frame={len(eda_frames)})")
    eda_save(_fig, "3_3_attr_by_class")
    return


@app.cell
def _(EDA_NAMES, eda_bal):
    eda_bal.assign(cls_name=[EDA_NAMES[c] for c in eda_bal.cls]).groupby("cls_name")[
        ["z", "intensity", "range", "elevation"]
    ].median().round(2).sort_values("z")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## [4] Sebaran spasial

    ### [4.1] Peta BEV kepadatan titik

    Kepadatan titik mentah seluruh frame pada grid 1 m × 1 m di sekitar sensor (skala log). Pola cincin menunjukkan
    pemindaian 32 kanal; kepadatan turun cepat dengan jarak.
    """)
    return


@app.cell
def _(LogNorm, eda_frames, eda_pass, eda_raw, eda_save, plt):
    _h = eda_pass.BEV_HALF
    _fig, _ax = plt.subplots(figsize=(6, 5.4))
    _im = _ax.imshow(eda_raw["bev"].sum(0).T + 1, origin="lower", extent=[-_h, _h, -_h, _h], norm=LogNorm(), cmap="inferno")
    _ax.set(xlabel="x [m] (depan +)", ylabel="y [m] (kiri +)", title=f"BEV kepadatan titik mentah (n frame={len(eda_frames)})")
    _ax.grid(False)
    _fig.colorbar(_im, ax=_ax, label="titik (log)")
    eda_save(_fig, "4_1_bev_density")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### [4.2] Peta BEV per kelas

    Lokasi relatif tiap kelas terhadap kendaraan. Kelas yang terkonsentrasi di satu area (mis. hanya di depan)
    berarti fitur posisi bisa membantu, tetapi juga berisiko dipelajari sebagai jalan pintas.
    """)
    return


@app.cell
def _(EDA_ACTIVE, EDA_NAMES, LogNorm, eda_pass, eda_raw, eda_save, plt):
    _h = eda_pass.BEV_HALF
    _fig, _axes = plt.subplots(3, 5, figsize=(15, 9))
    for _ax, _c in zip(_axes.ravel(), [0] + EDA_ACTIVE):
        _m = eda_raw["bev"][_c].T
        _ax.imshow(_m + 1, origin="lower", extent=[-_h, _h, -_h, _h], norm=LogNorm(), cmap="viridis")
        _ax.set_title(f"{EDA_NAMES[_c]} (n={_m.sum():,})", fontsize=8)
        _ax.grid(False)
        _ax.tick_params(labelsize=6)
    _fig.suptitle("BEV per kelas, titik mentah dalam ±50 m (x ke kanan = depan)")
    eda_save(_fig, "4_2_bev_per_class")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### [4.3] Komposisi kelas terhadap jarak

    Proporsi kelas pada tiap rentang jarak (titik mentah, termasuk `void`). Grafik kanan menunjukkan berapa titik
    tiap kelas yang hilang oleh filter jarak 1–50 m.
    """)
    return


@app.cell
def _(
    EDA_COLORS,
    EDA_NAMES,
    eda_class_table,
    eda_pass,
    eda_raw,
    eda_rownorm,
    eda_save,
    np,
    plt,
):
    _cr = eda_raw["class_range"].sum(0).T  # (range_bin, class)
    _p = eda_rownorm(_cr)
    _e = eda_pass.RANGE_EDGES
    _lab = [f"{_e[i]:g}–{_e[i + 1]:g}" for i in range(len(_e) - 1)]
    _fig, _ax = plt.subplots(1, 2, figsize=(14, 4.5))
    _bottom = np.zeros(len(_lab))
    for _c in range(len(EDA_NAMES)):
        _ax[0].bar(_lab, _p[:, _c], bottom=_bottom, color=EDA_COLORS[_c], label=EDA_NAMES[_c], edgecolor="none")
        _bottom += _p[:, _c]
    _ax[0].set(xlabel="rentang jarak [m]", ylabel="proporsi titik", title="Komposisi kelas per rentang jarak (titik mentah)")
    _ax[0].tick_params(axis="x", rotation=45)
    _ax[0].legend(fontsize=6, ncol=2, bbox_to_anchor=(1, 1))
    _lost = 100 * (1 - eda_class_table.points_after_range / eda_class_table.points_raw.clip(lower=1))
    _ax[1].barh(_lost.index, _lost, color=EDA_COLORS)
    _ax[1].set(xlabel="% titik dibuang filter 1–50 m", title="Dampak filter jarak per kelas")
    _ax[1].invert_yaxis()
    eda_save(_fig, "4_3_class_vs_range")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### [4.4] Contoh *scan* per sekuens

    Satu frame per sekuens (frame tengah), tampak atas dan tampak samping, diwarnai label. Titik `void` abu-abu.
    """)
    return


@app.cell
def _(EDA_COLORS, eda_arch, eda_frames, eda_save, plt, rellis):
    _fig, _axes = plt.subplots(2, 5, figsize=(17, 7), gridspec_kw=dict(height_ratios=[3, 1]))
    for _j, (_seq, _d) in enumerate(eda_frames.groupby("seq")):
        _r = _d.iloc[len(_d) // 2]
        _p = rellis.read_bin(eda_arch.read("vel_bin", _seq, int(_r.frame)))
        _c = rellis.RAW_TO_LEARN[rellis.read_label(eda_arch.read("vel_label", _seq, int(_r.frame)))[0]]
        _c = _c.clip(max=len(EDA_COLORS) - 1)
        _m = (abs(_p[:, 0]) < 40) & (abs(_p[:, 1]) < 40)
        _axes[0, _j].scatter(_p[_m, 0], _p[_m, 1], c=EDA_COLORS[_c[_m]], s=0.3)
        _axes[0, _j].set(title=f"{_seq}/{int(_r.frame):06d} ({_r.split})", xlabel="x [m]", ylabel="y [m]", aspect="equal")
        _axes[1, _j].scatter(_p[_m, 0], _p[_m, 2], c=EDA_COLORS[_c[_m]], s=0.3)
        _axes[1, _j].set(xlabel="x [m]", ylabel="z [m]", ylim=(-4, 6))
    eda_save(_fig, "4_4_example_scans")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## [5] Dampak *preprocessing* proposal

    ### [5.1] Reduksi titik per tahap

    Rantai proposal: titik mentah → filter jarak 1–50 m → buang `void` → voxel 0,08 m (satu titik per voxel)
    → batas 8.000 titik/frame. Tabel menunjukkan rata-rata titik per frame di tiap tahap dan berapa frame
    yang masih melebihi 8.000 titik setelah voxel (frame yang akan dipotong acak).
    """)
    return


@app.cell
def _(CFG, eda_frames, pd):
    _f = eda_frames
    eda_reduction = pd.DataFrame(
        {
            "mean_points_per_frame": [_f.n_raw.mean(), _f.n_range_kept.mean(), _f.n_labelled_kept.mean(), _f.n_voxel.mean(), _f.n_after_cap.mean()],
            "median": [_f.n_raw.median(), _f.n_range_kept.median(), _f.n_labelled_kept.median(), _f.n_voxel.median(), _f.n_after_cap.median()],
        },
        index=["raw", "range 1–50 m", "drop void", f"voxel {CFG['voxel']} m", f"cap {CFG['max_points']}"],
    )
    eda_reduction["kept_%_of_raw"] = 100 * eda_reduction.mean_points_per_frame / _f.n_raw.mean()
    eda_frames_over_cap = int((_f.n_voxel > CFG["max_points"]).sum())
    print(f"frames still above {CFG['max_points']} after voxel: {eda_frames_over_cap} / {len(_f)}")
    eda_reduction.round(1)
    return eda_frames_over_cap, eda_reduction


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### [5.2] Voxel 0,08 m: titik duplikat dan voxel campuran

    Voxel "campuran" berisi titik dengan lebih dari satu label; mengambil satu titik per voxel menghapus informasi
    label itu. Persentase tinggi pada kelas tertentu berarti voxel 0,08 m terlalu kasar untuk kelas tersebut.
    Bagian kanan membandingkan proporsi kelas sebelum dan sesudah voxel (voxel cenderung mengurangi kelas di dekat sensor yang padat).
    """)
    return


@app.cell
def _(EDA_ACTIVE, EDA_NAMES, eda_frames, eda_raw, eda_save, pd, plt):
    _vox = eda_raw["counts"][:, 2].sum(0)
    _mixed = eda_raw["mixed"].sum(0)
    _rng = eda_raw["counts"][:, 1].sum(0)
    _act = EDA_ACTIVE
    eda_voxel_table = pd.DataFrame(
        {
            "voxels": _vox[_act],
            "mixed_voxel_%": 100 * _mixed[_act] / _vox[_act].clip(min=1),
            "share_before_%": 100 * _rng[_act] / _rng[_act].sum(),
            "share_after_%": 100 * _vox[_act] / _vox[_act].sum(),
        },
        index=[EDA_NAMES[i] for i in _act],
    )
    _fig, _ax = plt.subplots(1, 2, figsize=(12, 4))
    eda_voxel_table["mixed_voxel_%"].plot.bar(ax=_ax[0], color="tab:red")
    _ax[0].set(ylabel="% voxel berlabel campuran", title=f"Voxel campuran per kelas (n frame={len(eda_frames)})")
    eda_voxel_table[["share_before_%", "share_after_%"]].plot.bar(ax=_ax[1], logy=True)
    _ax[1].set(ylabel="% titik aktif (log)", title="Proporsi kelas sebelum vs sesudah voxel")
    eda_save(_fig, "5_2_voxel")
    eda_voxel_table.round(3)
    return (eda_voxel_table,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## [6] Fusi LiDAR–kamera

    ### [6.1] Verifikasi arah kalibrasi

    `transforms.yaml` tidak menyebut arah transformasinya. Empat kombinasi arah (Ouster↔kamera, Velodyne↔Ouster),
    dengan dan tanpa koreksi distorsi, diuji pada frame acak: titik berlabel diproyeksikan ke citra, lalu label titik
    dibandingkan dengan label piksel resmi di posisi yang sama. Kalibrasi yang benar memberi kecocokan tertinggi.
    """)
    return


@app.cell
def _(CFG, eda_arch, eda_frames, np, pd, rellis):
    _rng = np.random.default_rng(CFG["seed"])
    _pick = eda_frames.iloc[_rng.choice(len(eda_frames), min(CFG["calib_check_frames"], len(eda_frames)), replace=False)]
    _inv = np.linalg.inv
    _rows = []
    for _r in _pick.itertuples():
        _C = rellis.load_calib(eda_arch, _r.seq)
        _xyz = rellis.read_bin(eda_arch.read("vel_bin", _r.seq, _r.frame))[:, :3].astype(np.float64)
        _pl = rellis.RAW_TO_LEARN[rellis.read_label(eda_arch.read("vel_label", _r.seq, _r.frame))[0]]
        _il = rellis.decode_label_image(eda_arch.read("image_label", _r.seq, _r.frame))
        _cands = {
            "inv(T_cam)·T_vel": _inv(_C["T_cam_stored"]) @ _C["T_vel"],
            "inv(T_cam)·inv(T_vel)": _inv(_C["T_cam_stored"]) @ _inv(_C["T_vel"]),
            "T_cam·T_vel": _C["T_cam_stored"] @ _C["T_vel"],
            "T_cam·inv(T_vel)": _C["T_cam_stored"] @ _inv(_C["T_vel"]),
        }
        for _name, _T in _cands.items():
            for _dist_name, _dist in [("Brown-Conrady", rellis.BASLER_DIST), ("tanpa distorsi", (0, 0, 0, 0, 0))]:
                _u, _v, _, _m = rellis.project(_xyz, _T, _C["K"], _dist)
                _ok = _m & (_pl > 0) & (_pl < 255)
                _lab = _il[_v[_ok].astype(int), _u[_ok].astype(int)]
                _rows.append(dict(transform=_name, distortion=_dist_name, in_fov=_m.mean(),
                                  agree=(_lab == _pl[_ok]).mean() if _ok.any() else np.nan))
    eda_calib_check = (
        pd.DataFrame(_rows).groupby(["transform", "distortion"])
        .agg(in_fov_mean=("in_fov", "mean"), agree_mean=("agree", "mean"), agree_std=("agree", "std"))
        .sort_values("agree_mean", ascending=False)
    )
    eda_calib_best = eda_calib_check.index[0]
    assert eda_calib_best[0] == "inv(T_cam)·T_vel", f"calibration convention changed: {eda_calib_best}"
    eda_calib_check.round(4)
    return eda_calib_best, eda_calib_check


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### [6.2] Galeri overlay proyeksi

    Kiri: citra Basler dengan titik Velodyne diwarnai kedalaman. Tengah: titik diwarnai label Velodyne.
    Kanan: label piksel resmi. Frame dipilih yang memuat kelas datar sulit (`puddle`, `mud`, `concrete`) bila ada.
    """)
    return


@app.cell
def _(EDA_COLORS, eda_arch, eda_frames, eda_pass, eda_save, np, plt, rellis):
    _cands = []
    for _cls in ["n_puddle", "n_mud", "n_concrete"]:
        _d = eda_frames[eda_frames[_cls] > 0].sort_values(_cls, ascending=False)
        if len(_d):
            _cands.append(_d.iloc[0])
    _fig, _axes = plt.subplots(len(_cands), 3, figsize=(16, 3.4 * len(_cands)), squeeze=False)
    for _i, _r in enumerate(_cands):
        _seq, _fr = _r.seq, int(_r.frame)
        _C = rellis.load_calib(eda_arch, _seq)
        _xyz = rellis.read_bin(eda_arch.read("vel_bin", _seq, _fr))[:, :3].astype(np.float64)
        _pl = rellis.RAW_TO_LEARN[rellis.read_label(eda_arch.read("vel_label", _seq, _fr))[0]].clip(max=14)
        _u, _v, _z, _m = rellis.project(_xyz, eda_pass.cam_from_vel(_C), _C["K"])
        _img = rellis.decode_image(eda_arch.read("images", _seq, _fr))
        _il = rellis.decode_label_image(eda_arch.read("image_label", _seq, _fr)).clip(max=14)
        for _a in _axes[_i]:
            _a.grid(False)
            _a.axis("off")
        _axes[_i, 0].imshow(_img)
        _axes[_i, 0].scatter(_u[_m], _v[_m], c=_z[_m], s=0.8, cmap="turbo", vmax=30)
        _axes[_i, 0].set_title(f"{_seq}/{_fr:06d} — kedalaman, {_m.sum()} / {len(_m)} titik in-FOV", fontsize=8)
        _axes[_i, 1].imshow(_img)
        _axes[_i, 1].scatter(_u[_m], _v[_m], c=EDA_COLORS[_pl[_m]], s=0.8)
        _axes[_i, 1].set_title("label Velodyne (transfer dari Ouster)", fontsize=8)
        _axes[_i, 2].imshow(EDA_COLORS[_il])
        _axes[_i, 2].set_title("label piksel resmi", fontsize=8)
    eda_save(_fig, "6_2_projection_gallery")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### [6.3] Cakupan bidang pandang kamera

    Proporsi titik (setelah voxel) yang masuk FOV kamera per frame dan per sekuens, serta perbandingan komposisi
    kelas di dalam FOV dengan komposisi 360°. Fitur RGB hanya tersedia untuk titik in-FOV, jadi efek fusi pada metrik 360°
    dibatasi oleh angka ini.
    """)
    return


@app.cell
def _(EDA_ACTIVE, EDA_NAMES, eda_frames, eda_raw, eda_save, pd, plt):
    _fig, _ax = plt.subplots(1, 2, figsize=(13, 4))
    for _seq, _d in eda_frames.groupby("seq"):
        _ax[0].hist(100 * _d.fov_frac, bins=40, histtype="step", label=f"{_seq} (median {100 * _d.fov_frac.median():.1f}%)")
    _ax[0].set(xlabel="% titik voxel in-FOV per frame", ylabel="jumlah frame", title=f"Cakupan FOV kamera (n frame={len(eda_frames)})")
    _ax[0].legend(fontsize=7)
    _all = eda_raw["counts"][:, 2, EDA_ACTIVE].sum(0)
    _fov = eda_raw["counts_fov"][:, EDA_ACTIVE].sum(0)
    eda_fov_table = pd.DataFrame(
        {"share_360_%": 100 * _all / _all.sum(), "share_fov_%": 100 * _fov / _fov.sum(), "fov_coverage_%": 100 * _fov / _all.clip(min=1)},
        index=[EDA_NAMES[i] for i in EDA_ACTIVE],
    )
    eda_fov_table[["share_360_%", "share_fov_%"]].plot.bar(ax=_ax[1], logy=True)
    _ax[1].set(ylabel="% titik aktif (log)", title="Komposisi kelas: 360° vs in-FOV")
    eda_save(_fig, "6_3_fov")
    eda_fov_table.round(2)
    return (eda_fov_table,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### [6.4] Kecocokan label titik vs label piksel (proksi *noise* label)

    Untuk titik in-FOV, label Velodyne dibandingkan dengan label piksel resmi di posisi proyeksinya.
    Ketidakcocokan berasal dari galat transfer Ouster→Velodyne, tepi objek, oklusi (titik di belakang objek
    terproyeksi ke piksel objek depan), dan selisih waktu sensor. Kelas dengan kecocokan rendah adalah kelas yang
    labelnya paling tidak bisa dipercaya, dan batas atas performa model untuk kelas itu ikut turun.
    """)
    return


@app.cell
def _(EDA_ACTIVE, EDA_NAMES, eda_raw, eda_rownorm, eda_save, np, pd, plt):
    _a = eda_raw["agree"].sum(0)
    eda_agree_table = pd.DataFrame(
        {"points_in_fov": _a[0, EDA_ACTIVE], "agree_%": 100 * _a[1, EDA_ACTIVE] / _a[0, EDA_ACTIVE].clip(min=1)},
        index=[EDA_NAMES[i] for i in EDA_ACTIVE],
    ).sort_values("agree_%")
    eda_agree_overall = 100 * _a[1, EDA_ACTIVE].sum() / _a[0, EDA_ACTIVE].sum()
    _cm = eda_rownorm(eda_raw["confusion_img"][np.ix_(EDA_ACTIVE, range(len(EDA_NAMES)))])
    _fig, _ax = plt.subplots(figsize=(9, 7))
    _ax.imshow(_cm, cmap="Blues", vmin=0, vmax=1)
    _ax.set_xticks(range(len(EDA_NAMES)), EDA_NAMES, rotation=60)
    _ax.set_yticks(range(len(EDA_ACTIVE)), [EDA_NAMES[i] for i in EDA_ACTIVE])
    for (_i, _j), _v in np.ndenumerate(_cm):
        if _v >= 0.01:
            _ax.text(_j, _i, f"{_v:.2f}", ha="center", va="center", fontsize=6, color="w" if _v > 0.5 else "k")
    _ax.set(xlabel="label piksel citra", ylabel="label titik Velodyne",
            title=f"Label titik vs piksel, titik in-FOV (kecocokan total {eda_agree_overall:.1f}%)")
    _ax.grid(False)
    eda_save(_fig, "6_4_label_agreement")
    eda_agree_table.round(2)
    return eda_agree_overall, eda_agree_table


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### [6.5] Warna per kelas

    Distribusi R, G, B dan HSV titik in-FOV per kelas (baris dinormalisasi). Kelas datar dengan geometri mirip
    (`grass`, `concrete`, `puddle`, `mud`) ditampilkan juga sebagai kurva terpisah: bila kurva warnanya berbeda,
    fitur RGB berpeluang membantu memisahkan kelas yang tidak bisa dipisahkan geometri.
    """)
    return


@app.cell
def _(
    CFG,
    EDA_COLORS,
    EDA_NAMES,
    eda_pass,
    eda_raw,
    eda_rownorm,
    eda_save,
    plt,
):
    _keys = ["r", "g", "b", "hue", "sat", "val"]
    _fig, _axes = plt.subplots(2, 6, figsize=(18, 7.5), gridspec_kw=dict(height_ratios=[1.4, 1]))
    for _j, _k in enumerate(_keys):
        _e = eda_pass.BINS[_k]
        _h = eda_raw["hist_rgb"][_k].sum(0)
        _axes[0, _j].imshow(eda_rownorm(_h[1:]), aspect="auto", cmap="magma", extent=[_e[0], _e[-1], len(EDA_NAMES) - 1.5, -0.5], interpolation="nearest")
        _axes[0, _j].set_title(f"{_k} per kelas (in-FOV)")
        _axes[0, _j].grid(False)
        _axes[0, _j].set_yticks(range(len(EDA_NAMES) - 1), EDA_NAMES[1:] if _j == 0 else [""] * (len(EDA_NAMES) - 1))
        _ctr = (_e[:-1] + _e[1:]) / 2
        for _n in CFG["flat_classes"]:
            _c = EDA_NAMES.index(_n)
            _row = _h[_c] / max(_h[_c].sum(), 1)
            _axes[1, _j].plot(_ctr, _row, color=EDA_COLORS[_c], lw=2, label=f"{_n} (n={_h[_c].sum():,})")
        _axes[1, _j].set(xlabel=_k + (" [°]" if _k == "hue" else " [0–1]"), ylabel="proporsi")
    _axes[1, 0].legend(fontsize=7)
    eda_save(_fig, "6_5_color_by_class")
    return


@app.cell
def _(EDA_NAMES, eda_bal):
    _d = eda_bal[eda_bal.in_fov > 0.5]
    _d.assign(cls_name=[EDA_NAMES[c] for c in _d.cls]).groupby("cls_name")[["r", "g", "b"]].agg(["mean", "std"]).round(3)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## [7] Fitur geometri lokal dan keterpisahan kelas

    ### [7.1] Fitur konteks lokal per kelas

    Fitur proposal Tabel 2 dihitung di grid XY 0,5 m setelah voxel: tinggi relatif terhadap titik terendah sel
    (`z_rel_local`), simpangan baku tinggi (`z_std_local`), dan log jumlah titik per sel (`log_density_local`).
    Objek vertikal (pohon, tiang, semak) diharapkan punya `z_rel`/`z_std` lebih tinggi daripada permukaan datar.
    """)
    return


@app.cell
def _(EDA_NAMES, eda_frames, eda_pass, eda_raw, eda_rownorm, eda_save, plt):
    _keys = ["z_rel_local", "z_std_local", "log_density_local"]
    _fig, _axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)
    for _ax, _k in zip(_axes, _keys):
        _e = eda_pass.BINS[_k]
        _ax.imshow(eda_rownorm(eda_raw["hist_vox"][_k].sum(0)[1:]), aspect="auto", cmap="magma",
                   extent=[_e[0], _e[-1], len(EDA_NAMES) - 1.5, -0.5], interpolation="nearest")
        _ax.set(xlabel=_k, title=_k)
        _ax.grid(False)
    _axes[0].set_yticks(range(len(EDA_NAMES) - 1), EDA_NAMES[1:])
    _fig.suptitle(f"Fitur konteks lokal per kelas, setelah voxel (n frame={len(eda_frames)})")
    eda_save(_fig, "7_1_local_features")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### [7.2] *Mutual information* fitur terhadap kelas

    Estimasi *mutual information* (MI, nats) setiap fitur dengan label kelas, dihitung pada sampel seimbang
    titik in-FOV agar fitur RGB dan LiDAR dinilai pada titik yang sama. Dua kasus: semua 14 kelas, dan hanya
    empat kelas datar. MI hanya mengukur keterkaitan satu fitur dengan kelas; interaksi antarfitur tidak tertangkap.
    """)
    return


@app.cell
def _(CFG, EDA_NAMES, eda_bal, eda_save, mutual_info_classif, pd, plt):
    _lidar = ["x", "y", "z", "range", "sin_az", "cos_az", "elevation", "intensity", "z_rel_local", "z_std_local", "log_density_local"]
    _rgb = ["r", "g", "b"]
    _d = eda_bal[eda_bal.in_fov > 0.5]
    _flat_ids = [EDA_NAMES.index(n) for n in CFG["flat_classes"]]
    _res = {}
    for _name, _sub in [("14 kelas", _d), ("kelas datar", _d[_d.cls.isin(_flat_ids)])]:
        _sub = _sub.sample(frac=1, random_state=CFG["seed"]).groupby("cls").head(3000)
        _res[_name] = pd.Series(mutual_info_classif(_sub[_lidar + _rgb], _sub.cls, random_state=CFG["seed"]), index=_lidar + _rgb)
        _res[_name + " n"] = len(_sub)
    eda_mi = pd.DataFrame({k: v for k, v in _res.items() if not k.endswith(" n")})
    _fig, _ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for _a, _col in zip(_ax, eda_mi.columns):
        _s = eda_mi[_col].sort_values()
        _a.barh(_s.index, _s, color=["tab:orange" if i in _rgb else "tab:blue" for i in _s.index])
        _a.set(xlabel="mutual information [nats]", title=f"MI fitur vs kelas — {_col} (n={_res[_col + ' n']:,}, in-FOV)")
    eda_save(_fig, "7_2_mutual_information")
    eda_mi.round(3)
    return (eda_mi,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### [7.3] Kelas datar: geometri vs warna

    Sebaran dua fitur geometri terbaik dan dua fitur warna untuk empat kelas datar (titik in-FOV, sampel seimbang).
    Tumpang tindih di panel geometri tetapi terpisah di panel warna adalah argumen visual utama untuk fusi RGB.
    """)
    return


@app.cell
def _(CFG, EDA_COLORS, EDA_NAMES, eda_bal, eda_save, plt):
    _d = eda_bal[(eda_bal.in_fov > 0.5) & eda_bal.cls.isin([EDA_NAMES.index(n) for n in CFG["flat_classes"]])]
    _d = _d.sample(frac=1, random_state=CFG["seed"]).groupby("cls").head(1500)
    _fig, _ax = plt.subplots(1, 2, figsize=(12, 4.8))
    for _c, _g in _d.groupby("cls"):
        _kw = dict(s=3, alpha=0.4, color=EDA_COLORS[_c], label=f"{EDA_NAMES[_c]} (n={len(_g)})")
        _ax[0].scatter(_g.z_std_local, _g.intensity, **_kw)
        _ax[1].scatter(_g.g - _g.r, _g.b - (_g.r + _g.g) / 2, **_kw)
    _ax[0].set(xlabel="z_std_local [m]", ylabel="intensity", title="Kelas datar — fitur LiDAR", xlim=(0, 0.6))
    _ax[1].set(xlabel="g − r", ylabel="b − (r+g)/2", title="Kelas datar — fitur warna")
    _ax[1].legend(markerscale=4, fontsize=7)
    eda_save(_fig, "7_3_flat_classes")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## [8] *Split* resmi dan potensi kebocoran

    ### [8.0] Frame per *split* dan sekuens

    Tabel ini menunjukkan apakah *split* resmi membagi frame di dalam sekuens atau memisahkan sekuens utuh.
    Sekuens tanpa frame *train* adalah lokasi yang benar-benar baru bagi model.
    """)
    return


@app.cell
def _(eda_frames, pd):
    pd.crosstab(eda_frames.split, eda_frames.seq, margins=True)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### [8.1] Jarak temporal ke frame *train* terdekat

    *Split* resmi RELLIS-3D mengambil frame dari sekuens yang sama. Untuk setiap frame *val*/*test*, dihitung selisih
    nomor frame dan selisih waktu ke frame *train* terdekat di sekuens yang sama. Selisih kecil berarti frame
    *test* hampir identik dengan frame latih (robot bergerak lambat), sehingga skor *test* bisa optimistis.
    """)
    return


@app.cell
def _(eda_frames, eda_save, np, pd, plt):
    _rows = []
    for _seq, _d in eda_frames.groupby("seq"):
        _tr = _d[_d.split == "train"].sort_values("frame")
        if _tr.empty:
            continue
        for _split in ["val", "test"]:
            _q = _d[_d.split == _split]
            _pos = np.searchsorted(_tr.frame.to_numpy(), _q.frame.to_numpy())
            for _qi, _p in zip(_q.itertuples(), _pos):
                _near = [_tr.iloc[i] for i in (_p - 1, _p) if 0 <= i < len(_tr)]
                _best = min(_near, key=lambda r: abs(r.frame - _qi.frame))
                _rows.append(dict(seq=_seq, split=_split, gap_frames=abs(_best.frame - _qi.frame),
                                  gap_seconds=abs(_best.ts - _qi.ts), selected=_qi.selected))
    eda_gaps = pd.DataFrame(_rows)
    _fig, _ax = plt.subplots(1, 2, figsize=(12, 3.8))
    for _split, _g in eda_gaps.groupby("split"):
        _ax[0].hist(_g.gap_frames.clip(lower=1), bins=np.logspace(0, 4, 41), histtype="step", label=f"{_split} (n={len(_g)})")
        _ax[1].hist(_g.gap_seconds.clip(lower=0.1), bins=np.logspace(-1, 3, 41), histtype="step", label=_split)
    _ax[0].set(xscale="log", xlabel="selisih nomor frame ke train terdekat (log)", ylabel="jumlah frame", title="Jarak frame val/test ke train (sekuens yang punya train)")
    _ax[1].set(xscale="log", xlabel="selisih waktu [s] (log)", ylabel="jumlah frame", title="Jarak waktu val/test ke train")
    _ax[0].legend()
    eda_save(_fig, "8_1_temporal_gap")
    eda_gaps.groupby("split")[["gap_frames", "gap_seconds"]].describe(percentiles=[0.1, 0.5, 0.9]).round(2).T
    return (eda_gaps,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### [8.2] Kemiripan komposisi kelas dengan frame tetangga

    Kemiripan kosinus vektor jumlah titik per kelas antara frame *test* dan frame *train* terdekat, dibandingkan
    dengan frame *train* acak dari sekuens yang sama. Selisih besar antara keduanya menandakan frame berdekatan
    hampir duplikat.
    """)
    return


@app.cell
def _(CFG, EDA_ACTIVE, eda_frames, eda_raw, np, pd):
    _v = eda_raw["counts"][:, 0, EDA_ACTIVE].astype(float)
    _v = _v / np.maximum(np.linalg.norm(_v, axis=1, keepdims=True), 1e-9)
    _rng = np.random.default_rng(CFG["seed"])
    _f = eda_frames.reset_index(drop=True)
    _rows = []
    for _seq, _d in _f.groupby("seq"):
        _tr = _d[_d.split == "train"]
        _te = _d[_d.split == "test"]
        if _tr.empty or _te.empty:
            continue
        _trf = _tr.frame.to_numpy()
        for _i, _fr in zip(_te.index, _te.frame):
            _near = _tr.index[np.argmin(np.abs(_trf - _fr))]
            _rand = _tr.index[_rng.integers(len(_tr))]
            _rows.append(dict(nearest=float(_v[_i] @ _v[_near]), random=float(_v[_i] @ _v[_rand])))
    eda_dup = pd.DataFrame(_rows)
    eda_dup.describe(percentiles=[0.1, 0.5, 0.9]).round(4)
    return (eda_dup,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### [8.3] Pergeseran distribusi fitur antar-*split*

    Statistik Kolmogorov–Smirnov (KS) antara *train* dan *val*/*test* untuk tiap fitur (sampel seragam).
    KS mendekati 0 berarti sebaran hampir sama. Dengan sampel sebesar ini p-value hampir selalu kecil,
    jadi yang dibaca adalah besar statistiknya, bukan signifikansinya.
    """)
    return


@app.cell
def _(eda_uni, ks_2samp, pd):
    _feats = ["x", "y", "z", "intensity", "range", "elevation", "z_rel_local", "z_std_local", "log_density_local"]
    _rgb = ["r", "g", "b"]
    _rows = {}
    _tr = eda_uni[eda_uni.split == "train"]
    for _split in ["val", "test"]:
        _o = eda_uni[eda_uni.split == _split]
        _rows[f"train vs {_split}"] = {
            **{f: ks_2samp(_tr[f], _o[f]).statistic for f in _feats},
            **{f: ks_2samp(_tr.loc[_tr.in_fov > 0.5, f], _o.loc[_o.in_fov > 0.5, f]).statistic for f in _rgb},
        }
    eda_ks_split = pd.DataFrame(_rows)
    eda_ks_split.round(4)
    return (eda_ks_split,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## [9] Representativitas subset 1.500 frame

    ### [9.1] Komposisi kelas subset vs data penuh

    Divergensi Jensen–Shannon (JS, basis 2; 0 = identik, 1 = terpisah total) antara proporsi kelas subset terpilih
    dan seluruh frame pada *split* yang sama, ditambah rasio proporsi per kelas. Subset sengaja memperbanyak kelas
    langka (kuota 40%), jadi rasio > 1 pada kelas langka adalah hasil yang diharapkan.
    """)
    return


@app.cell
def _(
    EDA_ACTIVE,
    EDA_NAMES,
    eda_frames,
    eda_raw,
    eda_save,
    jensenshannon,
    np,
    pd,
    plt,
):
    _c = eda_raw["counts"][:, 2, EDA_ACTIVE].astype(float)
    _rows, _ratio = {}, {}
    for _split in ["train", "val", "test"]:
        _m = (eda_frames.split == _split).to_numpy()
        _s = (_m & eda_frames.selected.to_numpy())
        _pa, _ps = _c[_m].sum(0), _c[_s].sum(0)
        _pa, _ps = _pa / _pa.sum(), _ps / max(_ps.sum(), 1)
        _rows[_split] = dict(js_divergence=float(jensenshannon(_pa, _ps, base=2) ** 2), frames_all=int(_m.sum()), frames_selected=int(_s.sum()))
        _ratio[_split] = _ps / np.maximum(_pa, 1e-12)
    eda_subset_js = pd.DataFrame(_rows).T
    eda_subset_ratio = pd.DataFrame(_ratio, index=[EDA_NAMES[i] for i in EDA_ACTIVE])
    _fig, _ax = plt.subplots(figsize=(10, 3.8))
    eda_subset_ratio.plot.bar(ax=_ax, logy=True)
    _ax.axhline(1, color="k", lw=0.8)
    _ax.set(ylabel="proporsi subset ÷ proporsi penuh (log)", title="Proporsi kelas setelah voxel: subset terpilih vs seluruh frame")
    eda_save(_fig, "9_1_subset_class_ratio")
    eda_subset_js.round(5)
    return (eda_subset_js,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### [9.2] Sebaran fitur subset vs data penuh

    Statistik KS per fitur antara titik dari frame terpilih dan seluruh frame pada *split* yang sama (sampel seragam).
    Nilai kecil berarti subset mempertahankan sebaran geometri dan warna data penuh.
    """)
    return


@app.cell
def _(eda_uni, ks_2samp, pd):
    _feats = ["x", "y", "z", "intensity", "range", "elevation", "z_rel_local", "z_std_local", "log_density_local", "r", "g", "b"]
    _rows = {}
    for _split in ["train", "val", "test"]:
        _a = eda_uni[eda_uni.split == _split]
        _s = _a[_a.selected]
        _rows[_split] = {}
        for _f in _feats:
            _aa, _ss = (_a, _s) if _f not in ("r", "g", "b") else (_a[_a.in_fov > 0.5], _s[_s.in_fov > 0.5])
            _rows[_split][_f] = ks_2samp(_aa[_f], _ss[_f]).statistic if len(_ss) else float("nan")
    eda_subset_ks = pd.DataFrame(_rows)
    eda_subset_ks.round(4)
    return (eda_subset_ks,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## [10] Kesimpulan dan batas interpretasi

    ### [10.1] Ringkasan terhitung
    """)
    return


@app.cell
def _(
    CFG,
    cfg_out,
    eda_agree_overall,
    eda_agree_table,
    eda_audit,
    eda_calib_best,
    eda_calib_check,
    eda_class_table,
    eda_dup,
    eda_fov_table,
    eda_frames,
    eda_frames_over_cap,
    eda_gaps,
    eda_imbalance,
    eda_ks_split,
    eda_mi,
    eda_reduction,
    eda_subset_js,
    eda_subset_ks,
    eda_voxel_table,
    json,
    mo,
):
    _mi = eda_mi["kelas datar"]
    eda_summary = dict(
        frames=len(eda_frames),
        points_raw=int(eda_audit.loc["points_raw", "value"]),
        nonfinite_points=int(eda_audit.loc["nonfinite_points", "value"]),
        duplicate_xyz_pct=float(eda_audit.loc["duplicate_xyz_pct", "value"]),
        imbalance_ratio=eda_imbalance,
        rarest_class=str(eda_class_table.iloc[1:].points_raw.idxmin()),
        void_share_pct=float(eda_class_table.loc["void", "share_raw_%"]),
        points_per_frame_after_voxel=float(eda_reduction.loc[f"voxel {CFG['voxel']} m", "mean_points_per_frame"]),
        frames_over_cap=eda_frames_over_cap,
        max_mixed_voxel_class=str(eda_voxel_table["mixed_voxel_%"].idxmax()),
        calib_best=list(eda_calib_best),
        calib_agree=float(eda_calib_check.iloc[0].agree_mean),
        fov_frac_median=float(eda_frames.fov_frac.median()),
        label_agree_overall_pct=float(eda_agree_overall),
        label_agree_worst=eda_agree_table.head(3)["agree_%"].round(1).to_dict(),
        mi_flat_rgb_max=float(_mi[["r", "g", "b"]].max()),
        mi_flat_lidar_max=float(_mi.drop(["r", "g", "b"]).max()),
        test_gap_frames_median=float(eda_gaps[eda_gaps.split == "test"].gap_frames.median()),
        test_nearest_cos_median=float(eda_dup.nearest.median()),
        test_random_cos_median=float(eda_dup.random.median()),
        ks_train_test_max=float(eda_ks_split["train vs test"].max()),
        subset_js_max=float(eda_subset_js.js_divergence.max()),
        subset_ks_max=float(eda_subset_ks.max().max()),
        fov_rare_coverage=eda_fov_table["fov_coverage_%"].round(1).to_dict(),
    )
    (cfg_out / "metrics.json").write_text(json.dumps(eda_summary, indent=2, default=float))
    print("E001_EDA_DONE")
    _s = eda_summary
    mo.md(
        f"""
    - **Skala.** {_s['frames']:,} frame berpasangan, {_s['points_raw']:,} titik mentah. Titik NaN/Inf: {_s['nonfinite_points']};
      koordinat duplikat: {_s['duplicate_xyz_pct']:.3f}%.
    - **Ketidakseimbangan.** `void` = {_s['void_share_pct']:.1f}% titik mentah; rasio kelas aktif terbanyak ÷ tersedikit
      ≈ {_s['imbalance_ratio']:,.0f}× (tersedikit: `{_s['rarest_class']}`).
    - **Preprocessing.** Setelah filter jarak, buang `void`, dan voxel {CFG['voxel']} m tersisa rata-rata
      {_s['points_per_frame_after_voxel']:,.0f} titik/frame; {_s['frames_over_cap']} frame masih > {CFG['max_points']} titik.
      Voxel campuran tertinggi pada `{_s['max_mixed_voxel_class']}`.
    - **Kalibrasi.** Konvensi `{_s['calib_best'][0]}` ({_s['calib_best'][1]}) memberi kecocokan label {100 * _s['calib_agree']:.1f}%,
      jauh di atas alternatifnya. Median cakupan FOV kamera {100 * _s['fov_frac_median']:.1f}% titik per frame.
    - **Noise label.** Kecocokan label titik vs piksel {_s['label_agree_overall_pct']:.1f}%; terendah: {_s['label_agree_worst']}.
    - **Warna vs geometri (kelas datar).** MI tertinggi fitur RGB {_s['mi_flat_rgb_max']:.3f} vs fitur LiDAR {_s['mi_flat_lidar_max']:.3f} nats.
    - **Kebocoran.** Median selisih frame *test* ke *train* terdekat = {_s['test_gap_frames_median']:.0f} frame; kemiripan kosinus
      komposisi kelas dengan tetangga {_s['test_nearest_cos_median']:.3f} vs acak {_s['test_random_cos_median']:.3f}.
      KS maksimum *train* vs *test* = {_s['ks_train_test_max']:.3f}.
    - **Subset 1.500 frame.** JS divergence komposisi kelas maks {_s['subset_js_max']:.4f}; KS fitur maks {_s['subset_ks_max']:.3f}.
    """
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### [10.2] Temuan utama dan implikasi untuk tahap berikutnya

    Angka di bawah berasal dari run penuh E001_eda (5.950 frame); rujukan bagian ada di dalam kurung.

    1. **Data mentah bersih secara format** ([1.1]): 0 titik NaN/Inf, 0 ID label tak dikenal, 0 koordinat duplikat,
       dan panjang `.bin` selalu sama dengan `.label`. Langkah "eliminasi NaN/Inf" di proposal tetap dipasang sebagai
       pengaman, tetapi tidak mengubah data. Jarak minimum sensor sudah 0,5 m. Tujuh frame di akhir sekuens 00001 dan 00002
       tidak punya `.bin` sehingga dikeluarkan (E000).
    2. **Ketidakseimbangan ekstrem** ([2.1]): `void` 32,2% titik; kelas aktif terbanyak (`bush`) ≈ 13.000× kelas tersedikit
       (`pole`, 4.801 titik di seluruh dataset). `water` hanya 14.456 titik dan muncul di ±5% frame. Pembobotan kelas
       saja kemungkinan tidak cukup untuk `pole`/`water`; IoU kedua kelas ini akan sangat tidak stabil.
    3. ***Split* resmi sebagian dibagi per sekuens** ([8.0]): sekuens 00001 tidak punya frame *train*, 00003 dan 00004
       hanya *train*. Frame *val*/*test* yang sekuensnya punya *train* umumnya berjarak ratusan frame dari *train*
       terdekat (median *test* 837 frame); hanya segelintir frame di batas blok yang berjarak < 10 frame ([8.1]),
       jadi kebocoran frame-tetangga kecil. Konsekuensinya *test* menguji generalisasi ke lokasi baru, dan
       *val* **tidak memuat** `water`, `pole`, `vehicle`, `fence` (E000): pemilihan *checkpoint* dengan val mIoU hanya
       mencerminkan 10 kelas.
    4. **Label `person` hampir pasti artefak transfer** ([2.1], [4.2], [6.4]): muncul di 99,7% frame dengan 5,3 juta titik
       yang tersebar di sekitar kendaraan, padahal hanya 4,2% titik `person` in-FOV jatuh di piksel `person`
       (sisanya di `grass`/`bush`). `fence` (7%) dan `pole` (6%) juga rendah. Perlu keputusan tim sebelum F4:
       tetap dilatih tetapi dilaporkan terpisah, atau mIoU dilaporkan juga tanpa `person`.
    5. **Noise label kelas datar** ([6.4]): 39% titik `puddle` dan 52% titik `mud` in-FOV jatuh di piksel `grass`.
       Kebingungan *grass*↔*mud*↔*puddle* pada model sebagian berasal dari label, bukan hanya fitur.
    6. **Kalibrasi terverifikasi** ([6.1], [6.2]): `T_cam←vel = inv(T_transforms) · T_vel2os1` memberi kecocokan label 71,8%,
       jauh di atas tiga alternatif. Koreksi distorsi hanya menambah 0,04 poin persen. Median cakupan FOV 15,3% titik
       per frame ([6.3]); efek RGB pada metrik 360° otomatis terencerkan, sehingga hasil in-FOV wajib dilaporkan.
    7. **Nilai informasi warna** ([6.5], [7.2], [7.3]): `concrete` terpisah jelas lewat warna (terang, saturasi rendah),
       tetapi `grass`, `puddle`, dan `mud` saling tumpang tindih di RGB/HSV. Untuk kelas datar, MI fitur warna
       (maks 0,12 nats) di bawah fitur geometri terbaik (elevasi 0,22). Ekspektasi realistis: RGB membantu `concrete`
       dan sebagian `mud`, bukan semua kelas datar.
    8. **Pergeseran warna antar-*split*** ([8.3]): statistik KS untuk r/g/b *train* vs *val* 0,37–0,38 dan vs *test* 0,15–0,22,
       jauh di atas fitur geometri (≤ 0,11). Pencahayaan berbeda antarsekuens ([1.2]). Normalisasi warna per citra
       atau augmentasi warna layak dipertimbangkan di F3.
    9. ***Preprocessing* proposal** ([5.1], [5.2]): rata-rata 36.402 titik mentah → 19.392 setelah jarak, buang `void`, dan voxel.
       5.862 dari 5.950 frame masih > 8.000 titik, sehingga batas 8.000 membuang ±59% titik voxel (hanya 22% titik mentah
       tersisa). Voxel 0,08 m aman: voxel campuran ≤ 3% (tertinggi `mud`). Batas 8.000 sebaiknya hanya untuk *training*;
       evaluasi memakai semua titik voxel.
    10. **Subset 1.500 frame representatif** ([9.1], [9.2]): JS divergence komposisi kelas ≤ 0,0018 dan KS fitur ≤ 0,055
        terhadap data penuh di *split* yang sama.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### [10.3] Batas interpretasi

    - Label Velodyne adalah hasil transfer dari Ouster; semua statistik per kelas di notebook ini mewarisi galat transfer itu.
      Kecocokan dengan label piksel adalah proksi, bukan ukuran akurasi label sebenarnya: oklusi dan tepi objek ikut menurunkannya.
    - Koefisien distorsi Basler berasal dari proposal, bukan dari berkas resmi; dampaknya pada kecocokan label kecil ([6.1]).
    - MI dihitung per fitur pada sampel seimbang in-FOV; MI tinggi tidak menjamin model memanfaatkan fitur itu, dan
      MI rendah tidak menyingkirkan manfaat lewat interaksi antarfitur.
    - Statistik KS dan JS berasal dari sampel (150 titik acak/frame dan jumlah titik setelah voxel), bukan seluruh titik.
    - Analisis kebocoran memakai nomor frame dan waktu, bukan pose kendaraan; frame yang jauh dalam waktu tetapi
      di lokasi sama (lintasan berulang) tidak terdeteksi.
    """)
    return


if __name__ == "__main__":
    app.run()
