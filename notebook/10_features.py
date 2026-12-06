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

      <h3>Final Project Data Mining - Preprocessing &amp; Rekayasa Fitur Multimodal</h3>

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

    Notebook ini menjalankan tahap *preprocessing* dan ekstraksi 15 fitur multimodal (11 fitur geometri/konteks LiDAR + 4 fitur warna RGB/`in_fov`) pada subset terstratifikasi **1.500 frame** (`900 train / 225 val / 375 test`) untuk eksperimen `E002_features` (*parent* `E001_eda`).

    ---

    ### **Perbaikan Berbasis Temuan EDA (`E001_eda`)**

    1. **Label `0..13`**: Memetakan kelas aktif ke `0..13` (`y = learn_id - 1`) dan membuang `void`.
    2. **Tanpa *cap* `8.000` titik**: Mempertahankan seluruh titik hasil *voxel* `0,08 m` pada `train`, `val`, dan `test` agar kelas langka (`pole`, `water`) dan titik *in-FOV* tidak terbuang.
    3. **Urutan konteks lokal**: Menghitung konteks grid `0,5 m` pada titik *voxel* lengkap.
    4. **Mitigasi *color shift* & *out-of-FOV***: Normalisasi pencahayaan *per-frame* (persentil 2%–98%), *z-score* RGB di-*fit* hanya pada titik `train` dengan `in_fov == 1`, dan titik *out-of-FOV* di-nolkan **setelah** standarisasi.

    ---

    Sumber: [P. Jiang, P. Osteen, M. Wigness, S. Saripalli, RELLIS-3D Dataset: Data, Benchmarks and Analysis](https://github.com/unmannedlab/RELLIS-3D), IEEE ICRA, 2021 (CC BY-NC-SA 3.0).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Import

    Dijalankan di molab dari `/marimo/rellis/`. Logika ekstraksi fitur dan standarisasi bebas kebocoran berada di `src/features.py` agar dapat dipakai ulang oleh notebook pelatihan (`20_train`) dan aplikasi visualisasi.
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

    ROOT = Path(mo.notebook_dir()).parent
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from src import features, rellis

    plt.rcParams.update({"figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.3, "font.size": 9})
    return Path, ROOT, features, json, mo, np, pd, plt, rellis, time


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Setup & Konfigurasi (`E002_features`)

    Parameter dapat di-*override* lewat argumen CLI (`-- --exp-id E002_features --run 1`).
    """)
    return


@app.cell
def _(ROOT, json, mo):
    _cli = {k.replace("-", "_"): v for k, v in mo.cli_args().items()}
    CFG = dict(
        exp_id="E002_features",
        parent="E001_eda",
        seed=42,
        raw_dir=str(ROOT / "data/raw"),
        interim_dir=str(ROOT / "data/interim"),
        selected_file=str(ROOT / "data/interim/selected_frames.txt"),
        r_min=1.0,
        r_max=50.0,
        voxel=0.08,
        local_cell=0.5,
        workers=16,
        run=0,
    )
    for _k, _v in _cli.items():
        if _k in CFG and _v is not None:
            CFG[_k] = type(CFG[_k])(_v)

    cfg_out = ROOT / "output" / CFG["exp_id"]
    (cfg_out / "figures").mkdir(parents=True, exist_ok=True)
    (cfg_out / "config.json").write_text(json.dumps(CFG, indent=2), encoding="utf-8")

    cfg_gate_auto = mo.app_meta().mode == "script" or bool(CFG["run"])
    cfg_run_btn = mo.ui.run_button(label="Jalankan Preprocessing E002_features")
    cfg_run_btn
    return CFG, cfg_gate_auto, cfg_out, cfg_run_btn


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Eksekusi Preprocessing & Ekstraksi 15 Fitur
    """)
    return


@app.cell
def _(CFG, cfg_gate_auto, cfg_out, cfg_run_btn, features, mo):
    mo.stop(
        not (cfg_gate_auto or cfg_run_btn.value),
        mo.md("Klik **Jalankan Preprocessing E002_features** (atau jalankan dengan `--run 1`)."),
    )
    feat_summary = features.run_preprocessing(
        raw_dir=CFG["raw_dir"],
        selected_path=CFG["selected_file"],
        out_interim_dir=CFG["interim_dir"],
        out_exp_dir=cfg_out,
        workers=CFG["workers"],
    )
    (cfg_out / "run.log").write_text(
        f"E002_features done in {feat_summary['elapsed_sec']}s\n", encoding="utf-8"
    )
    return (feat_summary,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Ringkasan Split & Verifikasi Integritas Fitur
    """)
    return


@app.cell
def _(CFG, Path, feat_summary, features, mo, np, pd):
    _rows = []
    _interim = Path(CFG["interim_dir"])
    for _s in ("train", "val", "test"):
        _info = feat_summary["splits"][_s]
        _d = np.load(_interim / f"{_s}_features.npz")
        _X, _y = _d["X"], _d["y"]
        _fov = _X[:, 14] > 0.5
        assert np.isfinite(_X).all(), f"{_s}: non-finite values detected"
        assert _y.min() >= 0 and _y.max() <= 13, f"{_s}: label out of 0..13"
        assert np.allclose(_X[~_fov, 11:14], 0.0), f"{_s}: out-of-FOV RGB not zero"
        _rows.append(
            dict(
                split=_s,
                frames=_info["frames"],
                points=_info["points"],
                in_fov_points=_info["in_fov_points"],
                in_fov_pct=_info["in_fov_pct"],
                active_classes_present=len(_info["present_classes"]),
            )
        )

    feat_split_df = pd.DataFrame(_rows)
    mo.vstack([
        mo.md(f"Selesai dalam **{feat_summary['elapsed_sec']} detik**. Verifikasi `NaN/Inf`, label `0..13`, dan *mask* `out-of-FOV == 0.0` **LULUS**."),
        feat_split_df,
    ])
    return (feat_split_df,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Distribusi Kelas Setelah Preprocessing (`train / val / test`)
    """)
    return


@app.cell
def _(cfg_out, feat_summary, features, np, plt):
    _classes = features.ACTIVE_CLASSES
    _x = np.arange(len(_classes))
    _w = 0.27

    _fig, _ax = plt.subplots(figsize=(12, 4.5))
    for _i, _s in enumerate(("train", "val", "test")):
        _counts = [feat_summary["splits"][_s]["class_counts"][_c] for _c in _classes]
        _ax.bar(_x + (_i - 1) * _w, _counts, width=_w, label=_s)

    _ax.set_yscale("log")
    _ax.set_xticks(_x)
    _ax.set_xticklabels(_classes, rotation=35, ha="right")
    _ax.set_ylabel("Jumlah Titik (log scale)")
    _ax.set_title("Distribusi 14 Kelas Aktif Setelah Preprocessing (E002_features)")
    _ax.legend()
    _fig.tight_layout()
    _fig.savefig(cfg_out / "figures" / "1_split_class_counts.png", dpi=110)
    _fig
    return


if __name__ == "__main__":
    app.run()
