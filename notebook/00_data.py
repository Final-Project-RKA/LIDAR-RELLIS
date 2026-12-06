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

      <h3>Final Project Data Mining - Akuisisi Data dan Stratified Sampling</h3>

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

    Menginventarisasi arsip mentah, memasangkan setiap citra pada *split* resmi dengan *scan* Velodyne dan labelnya, mengaudit integritas label, lalu memilih **1.500 frame** (900/225/375) dengan *stratified frame sampling* sesuai proposal. Notebook ini belum melatih model (eksperimen `E000_data`).

    ---

    Sumber: [P. Jiang, P. Osteen, M. Wigness, S. Saripalli, RELLIS-3D Dataset: Data, Benchmarks and Analysis](https://github.com/unmannedlab/RELLIS-3D), IEEE ICRA, 2021 (CC BY-NC-SA 3.0).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Import

    Notebook dijalankan di molab dari folder proyek `/marimo/rellis/`. Arsip zip dibaca langsung tanpa diekstrak.
    Fungsi pembaca dan *worker* paralel ada di `src/rellis.py` karena dipakai juga oleh `01_eda.py`.
    """)
    return


@app.cell
def _():
    import json
    import sys
    import time
    import zipfile
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    ROOT = Path(mo.notebook_dir()).parent
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from src import rellis

    return Path, ROOT, json, mo, np, pd, plt, rellis, time, zipfile


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Setup

    ### [1.2] Konfigurasi

    Semua nilai yang bisa diubah ada di `CFG`. Argumen CLI (`--exp-id`, `--run`, `--debug`) menimpa nilai bawaan.
    Kuota mengikuti proposal: 1.500 frame, 40% diprioritaskan untuk frame berkelas langka.
    """)
    return


@app.cell
def _(ROOT, json, mo):
    _cli = {k.replace("-", "_"): v for k, v in mo.cli_args().items()}
    CFG = dict(
        exp_id="E000_data",
        parent=None,
        seed=42,
        raw_dir=str(ROOT / "data/raw"),
        interim_dir=str(ROOT / "data/interim"),
        zips=dict(
            vel_bin="vel_bin.zip",
            vel_label="vel_label.zip",
            images="images.zip",
            image_label="image_label_id.zip",
            vel2os1="vel2os1.zip",
            transforms="transforms.zip",
            camera_info="camera_info.zip",
        ),
        split_zip="image_split.zip",
        quota=dict(train=900, val=225, test=375),
        rare_frac=0.40,
        rare_min_points=20,
        workers=16,
        debug=0,
        run=0,
    )
    CFG.update({k: type(CFG[k])(v) if k in CFG and CFG[k] is not None else v for k, v in _cli.items()})
    cfg_out = ROOT / "output" / CFG["exp_id"]
    (cfg_out / "figures").mkdir(parents=True, exist_ok=True)
    (cfg_out / "config.json").write_text(json.dumps(CFG, indent=2))
    cfg_gate_auto = mo.app_meta().mode == "script" or bool(CFG["run"])
    cfg_run_btn = mo.ui.run_button(label="Jalankan scan label")
    cfg_run_btn
    return CFG, cfg_gate_auto, cfg_out, cfg_run_btn


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Load Data

    ## [1] Berkas dan struktur arsip

    ### [1.1] Inventaris arsip

    Setiap zip diindeks berdasarkan `(sekuens, nomor frame)`. Tabel menunjukkan jumlah berkas per sekuens
    untuk tiap modalitas; selisih antarmodalitas adalah frame yang tidak bisa dipakai.
    """)
    return


@app.cell
def _(CFG, Path, pd, rellis):
    _missing = [z for z in list(CFG["zips"].values()) + [CFG["split_zip"]] if not (Path(CFG["raw_dir"]) / z).exists()]
    if _missing:
        raise FileNotFoundError(f"missing archives in {CFG['raw_dir']}: {_missing}")
    data_arch = rellis.RellisArchive(CFG["raw_dir"], CFG["zips"])
    data_inventory = (
        pd.DataFrame(
            [(kind, seq) for kind, idx in data_arch.index.items() for (seq, _f) in idx],
            columns=["kind", "seq"],
        )
        .value_counts()
        .unstack("seq", fill_value=0)
    )
    data_inventory["total"] = data_inventory.sum(axis=1)
    data_inventory
    return (data_arch,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### [1.2] Split resmi dan pemasangan frame

    Daftar *split* resmi berisi path citra Basler. Nama citra `frameNNNNNN-<detik>_<milidetik>.jpg` dipasangkan
    dengan `NNNNNN.bin` dan `NNNNNN.label` Velodyne pada sekuens yang sama. Frame dianggap lengkap bila
    keempat berkas (citra, label citra, `.bin`, `.label`) ada.
    """)
    return


@app.cell
def _(CFG, Path, data_arch, pd, rellis, zipfile):
    _rows = []
    with zipfile.ZipFile(Path(CFG["raw_dir"]) / CFG["split_zip"]) as _zf:
        for _split in ["train", "val", "test"]:
            for _line in _zf.read(f"{_split}.lst").decode().split("\n"):
                if not _line.strip():
                    continue
                _img = _line.split()[0]
                _seq, _frame, _ts = rellis.parse_frame(_img)
                _rows.append(dict(split=_split, seq=_seq, frame=_frame, ts=_ts, img_path=_img))
    _df = pd.DataFrame(_rows)
    for _kind in ["images", "image_label", "vel_bin", "vel_label"]:
        _keys = set(data_arch.index[_kind])
        _df[f"has_{_kind}"] = [(s, f) in _keys for s, f in zip(_df.seq, _df.frame)]
    _df["complete"] = _df[[c for c in _df if c.startswith("has_")]].all(axis=1)
    if _df.duplicated(["seq", "frame"]).any():
        raise ValueError("a frame appears in more than one split entry")
    data_split = _df
    data_pairing = (
        data_split.groupby("split", sort=False)[[c for c in data_split if c.startswith("has_")] + ["complete"]]
        .agg(["sum"])
        .droplevel(1, axis=1)
        .assign(n_listed=data_split.groupby("split", sort=False).size())
    )
    data_pairing
    return data_pairing, data_split


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## [2] Audit label per frame

    ### [2.1] Scan seluruh frame berpasangan

    Setiap frame lengkap dibaca sekali: jumlah titik, kecocokan panjang `.bin` dan `.label`, titik NaN/Inf,
    ID label di luar `rellis.yaml`, dan jumlah titik per kelas. Hasil disimpan ke
    `data/interim/frame_stats.parquet` dan dipakai ulang oleh `01_eda.py`.
    """)
    return


@app.cell
def _(CFG, Path, cfg_gate_auto, cfg_run_btn, data_split, mo, pd, rellis, time):
    mo.stop(not (cfg_gate_auto or cfg_run_btn.value), mo.md("Klik **Jalankan scan label** untuk mulai."))
    _path = Path(CFG["interim_dir"]) / "frame_stats.parquet"
    _keys = list(data_split.loc[data_split.complete, ["seq", "frame"]].itertuples(index=False, name=None))
    if CFG["debug"]:
        _keys = _keys[:: max(1, len(_keys) // 200)]
    if _path.exists() and not CFG["debug"]:
        data_frame_stats = pd.read_parquet(_path)
    else:
        _t0 = time.time()
        _rows = list(
            mo.status.progress_bar(
                rellis.map_frames(rellis.scan_labels, _keys, CFG["raw_dir"], CFG["zips"], CFG["workers"]),
                total=len(_keys),
                title="scan label",
            )
        )
        data_frame_stats = data_split.merge(pd.DataFrame(_rows), on=["seq", "frame"], validate="one_to_one")
        if not CFG["debug"]:
            _path.parent.mkdir(parents=True, exist_ok=True)
            data_frame_stats.to_parquet(_path)
        print(f"scanned {len(_keys)} frames in {time.time() - _t0:.0f}s")
    data_frame_stats[["n_points", "n_labels", "n_nonfinite", "n_unknown_id", "n_void"]].describe().round(1)
    return (data_frame_stats,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### [2.2] Pemeriksaan integritas

    Panjang `.label` harus sama dengan jumlah titik `.bin`; frame yang tidak cocok dikeluarkan.
    ID label di luar `rellis.yaml` dan titik NaN/Inf dihitung untuk dilaporkan, bukan diperbaiki di sini.
    """)
    return


@app.cell
def _(data_frame_stats, pd):
    data_integrity = pd.Series(
        {
            "frames_scanned": len(data_frame_stats),
            "frames_len_mismatch": int((data_frame_stats.n_points != data_frame_stats.n_labels).sum()),
            "frames_with_nonfinite": int((data_frame_stats.n_nonfinite > 0).sum()),
            "points_nonfinite": int(data_frame_stats.n_nonfinite.sum()),
            "frames_with_unknown_id": int((data_frame_stats.n_unknown_id > 0).sum()),
            "points_unknown_id": int(data_frame_stats.n_unknown_id.sum()),
            "frames_all_void": int((data_frame_stats.n_void == data_frame_stats.n_labels).sum()),
        }
    )
    data_usable = data_frame_stats[
        (data_frame_stats.n_points == data_frame_stats.n_labels)
        & (data_frame_stats.n_void < data_frame_stats.n_labels)
    ].reset_index(drop=True)
    data_integrity
    return data_integrity, data_usable


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## [3] Stratified frame sampling

    ### [3.1] Fungsi seleksi

    Per *split*, 40% kuota diambil bergiliran dari kelas langka, mulai dari kelas yang muncul di paling sedikit
    frame, sehingga tiap kelas langka terwakili sebelum kuota habis. Frame dihitung "mengandung" kelas bila punya
    minimal `rare_min_points` titik kelas itu. Sisa kuota dibagi proporsional per sekuens dan diambil dengan
    jarak frame seragam. *Split* tidak pernah dicampur.
    """)
    return


@app.cell
def _(np, rellis):
    def select_frames(df, quota, rare_frac, rare_min_points, seed):
        """Return the index labels of df chosen for one split (rare round-robin + proportional spacing)."""
        rng = np.random.default_rng(seed)
        quota = min(quota, len(df))
        rare_quota = int(round(rare_frac * quota))
        has = {c: set(df.index[df[f"n_{c}"] >= rare_min_points]) for c in rellis.RARE_CLASSES}
        order = sorted((c for c in has if has[c]), key=lambda c: len(has[c]))
        picked: list = []
        while len(picked) < rare_quota and order:
            for c in list(order):
                cand = sorted(has[c].difference(picked))
                if not cand:
                    order.remove(c)
                    continue
                picked.append(cand[rng.integers(len(cand))])
                if len(picked) == rare_quota:
                    break
        rest = df.drop(index=picked)
        need = quota - len(picked)
        share = rest.groupby("seq").size()
        exact = need * share / share.sum()
        alloc = np.floor(exact).astype(int)
        alloc[(exact - alloc).sort_values(ascending=False).index[: need - alloc.sum()]] += 1
        for seq, k in alloc.items():
            pool = rest[rest.seq == seq].sort_values("frame").index.to_numpy()
            pos = np.unique(np.round(np.linspace(0, len(pool) - 1, k)).astype(int)) if k else []
            picked.extend(pool[pos].tolist())
        assert len(picked) == len(set(picked)) == quota, (len(picked), quota)
        return picked

    return (select_frames,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### [3.2] Jalankan seleksi dan simpan daftar frame

    Daftar disimpan ke `data/interim/selected_frames.txt` (`split seq frame`) dan salinannya ke folder eksperimen.
    """)
    return


@app.cell
def _(CFG, Path, cfg_out, data_usable, pd, select_frames):
    _sel = []
    for _i, (_split, _q) in enumerate(CFG["quota"].items()):
        _df = data_usable[data_usable.split == _split]
        _sel.extend(select_frames(_df, _q, CFG["rare_frac"], CFG["rare_min_points"], CFG["seed"] + _i))
    data_selected = data_usable.loc[sorted(_sel)].sort_values(["split", "seq", "frame"]).reset_index(drop=True)
    assert not data_selected.duplicated(["seq", "frame"]).any()
    _txt = "\n".join(f"{r.split} {r.seq} {r.frame:06d}" for r in data_selected.itertuples()) + "\n"
    if not CFG["debug"]:
        (Path(CFG["interim_dir"]) / "selected_frames.txt").write_text(_txt)
    (cfg_out / "selected_frames.txt").write_text(_txt)
    data_usable.assign(selected=data_usable.set_index(["seq", "frame"]).index.isin(
        data_selected.set_index(["seq", "frame"]).index)).to_parquet(cfg_out / "frames.parquet")
    pd.crosstab(data_selected.split, data_selected.seq, margins=True)
    return (data_selected,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### [3.3] Cakupan kelas langka: subset vs seluruh frame

    Tabel membandingkan jumlah frame yang mengandung tiap kelas langka sebelum dan sesudah seleksi.
    Pemeriksaan representativitas yang lebih lengkap (distribusi titik, xyz, RGB) ada di `01_eda.py` bagian [8].
    """)
    return


@app.cell
def _(CFG, data_selected, data_usable, pd, rellis):
    _rows = {}
    for _name, _df in [("all", data_usable), ("selected", data_selected)]:
        for _split in CFG["quota"]:
            _d = _df[_df.split == _split]
            _rows[(_name, _split)] = {c: int((_d[f"n_{c}"] >= CFG["rare_min_points"]).sum()) for c in rellis.RARE_CLASSES}
            _rows[(_name, _split)]["n_frames"] = len(_d)
    data_rare_coverage = pd.DataFrame(_rows).T
    data_rare_coverage
    return


@app.cell
def _(cfg_out, data_selected, data_usable, plt):
    _fig, _axes = plt.subplots(5, 1, figsize=(11, 7), sharex=False)
    for _ax, (_seq, _d) in zip(_axes, data_usable.groupby("seq")):
        for _split, _c in [("train", "tab:blue"), ("val", "tab:orange"), ("test", "tab:green")]:
            _x = _d.frame[_d.split == _split]
            _ax.scatter(_x, [0] * len(_x), s=4, c=_c, marker="|", label=_split)
            _xs = data_selected.frame[(data_selected.seq == _seq) & (data_selected.split == _split)]
            _ax.scatter(_xs, [1] * len(_xs), s=8, c=_c, marker="|")
        _ax.set_yticks([0, 1], ["semua", "terpilih"])
        _ax.set_ylim(-0.6, 1.6)
        _ax.set_ylabel(_seq, rotation=0, labelpad=20)
    _axes[0].legend(ncol=3, loc="upper right", fontsize=8)
    _axes[-1].set_xlabel("nomor frame dalam sekuens")
    _fig.suptitle(f"Posisi frame per split di sepanjang sekuens (semua n={len(data_usable)}, terpilih n={len(data_selected)})")
    _fig.tight_layout()
    _fig.savefig(cfg_out / "figures/frame_timeline.png", dpi=110)
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## [4] Kesimpulan dan batas interpretasi

    ### [4.1] Ringkasan terhitung
    """)
    return


@app.cell
def _(cfg_out, data_integrity, data_pairing, data_selected, json, mo):
    _summary = dict(
        pairing=data_pairing.to_dict(),
        integrity={k: int(v) for k, v in data_integrity.items()},
        selected=data_selected.groupby("split").size().to_dict(),
    )
    (cfg_out / "metrics.json").write_text(json.dumps(_summary, indent=2, default=int))
    print("E000_DATA_DONE")
    mo.md(
        f"""
    - Frame terdaftar di *split* resmi: **{int(data_pairing.n_listed.sum())}**; lengkap (4 berkas): **{int(data_pairing.complete.sum())}**.
    - Frame dengan panjang `.bin` ≠ `.label`: **{data_integrity.frames_len_mismatch}**; frame berisi NaN/Inf: **{data_integrity.frames_with_nonfinite}**;
      titik dengan ID di luar `rellis.yaml`: **{data_integrity.points_unknown_id}**.
    - Subset terpilih: **{len(data_selected)}** frame ({", ".join(f"{k} {v}" for k, v in _summary["selected"].items())}).

    **Batas interpretasi.** Label Velodyne adalah hasil transfer dari label Ouster, bukan anotasi manual,
    sehingga jumlah titik per kelas di sini mewarisi galat transfer tersebut. Kriteria "frame mengandung kelas
    langka" bergantung pada ambang `rare_min_points`; ambang lain menghasilkan subset lain.
    """
    )
    return


if __name__ == "__main__":
    app.run()
