"""Cells of notebook/13_comparison.ipynb (imported by build_scenarios.py)."""

from __future__ import annotations

from compare_viz_section import cells as compare_viz_cells


def cells(scenarios, header):
    listing = "\n".join(f"- **{s['id']}** (`{s['nb']}.ipynb`): {s['title']}" for s in scenarios)
    head = header.format(
        kicker="Perbandingan Skenario S0–S7",
        desc="Notebook ini membandingkan semua skenario yang dijalankan di lingkungan yang sama. Tidak ada model yang dilatih di sini; semua angka dibaca dari `output/<skenario>/` (metrik, *confusion* per frame, embedding pada sampel titik bersama, ringkasan xAI).\n\n" + listing,
        goal="(1) Menentukan skenario terbaik dengan uji yang jujur terhadap *noise* antar-*seed* dan antar-frame. (2) Menjawab RQ: apakah konteks spasial, kamera, fusi bergerbang, dan loss multimodal masing-masing menambah nilai? (3) Membandingkan representasi (CKA) dan penjelasan (xAI) lintas skenario. (4) Menempatkan hasil terhadap angka SOTA yang dipublikasikan.",
    )
    return [
        ("md", head),
        ("md", "# Import"),
        ("code", """import json
import os
import sys
from pathlib import Path

from IPython.display import Markdown, display
import matplotlib.pyplot as plt
import pandas as pd

ROOT = next(p for p in (Path.cwd(), Path.cwd().parent) if (p / "src").is_dir())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.harness import compare as C
from src.harness.stages import style

style()


def show(fig):
    # embed a PNG explicitly: under MPLBACKEND=Agg (nbconvert) display(fig) only emits "<Figure size ...>"
    if fig is not None:
        import io

        from IPython.display import Image

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
        display(Image(data=buf.getvalue()))
    plt.close("all")"""),
        ("md", """## Konfigurasi

`ref` adalah skenario acuan untuk uji berpasangan. S3 (Point U-Net LiDAR) dipakai sebagai acuan 360° karena semua
pertanyaan fusi dan loss dirumuskan relatif terhadapnya; S1 dipakai untuk pertanyaan konteks spasial."""),
        ("code", """CFG = dict(ref_all="S3", ref_fov="S3", n_boot=2000, debug=int(os.environ.get("SCN_DEBUG", 0)))
SCN = json.loads((ROOT / "notebook" / "scenarios.json").read_text())
OUT = ROOT / "output" / ("13_comparison" + ("_smoke" if CFG["debug"] else ""))
(OUT / "figures").mkdir(parents=True, exist_ok=True)


def save(fig, name):
    if fig is not None:
        fig.savefig(OUT / "figures" / f"{name}.png", bbox_inches="tight", dpi=200)
    return fig"""),
        ("md", "# Load Data\n\n## [1] Hasil semua skenario"),
        ("code", """R = C.load(ROOT, SCN, debug=CFG["debug"])
tab = {}
for i, r in R.items():
    m = r["m"]
    sc = C.scope_of(r)
    tab[i] = {"judul": r["meta"]["title"], "cakupan": sc,
              "mIoU uji": f"{m['test'][sc]['miou'][0]:.4f} ± {m['test'][sc]['miou'][1]:.4f}",
              "mIoU uji post": f"{m['post']['test'][sc]['miou'][0]:.4f} ± {m['post']['test'][sc]['miou'][1]:.4f}",
              "mIoU in-FOV post": f"{m['post']['test']['fov']['miou'][0]:.4f}",
              "mIoU13 post": f"{m['post']['test'][sc]['miou13'][0]:.4f}",
              "post-proc": m["post"]["chosen"], "param": m.get("n_params"), "ms/scan": round(m.get("latency_ms") or 0, 1),
              "menit": m.get("elapsed_min")}
missing = [s["id"] for s in SCN if s["id"] not in R]
print("belum ada hasil:", missing)
pd.DataFrame(tab).T"""),
        ("md", """# Approach: Perbandingan

## 1. Akurasi

### [1.1] mIoU per skenario

Lingkaran: keluaran model langsung; berlian: setelah *post-processing* yang dipilih di *val*. Batang galat = SD
antar 3 *seed*. S4 (kamera saja) hanya dapat dinilai *in-FOV*."""),
        ("code", 'show(save(C.fig_overview(R), "c1_overview"))'),
        ("md", """### [1.2] IoU per kelas

Peta panas IoU *in-FOV* per kelas dan skenario. Kelas dengan *support* sangat kecil (`water`, `person`) tidak boleh
dipakai untuk menyimpulkan keunggulan skenario."""),
        ("code", 'show(save(C.fig_per_class(R), "c2_per_class"))'),
        ("md", """## 2. Uji statistik berpasangan

### [2.1] Selisih terhadap acuan, *bootstrap* frame

*Confusion matrix* per frame dari ketiga *seed* dijumlahkan, lalu frame *test* di-*resample* dengan pengembalian
(2.000 kali) dan selisih mIoU dihitung pada sampel yang sama untuk kedua skenario. *p*-value dua sisi dikoreksi Holm
untuk banyak perbandingan. Skenario disebut lebih baik hanya bila CI-95% tidak memuat 0 **dan** |Δ| > 2 SD
antar-*seed* (kriteria yang ditetapkan di proposal sebelum hasil dilihat)."""),
        ("code", """T_all = C.paired_tests(R, CFG["ref_all"], "all", CFG["n_boot"])
T_fov = C.paired_tests(R, CFG["ref_fov"], "fov", CFG["n_boot"])
show(save(C.fig_paired(T_all, CFG["ref_all"], R, "all"), "c3_paired_all"))
show(save(C.fig_paired(T_fov, CFG["ref_fov"], R, "fov"), "c3_paired_fov"))"""),
        ("md", """### [2.2] Ketahanan: *bootstrap* blok per sekuens

Frame dalam satu sekuens berkorelasi, sehingga *bootstrap* frame dapat terlalu optimistis. Di sini unit *resampling*
adalah sekuens *test*. Karena jumlah sekuens sedikit, CI ini lebar; kesimpulan yang tetap berlaku di sini adalah
yang paling dapat dipercaya."""),
        ("code", """blocks = C.test_blocks(ROOT, CFG["debug"])
T_blk = C.paired_tests(R, CFG["ref_all"], "all", CFG["n_boot"], blocks=blocks)
show(save(C.fig_paired(T_blk, CFG["ref_all"], R, "all", kind="blok sekuens"), "c3_paired_blocks"))
pd.DataFrame({"frame": {k: f"{v['delta']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}] p_H={v['p_holm']:.3f}" for k, v in T_all.items()},
              "blok sekuens": {k: f"{v['delta']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}] p_H={v['p_holm']:.3f}" for k, v in T_blk.items()}})"""),
        ("md", """## 3. Biaya

### [3.1] Akurasi vs latensi dan ukuran model"""),
        ("code", 'show(save(C.fig_pareto(R), "c4_pareto"))'),
        ("md", """## 4. Representasi

### [4.1] CKA antar-skenario

Representasi akhir tiap skenario ($z_F$ untuk fusi, $z_L$/$z_C$ untuk model satu modalitas, ruang fitur untuk GBDT)
pada **titik uji yang sama** dibandingkan dengan CKA linear (Kornblith dkk., 2019). CKA tinggi berarti dua model
mempelajari geometri yang serupa walaupun arsitekturnya berbeda."""),
        ("code", """fig, M, ids = C.fig_cka(R)
show(save(fig, "c5_cka"))"""),
        ("md", """### [4.2] Kualitas ruang laten lintas skenario

Batang merah = laten fusi $z_F$. *Probe* sekuens yang tinggi berarti representasi menyimpan identitas sekuens
(informasi domain)."""),
        ("code", 'show(save(C.fig_latent_summary(R), "c6_latent"))'),
        ("md", """## 5. Penjelasan

### [5.1] Apa yang dipakai tiap model

Porsi atribusi global per grup fitur (TreeSHAP untuk S0, IG untuk model neural) dan Shapley modalitas pada model
fusi. Perubahan dari S5 ke S6 menunjukkan bagaimana $\\mathcal{L}_\\text{FCM}$ mengubah ketergantungan model."""),
        ("code", 'show(save(C.fig_xai_agreement(R), "c7_xai"))'),
        ("md", """## 6. Terhadap SOTA

### [6.1] Konteks angka yang dipublikasikan

Angka Jiang dkk. (2021) memakai Ouster 64 kanal dan split penuh, sedangkan kami memakai Velodyne 32 kanal (label hasil
transfer) dan 1.500 frame. Grafik ini memberi konteks, **bukan** perbandingan setara. PTv3 dan 2DPASS tidak
dijalankan karena membutuhkan `spconv` yang belum tersedia untuk CUDA 13/Blackwell."""),
        ("code", 'show(save(C.fig_sota(R), "c8_sota"))'),
        *compare_viz_cells(),
        ("md", "## 8. Ringkasan hasil\n\n### [8.1] Ringkasan terhitung"),
        ("code", """best = max((i for i in R if C.scope_of(R[i]) == "all"), key=lambda i: R[i]["m"]["post"]["test"]["all"]["miou"][0])
lines = [f"- skenario terbaik 360° (post-proc): **{best}** {R[best]['m']['post']['test']['all']['miou'][0]:.4f}"]
for i, t in T_all.items():
    sd = (R[i]["m"]["post"]["test"]["all"]["miou"][1] ** 2 + R[CFG["ref_all"]]["m"]["post"]["test"]["all"]["miou"][1] ** 2) ** 0.5
    ok = (t["lo"] > 0 or t["hi"] < 0) and abs(t["delta"]) > 2 * sd
    lines.append(f"- {i} vs {CFG['ref_all']}: Δ {t['delta']:+.4f} [{t['lo']:+.4f}, {t['hi']:+.4f}], p_Holm {t['p_holm']:.3f}"
                 f" → {'bermakna' if ok else 'tidak bermakna'}")
(OUT / "metrics.json").write_text(json.dumps(dict(T_all=T_all, T_fov=T_fov, T_blk=T_blk, cka_ids=ids, cka=M.tolist()), indent=2))
Markdown("\\n".join(lines))"""),
        ("md", """# Kesimpulan dan batas interpretasi

Ringkasan terhitung di atas adalah dasar kesimpulan. Semua skenario berbagi data, *scaler*, *seed*, metrik, dan
protokol pemilihan, sehingga selisih yang bermakna dapat diatribusikan ke model dan metode. Batasnya: 3 *seed*,
*val* hanya 10 kelas, label Velodyne hasil transfer, dan sekuens *test* yang sedikit membuat CI blok sekuens lebar."""),
    ]
