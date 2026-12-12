"""Generate the scenario notebooks 05-13 (contoh format, Indonesian).

Every scenario notebook has the same sections and calls the same harness stages
(src/harness/stages.py); only CFG["model"] and CFG["method"] differ.
Run:  python scripts/build_scenarios.py
"""

from __future__ import annotations

import json
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]

HEADER = """<div align="center">
  <div style="display: flex; justify-content: center; align-items: center; gap: 40px;">
    <img src="https://www.its.ac.id/wp-content/uploads/2020/06/Lambang-ITS.png" width="150"/>
  </div>

  <h3>Final Project Data Mining - {kicker}</h3>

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

{desc}

---

### **Tujuan dan hipotesis**

{goal}

---

### **Lingkungan yang sama untuk semua skenario**

Semua skenario (S0–S7) memakai *cache* titik yang sama (`data/interim/scn_v1`, dibangun ulang dari `E002_features`:
1.500 frame 900/225/375, voxel 0,08 m, jarak 1–50 m, normalisasi eksposur RGB p2–p98, *z-score* yang di-*fit* hanya
pada *train*), metrik yang sama (mIoU 14 kelas dan 13 kelas tanpa `person`, 360° dan *in-FOV*), *seed* yang sama
(0, 1, 2), pemilihan *checkpoint* hanya pada *val*, dan *test* dipakai sekali di akhir. Kode bersama ada di
`src/harness/`; notebook ini hanya mengubah **model** dan **metode** di `CFG`. Urutan bagian juga sama:
*preprocessing* → pelatihan → evaluasi → *post-processing* → *post-analysis* → xAI → visualisasi ruang laten.

---

Sumber: [P. Jiang, P. Osteen, M. Wigness, S. Saripalli, RELLIS-3D Dataset: Data, Benchmarks and Analysis](https://github.com/unmannedlab/RELLIS-3D), IEEE ICRA, 2021 (CC BY-NC-SA 3.0)."""

IMPORT_MD = """# Import

Jalankan notebook dari folder `notebook/` (atau dari root repo) dengan arsip RELLIS-3D di `data/raw/`. Semua tahap
dipanggil dari `src/harness/stages.py`, sehingga perbedaan antar-skenario hanya berasal dari `CFG`. Hasil di bawah
berasal dari run di GPU molab (RTX PRO 6000). Set variabel lingkungan `SCN_DEBUG=1` untuk *smoke test* cepat."""

IMPORT_CODE = """import os
import sys
from pathlib import Path

from IPython.display import Markdown, display
import matplotlib.pyplot as plt
import pandas as pd

ROOT = next(p for p in (Path.cwd(), Path.cwd().parent) if (p / "src").is_dir())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.harness.stages import Scenario

pd.set_option("display.max_rows", 200)


def show(fig):
    # embed a PNG explicitly: under MPLBACKEND=Agg (nbconvert) display(fig) only emits "<Figure size ...>"
    if fig is not None:
        import io

        from IPython.display import Image

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
        display(Image(data=buf.getvalue()))
    plt.close("all")"""

CFG_MD = """## Konfigurasi

{cfg_text} `debug=1` (lewat `SCN_DEBUG=1`) memakai tiap frame ke-60, 1 *seed*, dan 2 *epoch* sebagai *smoke test*.
Semua keluaran disimpan ke `output/{out}/` (`metrics.json`, `figures/`, `preds/`, `latent/`, `models/`)."""


def cfg_code(sc):
    c = dict(scenario=sc["id"], title=sc["title"], out_name=sc["out"], model=sc["model"], method=sc["method"],
             use_rgb=sc.get("use_rgb", False), camera=sc.get("camera", False), camera_only=sc.get("camera_only", False),
             seeds=[0, 1, 2], **sc.get("hp", {}))
    body = json.dumps(c, indent=4, ensure_ascii=False).replace("true", "True").replace("false", "False").replace("null", "None")
    return f"""CFG = {body}
CFG["root"] = str(ROOT)
CFG["debug"] = int(os.environ.get("SCN_DEBUG", 0))
if CFG["debug"]:
    CFG.update(seeds=[0], epochs=2, n_estimators=30, out_name=CFG["out_name"] + "_smoke")
S = Scenario(CFG)"""


SECTIONS_COMMON = [
    ("md", """# Load Data

## [1] *Cache* titik bersama

`prepare()` membaca *cache* `scn_v1` (atau membangunnya sekali dari arsip mentah). Isinya sama dengan `E002_features`,
ditambah koordinat piksel $(u, v)$ tiap titik *in-FOV* yang dibutuhkan model kamera. *Scaler* di-*fit* hanya pada
*train*. Untuk skenario kamera, fitur ResNet-34 beku (ImageNet, `layer2`+`layer3`, 384 dimensi) di-*sample* di piksel
setiap titik *in-FOV* dan di-*cache* sekali untuk semua skenario kamera."""),
    ("code", """summary = S.prepare()
pd.DataFrame({s: {k: v for k, v in d.items() if k != "class_counts"} for s, d in summary.items()}).T"""),
    ("md", """# EDA

## [1] *Preprocessing* dari sudut pandang model ini

Bagian ini memeriksa data **persis seperti yang dikonsumsi model skenario ini** (kolom fitur, cakupan 360° atau
*in-FOV*, citra *range*, atau fitur kamera). Tujuannya agar setiap keputusan model dapat dikaitkan kembali ke sifat
datanya."""),
    ("code", "VIEW = S.view_report()"),
    ("md", """### [1.1] Distribusi kelas pada cakupan model

Sumbu y memakai skala log karena kelas sangat timpang. Kelas yang tidak muncul pada *val* tidak ikut memengaruhi
pemilihan *checkpoint*; IoU-nya pada *test* karena itu murni hasil generalisasi."""),
    ("code", 'show(VIEW["1_1_class_distribution"])'),
    ("md", """### [1.2] Apa yang dilihat model

Satu frame *test* ditampilkan dalam representasi masukan model ini, berdampingan dengan label."""),
    ("code", 'show(VIEW["1_2_input_view"])'),
    ("md", """### [1.3] Separabilitas ruang masukan

Kiri: rasio Fisher per fitur ($\\sigma^2_\\text{antar}/\\sigma^2_\\text{dalam}$), ukuran univariat seberapa jauh rerata
kelas terpisah relatif terhadap sebaran di dalam kelas. Kanan: jarak Bhattacharyya antarpasangan kelas di ruang
PCA-10 dengan asumsi Gaussian,
$D_B = \\tfrac18 \\Delta\\mu^\\top \\Sigma^{-1} \\Delta\\mu + \\tfrac12 \\ln \\tfrac{|\\Sigma|}{\\sqrt{|\\Sigma_1||\\Sigma_2|}}$.
Sel gelap menandai pasangan yang hampir tak terpisahkan secara linear-Gaussian; pasangan ini diharapkan muncul lagi
pada *confusion graph* di bagian *post-analysis*."""),
    ("code", 'show(VIEW["1_3_separability"])'),
    ("md", """### [1.4] Pergeseran distribusi fitur masukan

Statistik Kolmogorov–Smirnov antara *train* dan *val*/*test* per fitur. Nilai tinggi menandai fitur yang dapat
membuat model gagal bergeneralisasi lintas sekuens."""),
    ("code", 'show(VIEW["1_4_drift"])'),
]

MINING = [
    ("md", """## [2] *Data mining* global (hanya di S0)

Analisis berikut tidak bergantung pada model skenario mana pun dan dijalankan sekali. Hasilnya (khususnya penanda
*noise* label pada *test*) dipakai oleh bagian *post-analysis* semua skenario."""),
    ("code", """from src.harness import mining

MINE = mining.run(S)"""),
    ("md", """### [2.1] Informasi label per grup fitur

Untuk tiap grup fitur $G$ diestimasi (a) $I(Y;G)$, yaitu penurunan *cross-entropy* *val* bila hanya $G$ dipakai
dibanding *prior* kelas, dan (b) informasi unik $I(Y;G\\mid\\text{lainnya}) \\approx
\\mathrm{CE}(\\text{tanpa } G) - \\mathrm{CE}(\\text{semua})$, keduanya dengan GBDT pada titik *in-FOV*. Grup dengan
batang (a) tinggi tetapi (b) rendah membawa informasi yang redundan dengan grup lain."""),
    ("code", 'show(MINE["0_1_information"])'),
    ("md", """### [2.2] *Confident learning*: dugaan *noise* label

Probabilitas *out-of-fold* (GroupKFold per frame) dibandingkan dengan ambang per kelas $t_c$ (rerata $p_c$ pada titik
berlabel $c$). Titik ditandai bila label tercatatnya di bawah ambang sementara kelas lain melampaui ambangnya. Label
Velodyne RELLIS-3D hasil transfer dari Ouster, sehingga *noise* sistematis memang diharapkan."""),
    ("code", 'show(MINE["0_2_confident_learning"])'),
    ("md", """### [2.3] Validasi adversarial dan komposisi sekuens

Klasifier dilatih membedakan titik *train* dari titik *val*/*test* (GroupKFold per frame). AUC mendekati 0,5 berarti
split sebanding; fitur dengan *importance* tinggi adalah sumber pergeseran domain."""),
    ("code", 'show(MINE["0_3_adversarial_sequences"])'),
]


def approach(sc):
    return [
        ("md", f"""# Approach: {sc['title']}

{sc['approach']}

## 1. Training

### [1.1] Kurva pelatihan

Tiga *seed* (0, 1, 2) dengan aturan yang sama: *checkpoint* dengan mIoU *val* terbaik dan *early stopping*. Model *point-wise* (S1, S2, S4) dilatih 30 *epoch*;
model berbasis *frame* (S3, S5, S6, S7) memakai anggaran yang sama, 15 *epoch* dengan *patience* 6. Titik merah adalah *checkpoint* yang dipakai."""),
        ("code", "show(S.train())"),
        ("md", """## 2. Evaluation

### [2.1] IoU per kelas dan *confusion matrix*

Titik biru kecil adalah tiap *seed*, berlian merah adalah reratanya. Kelas diurutkan dari IoU terendah. Label
sumbu menyertakan *support* (jumlah titik *test*), karena IoU kelas dengan *support* kecil sangat tidak stabil."""),
        ("code", """show(S.evaluate())
pd.DataFrame({sc: {k: f"{v[0]:.4f} ± {v[1]:.4f}" for k, v in m.items() if isinstance(v, list) and len(v) == 2}
              for sc, m in S.res["test"].items()})"""),
        ("md", """## 3. Post-processing

### [3.1] Pemilihan *post-processing* di *val*

Kandidat: (a) *kNN voting* 3D, yaitu rerata probabilitas $k$ tetangga terdekat dalam radius 1 m, yang menghaluskan
prediksi titik yang terisolasi; (b) *test-time augmentation* (rotasi 0/90/180/270° dan *flip*, fitur sudut dihitung
ulang); (c) kombinasinya; serta (d) *temperature scaling* $p \\propto \\exp(\\log p / T)$ untuk kalibrasi. Kandidat
**dipilih di *val*** (★), lalu diterapkan sekali ke *test*; titik persegi menunjukkan efeknya di *test* sebagai
pemeriksaan jujur, bukan sebagai dasar pemilihan."""),
        ("code", """show(S.postprocess())
Markdown(f"Dipilih: **{S.res['post']['chosen']}** · ECE uji {S.res['post']['ece_before']:.3f} → "
         f"{S.res['post']['ece_after']:.3f} (T = {S.res['post']['temperature'][0]:.2f})")"""),
        ("md", """## 4. Post-analysis

### [4.1] Di mana dan mengapa model gagal

(a) mIoU sebagai fungsi jarak dan (b) kerapatan lokal, dengan pita CI-95% dari *bootstrap* frame; (c) mIoU di dalam
vs di luar FOV kamera dan per sekuens *test*; (d) *confusion graph*: panah dari label ke prediksi, tebal ∝ laju
salah; (e) kurva *risk–coverage*: bila model boleh menolak titik paling tidak yakin, seberapa cepat laju galat
turun (AUROC entropi→galat mengukur apakah ketidakpastian model informatif); (f) laju galat pada titik yang ditandai
sebagai *noise* label oleh *confident learning* S0. Galat yang jauh lebih tinggi pada titik bertanda berarti
sebagian "kesalahan" model sebenarnya adalah label yang meragukan."""),
        ("code", "show(S.post_analysis())"),
        ("md", f"""## 5. Explainable AI

{sc['xai']}

Semua metode dijalankan dengan protokol yang sama di semua skenario: *permutation importance* per grup fitur di 40
frame *val*, atribusi per kelas pada sampel *test* terstratifikasi, kurva *deletion* untuk menguji *faithfulness*,
dan *sanity check* Adebayo dkk. (2018) untuk model neural."""),
        ("code", "XAI = S.xai()\nsorted(XAI)"),
        ("md", """### [5.1] *Permutation importance*

Penurunan mIoU *val* ketika satu grup fitur diacak antar-titik (2 ulangan, ±1 SD). Ini adalah kontribusi
**fungsional** grup bagi model, termasuk interaksinya."""),
        ("code", 'show(XAI.get("6_1_permutation"))'),
        ("md", """### [5.2] Atribusi per kelas

Porsi atribusi absolut tiap grup fitur untuk kelas benar, dirata-rata per kelas (baris berjumlah 1). Untuk GBDT
dipakai TreeSHAP yang eksak; untuk model neural dipakai Integrated Gradients dengan *baseline* rerata *train*
(= 0 setelah *z-score*), $\\mathrm{IG}_i = (x_i - x'_i)\\int_0^1 \\partial_i f(x' + \\alpha(x-x'))\\,d\\alpha$."""),
        ("code", 'show(XAI.get("6_2_attribution"))'),
        ("md", """### [5.3] *Faithfulness*: kurva *deletion*

Grup fitur dihapus (diganti rerata *train*) berurutan menurut atribusi. Bila atribusi *faithful*, mIoU turun paling
cepat pada urutan "teratas dulu"; AOPC (rerata penurunan) dibandingkan dengan urutan acak."""),
        ("code", 'show(XAI.get("6_3_deletion"))'),
        ("md", """### [5.4] *Sanity check* randomisasi bobot

Atribusi model terlatih dibandingkan dengan model berbobot acak berarsitektur sama. Korelasi rank yang tinggi
berarti peta atribusi lebih mencerminkan struktur masukan daripada apa yang dipelajari model."""),
        ("code", 'show(XAI.get("6_4_sanity"))'),
    ] + _xai_extra(sc) + [
        ("md", f"""## 6. Deep visualization: ruang laten

Sampel bersama: 400 titik *in-FOV* per kelas dari *test* (`seed=42`), **titik yang sama di semua skenario**, sehingga
notebook `13_comparison` dapat membandingkan representasi antar-skenario dengan CKA. {sc['latent']}"""),
        ("code", "LAT = S.latent()\nsorted(LAT)"),
        ("md", """### [6.1] Proyeksi UMAP

Baris atas diwarnai kelas, baris bawah diwarnai sekuens. Representasi yang baik mengelompokkan kelas tetapi
**tidak** mengelompokkan sekuens; *probe* sekuens (akurasi seimbang regresi logistik, GroupKFold per frame) yang jauh
di atas peluang berarti representasi menyimpan informasi domain yang dapat merusak generalisasi."""),
        ("code", 'show(LAT.get("7_1_umap"))'),
        ("md", """### [6.2] Geometri ruang laten

kNN-*purity* per kelas (fraksi 10 tetangga terdekat yang sekelas), *linear probe*, NMI klaster GMM terhadap label,
dan *silhouette*. Dimensi intrinsik (TwoNN; Facco dkk., 2017) dan *rank* efektif menunjukkan berapa banyak
derajat kebebasan yang benar-benar dipakai representasi."""),
        ("code", 'show(LAT.get("7_2_geometry"))'),
        ("md", """### [6.3] Taksonomi kelas yang dipelajari

*Dendrogram* *average linkage* atas jarak kosinus antar-*centroid* kelas. Kelas yang bergabung pada ketinggian
rendah adalah pasangan yang dianggap mirip oleh model; bandingkan dengan jarak Bhattacharyya di [1.3]."""),
        ("code", 'show(LAT.get("7_3_dendrogram"))'),
    ] + ([
        ("md", """### [6.4] Keselarasan LiDAR–kamera

CKA linear antara $z_L$, $z_C$, $z_F$; *modality gap* (jarak antar-*centroid* embedding ternormalisasi, Liang dkk.
2022); dan distribusi $\\cos(z_L, z_C)$ untuk titik yang sama, titik lain sekelas, dan pasangan acak."""),
        ("code", 'show(LAT.get("7_4_fusion_alignment"))'),
    ] if sc["model"] == "fusion" else []) + [
        ("md", """## 7. Ringkasan hasil

### [7.1] Ringkasan terhitung

Sel ini menyusun ringkasan langsung dari `metrics.json` skenario ini."""),
        ("code", SUMMARY_CODE),
    ]


def _xai_extra(sc):
    out = []
    if sc["model"] == "fusion":
        out += [
            ("md", """### [5.5] Shapley dua pemain: LiDAR vs kamera

Nilai koalisi $v(S)$ adalah mIoU *in-FOV* bila cabang di luar $S$ diganti embedding rerata *train*.
$\\phi_L = \\tfrac12[(v(L)-v(\\varnothing)) + (v(LC)-v(C))]$, dan $\\phi_C$ simetris; $\\phi_L+\\phi_C =
v(LC)-v(\\varnothing)$. Dihitung juga per kelas."""),
            ("code", 'show(XAI.get("6_5_modality_shapley"))'),
            ("md", """### [5.6] Gerbang fusi per kelas

Rerata gerbang $g$ (0 = percaya kamera, 1 = percaya LiDAR) pada titik *in-FOV*. Ini adalah penjelasan yang dibangun
ke dalam arsitektur, sehingga dapat dibandingkan dengan Shapley di atas."""),
            ("code", 'show(XAI.get("6_6_gate"))'),
        ]
    if sc.get("use_rgb") and sc["model"] in ("gbdt", "mlp"):
        out += [
            ("md", """### [5.5] *Counterfactual* warna

Warna titik kelas baris diganti dengan rerata warna kelas kolom (geometri tetap). Sel di luar diagonal adalah fraksi
prediksi yang berpindah ke kelas kolom: seberapa besar keputusan model dapat "dibeli" oleh warna saja."""),
            ("code", 'show(XAI.get("6_7_colour_cf"))'),
        ]
    if sc["model"] in ("point_unet", "fusion", "salsanext"):
        out += [
            ("md", """### [5.7] Peta saliensi BEV

Satu frame *test*: label, total |IG| per titik (log), dan grup fitur yang dominan di tiap titik. Ini memperlihatkan
**di mana** dalam adegan model mengambil keputusannya."""),
            ("code", 'show(XAI.get("6_8_bev_saliency"))'),
        ]
    if sc.get("camera"):
        out += [
            ("md", """### [5.8] Grad-CAM++ pada cabang kamera

Gradien logit kelas benar (dijumlah atas titik *in-FOV* kelas tersebut) dirambatkan balik melalui fitur yang
di-*sample* ke `layer3` ResNet-34. *Pointing game*: apakah puncak peta jatuh dalam 20 piksel dari titik berlabel kelas
itu (label LiDAR terproyeksi; titik putih)."""),
            ("code", 'show(XAI.get("6_9_gradcam"))'),
        ]
    return out


SUMMARY_CODE = """r = S.res
sc = "fov" if CFG.get("camera_only") else "all"
lines = [f"**{r['scenario']} — {r['title']}**", ""]
lines.append(f"- mIoU uji {'in-FOV' if sc == 'fov' else '360°'}: {r['test'][sc]['miou'][0]:.4f} ± {r['test'][sc]['miou'][1]:.4f}"
             f" (13 kelas: {r['test'][sc]['miou13'][0]:.4f}); in-FOV {r['test']['fov']['miou'][0]:.4f}")
lines.append(f"- setelah post-processing ({r['post']['chosen']}): {r['post']['test'][sc]['miou'][0]:.4f} ± {r['post']['test'][sc]['miou'][1]:.4f}")
lines.append(f"- mIoU val: {r['val'][sc]['miou'][0]:.4f}; parameter: {r.get('n_params')}; latensi {r['latency_ms']:.1f} ms/scan")
pa = r.get("post_analysis", {})
if pa.get("top_confusions"):
    t = pa["top_confusions"][0]
    lines.append(f"- kebingungan terbesar: {t['label']} → {t['pred']} ({100 * t['rate']:.1f}%)")
x = r.get("xai", {})
if "permutation" in x:
    k = max(x["permutation"]["drop"], key=lambda k: x["permutation"]["drop"][k][0])
    lines.append(f"- grup terpenting (permutasi): {k} (Δ mIoU {x['permutation']['drop'][k][0]:.3f})")
if "modality_shapley" in x:
    lines.append(f"- Shapley modalitas: φ_L {x['modality_shapley']['phi_L']:.3f}, φ_C {x['modality_shapley']['phi_C']:.3f}")
lt = r.get("latent", {})
for k, v in lt.items():
    if isinstance(v, dict) and "knn_purity_mean" in v:
        lines.append(f"- laten {k}: kNN-purity {v['knn_purity_mean']:.2f}, probe linear {v['linear_probe_bal_acc']:.2f}, ID {v['twonn_id']:.1f}")
if r.get("xai_failures"):
    lines.append(f"- tahap xAI yang gagal: {', '.join(r['xai_failures'])}")
Markdown("\\n".join(lines))"""

CONCLUSION = """# Kesimpulan dan batas interpretasi

Kesimpulan kuantitatif skenario ini ada pada ringkasan terhitung di atas, dan perbandingan lintas skenario (uji
*bootstrap* berpasangan per sekuens dengan koreksi Holm) ada di `13_comparison.ipynb`. Sebuah perubahan dianggap
bermakna hanya bila CI-95% selisih mIoU tidak memuat 0 **dan** selisihnya lebih besar dari 2 SD antar-*seed*.

**Batas interpretasi.** Hanya 3 *seed*; *val* hanya memuat 10 dari 14 kelas sehingga *checkpoint* tidak pernah dipilih
berdasarkan `water`, `pole`, `vehicle`, `fence`; label Velodyne adalah hasil transfer dari Ouster (kecocokan dengan
label piksel 71,8%) dan `person` diduga artefak transfer, sehingga mIoU 13 kelas juga dilaporkan. Atribusi xAI
menjelaskan **model**, bukan dunia; *faithfulness* dan *sanity check* di bagian 5 menunjukkan seberapa jauh atribusi
itu dapat dipercaya."""

SCENARIOS = [
    dict(id="S0", nb="05_s0_gbdt", out="05_s0_gbdt", title="GBDT (XGBoost) pada 15 fitur titik + data mining global",
         kicker="Skenario S0: GBDT dan Data Mining Global", model="gbdt", method=dict(loss="ce"), use_rgb=True,
         hp=dict(n_estimators=400),
         desc="Skenario S0 melatih XGBoost (histogram, GPU) pada 15 fitur per titik hasil `E002_features` (11 LiDAR + 3 RGB + penanda FOV). GBDT adalah *baseline* tabular yang kuat dan dapat dijelaskan secara eksak dengan TreeSHAP. Notebook ini juga memuat *data mining* global yang dipakai skenario lain: informasi label per grup fitur, *confident learning* untuk *noise* label, dan validasi adversarial.",
         goal="(1) Menetapkan batas atas yang dapat dicapai tanpa konteks spasial yang dipelajari. (2) Mengukur informasi unik tiap grup fitur, termasuk warna, secara informasi-teoretis. (3) Menandai titik yang labelnya meragukan. **H:** GBDT menyamai atau melampaui PointMLPNet (E004 `unweighted_ce`, mIoU uji 0,185) karena interaksi fitur dimodelkan eksplisit oleh pohon.",
         cfg_text="Model `gbdt`: XGBoost `hist` di GPU, 400 pohon, kedalaman 8, *learning rate* 0,1, *early stopping* 30 iterasi pada log-loss *val*.",
         approach="XGBoost dilatih pada semua titik *train* (≈17,8 juta) dengan 15 fitur terstandar. Tidak ada pembobotan kelas karena E004 menunjukkan bobot ENet merugikan. Setiap *seed* mengubah *subsampling* baris dan kolom.",
         xai="Untuk GBDT, TreeSHAP (Lundberg dkk.) memberikan nilai Shapley eksak per titik, per kelas, per fitur.",
         latent="Untuk GBDT, ruang \"laten\" adalah ruang 15 fitur masukan itu sendiri; skenario lain dibandingkan terhadapnya."),
    dict(id="S1", nb="06_s1_mlp_lidar", out="06_s1_mlp_lidar", title="PointMLPNet LiDAR-only (11 fitur)",
         kicker="Skenario S1: PointMLPNet LiDAR", model="mlp", method=dict(loss="ce"), use_rgb=False,
         hp=dict(epochs=30, batch=8192, lr=1e-3),
         desc="Skenario S1 adalah Model A dari E003 (PointMLPNet *point-wise*, 11 fitur LiDAR) yang dilatih ulang dengan *cross-entropy* tanpa bobot (temuan E004) di lingkungan bersama, sebagai titik acuan LiDAR tanpa konteks spasial yang dipelajari.",
         goal="Menetapkan acuan LiDAR *point-wise*. **H:** S1 berada di bawah model spasial S3 karena konteks lokal hanya tersedia lewat 3 fitur buatan tangan.",
         cfg_text="Model `mlp`: PointMLPNet (128 dimensi, 3 *residual block*), AdamW 1e-3, 30 *epoch*, *batch* 8.192 titik, CE tanpa bobot.",
         approach="PointMLPNet memetakan 11 fitur LiDAR per titik ke 14 kelas tanpa melihat titik lain.",
         xai="Model menerima vektor fitur per titik, sehingga atribusi IG langsung dapat dibaca per grup fitur.",
         latent="Ruang laten adalah embedding 128 dimensi sebelum *head* klasifikasi."),
    dict(id="S2", nb="07_s2_mlp_fusion", out="07_s2_mlp_fusion", title="PointMLPNet LiDAR + RGB (fusi awal, 15 fitur)",
         kicker="Skenario S2: PointMLPNet Fusi Awal", model="mlp", method=dict(loss="ce"), use_rgb=True,
         hp=dict(epochs=30, batch=8192, lr=1e-3),
         desc="Skenario S2 adalah Model B dari E003: PointMLPNet yang sama dengan S1, tetapi dengan warna RGB titik (dari proyeksi ke kamera) dan penanda FOV sebagai fitur tambahan, yaitu fusi tingkat awal (*early fusion*).",
         goal="Mengukur nilai warna per titik pada arsitektur yang identik dengan S1. **H:** warna menaikkan IoU kelas datar (`grass`, `concrete`, `mud`) tetapi tidak menaikkan mIoU total secara bermakna (replikasi E003).",
         cfg_text="Sama dengan S1, tetapi 15 fitur (`use_rgb=True`).",
         approach="Satu-satunya perbedaan dengan S1 adalah 4 kolom tambahan: R, G, B ternormalisasi dan `in_fov`.",
         xai="Selain IG, dipakai *counterfactual* warna untuk mengukur ketergantungan keputusan pada RGB.",
         latent="Ruang laten adalah embedding 128 dimensi sebelum *head* klasifikasi."),
    dict(id="S3", nb="08_s3_pointunet_lidar", out="08_s3_pointunet_lidar", title="Point U-Net kNN LiDAR-only",
         kicker="Skenario S3: Point U-Net LiDAR", model="point_unet", method=dict(loss="ce", lovasz=True), use_rgb=False,
         hp=dict(epochs=15, batch_frames=4, lr=2e-3, weight_decay=1e-4, patience=6),
         desc="Skenario S3 adalah *encoder* LiDAR spasial: Point U-Net multi-skala berbasis kNN (PyTorch murni; `spconv`/MinkowskiEngine tidak tersedia untuk CUDA 13/Blackwell). Agregasi lokal $\\max_j \\mathrm{MLP}([f_j - f_i, (p_j - p_i)/s])$ pada 4 skala *grid* (0,32/1/3 m) dengan *skip connection*.",
         goal="Mengukur nilai konteks spasial yang dipelajari. **H:** S3 jauh melampaui S1 karena kelas vegetasi dan kelas datar dibedakan oleh bentuk lingkungan, bukan oleh titik tunggal.",
         cfg_text="Model `point_unet`: 4 frame per *batch*, AdamW 2e-3 + OneCycle, 15 *epoch*, augmentasi rotasi-z/flip/skala 0,95–1,05, CE + Lovász-Softmax, bf16.",
         approach="Frame utuh diproses sekaligus. Augmentasi rotasi dan *flip* dihitung ulang pada fitur sudut sehingga invarian rotasi dipelajari dari data. Loss Lovász-Softmax (Berman dkk., 2018) mengoptimalkan surrogat IoU langsung.",
         xai="IG dihitung terhadap fitur masukan setiap titik pada frame utuh (graf kNN tetap), sehingga atribusi memuat efek tetangga.",
         latent="Ruang laten $z_L$ adalah fitur 96 dimensi di resolusi titik penuh setelah dekoder."),
    dict(id="S4", nb="09_s4_camera", out="09_s4_camera", title="Kamera saja: ResNet-34 beku + MLP (in-FOV)",
         kicker="Skenario S4: Kamera", model="mlp", method=dict(loss="ce"), camera=True, camera_only=True,
         hp=dict(epochs=30, batch=8192, lr=1e-3),
         desc="Skenario S4 memakai **hanya kamera**: fitur ResNet-34 ImageNet yang dibekukan (`layer2` + `layer3`, 384 dimensi) di-*sample* secara bilinear di piksel proyeksi setiap titik *in-FOV*, lalu diklasifikasi PointMLPNet. Titik di luar FOV tidak dapat diprediksi, sehingga metrik utama S4 adalah mIoU *in-FOV*.",
         goal="Mengukur berapa banyak label yang dapat dijelaskan oleh tekstur citra saja. **H:** kamera unggul pada kelas yang dibedakan tekstur/warna (`grass`, `mud`, `puddle`) dan kalah pada kelas geometris (`pole`, `fence`, `barrier`).",
         cfg_text="Model `mlp` dengan `camera_only=True`: masukan 384 fitur kamera, 30 *epoch*, CE tanpa bobot. Metrik utama *in-FOV*.",
         approach="Tidak ada fitur LiDAR selain yang dipakai untuk proyeksi. Ini adalah batas bawah fusi: semua yang dicapai S5/S6 di atas S3 harus datang dari informasi seperti ini.",
         xai="Atribusi IG dipisah antara `layer2` (tekstur halus) dan `layer3` (konteks lebih luas), dan Grad-CAM++ menunjukkan bagian citra yang dipakai.",
         latent="Ruang laten $z_C$ adalah embedding 128 dimensi MLP di atas fitur kamera."),
    dict(id="S5", nb="10_s5_gated_fusion", out="10_s5_gated_fusion", title="Fusi bergerbang Point U-Net + ResNet (loss standar)",
         kicker="Skenario S5: Fusi Bergerbang", model="fusion", method=dict(loss="ce", lovasz=True), camera=True,
         hp=dict(epochs=15, batch_frames=4, lr=2e-3, weight_decay=1e-4, patience=6),
         desc="Skenario S5 menggabungkan *encoder* S3 dan fitur kamera S4 dengan **fusi bergerbang per kanal**: $z_F = g \\odot z_L + (1-g) \\odot W z_C$ dengan $g = \\sigma(W_g[z_L; z_C])$ pada titik *in-FOV*, dan $z_F = z_L$ di luar FOV. Loss hanya pada keluaran fusi (CE + Lovász).",
         goal="Mengukur nilai fusi tingkat fitur dibanding S3. **H:** S5 > S3 pada mIoU *in-FOV*, dan tidak lebih buruk di luar FOV.",
         cfg_text="Model `fusion`: Point U-Net (S3) + CameraMLP(384→192→96) + gerbang, hiperparameter sama dengan S3.",
         approach="Satu-satunya perbedaan dengan S3 adalah cabang kamera dan gerbangnya; satu-satunya perbedaan dengan S6 adalah loss.",
         xai="Fusi dijelaskan dari tiga sisi: Shapley dua pemain (LiDAR vs kamera), gerbang $g$ bawaan arsitektur, dan Grad-CAM++ pada cabang kamera.",
         latent="Tiga ruang laten dianalisis: $z_L$, $z_C$, dan $z_F$, beserta CKA dan *modality gap* di antaranya."),
    dict(id="S6", nb="11_s6_gated_fcm", out="11_s6_gated_fcm", title="Fusi bergerbang + loss multimodal L_FCM",
         kicker="Skenario S6: Fusi Bergerbang + L_FCM", model="fusion",
         method=dict(loss="ce", lovasz=True, aux_L=True, aux_C=True, kd=True, nce=True, uncert=True, moddrop=0.2,
                     lam_L=0.5, lam_C=0.5, lam_KD=0.5, lam_NCE=0.1),
         camera=True, hp=dict(epochs=15, batch_frames=4, lr=2e-3, weight_decay=1e-4, patience=6),
         desc="Skenario S6 memakai arsitektur S5 dengan **loss multimodal kustom** $\\mathcal{L}_\\text{FCM} = \\mathcal{L}_\\text{seg}(F) + \\lambda_L\\mathcal{L}_\\text{seg}(L) + \\lambda_C\\mathcal{L}^\\text{FOV}_\\text{seg}(C) + \\lambda_\\text{KD}\\,\\mathrm{KL}(\\mathrm{sg}[p_F]\\,\\|\\,p_L)^\\text{FOV} + \\lambda_\\text{NCE}\\,\\mathcal{L}_\\text{InfoNCE}(z_L, z_C)$, dengan bobot ketidakpastian Kendall dan *modality dropout* 20%.",
         goal="Menguji apakah menggabungkan loss LiDAR dan kamera memperbaiki fusi. **H:** (a) *head* LiDAR S6 lebih baik dari S3 di luar FOV karena distilasi dari fusi; (b) $z_L$ dan $z_C$ lebih selaras (CKA lebih tinggi, *modality gap* lebih kecil) dibanding S5; (c) mIoU fusi ≥ S5.",
         cfg_text="Sama dengan S5, ditambah suku loss *auxiliary* LiDAR/kamera, distilasi KL ($T=2$), InfoNCE ($\\tau=0{,}1$, 4.096 pasangan), bobot ketidakpastian, dan *modality dropout* 0,2.",
         approach="Supervisi tiap cabang memaksa $z_L$ dan $z_C$ masing-masing informatif; distilasi memindahkan pengetahuan fusi ke cabang LiDAR yang juga bekerja di luar FOV; InfoNCE menyelaraskan embedding titik yang sama lintas modalitas; *modality dropout* mencegah ketergantungan berlebih pada kamera.",
         xai="Protokol xAI sama dengan S5 agar efek loss dapat dibaca langsung dari perubahan Shapley, gerbang, dan Grad-CAM++.",
         latent="Tiga ruang laten $z_L$, $z_C$, $z_F$; InfoNCE diharapkan memperkecil *modality gap* dibanding S5."),
    dict(id="S7", nb="12_s7_salsanext", out="12_s7_salsanext", title="SalsaNext (citra range 64×1024) LiDAR-only",
         kicker="Skenario S7: SalsaNext", model="salsanext", method=dict(loss="ce", lovasz=True), use_rgb=False,
         hp=dict(epochs=15, batch_frames=8, lr=2e-3, weight_decay=1e-4, patience=6),
         desc="Skenario S7 mengikuti keluarga model yang dilaporkan sebagai terbaik pada *benchmark* LiDAR RELLIS-3D (SalsaNext, Cortinhal dkk. 2020): titik diproyeksikan ke citra *range* sferis 64×1024 (5 kanal: jarak, x, y, z, intensitas), disegmentasi dengan *encoder-decoder* 2D, lalu label piksel dikembalikan ke titik.",
         goal="Membandingkan representasi titik (S3) dengan representasi proyeksi (S7) pada data dan protokol yang sama, sebagai jembatan ke angka SOTA yang dipublikasikan. **H:** S7 kompetitif dengan S3 tetapi kalah pada titik yang bertumpuk dalam satu piksel (jauh, rapat).",
         cfg_text="Model `salsanext`: citra 64×1024, FOV vertikal +15°/−25°, 8 frame per *batch*, CE + Lovász pada piksel, 15 *epoch*.",
         approach="Dalam satu piksel, titik terdekat menang; titik lain dalam piksel yang sama mewarisi prediksi piksel itu. Ini adalah sumber galat struktural yang diukur pada *post-analysis* (mIoU vs jarak/kerapatan).",
         xai="IG dihitung terhadap 5 kanal citra *range*, lalu dipetakan kembali ke titik.",
         latent="Ruang laten adalah fitur dekoder 32 dimensi pada piksel tiap titik."),
]


from viz_section import viz_cells  # noqa: E402


def nb_for(sc):
    cells = [("md", HEADER.format(kicker=sc["kicker"], desc=sc["desc"], goal=sc["goal"])),
             ("md", IMPORT_MD), ("code", IMPORT_CODE),
             ("md", CFG_MD.format(cfg_text=sc["cfg_text"], out=sc["out"])), ("code", cfg_code(sc))]
    cells += SECTIONS_COMMON
    if sc["id"] == "S0":
        cells += MINING
    cells += approach(sc)
    cells += viz_cells(sc)
    cells += [("md", CONCLUSION)]
    return cells


def write(name, cells, prefix):
    nb = nbf.v4.new_notebook()
    nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}
    for i, (kind, src) in enumerate(cells, 1):
        c = nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src)
        c.id = f"{prefix}-{i:03d}"
        nb.cells.append(c)
    path = ROOT / "notebook" / f"{name}.ipynb"
    nbf.write(nb, path)
    return path


def main():
    for sc in SCENARIOS:
        p = write(sc["nb"], nb_for(sc), sc["id"].lower())
        print(p.relative_to(ROOT))
    from comparison_nb import cells as cmp_cells  # noqa: E402

    print(write("13_comparison", cmp_cells(SCENARIOS, HEADER), "cmp").relative_to(ROOT))
    (ROOT / "notebook" / "scenarios.json").write_text(json.dumps(
        [dict(id=s["id"], nb=s["nb"], out=s["out"], title=s["title"], model=s["model"]) for s in SCENARIOS], indent=2))


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    main()
