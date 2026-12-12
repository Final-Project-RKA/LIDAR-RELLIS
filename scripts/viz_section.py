"""Section 8 cells ("Visualisasi lanjutan") shared by build_scenarios.py and splice_viz.py."""

from __future__ import annotations

S5_NOTE = """
> **Catatan bobot S5.** Bobot *seed* 0 yang dipakai di bagian ini berasal dari *rerun* S5 (antrean F3b, konfigurasi dan
> *seed* identik; lihat `output/10_s5_gated_fusion_rerun/README.md`), karena bobot run yang dilaporkan tertimpa di
> molab. Angka uji di bagian 2–7 tetap milik run yang dilaporkan; sel pertama di bawah mencetak mIoU *seed* 0 dari
> kedua run sehingga selisihnya terlihat."""


def viz_cells(sc: dict) -> list[tuple[str, str]]:
    note = S5_NOTE if sc["id"] == "S5" else ""
    fusion = sc["model"] == "fusion"
    salsa = sc["model"] == "salsanext"
    extra = ""
    if fusion:
        extra = (" Untuk model fusi ditambahkan peta gerbang $g$ di citra (seberapa besar model mempercayai LiDAR vs kamera "
                 "pada tiap titik) dan sebarannya per kelas.")
    if salsa:
        extra = (" Untuk SalsaNext ditambahkan masukan yang benar-benar dilihat jaringan, yaitu kanal jarak citra *range* "
                 "64×1024, beserta keluaran per pikselnya.")
    return [
        ("md", f"""## 8. Visualisasi lanjutan: apa yang dilihat sensor dan model

Bagian ini memakai bobot *seed* 0 yang sudah tersimpan di `output/{sc['out']}/models/` (tidak ada pelatihan ulang)
dan **dua frame uji yang sama di semua notebook skenario**: frame *beragam* (paling banyak kelas dengan ≥ 200 titik
*in-FOV*) dan frame *permukaan basah* (paling banyak titik *puddle* + *mud* + *water* *in-FOV*). Frame dipilih dari data
saja, bukan dari kinerja model, sehingga notebook dapat dibandingkan berdampingan. Angka disimpan ke
`output/{sc['out']}/viz.json`; `metrics.json` tidak diubah.{note}"""),
        ("code", """from src.harness import viz

V = viz.Viz(S)
pd.DataFrame(V.res["frames"]).T.assign(
    mIoU_seed0_bobot_ini=V.res["test_miou_seed"], mIoU_seed0_tersimpan=V.res["test_miou_saved_seed"])"""),
        ("md", """## [8.1] Kalibrasi LiDAR–kamera: apa yang dilihat kedua sensor

(a) Citra kamera mentah. (b) Citra setelah normalisasi eksposur per frame (`p2–p98`), yaitu citra yang benar-benar
dikonsumsi model kamera, dengan titik LiDAR diproyeksikan memakai kalibrasi
$\\mathbf T_{\\text{os1}\\leftarrow\\text{cam}}^{-1}\\mathbf T_{\\text{os1}\\leftarrow\\text{vel}}$ dan distorsi Brown–Conrady,
diwarnai jarak. (c) Label piksel kamera (latar transparan) dan label LiDAR (titik). (d) Titik yang labelnya sama
(hijau) dan berbeda (silang oranye). Ketidakcocokan yang mengumpul di tepi objek menunjukkan paralaks dan sisa galat
kalibrasi; yang tersebar di dalam objek menunjukkan perbedaan anotasi antar-sensor."""),
        ("code", "show(V.calibration_view())"),
        ("md", """## [8.2] Kalibrasi pada seluruh *test*

(a) Proporsi titik *in-FOV* yang label LiDAR-nya sama dengan label piksel kamera, menurut jarak (CI-95% dari
*bootstrap* per frame; `n` = jumlah titik per bin). (b) Untuk tiap label LiDAR, ke label piksel mana titiknya jatuh
(baris berjumlah 1). Diagonal yang lemah berarti label LiDAR kelas itu kurang dapat dipercaya sebagai kebenaran,
dan ini membatasi mIoU yang mungkin dicapai."""),
        ("code", """show(V.calibration_stats())
c = V.res["calibration"]
Markdown(f"Kecocokan label LiDAR–piksel pada {c['n_points']:,} titik *in-FOV*: **{c['overall_agreement']:.1%}**.")"""),
        ("md", f"""## [8.3] Apa yang dilihat model

Untuk kedua frame: label dan prediksi di citra (titik *in-FOV*), label dan prediksi 360° dari atas (BEV, sensor di
pusat menghadap kanan), serta titik yang salah (oranye). Judul kolom terakhir memuat mIoU frame dari bobot ini.
{"Model kamera hanya memprediksi titik *in-FOV*; titik lain diberi warna abu-abu." if sc.get("camera_only") else ""}"""),
        ("code", "show(V.model_view())"),
        ("md", """## [8.4] Ketidakpastian

(a, b) Entropi prediksi ternormalisasi ($H/\\ln 14$) pada frame *beragam*, dari atas dan di citra. (c) Sebaran entropi
titik benar vs salah di seluruh *test*. Entropi yang tinggi di batas objek dan di kejauhan berarti model "tahu" di
mana ia ragu; AUROC mengukur seberapa baik entropi memisahkan titik salah dari titik benar."""),
        ("code", "show(V.uncertainty_view())"),
        ("md", f"""## [8.5] Apa yang dilihat model di dalam: ruang laten di ruang fisik

Laten akhir tiap titik pada frame *beragam* direduksi ke 3 komponen utama (PCA) dan dipakai langsung sebagai warna
RGB. Titik dengan warna serupa diperlakukan serupa oleh model, apa pun labelnya. Ini menunjukkan struktur apa yang
dibedakan model (tanah vs vegetasi, jarak, tepi objek) tanpa memakai label.{extra}"""),
        ("code", "show(V.inside_view())"),
        ("md", """## [8.6] Klasterisasi tanpa label pada ruang laten

(a, b) *k-means* ($k = 14$) pada laten titik frame *beragam*, setiap klaster diwarnai dengan kelas mayoritasnya,
berdampingan dengan label. (c) Pada sampel bersama 400 titik/kelas (sama dengan bagian 6), komposisi kelas tiap
klaster setelah pencocokan Hungaria klaster→kelas: diagonal yang tegas berarti kelas terpisah secara alami di ruang
laten. (d) NMI dan ARI terhadap label untuk berbagai $k$."""),
        ("code", "show(V.clustering())"),
        ("md", """## [8.7] Kesalahan di batas kelas

Untuk setiap titik *test* dihitung jarak 3D ke titik terdekat yang berlabel lain dalam frame yang sama. (a) Akurasi
menurut jarak tersebut (CI-95% *bootstrap* per frame). (b) IoU per kelas untuk titik batas (< 0,2 m) dan interior
(≥ 0,8 m). Selisih besar berarti galat terkonsentrasi di dekat batas kelas; sebagian berasal dari label transfer
yang tidak tajam di tepi objek."""),
        ("code", "show(V.boundary())"),
        ("md", """## [8.8] *Noise* label: label mana yang diikuti model?

Pada titik *in-FOV* yang label LiDAR-nya berbeda dari label piksel kamera, apakah model memprediksi label LiDAR (yang
dipakai saat latih), label kamera, atau kelas lain? Bila porsi "label kamera" besar, sebagian "kesalahan" model
menurut label LiDAR kemungkinan adalah label LiDAR yang keliru."""),
        ("code", "show(V.label_noise())"),
        ("md", """## [8.9] Ringkasan visualisasi lanjutan"""),
        ("code", """r = V.res
lines = [f"- kecocokan label LiDAR–piksel (seluruh *test*): {r['calibration']['overall_agreement']:.1%}",
         f"- AUROC entropi → galat (*seed* 0): {r['entropy_auroc_seed']:.2f}",
         f"- mIoU titik batas (< 0,2 m) {r['boundary']['miou_boundary']:.3f} vs interior (≥ 0,8 m) {r['boundary']['miou_interior']:.3f}; "
         f"{r['boundary']['frac_boundary']:.0%} titik adalah titik batas",
         f"- titik dengan label LiDAR ≠ piksel: model mengikuti LiDAR {r['label_noise']['overall']['follows_lidar']:.0%}, "
         f"kamera {r['label_noise']['overall']['follows_camera']:.0%}, kelas lain {r['label_noise']['overall']['other']:.0%}",
         f"- klaster laten ({r['clustering']['latent']}): NMI k=14 {r['clustering']['nmi'][r['clustering']['ks'].index(14)]:.2f}, "
         f"ARI {r['clustering']['ari'][r['clustering']['ks'].index(14)]:.2f}"]
if "gate_frame_mean" in r:
    lines.append(f"- rerata gerbang g pada frame *beragam* (in-FOV): {r['gate_frame_mean']:.2f} (1 = LiDAR)")
Markdown("\\n".join(lines))"""),
    ]


def setup_cells(nb_cells: list[dict]) -> list[tuple[str, str]]:
    """Cells that rebuild `S` in a fresh kernel for executing section 8 alone (never spliced back):
    the notebook's own Import and CFG cells, then prepare() with dump() disabled so the finished
    metrics.json is not overwritten."""
    srcs = ["".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in nb_cells if c["cell_type"] == "code"]
    imp = next(s for s in srcs if "from src.harness.stages import Scenario" in s)
    cfg = next(s for s in srcs if s.startswith("CFG = {"))
    prep = ("S.dump = lambda: None  # setup only: keep the finished metrics.json\n"
            "_ = S.prepare()\n"
            "import json\nS.res = json.loads((S.out / 'metrics.json').read_text())")
    return [("code", imp), ("code", cfg), ("code", prep)]
