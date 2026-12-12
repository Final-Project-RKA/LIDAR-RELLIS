"""Section 7 of notebook/13_comparison.ipynb ("Analisis lintas skenario dari visualisasi lanjutan").

    python scripts/compare_viz_section.py build OUT_DIR    # viz_13_comparison.ipynb: setup + section 7
    python scripts/compare_viz_section.py splice EXEC_DIR  # insert executed section 7 before "## 7. Ringkasan hasil"
                                                           # (renumbered to 8) in notebook/13_comparison.ipynb

The setup cells are the notebook's own Import, CFG and Load cells; they are not spliced back.
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebook" / "13_comparison.ipynb"
SETUP_IDS = ("cmp-003", "cmp-005", "cmp-007")


def cells() -> list[tuple[str, str]]:
    return [
        ("md", """## 7. Analisis lintas skenario dari visualisasi lanjutan

Bagian ini memakai keluaran bagian 8 tiap notebook skenario: prediksi *seed* 0 per titik uji
(`preds/test_pred_s0.npy`), *confusion* per frame, dan `viz.json`. Tidak ada model yang dilatih atau dipilih di sini.
Voting mayoritas dan *oracle* di [7.1] bersifat **deskriptif**: keduanya menggabungkan prediksi uji atau melihat label
uji, sehingga hanya mengukur seberapa saling melengkapi skenario-skenario ini dan **tidak** dilaporkan sebagai hasil
model. Ansambel yang sah harus dipilih pada *val*."""),
        ("code", """from src.harness import compare_viz as CV

P = CV.load(ROOT, R, debug=CFG["debug"])
VZ = {}
print("prediksi seed 0:", list(P["pred"]), "| viz.json:", list(P["viz"]))"""),
        ("md", """### [7.1] Kesepakatan prediksi dan komplementaritas

(a) κ Cohen antar-prediksi *seed* 0 pada titik *in-FOV* (semua skenario, termasuk S4 kamera, memprediksi titik ini),
diurutkan dengan klasterisasi hierarkis (*average linkage* pada $1-\\kappa$). Skenario yang berdekatan di dendrogram
membuat keputusan yang mirip, apa pun arsitekturnya. (b) *Recall* per kelas untuk skenario tunggal terbaik, voting
mayoritas, dan *oracle* (titik dianggap benar bila sedikitnya satu skenario benar). Selisih besar antara skenario
terbaik dan *oracle* berarti ada informasi yang benar di skenario lain yang belum dimanfaatkan."""),
        ("code", """fig, VZ["agreement"] = CV.fig_agreement(P, ref=CFG["ref_all"])
show(save(fig, "c9_agreement"))
a = VZ["agreement"]
Markdown(f"Titik in-FOV yang benar menurut **semua** skenario: {a['frac_all_correct']:.1%}; menurut **≥ 1** skenario: "
         f"{a['frac_any_correct']:.1%}; **tidak ada** yang benar: {a['frac_none_correct']:.1%}.")"""),
        ("md", """### [7.2] Kesulitan per frame dan penyebabnya

(a) mIoU *in-FOV* tiap frame uji (gabungan 3 *seed*, setelah *post-processing*) per skenario, diurutkan menurut waktu
dalam sekuens. Kolom gelap yang memanjang vertikal adalah frame yang sulit bagi semua model. (b–d) mIoU frame (rerata
skenario) terhadap tiga sifat frame yang dihitung dari data saja: kecocokan label LiDAR dengan label piksel kamera
(proksi kualitas label), porsi titik batas, dan porsi permukaan basah. ρ Spearman mengukur hubungan monoton; ini
korelasi, bukan bukti sebab-akibat, dan frame dalam satu sekuens tidak independen."""),
        ("code", """fig, VZ["frames"] = CV.fig_frame_difficulty(P)
show(save(fig, "c10_frame_difficulty"))
f = VZ["frames"]
Markdown(f"Median ρ Spearman mIoU frame antar-skenario: **{f['rho_between_scenarios_median']:.2f}**. "
         f"ρ terhadap kecocokan label {f['rho_agree']:+.2f}, porsi titik batas {f['rho_boundary']:+.2f}, "
         f"porsi permukaan basah {f['rho_wet']:+.2f}.")"""),
        ("md", """### [7.3] Angka bagian 8 berdampingan

(a) mIoU titik batas (< 0,2 m dari titik kelas lain) vs interior (≥ 0,8 m). (b) Akurasi menurut jarak ke batas kelas
untuk semua skenario. (c) Pada titik yang label LiDAR-nya berbeda dari label piksel kamera, label mana yang diikuti
model. (d) AUROC entropi sebagai pendeteksi galat (0,5 = tidak lebih baik dari acak) dan NMI klaster *k-means*
($k = 14$) pada ruang laten terhadap label. S4 dihitung hanya pada titik *in-FOV*."""),
        ("code", """fig, VZ["summary"] = CV.fig_viz_summary(P)
show(save(fig, "c11_viz_summary"))
(OUT / "viz_compare.json").write_text(json.dumps(VZ, indent=2, default=float))
pd.DataFrame(VZ["summary"]).T.round(3)"""),
    ]


def _src(c):
    return "".join(c["source"]) if isinstance(c["source"], list) else c["source"]


def build(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    full = nbf.read(NB, 4)
    setup = [c for c in full.cells if c.get("id") in SETUP_IDS]
    assert len(setup) == 3
    nb = nbf.v4.new_notebook()
    nb.metadata = full.metadata
    for i, (kind, src) in enumerate([("code", _src(c)) for c in setup] + cells(), 1):
        c = nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src)
        c.id = f"cmp-vz{i:02d}"
        nb.cells.append(c)
    p = out_dir / "viz_13_comparison.ipynb"
    nbf.write(nb, p)
    print(p)


def splice(exec_dir: Path):
    ex = nbf.read(exec_dir / "viz_13_comparison.ipynb", 4)
    new = ex.cells[3:]
    errs = sum(1 for c in new if c.cell_type == "code" for o in c.get("outputs", []) if o.get("output_type") == "error")
    nb = nbf.read(NB, 4)
    nb.cells = [c for c in nb.cells if not c.get("id", "").startswith("cmp-v7")]  # idempotent
    for c in nb.cells:  # renumber the old summary section 7 -> 8 (idempotent)
        if c.cell_type == "markdown" and c.source.startswith("## 7. Ringkasan hasil"):
            c.source = c.source.replace("## 7. Ringkasan hasil", "## 8. Ringkasan hasil").replace("[7.1]", "[8.1]")
    k = next(i for i, c in enumerate(nb.cells) if c.cell_type == "markdown" and c.source.startswith("## 8. Ringkasan hasil"))
    n_exec = max([c.get("execution_count") or 0 for c in nb.cells if c.cell_type == "code"] + [0])
    for j, c in enumerate(new, 1):
        c.id = f"cmp-v7{j:02d}"
        if c.cell_type == "code":
            n_exec += 1
            c.execution_count = n_exec
            for o in c.get("outputs", []):
                if "execution_count" in o:
                    o["execution_count"] = n_exec
    nb.cells[k:k] = new
    nbf.validate(nb)
    nbf.write(nb, NB)
    print(f"{NB.relative_to(ROOT)}: +{len(new)} cells, errors: {errs}")


if __name__ == "__main__":
    mode, d = sys.argv[1], Path(sys.argv[2])
    {"build": build, "splice": splice}[mode](d)
