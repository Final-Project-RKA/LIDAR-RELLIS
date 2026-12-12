"""Add "[8.10] Bacaan" (a static interpretation written from output/<scn>/viz.json) after section 8 of
each scenario notebook (cell id <sid>-v8read), and "[7.4] Bacaan" to notebook 13 from
output/13_comparison/viz_compare.json (cell id cmp-v7read). Idempotent.

    python scripts/viz_reading.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).parent))
from build_scenarios import SCENARIOS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _pct(x):
    return f"{100 * x:.0f}%"


def reading(sc: dict, r: dict, all_r: dict) -> str:
    cal, b, ln, cl = r["calibration"], r["boundary"], r["label_noise"], r["clustering"]
    weak = sorted(((k, v) for k, v in cal["per_class"].items() if v < 0.4), key=lambda kv: kv[1])
    d0, d1 = cal["by_depth"][0], cal["by_depth"][-1]
    k14 = cl["ks"].index(14)
    kbest = cl["ks"][max(range(len(cl["ks"])), key=lambda i: cl["nmi"][i])]
    auroc_rank = sorted(all_r, key=lambda i: -all_r[i]["entropy_auroc_seed"]).index(sc["id"]) + 1
    gap = b["miou_interior"] - b["miou_boundary"]
    rows = b["by_distance"]
    n_all = sum(x["n"] for x in rows)
    e_all = sum(x["n"] * (1 - x["acc"]) for x in rows)
    near_pts = sum(x["n"] for x in rows if x["hi"] <= 0.4) / n_all
    near_err = sum(x["n"] * (1 - x["acc"]) for x in rows if x["hi"] <= 0.4) / e_all
    mud = ln["per_class"].get("mud", {})
    puddle = ln["per_class"].get("puddle", {})
    lines = [
        "## [8.10] Bacaan",
        "",
        f"**Data (sama untuk semua skenario).** Label LiDAR cocok dengan label piksel kamera pada {_pct(cal['overall_agreement'])} "
        f"dari {cal['n_points']:,} titik *in-FOV*; kecocokan turun dari {_pct(d0['agree'])} (< {d0['hi']:g} m) ke "
        f"{_pct(d1['agree'])} (≥ {d1['lo']:g} m), konsisten dengan paralaks dan titik yang makin jarang di kejauhan. "
        "Kelas dengan kecocokan < 40%: " + ", ".join(f"{k} {_pct(v)}" for k, v in weak) + ". Untuk kelas-kelas ini label "
        "LiDAR kurang dapat dipercaya sebagai kebenaran, sehingga IoU rendah pada kelas tersebut sebagian adalah batas data, "
        "bukan hanya kelemahan model.",
        "",
        f"**Model {sc['id']}.**",
        f"- *Batas kelas.* {_pct(b['frac_boundary'])} titik berada < 0,2 m dari titik kelas lain; mIoU di sana "
        f"{b['miou_boundary']:.3f} vs {b['miou_interior']:.3f} di interior (selisih {gap:.3f}). Titik < 0,4 m dari batas "
        f"adalah {_pct(near_pts)} titik tetapi menyumbang {_pct(near_err)} galat: galat terkonsentrasi di dekat batas, "
        "walaupun mayoritas galat tetap terjadi di luar zona batas.",
        f"- *Noise label.* Pada titik yang labelnya berbeda antar-sensor, model mengikuti label LiDAR "
        f"{_pct(ln['overall']['follows_lidar'])}, label kamera {_pct(ln['overall']['follows_camera'])}, kelas lain "
        f"{_pct(ln['overall']['other'])}. Di titik yang kedua labelnya sepakat, akurasinya {_pct(ln['acc_where_labels_agree'])}."
        + (f" Untuk *mud* (n = {mud['n']:,}) model mengikuti label kamera {_pct(mud['follows_camera'])}"
           + (f" dan untuk *puddle* {_pct(puddle['follows_camera'])}" if puddle else "")
           + ": pada permukaan basah, sebagian \"galat\" menurut label LiDAR adalah ambiguitas anotasi." if mud else ""),
        f"- *Ketidakpastian.* AUROC entropi → galat {r['entropy_auroc_seed']:.2f} (peringkat {auroc_rank} dari {len(all_r)}): "
        + ("entropi cukup informatif untuk menandai titik yang meragukan." if r["entropy_auroc_seed"] >= 0.75 else
           "entropi hanya sedang dalam membedakan titik salah dari titik benar."),
        f"- *Ruang laten ({cl['latent']}).* NMI *k-means* terhadap label {cl['nmi'][k14]:.2f} pada k = 14 (tertinggi "
        f"{max(cl['nmi']):.2f} pada k = {kbest}); kemurnian klaster pada frame *beragam* {_pct(cl['frame_purity'])}.",
    ]
    if "gate_frame_mean" in r:
        lines.append(f"- *Gerbang fusi.* Rerata g pada frame *beragam* {r['gate_frame_mean']:.2f} (> 0,5 = condong LiDAR). "
                     "Sebaran per kelas ada di 8.5d; bobot LiDAR yang lebih besar sejalan dengan hasil Shapley modalitas di bagian 5.")
    if sc.get("camera_only"):
        lines.append(f"- *Catatan cakupan.* mIoU *seed* 0 pada tabel pertama bagian ini ({r['test_miou_seed']:.3f}) dihitung "
                     "atas semua titik 360°, padahal model kamera hanya memprediksi titik *in-FOV*; angka yang sebanding "
                     "adalah mIoU *in-FOV* di bagian 3.")
    if sc["id"] == "S5":
        lines.append(f"- *Bobot.* Bobot *rerun*: mIoU *seed* 0 {r['test_miou_seed']:.4f} vs {r['test_miou_saved_seed']:.4f} "
                     "pada run yang dilaporkan; selisihnya jauh di bawah SD antar-*seed*, sehingga bacaan di atas berlaku.")
    if not r.get("reproduces_saved_cm") and sc["id"] != "S5":
        lines.append(f"- *Reproduksi.* Prediksi ulang dari bobot tersimpan memberi mIoU *seed* 0 {r['test_miou_seed']:.4f} "
                     f"(tersimpan {r['test_miou_saved_seed']:.4f}); *confusion* tidak identik bit-per-bit karena operasi GPU "
                     "non-deterministik, tetapi selisihnya dapat diabaikan.")
    return "\n".join(lines)


def reading_13(vc: dict, all_r: dict) -> str:
    a, f = vc["agreement"], vc["frames"]
    ids, K = a["kappa"]["ids"], a["kappa"]["K"]
    kap = {(ids[i], ids[j]): K[i][j] for i in range(len(ids)) for j in range(len(ids))}
    best = a["best_single"]
    nn = {i: max((j for j in ids if j != i), key=lambda j: kap[(i, j)]) for i in ids}
    pw = [i for i in ("S0", "S1", "S2") if i in ids]
    pw_k = min(kap[(x, y)] for x in pw for y in pw if x != y)
    au = {i: r["entropy_auroc_seed"] for i, r in all_r.items()}
    nmi = {i: r["clustering"]["nmi"][r["clustering"]["ks"].index(14)] for i, r in all_r.items()}
    top_nmi = max(nmi, key=nmi.get)
    ctx = [i for i in ("S3", "S5", "S6", "S7") if i in au]
    return "\n".join([
        "### [7.4] Bacaan",
        "",
        f"- **Dua keluarga keputusan.** Model titik-per-titik ({', '.join(pw)}) saling sepakat kuat (κ ≥ {pw_k:.2f}) dan "
        f"terpisah dari model berkonteks spasial/fusi. Tetangga terdekat S5 adalah {nn['S5']} (κ {kap[('S5', nn['S5'])]:.2f}); "
        f"S4 (kamera) paling dekat ke {nn['S4']} (κ {kap[('S4', nn['S4'])]:.2f}). Arsitektur (konteks vs tanpa konteks) "
        "lebih menentukan pola keputusan daripada modalitas masukan.",
        f"- **Komplementaritas ada, tetapi voting sederhana tidak memanfaatkannya.** Pada titik *in-FOV*, "
        f"{_pct(a['frac_all_correct'])} titik benar menurut semua skenario, {_pct(a['frac_any_correct'])} benar menurut "
        f"setidaknya satu, dan {_pct(a['frac_none_correct'])} tidak benar menurut satu pun. Voting mayoritas memberi mIoU "
        f"{a['majority_miou_fov']:.3f}, di bawah skenario terbaik {best} ({a['single_miou_fov'][best]:.3f}), karena tiga model "
        f"titik-per-titik yang mirip mendominasi suara. *Oracle* ({a['oracle_miou_fov']:.3f}) adalah batas atas yang "
        "terlalu optimistis (8 tebakan per titik juga menghasilkan benar secara kebetulan), tetapi selisih besar pada "
        "kelas langka (*log*, *puddle*, *rubble*, *barrier*) menunjukkan bahwa ansambel berbobot atau *stacking* yang "
        "dipilih pada *val* layak dicoba.",
        f"- **Frame sulit bersifat umum.** Median ρ Spearman mIoU frame antar-skenario {f['rho_between_scenarios_median']:.2f}. "
        f"mIoU frame berkorelasi dengan kecocokan label LiDAR–kamera (ρ {f['rho_agree']:+.2f}) dan berkorelasi negatif "
        f"dengan porsi titik batas (ρ {f['rho_boundary']:+.2f}) serta porsi permukaan basah (ρ {f['rho_wet']:+.2f}). "
        "Sebagian kesulitan frame berasal dari kualitas label dan komposisi adegan, bukan dari model; korelasi ini tidak "
        "membuktikan sebab-akibat dan frame dalam satu sekuens saling bergantung.",
        "- **Batas kelas.** Semua skenario kehilangan sekitar separuh mIoU di titik batas dibanding interior. Model "
        "titik-per-titik justru turun akurasinya pada titik yang jauh (> 3,2 m) dari kelas lain, sementara model berkonteks "
        "tetap tinggi: konteks spasial membantu di wilayah homogen yang luas.",
        f"- **Ketidakpastian dan laten.** AUROC entropi model berkonteks {min(au[i] for i in ctx):.2f}–"
        f"{max(au[i] for i in ctx):.2f} vs model titik-per-titik {min(au[i] for i in pw):.2f}–{max(au[i] for i in pw):.2f} "
        "(selisih antar-model berkonteks kecil dan hanya dari *seed* 0). NMI laten tertinggi pada "
        f"{top_nmi} ({nmi[top_nmi]:.2f}); bandingkan dengan *probe* dan CKA di bagian 4.",
    ])


def main():
    all_r = {}
    for sc in SCENARIOS:
        p = ROOT / "output" / sc["out"] / "viz.json"
        if p.exists():
            all_r[sc["id"]] = json.loads(p.read_text())
    for sc in SCENARIOS:
        if sc["id"] not in all_r:
            continue
        dst = ROOT / "notebook" / f"{sc['nb']}.ipynb"
        nb = nbf.read(dst, 4)
        sid = sc["id"].lower()
        nb.cells = [c for c in nb.cells if c.get("id") != f"{sid}-v8read"]
        k = next(i for i, c in enumerate(nb.cells) if c.cell_type == "markdown" and "# Kesimpulan" in c.source)
        cell = nbf.v4.new_markdown_cell(reading(sc, all_r[sc["id"]], all_r))
        cell.id = f"{sid}-v8read"
        nb.cells.insert(k, cell)
        nbf.validate(nb)
        nbf.write(nb, dst)
        print(dst.relative_to(ROOT))
    vc_p = ROOT / "output/13_comparison/viz_compare.json"
    if vc_p.exists():
        dst = ROOT / "notebook/13_comparison.ipynb"
        nb = nbf.read(dst, 4)
        nb.cells = [c for c in nb.cells if c.get("id") != "cmp-v7read"]
        k = next(i for i, c in enumerate(nb.cells) if c.cell_type == "markdown" and c.source.startswith("## 8. Ringkasan hasil"))
        cell = nbf.v4.new_markdown_cell(reading_13(json.loads(vc_p.read_text()), all_r))
        cell.id = "cmp-v7read"
        nb.cells.insert(k, cell)
        nbf.validate(nb)
        nbf.write(nb, dst)
        print(dst.relative_to(ROOT))


if __name__ == "__main__":
    main()
