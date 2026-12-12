import plotly.graph_objects as go
import streamlit as st

from lib import data as D
from lib import ui

ui.require_results()

ui.hero(
    "Konteks spasial, bukan kamera, yang paling menaikkan akurasi.",
    "Delapan model dilatih untuk memberi label pada setiap titik LiDAR di medan <i>off-road</i> RELLIS-3D, "
    "dengan data, <i>split</i>, dan anggaran pelatihan yang sama. Grafik ini adalah hasil utamanya.",
)

post = st.toggle("Sesudah pascaproses", value=False,
                 help="Pascaproses (penghalusan kNN atau TTA) dipilih pada data validasi untuk tiap skenario.")


def score(sid: str, scope: str) -> tuple[float, float]:
    m = D.metrics(sid)
    block = m["post"]["test"] if post else m["test"]
    return D.mean_sd(block[scope]["miou"])


rows = []
for s in D.SCENARIOS:
    a, a_sd = score(s.sid, "all")
    f, f_sd = score(s.sid, "fov")
    rows.append((s, a, a_sd, f, f_sd))
# S4 only predicts in-FOV points, so its 360° score is not comparable: rank it by in-FOV
rows.sort(key=lambda r: r[3] if r[0].sid == "S4" else r[1])

fig = go.Figure()
labels = [f"{s.sid}  {s.name}" for s, *_ in rows]
for s, a, a_sd, f, f_sd in rows:
    c = ui.color(s.sid)
    lab = f"{s.sid}  {s.name}"
    if s.sid != "S4":
        fig.add_trace(go.Scatter(
            x=[a], y=[lab], mode="markers", marker=dict(size=15, color=c, symbol="circle"),
            error_x=dict(type="data", array=[a_sd], color=c, thickness=2, width=6), showlegend=False,
            hovertemplate=f"{s.sid} 360°: {ui.fmt(a)} ± {ui.fmt(a_sd)}<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=[f], y=[lab], mode="markers",
        marker=dict(size=13, color="rgba(0,0,0,0)", symbol="diamond", line=dict(color=c, width=2.5)),
        error_x=dict(type="data", array=[f_sd], color=c, thickness=1.5, width=4), showlegend=False,
        hovertemplate=f"{s.sid} dalam FOV: {ui.fmt(f)} ± {ui.fmt(f_sd)}<extra></extra>"))
# marker-shape legend
fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="Semua titik (360°)",
                         marker=dict(size=12, color=ui.INK)))
fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="Hanya titik yang terlihat kamera",
                         marker=dict(size=11, symbol="diamond", color="rgba(0,0,0,0)",
                                     line=dict(color=ui.INK, width=2))))
fig.update_layout(
    xaxis=dict(title="mIoU uji, rerata ± SD (3 seed)", range=[0.1, 0.42], tickformat=".2f"),
    yaxis=dict(categoryorder="array", categoryarray=labels, showgrid=False, ticks=""),
    separators=", ",
)
ui.family_legend()
ui.plot(fig, height=430, alt="Plot titik mIoU uji per skenario: S3 tertinggi untuk 360°, S5 dan S3 setara di dalam FOV kamera.")
ui.note("S4 hanya memprediksi titik di dalam FOV kamera, jadi hanya skor dalam FOV-nya yang ditampilkan. "
        "Titik di dalam FOV kamera adalah sekitar 16% dari semua titik.")

st.subheader("Yang perlu diketahui")

cmp = D.comparison()
vc = D.viz_compare()
s1 = D.mean_sd(D.metrics("S1")["test"]["all"]["miou"])[0]
s3 = D.mean_sd(D.metrics("S3")["test"]["all"]["miou"])[0]
d_all, d_fov = cmp["T_all"]["S5"], cmp["T_fov"]["S5"]
iou_fov = {sid: D.class_iou(sid, "fov")[0] for sid in ("S3", "S4", "S5", "S7")}
mud, puddle = D.CLASSES.index("mud"), D.CLASSES.index("puddle")
cal = D.viz("S5").get("calibration", {})

left, right = st.columns(2, gap="large")
with left:
    ui.finding(
        "Melihat titik tetangga adalah lompatan terbesar",
        f"Point U-Net (S3) menaikkan mIoU uji dari {ui.fmt(s1, 2)} (MLP per titik, S1) menjadi {ui.fmt(s3, 2)}, "
        "dan tetap stabil sampai jarak 40 m.", ui.FAMILY_COLOR["konteks"])
    ui.finding(
        "Kamera tidak memberi kenaikan yang terukur",
        f"Fusi S5 terbaik di validasi, tetapi di data uji berbeda {ui.fmt(d_all['delta'])} dari S3 untuk 360° "
        f"(CI [{ui.fmt(d_all['lo'])}; {ui.fmt(d_all['hi'])}]) dan {ui.fmt(d_fov['delta'])} di dalam FOV "
        f"(CI [{ui.fmt(d_fov['lo'])}; {ui.fmt(d_fov['hi'])}], tidak signifikan).", ui.FAMILY_COLOR["fusi"])
    ui.finding(
        "Tetapi kamera membantu di permukaan basah",
        f"Di dalam FOV, IoU lumpur naik dari {ui.fmt(iou_fov['S3'][mud], 2)} (S3) menjadi "
        f"{ui.fmt(iou_fov['S5'][mud], 2)} (S5), dan genangan dari {ui.fmt(iou_fov['S3'][puddle], 2)} menjadi "
        f"{ui.fmt(iou_fov['S4'][puddle], 2)} dengan kamera saja (S4). Keduanya tetap kelas terlemah.",
        ui.FAMILY_COLOR["kamera"])
with right:
    if cal:
        pc = cal["per_class"]
        ui.finding(
            "Label LiDAR sendiri tidak selalu benar",
            f"Label LiDAR sama dengan label piksel kamera pada {ui.pct(cal['overall_agreement'])} titik di dalam FOV. "
            f"Untuk lumpur hanya {ui.pct(pc['mud'], 0)}, untuk batang kayu {ui.pct(pc['log'], 0)}.")
    if vc:
        sm = vc["summary"]["S3"]
        ag = vc["agreement"]
        ui.finding(
            "Galat menumpuk di batas kelas",
            f"Pada S3, mIoU titik di dekat batas kelas hanya {ui.fmt(sm['miou_boundary'], 2)}, "
            f"dibanding {ui.fmt(sm['miou_interior'], 2)} di bagian dalam objek. Pola yang sama muncul di semua skenario.")
        ui.finding(
            "Model saling melengkapi, voting tidak memanfaatkannya",
            f"{ui.pct(ag['frac_any_correct'], 0)} titik benar di setidaknya satu skenario, tetapi majority vote "
            f"({ui.fmt(ag['majority_miou_fov'])}) masih di bawah model tunggal terbaik "
            f"({ui.fmt(ag['single_miou_fov'][ag['best_single']])}). Ini gambaran data, bukan hasil model.")

st.subheader("Apa yang dilihat sensor")
fig_path = D.OUTPUT / D.BY_ID["S3"].folder / "figures" / "8_1_calibration_view.png"
if fig_path.exists():
    st.image(str(fig_path), width="stretch",
             caption="Satu frame uji: citra kamera, titik LiDAR yang diproyeksikan ke citra, label kamera vs label "
                     "LiDAR, dan titik di mana keduanya berbeda (notebook 08, bagian 8.1).")
src = D.OUTPUT.relative_to(D.REPO) if D.OUTPUT.is_relative_to(D.REPO) else D.OUTPUT
ui.note(f"Sumber: <code>{src}/</code>. Semua angka dibaca langsung dari hasil notebook 05–13; "
        "aplikasi ini tidak melatih atau mengubah apa pun.")
