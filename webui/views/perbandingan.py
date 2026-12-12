import numpy as np
import plotly.graph_objects as go
import streamlit as st

from lib import data as D
from lib import ui

ui.require_results()

st.title("Perbandingan skenario")
st.markdown('<p class="lede">Perbedaan mana yang nyata, dan di kelas mana tiap model menang atau kalah.</p>',
            unsafe_allow_html=True)

# ---------- forest plot ----------
st.subheader("Selisih terhadap S3, dengan selang kepercayaan")
cmp = D.comparison()
test_lbl = st.radio(
    "Uji", ["360°, bootstrap frame", "Dalam FOV, bootstrap frame", "360°, bootstrap blok sekuens"],
    horizontal=True, key="cmp_test")
T = cmp[{"360°, bootstrap frame": "T_all", "Dalam FOV, bootstrap frame": "T_fov",
         "360°, bootstrap blok sekuens": "T_blk"}[test_lbl]]
ids = [sid for sid in D.IDS if sid in T]
fig = go.Figure()
for sid in ids:
    r = T[sid]
    sig = r["p_holm"] < 0.05
    fig.add_trace(go.Scatter(
        x=[r["delta"]], y=[ui.scenario_option(sid)], mode="markers",
        marker=dict(size=13, color=ui.color(sid) if sig else "rgba(0,0,0,0)",
                    line=dict(color=ui.color(sid), width=2)),
        error_x=dict(type="data", symmetric=False, array=[r["hi"] - r["delta"]],
                     arrayminus=[r["delta"] - r["lo"]], color=ui.color(sid), thickness=2),
        showlegend=False,
        hovertemplate=(f"{sid}: Δ {ui.fmt(r['delta'])}<br>CI [{ui.fmt(r['lo'])}; {ui.fmt(r['hi'])}]"
                       f"<br>p Holm {ui.fmt(r['p_holm'])}<extra></extra>")))
fig.add_vline(x=0, line=dict(color=ui.INK, width=1.5))
fig.update_layout(xaxis_title="Δ mIoU uji (skenario − S3)", yaxis=dict(autorange="reversed", ticks="", showgrid=False),
                  separators=", ")
ui.plot(fig, height=360, alt="Selisih mIoU tiap skenario terhadap S3 dengan selang kepercayaan 95%.")
ui.note("Titik terisi: signifikan setelah koreksi Holm (p < 0,05). Titik kosong: tidak signifikan. "
        "Bootstrap blok sekuens lebih konservatif karena data uji hanya berisi 3 sekuens.")

# ---------- class heatmap ----------
st.subheader("IoU per kelas")
scope_lbl = st.radio("Titik yang dihitung", ["Dalam FOV kamera", "Semua titik (360°)", "Luar FOV kamera"],
                     horizontal=True, key="cmp_scope")
scope = {"Dalam FOV kamera": "fov", "Semua titik (360°)": "all", "Luar FOV kamera": "out"}[scope_lbl]
rows, ylab = [], []
for s in D.SCENARIOS:
    if s.sid == "S4" and scope != "fov":
        continue
    res = D.class_iou(s.sid, scope)
    if res is None:
        continue
    rows.append(res[0])
    ylab.append(f"{s.sid}  {s.name}")
Z = np.array(rows)
share = D.frame_cms("S3", scope)[0].sum((0, 2))
share = share / share.sum()
xlab = [f"{D.CLASS_ID[c]}<br><span style='font-size:11px'>{100 * share[k]:.1f}%</span>"
        for k, c in enumerate(D.CLASSES)]
text = [[("" if np.isnan(v) else f"{v:.2f}".replace(".", ",")) for v in row] for row in Z]
fig = go.Figure(go.Heatmap(
    z=Z, x=xlab, y=ylab, text=text, texttemplate="%{text}", zmin=0, zmax=1,
    colorscale=[[0, "#F4F6F2"], [0.5, "#8FAF83"], [1, "#2F5B4C"]],
    colorbar=dict(title="IoU", thickness=12), hoverongaps=False,
    hovertemplate="%{y}<br>%{x}: IoU %{z:.3f}<extra></extra>"))
fig.update_layout(yaxis=dict(autorange="reversed", ticks=""), xaxis=dict(ticks="", side="top"))
ui.plot(fig, height=420, alt=f"Heatmap IoU per kelas untuk semua skenario, {scope_lbl}.")
ui.note("Angka di bawah nama kelas adalah porsi titik kelas tersebut pada cakupan ini. "
        "Sel kosong: kelas tidak muncul pada label. S4 hanya ditampilkan untuk titik dalam FOV.")

# ---------- pareto + kappa ----------
a, b = st.columns(2, gap="large")
with a:
    st.subheader("Akurasi terhadap kecepatan")
    fig = go.Figure()
    for s in D.SCENARIOS:
        m = D.metrics(s.sid)
        y = D.mean_sd(m["test"]["fov" if s.sid == "S4" else "all"]["miou"])[0]
        fig.add_trace(go.Scatter(
            x=[m["latency_ms"]], y=[y], mode="markers+text", text=[s.sid], textfont=dict(color=ui.INK),
            textposition={"S6": "bottom center", "S1": "bottom center", "S2": "middle left", "S0": "middle right"}.get(s.sid, "top center"),
            marker=dict(size=14, color=ui.color(s.sid), symbol="diamond-open" if s.sid == "S4" else "circle",
                        line=dict(width=2, color=ui.color(s.sid))),
            showlegend=False,
            hovertemplate=f"{s.sid} {s.name}<br>%{{x:.1f}} ms per scan<br>mIoU %{{y:.3f}}<extra></extra>"))
    fig.update_layout(xaxis=dict(type="log", title="latensi per scan (ms, skala log)"),
                      yaxis_title="mIoU uji", separators=", ")
    ui.plot(fig, height=380, alt="Plot latensi terhadap mIoU uji per skenario.")
    ui.note("S4 (belah ketupat kosong) memakai mIoU dalam FOV. Latensi diukur di GPU molab.")
with b:
    vc = D.viz_compare()
    if vc:
        st.subheader("Seberapa sering dua model sepakat")
        k = vc["agreement"]["kappa"]
        K = np.array(k["K"])
        fig = go.Figure(go.Heatmap(
            z=K, x=k["ids"], y=k["ids"], zmin=0.4, zmax=1, texttemplate="%{text}",
            text=[[ui.fmt(v, 2) for v in row] for row in K],
            colorscale=[[0, "#F4F6F2"], [1, "#2D6A85"]], colorbar=dict(title="κ", thickness=12),
            hovertemplate="%{y} vs %{x}: κ %{z:.2f}<extra></extra>"))
        fig.update_layout(yaxis=dict(autorange="reversed", ticks=""), xaxis=dict(ticks=""), separators=", ")
        ui.plot(fig, height=380, alt="Matriks kappa Cohen antar skenario pada titik dalam FOV.")
        ui.note("Cohen's κ antara prediksi seed 0 pada titik dalam FOV. Model per titik (S0–S2) membentuk "
                "satu kelompok, model berkonteks dan fusi membentuk kelompok lain.")

if vc:
    ag = vc["agreement"]
    st.subheader("Saling melengkapi")
    ui.spec([
        ("Benar di setidaknya satu skenario", ui.pct(ag["frac_any_correct"])),
        ("Benar di semua skenario", ui.pct(ag["frac_all_correct"])),
        ("Salah di semua skenario", ui.pct(ag["frac_none_correct"])),
        ("Model tunggal terbaik (dalam FOV)", f"{ag['best_single']}, mIoU {ui.fmt(ag['single_miou_fov'][ag['best_single']])}"),
        ("Majority vote", f"mIoU {ui.fmt(ag['majority_miou_fov'])}"),
        ("Oracle (selalu memilih skenario yang benar)", f"mIoU {ui.fmt(ag['oracle_miou_fov'])}"),
    ])
    ui.note("Oracle dan majority vote hanya menggambarkan data uji. Keduanya bukan hasil model, karena oracle "
            "melihat label uji. Ensemble yang sah harus memilih bobotnya pada data validasi.")
