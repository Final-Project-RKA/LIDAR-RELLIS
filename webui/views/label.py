import plotly.graph_objects as go
import streamlit as st

from lib import data as D
from lib import ui

ui.require_results()

st.title("Label dan sensor")
st.markdown('<p class="lede">Di dalam FOV kamera, setiap titik LiDAR punya dua label: label LiDAR-nya sendiri dan '
            'label piksel kamera tempat titik itu jatuh. Halaman ini menunjukkan seberapa sering keduanya sepakat, '
            'dan apa yang dilakukan model saat keduanya berbeda.</p>', unsafe_allow_html=True)

cal = D.viz("S3").get("calibration")
if not cal:
    st.info("Hasil bagian 8 (viz.json) belum ada. Jalankan bagian 8 di notebook skenario terlebih dahulu.")
    st.stop()

a, b = st.columns(2, gap="large")
with a:
    st.subheader("Kesepakatan terhadap jarak")
    bd = cal["by_depth"]
    x = [f"{int(r['lo'])}–{int(r['hi'])} m" if r["hi"] < 1e3 else f"> {int(r['lo'])} m" for r in bd]
    y = [r["agree"] for r in bd]
    lo = [r["agree"] - r["ci"][0] for r in bd]
    hi = [r["ci"][1] - r["agree"] for r in bd]
    fig = go.Figure(go.Scatter(
        x=x, y=y, mode="lines+markers", line=dict(color=ui.INK, width=2), marker=dict(size=9),
        error_y=dict(type="data", symmetric=False, array=hi, arrayminus=lo, color=ui.INK, thickness=1.5),
        customdata=[r["n"] for r in bd], hovertemplate="%{x}: %{y:.1%} (n = %{customdata:,})<extra></extra>"))
    fig.update_layout(yaxis=dict(range=[0.5, 1], tickformat=".0%", title="titik dengan label sama"),
                      xaxis_title="jarak titik ke kamera", separators=", ")
    ui.plot(fig, height=360, alt="Kesepakatan label LiDAR dan kamera turun seiring jarak.")
    ui.note(f"Keseluruhan: {ui.pct(cal['overall_agreement'])} dari {ui.count(cal['n_points'])} titik uji dalam FOV. "
            "Selang: CI 95% dari bootstrap frame.")
with b:
    st.subheader("Kesepakatan per kelas LiDAR")
    pc = sorted(cal["per_class"].items(), key=lambda kv: kv[1])
    fig = go.Figure(go.Bar(
        x=[v for _, v in pc], y=[D.CLASS_ID[k] for k, _ in pc], orientation="h",
        marker_color=[ui.FAMILY_COLOR["fusi"] if v < 0.4 else ui.MUTED for _, v in pc],
        hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
    fig.add_vline(x=0.4, line=dict(color=ui.INK, dash="dot"))
    fig.update_layout(xaxis=dict(range=[0, 1], tickformat=".0%", title="titik dengan label sama"),
                      yaxis=dict(ticks=""), separators=", ")
    ui.plot(fig, height=360, alt="Kesepakatan label per kelas; batang coklat di bawah 40%.")
    ui.note("Batang coklat: kesepakatan di bawah 40%. Untuk kelas-kelas ini, label LiDAR sendiri meragukan.")

st.subheader("Saat label berbeda, model mengikuti siapa?")
sid = st.selectbox("Skenario", D.IDS, index=D.IDS.index("S5"), format_func=ui.scenario_option, key="lb_sid")
ln = D.viz(sid).get("label_noise")
if ln:
    items = sorted(ln["per_class"].items(), key=lambda kv: -kv[1]["follows_camera"])
    names = [D.CLASS_ID[k] for k, _ in items]
    fig = go.Figure()
    for key, lbl, col in [("follows_lidar", "label LiDAR", ui.FAMILY_COLOR["konteks"]),
                          ("follows_camera", "label kamera", ui.FAMILY_COLOR["kamera"]),
                          ("other", "kelas lain", "#B8C0B4")]:
        fig.add_trace(go.Bar(x=[v[key] for _, v in items], y=names, orientation="h", name=lbl,
                             marker_color=col, customdata=[v["n"] for _, v in items],
                             hovertemplate="%{y}: %{x:.1%} " + lbl + " (n = %{customdata})<extra></extra>"))
    fig.update_layout(barmode="stack", xaxis=dict(range=[0, 1], tickformat=".0%"), legend=dict(traceorder="normal"),
                      yaxis=dict(autorange="reversed", ticks=""), separators=", ")
    ui.plot(fig, height=380, alt=f"Pada titik yang labelnya berbeda, porsi prediksi {sid} yang mengikuti label "
                                 "LiDAR, label kamera, atau kelas lain.")
    o = ln["overall"]
    ui.note(f"Keseluruhan untuk {sid}: {ui.pct(o['follows_lidar'], 0)} mengikuti label LiDAR, "
            f"{ui.pct(o['follows_camera'], 0)} mengikuti label kamera, dari {ui.count(o['n'])} titik yang labelnya berbeda. "
            f"Di titik yang labelnya sepakat, akurasinya {ui.pct(ln['acc_where_labels_agree'])}.")

st.subheader("Galat di batas kelas")
c, d = st.columns(2, gap="large")
vc = D.viz_compare()
with c:
    if vc:
        st.markdown("**mIoU di batas kelas (kosong) vs di dalam objek (terisi)**")
        sm = vc["summary"]
        fig = go.Figure()
        for s in D.SCENARIOS:
            r = sm.get(s.sid)
            if not r:
                continue
            lab = ui.scenario_option(s.sid)
            fig.add_trace(go.Scatter(x=[r["miou_boundary"], r["miou_interior"]], y=[lab, lab], mode="lines",
                                     line=dict(color=ui.color(s.sid), width=3), showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=[r["miou_boundary"]], y=[lab], mode="markers", showlegend=False,
                                     marker=dict(size=11, color="#FFFFFF", line=dict(color=ui.color(s.sid), width=2.5)),
                                     hovertemplate=f"{s.sid} di batas: %{{x:.3f}}<extra></extra>"))
            fig.add_trace(go.Scatter(x=[r["miou_interior"]], y=[lab], mode="markers", showlegend=False,
                                     marker=dict(size=11, color=ui.color(s.sid)),
                                     hovertemplate=f"{s.sid} di dalam objek: %{{x:.3f}}<extra></extra>"))
        fig.update_layout(xaxis_title="mIoU",
                          yaxis=dict(autorange="reversed", ticks="", showgrid=False), separators=", ")
        ui.plot(fig, height=380, alt="mIoU titik di batas kelas sekitar setengah dari mIoU di dalam objek.")
        ui.note("Titik batas: berjarak kurang dari 0,2 m dari titik berkelas lain (seed 0).")
with d:
    st.markdown("**Akurasi terhadap jarak ke titik berkelas lain**")
    fig = go.Figure()
    for s in D.SCENARIOS:
        bdist = D.viz(s.sid).get("boundary", {}).get("by_distance")
        if not bdist:
            continue
        xs = [f"{ui.fmt(r['lo'], 1)}–{ui.fmt(r['hi'], 1)}" if r["hi"] < 10 else f"> {ui.fmt(r['lo'], 1)}"
              for r in bdist]
        fig.add_trace(go.Scatter(x=xs, y=[r["acc"] for r in bdist], mode="lines+markers", name=s.sid,
                                 line=dict(color=ui.color(s.sid), width=2), marker=dict(size=6),
                                 hovertemplate=f"{s.sid}: %{{x}} m, akurasi %{{y:.1%}}<extra></extra>"))
    fig.update_layout(xaxis=dict(title="jarak ke titik berkelas lain (m)", type="category"), yaxis=dict(tickformat=".0%", title="akurasi"),
                      separators=", ")
    ui.plot(fig, height=380, alt="Akurasi naik seiring titik menjauh dari batas kelas, untuk semua skenario.")

st.subheader("Gambar bagian 8")
sid8 = st.selectbox("Skenario untuk gambar", D.IDS, index=D.IDS.index("S3"), format_func=ui.scenario_option,
                    key="lb_fig_sid")
for p in [p for p in D.figures(sid8) if p.stem.startswith("8_")]:
    st.image(str(p), caption=p.stem, width="stretch")
