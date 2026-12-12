import numpy as np
import plotly.graph_objects as go
import streamlit as st

from lib import data as D
from lib import ui

ui.require_results()

sid = st.selectbox("Skenario", D.IDS, index=D.IDS.index(st.session_state.get("sid", "S3")),
                   format_func=ui.scenario_option, key="sid_select")
st.session_state["sid"] = sid
s = D.BY_ID[sid]
m = D.metrics(sid)
c = ui.color(sid)

st.title(f"{s.sid}: {s.name}")
st.markdown(f'<p class="lede">{s.question}</p>', unsafe_allow_html=True)


def ms(block, scope):
    mean, sd = D.mean_sd(block[scope]["miou"])
    return f'<span class="num">{ui.fmt(mean)} ± {ui.fmt(sd)}</span>'


method = m.get("method", {})
loss = {"ce": "cross-entropy"}.get(method.get("loss"), method.get("loss", "–"))
if method.get("lovasz"):
    loss += " + Lovász"
if m.get("model") == "fusion" and sid == "S6":
    loss = "L_FCM (CE + Lovász + head bantu, distilasi, InfoNCE)"
rows = [
    ("Keluarga", D.FAMILY_LABEL[s.family]),
    ("Masukan", s.inputs),
    ("Loss", loss),
    ("Parameter", f"{m['n_params'] / 1e6:.2f} jt".replace(".", ",") if m.get("n_params") else "– (pohon keputusan)"),
    ("Latensi", f"{ui.fmt(m['latency_ms'], 1)} ms per scan"),
    ("Waktu latih", f"{ui.fmt(m['elapsed_min'], 1)} menit untuk 3 seed"),
    ("mIoU validasi", ms(m["val"], "all") + (" (dalam FOV)" if sid == "S4" else "")),
    ("mIoU uji, 360°", ms(m["test"], "all") + (" (tidak bermakna: S4 hanya memprediksi titik dalam FOV)" if sid == "S4" else "")),
    ("mIoU uji, dalam FOV", ms(m["test"], "fov")),
    ("Pascaproses terpilih", f"{m['post']['chosen']}: 360° {ms(m['post']['test'], 'all')}, dalam FOV {ms(m['post']['test'], 'fov')}"),
]
ui.spec(rows)

tabs = st.tabs(["Per kelas", "Pelatihan", "Jarak dan kebingungan", "XAI", "Gambar notebook"])

with tabs[0]:
    scope_lbl = st.radio("Titik yang dihitung", ["Dalam FOV kamera", "Semua titik (360°)", "Luar FOV kamera"],
                         horizontal=True, key="sk_scope")
    scope = {"Dalam FOV kamera": "fov", "Semua titik (360°)": "all", "Luar FOV kamera": "out"}[scope_lbl]
    res = D.class_iou(sid, scope)
    if res is None:
        st.info("Confusion matrix per frame tidak tersedia untuk skenario ini.")
    else:
        iou, per_seed = res
        share = D.frame_cms(sid, scope)[0].sum((0, 2))
        share = share / max(share.sum(), 1)
        order = [k for k in np.argsort(-np.nan_to_num(iou, nan=-1))]
        names = [D.CLASS_ID[D.CLASSES[k]] for k in order]
        fig = go.Figure(go.Bar(
            x=[iou[k] for k in order], y=names, orientation="h", marker_color=c,
            customdata=[[100 * share[k]] for k in order],
            hovertemplate="%{y}: IoU %{x:.3f}<br>%{customdata[0]:.2f}% titik<extra></extra>"))
        fig.update_layout(xaxis=dict(range=[0, 1], title="IoU, rerata 3 seed"),
                          yaxis=dict(autorange="reversed", ticks=""), separators=", ",
                          title=f"mIoU {ui.fmt(float(np.mean(per_seed)))} ({scope_lbl.lower()})")
        ui.plot(fig, height=460, alt=f"IoU per kelas untuk {sid}, {scope_lbl}.")
        ui.note("Kelas yang tidak muncul pada label di cakupan ini tidak diberi batang. "
                "Arahkan kursor untuk melihat porsi titik setiap kelas.")

with tabs[1]:
    fig = go.Figure()
    key = "val_miou" if m["train"][0]["hist"] and "val_miou" in m["train"][0]["hist"][0] else "val_logloss"
    for run in m["train"]:
        h = run["hist"]
        fig.add_trace(go.Scatter(x=[r["epoch"] for r in h], y=[r[key] for r in h], mode="lines+markers",
                                 name=f"seed {run['seed']}", line=dict(width=2),
                                 marker=dict(size=5)))
    fig.update_layout(xaxis_title="epoch" if key == "val_miou" else "iterasi boosting",
                      yaxis_title="mIoU validasi" if key == "val_miou" else "log-loss validasi",
                      colorway=[c, ui.MUTED, "#A3ABA0"], separators=", ")
    ui.plot(fig, height=380, alt=f"Kurva validasi per seed untuk {sid}.")
    ui.note("Checkpoint yang dipakai adalah epoch dengan mIoU validasi tertinggi per seed.")

with tabs[2]:
    pa = m["post_analysis"]
    a, b = st.columns(2, gap="large")
    with a:
        r = pa["range"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=r["x"] + r["x"][::-1], y=r["hi"] + r["lo"][::-1], fill="toself",
                                 fillcolor="rgba(120,130,120,.18)", line=dict(width=0), hoverinfo="skip",
                                 showlegend=False))
        fig.add_trace(go.Scatter(x=r["x"], y=r["miou"], mode="lines+markers", line=dict(color=c, width=2.5),
                                 showlegend=False, hovertemplate="%{x} m: %{y:.3f}<extra></extra>"))
        fig.update_layout(title="mIoU terhadap jarak", xaxis_title="jarak ke sensor (m, titik tengah bin)",
                          yaxis=dict(title="mIoU", rangemode="tozero"), separators=", ")
        ui.plot(fig, height=340, alt=f"mIoU terhadap jarak untuk {sid} dengan selang kepercayaan.")
        ui.note("Pita abu-abu: selang kepercayaan 95% dari bootstrap frame.")
    with b:
        st.markdown("**Kebingungan terbesar** (porsi titik berlabel kelas kiri yang diprediksi sebagai kelas kanan)")
        tc = pa.get("top_confusions", [])
        st.dataframe(
            {"Label": [D.CLASS_ID.get(t["label"], t["label"]) for t in tc],
             "Diprediksi sebagai": [D.CLASS_ID.get(t["pred"], t["pred"]) for t in tc],
             "Porsi": [t["rate"] for t in tc]},
            hide_index=True, width="stretch",
            column_config={"Porsi": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)})
        fs = pa.get("fov_seq", {})
        if fs:
            st.markdown("**mIoU per bagian data uji**")
            st.dataframe({"Bagian": list(fs), "mIoU": list(fs.values())}, hide_index=True, width="stretch",
                         column_config={"mIoU": st.column_config.NumberColumn(format="%.3f")})

with tabs[3]:
    xai = m["xai"]
    drop = xai["permutation"]["drop"]
    items = sorted(drop.items(), key=lambda kv: -kv[1][0])
    fig = go.Figure(go.Bar(
        x=[v[0] for _, v in items], y=[k for k, _ in items], orientation="h", marker_color=c,
        error_x=dict(type="data", array=[v[1] for _, v in items], color=ui.INK, thickness=1.2),
        hovertemplate="%{y}: turun %{x:.3f}<extra></extra>"))
    fig.update_layout(title="Penurunan mIoU validasi saat satu grup fitur diacak",
                      xaxis_title="penurunan mIoU", yaxis=dict(autorange="reversed", ticks=""), separators=", ")
    ui.plot(fig, height=320, alt=f"Permutation importance per grup fitur untuk {sid}.")
    sh = xai.get("modality_shapley")
    if sh:
        st.markdown(
            f"**Nilai Shapley per modalitas (dalam FOV):** LiDAR φ_L = {ui.fmt(sh['phi_L'])}, "
            f"kamera φ_C = {ui.fmt(sh['phi_C'])}. Model ini lebih banyak bersandar pada LiDAR.")
    gate = xai.get("gate")
    if gate:
        g = sorted(((k, v["mean"]) for k, v in gate.items() if isinstance(v, dict) and "mean" in v),
                   key=lambda kv: -kv[1])
        fig = go.Figure(go.Bar(x=[v for _, v in g], y=[D.CLASS_ID.get(k, k) for k, _ in g], orientation="h",
                               marker_color=c, hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
        fig.add_vline(x=0.5, line=dict(color=ui.INK, dash="dot"))
        fig.update_layout(title="Bobot gerbang per kelas (> 0,5 berarti condong ke LiDAR)",
                          xaxis=dict(range=[0, 1]), yaxis=dict(autorange="reversed", ticks=""), separators=", ")
        ui.plot(fig, height=380, alt="Rerata bobot gerbang LiDAR per kelas.")
    ui.note("Metode atribusi yang gagal uji kesetiaan (deletion/insertion) ditandai di notebook; "
            "lihat tab Gambar notebook bagian 6.")

with tabs[4]:
    figs = D.figures(sid)
    if not figs:
        st.info("Belum ada gambar untuk skenario ini.")
    groups: dict[str, list] = {}
    for p in figs:
        groups.setdefault(p.stem.split("_")[0], []).append(p)
    for sec, paths in groups.items():
        with st.expander(f"Bagian {sec}: {D.SECTION_TITLES.get(sec, '')}", expanded=sec == "8"):
            for p in paths:
                st.image(str(p), caption=p.stem.replace("_", " ", 2).replace("_", " "), width="stretch")
    st.markdown(f"Notebook lengkap: `notebook/{s.folder}.ipynb`")
