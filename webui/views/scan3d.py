import numpy as np
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from lib import data as D
from lib import ui

ui.require_results()

st.title("Penampil scan 3D")

if not D.points_ready():
    st.markdown(
        '<p class="lede">Penampil ini membutuhkan koordinat titik uji, yang hanya ada di <i>cache</i> eksperimen '
        "di molab. Ekspor sekali, lalu salin hasilnya ke sini.</p>", unsafe_allow_html=True)
    st.markdown("**1. Di molab, dari root repositori:**")
    st.code("python webui/export/export_points.py", language="bash")
    st.markdown("**2. Salin folder hasil ekspor ke mesin ini:**")
    st.code(f"webui/data/points/   →   {D.POINTS}", language="text")
    st.markdown("**3. Muat ulang halaman ini.**")
    ui.note("Ekspor berisi xyz, label, penanda FOV, dan citra kamera untuk 375 frame uji (sekitar 70 MB). "
            "Prediksi setiap skenario sudah ada di <code>output/*/preds/test_pred_s0.npy</code>, jadi tidak perlu "
            "diekspor ulang.")
    st.stop()

P = D.points()
frames = D.test_frames()
n_frames = len(P["ptr"]) - 1
if n_frames != len(frames):
    st.error(f"Ekspor berisi {n_frames} frame, sedangkan daftar frame uji berisi {len(frames)}. "
             "Ekspor ulang dari cache yang sama dengan hasil eksperimen.")
    st.stop()

ctl, view = st.columns([1, 3], gap="large")
with ctl:
    i = st.number_input("Nomor frame uji (0–374)", 0, n_frames - 1, int(st.session_state.get("frame", 19)),
                        key="sc_frame")
    st.session_state["frame"] = int(i)
    st.caption(D.frame_label(int(i)))
    mode = st.radio("Warnai titik dengan", ["Label LiDAR", "Prediksi model", "Benar atau salah",
                                            "Label kamera vs LiDAR"], key="sc_mode")
    sid = st.selectbox("Model", D.IDS, index=D.IDS.index(st.session_state.get("sid", "S3")),
                       format_func=ui.scenario_option, key="sc_sid",
                       disabled=mode in ("Label LiDAR", "Label kamera vs LiDAR"))
    persp = st.radio("Sudut pandang", ["3D", "Dari atas"], horizontal=True, key="sc_view")
    max_pts = st.slider("Titik maksimum", 5_000, 60_000, 25_000, 5_000, key="sc_max",
                        help="Titik diambil acak (tetap untuk tiap frame) agar browser tetap ringan.")

sl = slice(int(P["ptr"][i]), int(P["ptr"][i + 1]))
xyz = P["xyz"][sl].astype(np.float32)
y = P["y"][sl].astype(int)
fov = P["fov"][sl]
pix = P["pix"][sl].astype(int)
uv = P["uv"][sl]
pred_all = D.predictions(sid)
pred = None if pred_all is None else np.asarray(pred_all[sl]).astype(int)

DIM, HOT, OFF = "#55635F", "#F0A43A", "#2E3A3D"
cls_colors = np.array(D.CLASS_COLORS)
names = np.array([D.CLASS_ID[c] for c in D.CLASSES])
valid_pred = fov if sid == "S4" else np.ones(len(y), bool)  # S4 only predicts in-FOV points

if mode == "Label LiDAR":
    colors, hover = cls_colors[y], names[y]
    legend = np.unique(y)
elif pred is None:
    st.warning(f"Prediksi {sid} (test_pred_s0.npy) tidak ditemukan.")
    st.stop()
elif mode == "Prediksi model":
    colors = np.where(valid_pred, cls_colors[pred], OFF)
    hover = np.where(valid_pred, np.char.add("prediksi: ", names[pred]), "tidak diprediksi")
    legend = np.unique(pred[valid_pred])
elif mode == "Benar atau salah":
    ok = pred == y
    colors = np.where(~valid_pred, OFF, np.where(ok, DIM, HOT))
    hover = np.where(ok, "benar: ", "salah: ")
    hover = np.char.add(np.char.add(hover, names[y]), np.where(ok, "", np.char.add(" → ", names[pred])))
    legend = None
else:
    has = pix >= 0
    same = has & (pix == y)
    colors = np.where(~has, OFF, np.where(same, DIM, HOT))
    hover = np.where(~has, "tanpa label kamera",
                     np.char.add(np.char.add("LiDAR: ", names[y]),
                                 np.char.add(", kamera: ", names[np.clip(pix, 0, 13)])))
    legend = None

rng = np.random.default_rng(int(i))
idx = np.arange(len(y)) if len(y) <= max_pts else np.sort(rng.choice(len(y), max_pts, replace=False))

with view:
    if persp == "3D":
        fig = go.Figure(go.Scatter3d(
            x=xyz[idx, 0], y=xyz[idx, 1], z=xyz[idx, 2], mode="markers",
            marker=dict(size=1.8, color=colors[idx], opacity=0.95), text=hover[idx],
            hovertemplate="%{text}<br>x %{x:.1f}, y %{y:.1f}, z %{z:.1f} m<extra></extra>"))
        fig.update_layout(
            paper_bgcolor=ui.NIGHT, margin=dict(l=0, r=0, t=0, b=0), height=620,
            scene=dict(bgcolor=ui.NIGHT, aspectmode="data", xaxis=dict(visible=False), yaxis=dict(visible=False),
                       zaxis=dict(visible=False), camera=dict(eye=dict(x=-0.9, y=0, z=0.55),
                                                              up=dict(x=0, y=0, z=1))))
    else:
        fig = go.Figure(go.Scattergl(
            x=xyz[idx, 0], y=xyz[idx, 1], mode="markers", marker=dict(size=3, color=colors[idx]),
            text=hover[idx], hovertemplate="%{text}<br>x %{x:.1f}, y %{y:.1f} m<extra></extra>"))
        fig.update_layout(
            paper_bgcolor=ui.NIGHT, plot_bgcolor=ui.NIGHT, height=620, margin=dict(l=0, r=0, t=0, b=0),
            xaxis=dict(visible=False), yaxis=dict(visible=False, scaleanchor="x", scaleratio=1))
    ui.plot(fig, alt=f"Awan titik frame uji {i}, diwarnai menurut {mode.lower()}.", key="scan_plot")
    if legend is not None:
        ui.class_legend([int(k) for k in legend])
    elif mode == "Benar atau salah":
        st.markdown(f'<div class="legend-row"><span><i style="background:{DIM}"></i>benar</span>'
                    f'<span><i style="background:{HOT}"></i>salah</span>'
                    + (f'<span><i style="background:{OFF}"></i>tidak diprediksi (luar FOV)</span>' if sid == "S4" else "")
                    + "</div>", unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="legend-row"><span><i style="background:{DIM}"></i>label sama</span>'
                    f'<span><i style="background:{HOT}"></i>label berbeda</span>'
                    f'<span><i style="background:{OFF}"></i>di luar FOV kamera</span></div>',
                    unsafe_allow_html=True)
    ui.note(f"Menampilkan {ui.count(len(idx))} dari {ui.count(len(y))} titik. "
            "Seret untuk memutar, gulir untuk memperbesar.")

st.subheader("Dari sudut pandang kamera")
img_path = D.camera_image(int(i))
a, b = st.columns([3, 2], gap="large")
with a:
    if img_path is None:
        st.info("Citra kamera untuk frame ini tidak ikut diekspor (ekspor dijalankan dengan --no-images).")
    else:
        img = np.asarray(Image.open(img_path))
        m = fov & (uv[:, 0] >= 0)
        fig = go.Figure(go.Image(z=img, hoverinfo="skip"))
        fig.add_trace(go.Scattergl(x=uv[m, 0], y=uv[m, 1], mode="markers",
                                   marker=dict(size=3, color=colors[m], line=dict(width=0)),
                                   text=hover[m], hovertemplate="%{text}<extra></extra>"))
        fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), height=int(P["img_h"]) * 560 // int(P["img_w"]),
                          xaxis=dict(visible=False, range=[0, int(P["img_w"])]),
                          yaxis=dict(visible=False, range=[int(P["img_h"]), 0], scaleanchor="x"),
                          showlegend=False)
        ui.plot(fig, alt=f"Citra kamera frame {i} dengan titik LiDAR yang diproyeksikan.", key="cam_plot")
with b:
    acc = []
    for s in D.SCENARIOS:
        p = D.predictions(s.sid)
        if p is None:
            continue
        p = np.asarray(p[sl]).astype(int)
        acc.append((s.sid, float((p[fov] == y[fov]).mean()) if fov.any() else np.nan))
    fig = go.Figure(go.Bar(
        x=[r[1] for r in acc], y=[ui.scenario_option(r[0]) for r in acc], orientation="h",
        marker_color=[ui.color(r[0]) for r in acc], hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
    fig.update_layout(title="Akurasi titik dalam FOV pada frame ini (seed 0)",
                      xaxis=dict(range=[0, 1], tickformat=".0%"), yaxis=dict(autorange="reversed", ticks=""),
                      separators=", ")
    ui.plot(fig, height=340, alt=f"Akurasi tiap skenario pada titik dalam FOV di frame {i}.")
    ui.note("Akurasi per titik, bukan mIoU: di satu frame banyak kelas hanya punya sedikit titik.")
