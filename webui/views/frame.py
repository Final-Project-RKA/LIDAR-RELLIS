import numpy as np
import plotly.graph_objects as go
import streamlit as st

from lib import data as D
from lib import ui

ui.require_results()

st.title("Frame uji")
st.markdown('<p class="lede">375 frame uji, satu kolom per frame. Frame yang sulit bagi satu model biasanya '
            'sulit bagi semua model.</p>', unsafe_allow_html=True)

scope_lbl = st.radio("Titik yang dihitung", ["Dalam FOV kamera", "Semua titik (360°)"], horizontal=True,
                     key="fr_scope")
scope = "fov" if scope_lbl.startswith("Dalam") else "all"
frames = D.test_frames()
M = D.frame_miou(scope)  # (frames, scenarios)
ids = list(D.IDS)
if scope == "all":  # S4 has no meaningful 360° score
    keep = [i for i, sid in enumerate(ids) if sid != "S4"]
    M, ids = M[:, keep], [ids[i] for i in keep]

seqs = [f[0] for f in frames]
fig = go.Figure(go.Heatmap(
    z=M.T, x=list(range(len(frames))), y=[ui.scenario_option(s) for s in ids], zmin=0, zmax=0.8,
    colorscale=[[0, "#F4F6F2"], [0.5, "#8FAF83"], [1, "#2F5B4C"]], colorbar=dict(title="mIoU", thickness=12),
    customdata=np.array([[f"{seqs[i]}/{frames[i][1]:06d}" for i in range(len(frames))]] * len(ids)),
    hovertemplate="frame #%{x} (%{customdata})<br>%{y}: mIoU %{z:.3f}<extra></extra>"))
bounds = [i for i in range(1, len(seqs)) if seqs[i] != seqs[i - 1]]
for b in bounds:
    fig.add_vline(x=b - 0.5, line=dict(color=ui.INK, width=1.5))
for start, end in zip([0] + bounds, bounds + [len(seqs)]):
    fig.add_annotation(x=(start + end - 1) / 2, y=1.02, yref="paper", text=f"sekuens {seqs[start]}",
                       showarrow=False, yanchor="bottom", font=dict(color=ui.MUTED))
fig.update_layout(xaxis=dict(title="frame uji", showgrid=False), yaxis=dict(autorange="reversed", ticks=""),
                  margin=dict(t=48), separators=", ")
ui.plot(fig, height=360, alt="Heatmap mIoU per frame uji untuk tiap skenario, dipisah per sekuens.")

with np.errstate(all="ignore"):
    mean = np.nanmean(M, 1)
order = np.argsort(np.nan_to_num(mean, nan=9))
st.subheader("Pilih satu frame")
c1, c2 = st.columns([2, 1])
with c1:
    default = int(st.session_state.get("frame", int(order[0])))
    i = st.number_input("Nomor frame uji (0–374)", 0, len(frames) - 1, default, key="fr_idx")
with c2:
    st.markdown("**Frame tersulit** (rerata semua skenario)")
    st.markdown(", ".join(f"#{k} ({ui.fmt(mean[k], 2)})" for k in order[:6]))
st.session_state["frame"] = int(i)

a, b = st.columns([3, 2], gap="large")
with a:
    vals = M[i]
    fig = go.Figure(go.Bar(
        x=vals, y=[ui.scenario_option(s) for s in ids], orientation="h",
        marker_color=[ui.color(s) for s in ids], hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    fig.update_layout(title=f"mIoU di {D.frame_label(i)}", xaxis=dict(range=[0, 1], title="mIoU"),
                      yaxis=dict(autorange="reversed", ticks=""), separators=", ")
    ui.plot(fig, height=360, alt=f"mIoU tiap skenario pada frame {i}.")
with b:
    share = D.frame_class_share(scope)[i]
    present = [k for k in np.argsort(-share) if share[k] > 0]
    fig = go.Figure()
    for k in present:
        fig.add_trace(go.Bar(x=[100 * share[k]], y=["kelas"], orientation="h", name=D.CLASS_ID[D.CLASSES[k]],
                             marker=dict(color=D.CLASS_COLORS[k], line=dict(color="#FFFFFF", width=0.5)),
                             hovertemplate=f"{D.CLASS_ID[D.CLASSES[k]]}: %{{x:.1f}}%<extra></extra>"))
    fig.update_layout(barmode="stack", title="Komposisi kelas pada frame ini", showlegend=False,
                      xaxis=dict(range=[0, 100], title="% titik berlabel"), yaxis=dict(visible=False))
    ui.plot(fig, height=170, alt=f"Komposisi kelas pada frame {i}.")
    ui.class_legend(present)
    if st.button("Buka frame ini di penampil 3D", type="primary"):
        st.switch_page("views/scan3d.py")
