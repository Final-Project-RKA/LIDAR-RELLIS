"""Penjelajah hasil RELLIS-3D. Jalankan dari folder webui/:  uv run streamlit run app.py"""

import streamlit as st

st.set_page_config(page_title="RELLIS-3D: LiDAR dan kamera", page_icon=":material/terrain:", layout="wide")

from lib import ui  # noqa: E402  (after set_page_config)

ui.style()

nav = st.navigation(
    [
        st.Page("views/ringkasan.py", title="Ringkasan", icon=":material/flag:", default=True),
        st.Page("views/skenario.py", title="Satu skenario", icon=":material/tune:"),
        st.Page("views/perbandingan.py", title="Perbandingan", icon=":material/compare_arrows:"),
        st.Page("views/frame.py", title="Frame uji", icon=":material/view_carousel:"),
        st.Page("views/label.py", title="Label dan sensor", icon=":material/sensors:"),
        st.Page("views/scan3d.py", title="Penampil scan 3D", icon=":material/3d_rotation:"),
    ],
    position="top",
)
nav.run()
