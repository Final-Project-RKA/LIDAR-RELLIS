"""Visual system: palette, Plotly template, and a few layout helpers.

Colour carries one meaning across every page: the sensor family of a scenario.
  per-point models (S0-S2)        gravel  #737A72
  LiDAR with spatial context (S3, S7)  moss    #4E7A3B
  camera only (S4)                puddle  #2D6A85
  LiDAR + camera fusion (S5, S6)  mud     #96661A
Class colours (grass, mud, ...) are RELLIS-3D's own map and appear only where points are drawn.
"""

from __future__ import annotations

import html

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from lib import data as D

INK = "#1F2D2A"
MUTED = "#56635E"
RULE = "#CBD3C8"
BG = "#EEF1EC"
SURFACE = "#E3E8E0"
NIGHT = "#1B2427"  # 3D scan background, the one dark surface

FAMILY_COLOR = {"titik": "#737A72", "konteks": "#4E7A3B", "kamera": "#2D6A85", "fusi": "#96661A"}

FONT = "Barlow, system-ui, sans-serif"
FONT_COND = "'Barlow Condensed', Barlow, system-ui, sans-serif"


def color(sid: str) -> str:
    return FAMILY_COLOR[D.BY_ID[sid].family]


def _template() -> go.layout.Template:
    t = go.layout.Template()
    t.layout = go.Layout(
        font=dict(family=FONT, size=14, color=INK),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        colorway=list(FAMILY_COLOR.values()),
        margin=dict(l=8, r=8, t=36, b=8),
        xaxis=dict(gridcolor=RULE, zerolinecolor=RULE, linecolor=RULE, ticks="outside", tickcolor=RULE,
                   automargin=True),
        yaxis=dict(gridcolor=RULE, zerolinecolor=RULE, linecolor=RULE, ticks="outside", tickcolor=RULE,
                   automargin=True),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(font=dict(family=FONT, color=INK), bgcolor="#FFFFFF", bordercolor=RULE),
        title=dict(font=dict(family=FONT_COND, size=18, color=INK), x=0, xanchor="left"),
    )
    return t


pio.templates["rellis"] = _template()
pio.templates.default = "rellis"

_CSS = """
<style>
:root { --ink: %(ink)s; --muted: %(muted)s; --rule: %(rule)s; }
.block-container { padding-top: 2.2rem; max-width: 1280px; }
.hero { font-family: %(cond)s; font-weight: 600; font-size: clamp(2.2rem, 4.6vw, 3.6rem);
        line-height: 1.02; letter-spacing: -0.01em; color: var(--ink); max-width: 18ch; margin: 0 0 .9rem; }
.lede { font-size: 1.12rem; line-height: 1.55; color: var(--muted); max-width: 62ch; margin: 0 0 1.4rem; }
.prose { max-width: 68ch; line-height: 1.6; }
.prose p { margin: 0 0 .8rem; }
.finding { border-left: 3px solid var(--fc, var(--rule)); padding: .15rem 0 .15rem .9rem; margin: 0 0 1.2rem; max-width: 60ch; }
.finding h4 { font-family: %(cond)s; font-weight: 600; font-size: 1.25rem; margin: 0 0 .25rem; color: var(--ink); padding: 0; }
.finding p { margin: 0; line-height: 1.5; color: %(ink)s; }
.spec { display: grid; grid-template-columns: max-content 1fr; gap: .3rem 1.4rem; margin: .4rem 0 1.2rem; }
.spec dt { color: var(--muted); }
.spec dd { margin: 0; font-variant-numeric: tabular-nums; }
.num { font-variant-numeric: tabular-nums; }
.note { color: var(--muted); font-size: .92rem; max-width: 70ch; }
.legend-row { display: flex; flex-wrap: wrap; gap: .4rem 1.1rem; margin: .2rem 0 .8rem; font-size: .92rem; }
.legend-row span { display: inline-flex; align-items: center; gap: .4rem; }
.legend-row i { width: .8rem; height: .8rem; border-radius: 2px; display: inline-block; }
</style>
""" % dict(ink=INK, muted=MUTED, rule=RULE, cond=FONT_COND)


def style() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def hero(title: str, lede: str | None = None) -> None:
    out = f'<div class="hero" role="heading" aria-level="1">{html.escape(title)}</div>'
    if lede:
        out += f'<p class="lede">{lede}</p>'
    st.markdown(out, unsafe_allow_html=True)


def finding(title: str, body: str, sid_color: str | None = None) -> None:
    fc = f' style="--fc:{sid_color}"' if sid_color else ""
    st.markdown(f'<div class="finding"{fc}><h4>{html.escape(title)}</h4><p>{body}</p></div>',
                unsafe_allow_html=True)


def spec(rows: list[tuple[str, str]]) -> None:
    items = "".join(f"<dt>{html.escape(k)}</dt><dd>{v}</dd>" for k, v in rows)
    st.markdown(f'<dl class="spec">{items}</dl>', unsafe_allow_html=True)


def note(text: str) -> None:
    st.markdown(f'<p class="note">{text}</p>', unsafe_allow_html=True)


def family_legend() -> None:
    items = "".join(f'<span><i style="background:{FAMILY_COLOR[f]}"></i>{html.escape(lbl)}</span>'
                    for f, lbl in D.FAMILY_LABEL.items())
    st.markdown(f'<div class="legend-row">{items}</div>', unsafe_allow_html=True)


def class_legend(ids) -> None:
    items = "".join(f'<span><i style="background:{D.CLASS_COLORS[k]};outline:1px solid {RULE}"></i>'
                    f'{html.escape(D.CLASS_ID[D.CLASSES[k]])}</span>' for k in ids)
    st.markdown(f'<div class="legend-row">{items}</div>', unsafe_allow_html=True)


def fmt(x: float, nd: int = 3) -> str:
    """Indonesian decimal comma."""
    if x is None or x != x:
        return "–"
    return f"{x:.{nd}f}".replace(".", ",")


def count(n: int) -> str:
    """Thousands with a dot, as in Indonesian."""
    return f"{int(n):,}".replace(",", ".")


def pct(x: float, nd: int = 1) -> str:
    return fmt(100 * x, nd) + "%"


def scenario_option(sid: str) -> str:
    s = D.BY_ID[sid]
    return f"{s.sid}: {s.name}"


def require_results() -> None:
    if not D.available():
        st.error(f"Hasil eksperimen tidak ditemukan di `{D.OUTPUT}`. Jalankan notebook 05–13 terlebih dahulu, "
                 "atau set variabel lingkungan `RELLIS_OUTPUT` ke folder output yang berisi hasilnya.")
        st.stop()


def plot(fig: go.Figure, alt: str, height: int | None = None, key: str | None = None) -> None:
    if height:
        fig.update_layout(height=height)
    st.plotly_chart(fig, theme=None, key=key, alt=alt,
                    config={"displaylogo": False, "modeBarButtonsToRemove": ["select2d", "lasso2d"]})
