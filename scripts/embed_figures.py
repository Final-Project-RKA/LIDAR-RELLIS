"""Embed the saved figures into executed notebooks whose figure outputs are only "<Figure size ...>" text.

The notebooks were executed with MPLBACKEND=Agg, under which IPython's display(fig) has no PNG formatter,
so every figure output is a text placeholder; the figures themselves were written to
output/<NN_name>/figures/<name>.png by the same cells. This script maps placeholders to those files and
embeds a downscaled copy (the full-resolution PNG stays in output/).

Mapping, per notebook: a placeholder whose cell source quotes exactly one figure stem (e.g. VIEW["1_2_input_view"],
save(fig, "c1_overview")) gets that file; the remaining placeholders get the remaining files in natural sort order
(stages number their figures in notebook order: 2_1 train, 3_1 evaluate, ..., 8_1 ... 8_8). The number of
placeholders must equal the number of files, otherwise the notebook is left untouched.

    python scripts/embed_figures.py [--dry-run] notebook/05_s0_gbdt.ipynb ...
"""

from __future__ import annotations

import base64
import io
import json
import re
import sys
from pathlib import Path

import nbformat as nbf
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MAX_W = 1600
JPEG_OVER = 450_000  # bytes; photo-heavy panels are re-encoded as JPEG above this


def _nat(s):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def _is_placeholder(o):
    d = o.get("data", {})
    return o.get("output_type") == "display_data" and set(d) == {"text/plain"} and str(d["text/plain"]).startswith("<Figure")


def _encode(path: Path):
    im = Image.open(path)
    im.load()
    if im.mode in ("RGBA", "LA", "P"):
        bg = Image.new("RGB", im.size, "white")
        bg.paste(im.convert("RGBA"), mask=im.convert("RGBA").split()[-1])
        im = bg
    if im.width > MAX_W:
        im = im.resize((MAX_W, round(im.height * MAX_W / im.width)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "PNG", optimize=True)
    mime = "image/png"
    if buf.tell() > JPEG_OVER:
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=88, optimize=True)
        mime = "image/jpeg"
    return mime, base64.b64encode(buf.getvalue()).decode(), im.size


def out_dir_of(nb_path: Path) -> Path:
    name = nb_path.stem
    scn = {s["nb"]: s["out"] for s in json.loads((ROOT / "notebook/scenarios.json").read_text())}
    return ROOT / "output" / scn.get(name, name)


def embed(nb_path: Path, dry=False):
    nb = nbf.read(nb_path, 4)
    figdir = out_dir_of(nb_path) / "figures"
    files = {p.stem: p for p in figdir.glob("*.png")}
    slots = [(c, k) for c in nb.cells if c.cell_type == "code" for k, o in enumerate(c.get("outputs", [])) if _is_placeholder(o)]
    if len(slots) != len(files):
        print(f"SKIP {nb_path.name}: {len(slots)} placeholders vs {len(files)} figures in {figdir.relative_to(ROOT)}")
        return False
    assign, used = {}, set()
    for j, (c, _) in enumerate(slots):
        named = [s for s in set(re.findall(r"[\"']([0-9A-Za-z_]+)[\"']", c.source)) if s in files]
        if len(named) == 1 and named[0] not in used:
            assign[j] = named[0]
            used.add(named[0])
    rest = iter(sorted((s for s in files if s not in used), key=_nat))
    for j in range(len(slots)):
        if j not in assign:
            assign[j] = next(rest)
    order = [assign[j] for j in range(len(slots))]
    by_order = [assign[j] for j in range(len(slots)) if assign[j] not in used]
    if by_order != sorted(by_order, key=_nat):
        print(f"WARN {nb_path.name}: order-assigned figures not in natural order: {by_order}")
    total = 0
    for j, (c, k) in enumerate(slots):
        mime, b64, (w, h) = _encode(files[assign[j]])
        total += len(b64)
        o = c.outputs[k]
        o["data"] = {mime: b64, "text/plain": f"<{assign[j]}.png {w}x{h}>"}
        o["metadata"] = {}
    print(f"{'DRY ' if dry else ''}{nb_path.name}: {len(slots)} figures embedded ({total / 1e6:.1f} MB): {', '.join(order)}")
    if not dry:
        nbf.validate(nb)
        nbf.write(nb, nb_path)
    return True


if __name__ == "__main__":
    args = sys.argv[1:]
    dry = "--dry-run" in args
    for a in [a for a in args if a != "--dry-run"]:
        embed(Path(a), dry)
