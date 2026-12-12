"""Add section 8 (src/harness/viz.py) to the already executed scenario notebooks without re-running them.

    python scripts/splice_viz.py build OUT_DIR      # write viz_<nb>.ipynb: setup cells + section 8
    python scripts/splice_viz.py splice EXEC_DIR    # insert the executed section 8 cells (with outputs)
                                                    # into notebook/<nb>.ipynb before "Kesimpulan"

The setup cells (the notebook's own Import and CFG cells plus a prepare() that keeps metrics.json) are
only used to rebuild `S` in a fresh kernel; they are not spliced back, because the full notebook
already defines `S` at that point.
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).parent))
from build_scenarios import SCENARIOS  # noqa: E402
from viz_section import setup_cells, viz_cells  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def build(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    for sc in SCENARIOS:
        full = nbf.read(ROOT / "notebook" / f"{sc['nb']}.ipynb", 4)
        nb = nbf.v4.new_notebook()
        nb.metadata = full.metadata
        for i, (kind, src) in enumerate(setup_cells(full.cells) + viz_cells(sc), 1):
            c = nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src)
            c.id = f"{sc['id'].lower()}-vz{i:02d}"
            nb.cells.append(c)
        p = out_dir / f"viz_{sc['nb']}.ipynb"
        nbf.write(nb, p)
        print(p)


def splice(exec_dir: Path):
    for sc in SCENARIOS:
        src = exec_dir / f"viz_{sc['nb']}.ipynb"
        if not src.exists():
            print("missing", src)
            continue
        ex = nbf.read(src, 4)
        n_setup = 3
        new = ex.cells[n_setup:]
        errs = sum(1 for c in new if c.cell_type == "code" for o in c.get("outputs", []) if o.get("output_type") == "error")
        dst = ROOT / "notebook" / f"{sc['nb']}.ipynb"
        nb = nbf.read(dst, 4)
        sid = sc["id"].lower()
        nb.cells = [c for c in nb.cells if not c.get("id", "").startswith(f"{sid}-v8")]  # idempotent
        k = next(i for i, c in enumerate(nb.cells) if c.cell_type == "markdown" and "# Kesimpulan" in c.source)
        n_exec = max([c.get("execution_count") or 0 for c in nb.cells if c.cell_type == "code"] + [0])
        for j, c in enumerate(new, 1):
            c.id = f"{sid}-v8{j:02d}"
            if c.cell_type == "code":
                n_exec += 1
                c.execution_count = n_exec
                for o in c.get("outputs", []):
                    if "execution_count" in o:
                        o["execution_count"] = n_exec
        nb.cells[k:k] = new
        nbf.validate(nb)
        nbf.write(nb, dst)
        print(f"{dst.relative_to(ROOT)}: +{len(new)} cells, errors in section 8: {errs}")


if __name__ == "__main__":
    mode, d = sys.argv[1], Path(sys.argv[2])
    {"build": build, "splice": splice}[mode](d)
