"""Recompute temperature scaling / ECE for finished scenarios with the corrected fit.

The original postprocess fitted T on raw val probabilities and applied it to the
post-processed (kNN / TTA) test probabilities, which over-softens them. This reloads
the saved seed-0 model, rebuilds the chosen post-processing on val and test, fits T on
the post-processed val probabilities inside the evaluation scope, and writes the result
to metrics.json under post.calibration_fixed. mIoU is unaffected (T does not change argmax).

Usage: python scripts/recalibrate.py 05_s0_gbdt 06_s1_mlp_lidar ...
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.harness import evaluate as E  # noqa: E402
from src.harness.stages import Scenario, _jsonable  # noqa: E402

TTA = ((0.0, False), (np.pi / 2, False), (np.pi, False), (3 * np.pi / 2, False), (0.0, True))


def load_model(S, seed=0):
    d = S.out / "models"
    if S.cfg["model"] == "gbdt":
        m = xgb.XGBClassifier()
        m.load_model(str(d / f"seed{seed}.json"))
        return m
    m = S.runner.build().to(S.runner.dev)
    m.load_state_dict(torch.load(d / f"seed{seed}.pt", map_location=S.runner.dev))
    return m


def chosen_probs(S, model, split, chosen):
    tta = TTA if chosen.startswith("TTA") else ((0.0, False),)
    p = S.runner.predict(model, split, tta=tta)[0]
    if "kNN" in chosen:
        k = int(chosen.split("kNN-")[1])
        q = E.knn_vote(S.data[split], p, k=k)
        if S.cfg.get("camera_only"):
            q[~S.data[split].fov] = p[~S.data[split].fov]
        p = q
    return p


def run(name):
    out = ROOT / "output" / name
    cfg = json.loads((out / "config.json").read_text())
    cfg["root"] = str(ROOT)
    met = json.loads((out / "metrics.json").read_text())  # read BEFORE Scenario: prepare() dumps self.res
    if "post" not in met:
        raise RuntimeError(f"{name}: metrics.json has no 'post' section; refusing to continue")
    S = Scenario(cfg, log=print)
    S.dump = lambda: None  # never overwrite the finished metrics.json during setup
    S.prepare()
    chosen = met["post"]["chosen"]
    model = load_model(S)
    pv = chosen_probs(S, model, "val", chosen)
    pt = chosen_probs(S, model, "test", chosen)
    sv, st = S.data["val"], S.data["test"]
    m_v = sv.fov if S.scope == "fov" else np.ones(len(sv.y), bool)
    m_t = st.fov if S.scope == "fov" else np.ones(len(st.y), bool)
    T = E.fit_temperature(pv[m_v], sv.y[m_v])
    e0, rel0 = E.ece(pt[m_t], st.y[m_t])
    e1, rel1 = E.ece(E.apply_temperature(pt, T)[m_t], st.y[m_t])
    met["post"]["calibration_fixed"] = dict(seed=0, chosen=chosen, scope=S.scope, temperature=T,
                                            ece_before=e0, ece_after=e1, reliability_before=rel0,
                                            reliability_after=rel1)
    met["post"]["calibration_note"] = ("post.temperature/ece_after were fitted on raw val probs and applied to "
                                       "post-processed test probs (bug); use post.calibration_fixed")
    (out / "metrics.json").write_text(json.dumps(_jsonable(met), indent=2))
    print(f"{name}: chosen={chosen} T={T:.3f} ECE {e0:.4f} -> {e1:.4f}", flush=True)


if __name__ == "__main__":
    for n in sys.argv[1:]:
        run(n)
        torch.cuda.empty_cache()
