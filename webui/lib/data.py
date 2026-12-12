"""Read-only access to the experiment results.

The web UI never writes into the experiment folders. It reads:
  output/<NN_name>/metrics.json, viz.json, figures/*.png, preds/*.npy   (written by notebooks 05-13)
  output/01_data/selected_frames.txt                                     (test frame order)
  webui/data/points/                                                     (optional 3D export, see export/)

Set RELLIS_OUTPUT to point at another copy of output/.
"""

from __future__ import annotations

import json
import os
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import streamlit as st

WEBUI = Path(__file__).resolve().parents[1]
REPO = WEBUI.parent
OUTPUT = Path(os.environ.get("RELLIS_OUTPUT", REPO / "output"))
POINTS = WEBUI / "data" / "points"

CLASSES = ["grass", "tree", "pole", "water", "vehicle", "log", "person", "fence",
           "bush", "concrete", "barrier", "puddle", "mud", "rubble"]
CLASS_ID = {
    "grass": "rumput", "tree": "pohon", "pole": "tiang", "water": "air", "vehicle": "kendaraan",
    "log": "batang kayu", "person": "orang", "fence": "pagar", "bush": "semak", "concrete": "beton",
    "barrier": "penghalang", "puddle": "genangan", "mud": "lumpur", "rubble": "puing",
}
# RELLIS-3D colour map as used in every project figure (src/rellis.py, BGR converted to RGB)
CLASS_COLORS = ["#006600", "#00ff00", "#999900", "#ff8000", "#00ffff", "#000066", "#ff99cc",
                "#cc0066", "#cc99ff", "#aaaaaa", "#ff7929", "#efff86", "#224263", "#8a166e"]


@dataclass(frozen=True)
class Scenario:
    sid: str
    folder: str
    name: str
    inputs: str
    family: str  # point-wise | context | camera | fusion
    question: str


SCENARIOS = [
    Scenario("S0", "05_s0_gbdt", "XGBoost", "15 fitur titik", "titik",
             "Sejauh mana fitur buatan tangan bisa membawa performa?"),
    Scenario("S1", "06_s1_mlp_lidar", "PointMLPNet", "11 fitur LiDAR", "titik",
             "Acuan LiDAR per titik, tanpa konteks."),
    Scenario("S2", "07_s2_mlp_fusion", "PointMLPNet + RGB", "LiDAR + RGB per titik", "titik",
             "Apa nilai tambah warna RGB per titik?"),
    Scenario("S3", "08_s3_pointunet_lidar", "kNN Point U-Net", "LiDAR saja", "konteks",
             "Apa nilai tambah konteks spasial yang dipelajari?"),
    Scenario("S4", "09_s4_camera", "ResNet-34 beku + MLP", "Kamera saja (dalam FOV)", "kamera",
             "Apa yang diketahui kamera sendirian?"),
    Scenario("S5", "10_s5_gated_fusion", "Fusi bergerbang", "LiDAR + kamera", "fusi",
             "Apa nilai tambah fusi tingkat fitur?"),
    Scenario("S6", "11_s6_gated_fcm", "Fusi bergerbang + L_FCM", "LiDAR + kamera", "fusi",
             "Apa nilai tambah loss multimodal?"),
    Scenario("S7", "12_s7_salsanext", "SalsaNext", "LiDAR saja (citra range)", "konteks",
             "Seberapa dekat dengan arsitektur SOTA terpublikasi?"),
]
BY_ID = {s.sid: s for s in SCENARIOS}
IDS = [s.sid for s in SCENARIOS]

FAMILY_LABEL = {
    "titik": "Per titik (tanpa konteks)",
    "konteks": "LiDAR dengan konteks spasial",
    "kamera": "Kamera saja",
    "fusi": "Fusi LiDAR + kamera",
}

SECTION_TITLES = {
    "1": "Tampilan praproses", "2": "Pelatihan", "3": "Evaluasi", "4": "Pascaproses",
    "5": "Analisis lanjutan", "6": "XAI", "7": "Ruang laten", "8": "Visualisasi lanjutan",
}


def available() -> bool:
    return all((OUTPUT / s.folder / "metrics.json").exists() for s in SCENARIOS)


@st.cache_data(show_spinner=False)
def metrics(sid: str) -> dict:
    return json.loads((OUTPUT / BY_ID[sid].folder / "metrics.json").read_text())


@st.cache_data(show_spinner=False)
def viz(sid: str) -> dict:
    p = OUTPUT / BY_ID[sid].folder / "viz.json"
    return json.loads(p.read_text()) if p.exists() else {}


@st.cache_data(show_spinner=False)
def comparison() -> dict:
    return json.loads((OUTPUT / "13_comparison" / "metrics.json").read_text())


@st.cache_data(show_spinner=False)
def viz_compare() -> dict:
    p = OUTPUT / "13_comparison" / "viz_compare.json"
    return json.loads(p.read_text()) if p.exists() else {}


@st.cache_data(show_spinner=False)
def test_frames() -> list[tuple[str, int]]:
    """Test frames in the cache order (sorted by sequence, then scan), matching preds/*.npy."""
    rows = []
    for line in (OUTPUT / "01_data" / "selected_frames.txt").read_text().split("\n"):
        parts = line.split()
        if len(parts) == 3 and parts[0] == "test":
            rows.append((parts[1], int(parts[2])))
    return sorted(rows)


def frame_label(i: int) -> str:
    seq, scan = test_frames()[i]
    return f"#{i}  sekuens {seq}, scan {scan:06d}"


def figures(sid_or_folder: str) -> list[Path]:
    folder = BY_ID[sid_or_folder].folder if sid_or_folder in BY_ID else sid_or_folder
    d = OUTPUT / folder / "figures"
    if not d.exists():
        return []

    def key(p: Path):
        parts = p.stem.split("_")
        nums = [int(x) if x.isdigit() else 999 for x in parts[:2]]
        return nums, p.stem

    return sorted(d.glob("*.png"), key=key)


# ---------- confusion matrices -> IoU ----------

def iou_from_cm(cm: np.ndarray) -> np.ndarray:
    """Per-class IoU; NaN for classes absent from the labels (same rule as src/model.py)."""
    cm = cm.astype(np.float64)
    tp = np.diag(cm)
    support = cm.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = tp / (support + cm.sum(0) - tp)
    return np.where(support > 0, np.nan_to_num(iou), np.nan)


@st.cache_data(show_spinner=False)
def frame_cms(sid: str, scope: str = "fov", post: bool = True) -> np.ndarray | None:
    """(seeds, frames, 14, 14) test confusions. scope: all | fov | out (= all - fov)."""
    pdir = OUTPUT / BY_ID[sid].folder / "preds"
    tag = "_post" if post else ""
    if scope == "out":
        a, f = frame_cms(sid, "all", post), frame_cms(sid, "fov", post)
        return None if a is None or f is None else a - f
    files = sorted(pdir.glob(f"test_cm_{scope}{tag}_s[0-9].npy"))
    if not files:
        return None
    return np.stack([np.load(p).astype(np.int64) for p in files])


@st.cache_data(show_spinner=False)
def class_iou(sid: str, scope: str, post: bool = True) -> tuple[np.ndarray, np.ndarray] | None:
    """Per-class IoU (mean over seeds) and mIoU per seed for one scope."""
    cms = frame_cms(sid, scope, post)
    if cms is None:
        return None
    per_seed = np.stack([iou_from_cm(c.sum(0)) for c in cms])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN class columns are expected
        return np.nanmean(per_seed, 0), np.nanmean(per_seed, 1)


@st.cache_data(show_spinner=False)
def frame_miou(scope: str = "fov") -> np.ndarray:
    """(frames, scenarios) mIoU per test frame, mean over seeds. NaN where a frame has no points."""
    cols = []
    for s in SCENARIOS:
        cms = frame_cms(s.sid, scope)
        if cms is None:
            cols.append(np.full(len(test_frames()), np.nan))
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            per = np.array([[np.nanmean(iou_from_cm(c)) if c.sum() else np.nan for c in seed] for seed in cms])
        cols.append(np.nanmean(per, 0))
    return np.column_stack(cols)


@st.cache_data(show_spinner=False)
def frame_class_share(scope: str = "fov") -> np.ndarray:
    """(frames, 14) share of labelled points per class in each test frame (labels are the same in
    every scenario, so S3's matrices are used)."""
    cms = frame_cms("S3", scope)[0]
    n = cms.sum(2)
    return n / np.maximum(n.sum(1, keepdims=True), 1)


# ---------- optional 3D export ----------

def points_ready() -> bool:
    return (POINTS / "test_points.npz").exists()


@st.cache_resource(show_spinner=False)
def points() -> dict:
    z = np.load(POINTS / "test_points.npz", allow_pickle=False)
    return {k: z[k] for k in z.files}


@st.cache_resource(show_spinner=False)
def predictions(sid: str) -> np.ndarray | None:
    p = OUTPUT / BY_ID[sid].folder / "preds" / "test_pred_s0.npy"
    return np.load(p, mmap_mode="r") if p.exists() else None


def camera_image(i: int) -> Path | None:
    seq, scan = test_frames()[i]
    p = POINTS / "images" / f"{seq}_{scan:06d}.jpg"
    return p if p.exists() else None


def mean_sd(pair) -> tuple[float, float]:
    """metrics.json stores [mean, sd] pairs."""
    return float(pair[0]), float(pair[1])
