"""RELLIS-3D helpers shared by notebooks 00_data, 01_eda, 10_features.

Archives are read in place with zipfile (no extraction) to halve disk use.
"""

from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

# rellis.yaml (benchmarks/SalsaNext config): raw id -> learning id, 0 = void
RAW_NAMES = {
    0: "void", 1: "dirt", 3: "grass", 4: "tree", 5: "pole", 6: "water", 7: "sky",
    8: "vehicle", 9: "object", 10: "asphalt", 12: "building", 15: "log",
    17: "person", 18: "fence", 19: "bush", 23: "concrete", 27: "barrier",
    31: "puddle", 33: "mud", 34: "rubble",
}
LEARNING_MAP = {
    0: 0, 1: 0, 3: 1, 4: 2, 5: 3, 6: 4, 7: 0, 8: 5, 9: 0, 10: 0, 12: 0,
    15: 6, 17: 7, 18: 8, 19: 9, 23: 10, 27: 11, 31: 12, 33: 13, 34: 14,
}
CLASS_NAMES = [
    "void", "grass", "tree", "pole", "water", "vehicle", "log", "person",
    "fence", "bush", "concrete", "barrier", "puddle", "mud", "rubble",
]
RARE_CLASSES = ["water", "pole", "vehicle", "log", "puddle", "rubble", "person", "fence"]
# rellis.yaml color_map is BGR; converted to RGB in [0, 1]
_BGR = {
    0: (0, 0, 0), 3: (0, 102, 0), 4: (0, 255, 0), 5: (0, 153, 153), 6: (0, 128, 255),
    8: (255, 255, 0), 15: (102, 0, 0), 17: (204, 153, 255), 18: (102, 0, 204),
    19: (255, 153, 204), 23: (170, 170, 170), 27: (41, 121, 255), 31: (134, 255, 239),
    33: (99, 66, 34), 34: (110, 22, 138),
}
CLASS_COLORS = np.array(
    [np.array(_BGR[[k for k, v in LEARNING_MAP.items() if v == c][0]][::-1]) / 255.0
     for c in range(len(CLASS_NAMES))]
)

# Unknown raw ids (not in rellis.yaml) map to 255 so audits can count them.
RAW_TO_LEARN = np.full(65536, 255, dtype=np.uint8)
for _raw, _learn in LEARNING_MAP.items():
    RAW_TO_LEARN[_raw] = _learn

# Basler distortion (k1, k2, p1, p2, k3) from the proposal; camera_info.txt holds only fx fy cx cy
BASLER_DIST = (-0.134313, -0.025905, 0.002181, 0.00084, 0.0)
IMG_W, IMG_H = 1920, 1200

_FRAME_RE = re.compile(r"(\d{5})/[^/]+/(?:frame)?(\d{6})(?:-(\d+)_(\d+))?\.\w+$")


def parse_frame(path: str):
    """'00000/pylon_camera_node/frame000104-1581624663_149.jpg' -> ('00000', 104, 1581624663.149)."""
    m = _FRAME_RE.search(path)
    if m is None:
        raise ValueError(f"unrecognised RELLIS path: {path}")
    ts = float(f"{m.group(3)}.{m.group(4)}") if m.group(3) else np.nan
    return m.group(1), int(m.group(2)), ts


def read_bin(buf: bytes) -> np.ndarray:
    """Velodyne .bin -> (N, 4) float32 x, y, z, intensity."""
    if len(buf) % 16:
        raise ValueError(f".bin size {len(buf)} is not a multiple of 16 bytes")
    return np.frombuffer(buf, dtype=np.float32).reshape(-1, 4)


def read_label(buf: bytes) -> tuple[np.ndarray, np.ndarray]:
    """SemanticKITTI .label -> (semantic raw id uint16, instance id uint16)."""
    lab = np.frombuffer(buf, dtype=np.uint32)
    return (lab & 0xFFFF).astype(np.uint16), (lab >> 16).astype(np.uint16)


def quat_to_T(q: dict, t: dict) -> np.ndarray:
    w, x, y, z = q["w"], q["x"], q["y"], q["z"]
    n = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    T = np.eye(4)
    T[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    T[:3, 3] = [t["x"], t["y"], t["z"]]
    return T


class RellisArchive:
    """Index of all zip members by (kind, seq, frame); reads members lazily."""

    def __init__(self, raw_dir: str | Path, zips: dict[str, str]):
        self.raw_dir = Path(raw_dir)
        self.zf = {k: zipfile.ZipFile(self.raw_dir / v) for k, v in zips.items()}
        self.index: dict[str, dict[tuple[str, int], str]] = {}
        for kind, zf in self.zf.items():
            idx = {}
            for n in zf.namelist():
                if n.endswith("/"):
                    continue
                try:
                    seq, frame, _ = parse_frame(n)
                except ValueError:
                    continue
                idx[(seq, frame)] = n
            self.index[kind] = idx

    def read(self, kind: str, seq: str, frame: int) -> bytes:
        return self.zf[kind].read(self.index[kind][(seq, frame)])

    def member(self, kind: str, name_suffix: str) -> bytes:
        """Read the single member whose path ends with name_suffix."""
        hits = [n for n in self.zf[kind].namelist() if n.endswith(name_suffix)]
        if len(hits) != 1:
            raise FileNotFoundError(f"{kind}: {len(hits)} members end with {name_suffix}")
        return self.zf[kind].read(hits[0])


def load_calib(arch: RellisArchive, seq: str) -> dict:
    """Per-sequence calibration: T_os1_vel, T_os1cam (as stored), intrinsics K."""
    vel = yaml.safe_load(arch.member("vel2os1", f"{seq}/vel2os1.yaml"))["vel2os1"]
    cam = yaml.safe_load(arch.member("transforms", f"{seq}/transforms.yaml"))
    cam = cam["os1_cloud_node-pylon_camera_node"]
    fx, fy, cx, cy = map(float, arch.member("camera_info", f"{seq}/camera_info.txt").split())
    return dict(
        T_vel=quat_to_T(vel["q"], vel["t"]),
        T_cam_stored=quat_to_T(cam["q"], cam["t"]),
        K=(fx, fy, cx, cy),
    )


def project(
    xyz: np.ndarray,
    T_cam_from_lidar: np.ndarray,
    K: tuple[float, float, float, float],
    dist=BASLER_DIST,
    w: int = IMG_W,
    h: int = IMG_H,
    min_depth: float = 0.1,
):
    """Velodyne xyz -> pixel (u, v), depth, in_fov mask (Brown-Conrady distortion)."""
    pc = xyz @ T_cam_from_lidar[:3, :3].T + T_cam_from_lidar[:3, 3]
    z = pc[:, 2]
    front = z > min_depth
    zs = np.where(front, z, 1.0)
    xn, yn = pc[:, 0] / zs, pc[:, 1] / zs
    k1, k2, p1, p2, k3 = dist
    r2 = xn * xn + yn * yn
    a = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
    xd = a * xn + 2 * p1 * xn * yn + p2 * (r2 + 2 * xn * xn)
    yd = a * yn + p1 * (r2 + 2 * yn * yn) + 2 * p2 * xn * yn
    fx, fy, cx, cy = K
    u, v = fx * xd + cx, fy * yd + cy
    # radius guard: the polynomial folds back far outside the image
    in_fov = front & (r2 < 1.0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    return u, v, z, in_fov


def decode_image(buf: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(buf)).convert("RGB"))


def decode_label_image(buf: bytes) -> np.ndarray:
    """Image label PNG (raw ids) -> learning ids (255 = unknown)."""
    return RAW_TO_LEARN[np.asarray(Image.open(io.BytesIO(buf)))]


def _self_check():
    sem, inst = read_label(np.array([(7 << 16) | 3, 34], dtype=np.uint32).tobytes())
    assert sem.tolist() == [3, 34] and inst.tolist() == [7, 0]
    assert RAW_TO_LEARN[3] == 1 and RAW_TO_LEARN[34] == 14 and RAW_TO_LEARN[2] == 255
    assert parse_frame("00000/pylon_camera_node/frame000104-1581624663_149.jpg") == ("00000", 104, 1581624663.149)
    assert parse_frame("Rellis-3D/00003/vel_cloud_node_kitti_bin/000007.bin")[:2] == ("00003", 7)
    assert np.allclose(quat_to_T({"w": 1, "x": 0, "y": 0, "z": 0}, {"x": 1, "y": 2, "z": 3})[:3, 3], [1, 2, 3])
    # point straight ahead on the optical axis lands on the principal point
    u, v, _, m = project(np.array([[0.0, 0.0, 5.0]]), np.eye(4), (1000, 1000, 960, 600))
    assert m[0] and abs(u[0] - 960) < 1e-6 and abs(v[0] - 600) < 1e-6
    assert CLASS_COLORS.shape == (15, 3)


if __name__ == "__main__":
    _self_check()
    print("rellis.py self-check OK")


# ---- parallel per-frame map (workers must be module-level to be picklable) ----
_ARCH: RellisArchive | None = None


def _init_worker(raw_dir, zips):
    global _ARCH
    _ARCH = RellisArchive(raw_dir, zips)


def map_frames(fn, keys, raw_dir, zips, workers: int = 8, chunksize: int = 8, ctx: str = "fork"):
    """Yield fn(archive, key) for each key, in order, using worker processes (`ctx` start method;
    use "forkserver" when the caller already holds a CUDA context)."""
    from concurrent.futures import ProcessPoolExecutor
    from functools import partial
    from multiprocessing import get_context

    with ProcessPoolExecutor(
        workers, mp_context=get_context(ctx), initializer=_init_worker, initargs=(raw_dir, zips)
    ) as ex:
        yield from ex.map(partial(_call, fn), keys, chunksize=chunksize)


def _call(fn, key):
    return fn(_ARCH, key)


def scan_labels(arch: RellisArchive, key) -> dict:
    """Integrity + per-class point counts for one Velodyne frame (no filtering)."""
    seq, frame = key
    pts = read_bin(arch.read("vel_bin", seq, frame))
    sem, _ = read_label(arch.read("vel_label", seq, frame))
    learn = RAW_TO_LEARN[sem]
    counts = np.bincount(np.where(learn == 255, 15, learn), minlength=16)
    row = dict(
        seq=seq, frame=frame, n_points=len(pts), n_labels=len(sem),
        n_nonfinite=int((~np.isfinite(pts)).any(1).sum()),
    )
    row.update({f"n_{c}": int(counts[i]) for i, c in enumerate(CLASS_NAMES)})
    row["n_unknown_id"] = int(counts[15])
    return row
