"""Export the test points for the web UI's 3D viewer.

Run this where the experiment cache lives (molab), from the repository root:

    python webui/export/export_points.py                 # all 375 test frames
    python webui/export/export_points.py --no-images     # points only

Reads (never writes) the experiment cache and raw archives:
    data/interim/scn_v1/test.npz            X_raw, y, uv, ptr, keys (built by src/harness/data.prepare)
    data/interim/scn_v1/test_pixlabel.npy   camera pixel label per test point (optional, section 8)
    data/raw/images.zip                     Basler images (optional, for the camera panel)

Writes only inside webui/data/points/:
    test_points.npz        xyz (float16), intensity (float16), y (int8), fov (bool), uv (int16, image px
                           after resizing, -1 outside the FOV), pix (int8 camera label, -1 none), ptr, seq, scan
    images/<seq>_<scan>.jpg  camera image resized to --width px

Then copy webui/data/points/ to the same place on the machine that runs the web UI.
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "webui" / "data" / "points"
IMG_W, IMG_H = 1920, 1200  # Basler resolution used by src/rellis.project


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default=str(REPO / "data/interim/scn_v1"))
    ap.add_argument("--raw", default=str(REPO / "data/raw"))
    ap.add_argument("--width", type=int, default=960, help="width of the exported camera images (px)")
    ap.add_argument("--no-images", action="store_true")
    args = ap.parse_args()

    cache = Path(args.cache)
    z = np.load(cache / "test.npz", allow_pickle=True)
    X, y, uv, ptr = z["X_raw"], z["y"], z["uv"], z["ptr"]
    keys = [(str(a), int(b)) for a, b in z["keys"]]
    fov = X[:, 14] > 0.5  # FEATURE_NAMES[14] == "in_fov"
    scale = args.width / IMG_W

    pix_path = cache / "test_pixlabel.npy"
    if pix_path.exists():
        pix = np.load(pix_path).astype(np.int16)
        pix = np.where((pix >= 0) & (pix < 14), pix, -1).astype(np.int8)
    else:
        print("test_pixlabel.npy not found: camera-label mode will be unavailable")
        pix = np.full(len(y), -1, np.int8)

    uv_out = np.where(fov[:, None], np.round(uv * scale), -1).astype(np.int16)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT / "test_points.npz",
        xyz=X[:, :3].astype(np.float16), intensity=X[:, 3].astype(np.float16),
        y=y.astype(np.int8), fov=fov, uv=uv_out, pix=pix, ptr=ptr.astype(np.int64),
        seq=np.array([k[0] for k in keys]), scan=np.array([k[1] for k in keys], np.int32),
        img_w=np.int32(args.width), img_h=np.int32(round(IMG_H * scale)),
    )
    print(f"wrote {OUT / 'test_points.npz'}: {len(y):,} points, {len(keys)} frames")

    if args.no_images:
        return
    sys.path.insert(0, str(REPO))
    from PIL import Image

    from src import rellis  # read-only use of the experiment helpers

    arch = rellis.RellisArchive(args.raw, {"images": "images.zip"})
    (OUT / "images").mkdir(exist_ok=True)
    for n, (seq, scan) in enumerate(keys):
        img = Image.open(io.BytesIO(arch.read("images", seq, scan))).convert("RGB")
        img = img.resize((args.width, round(IMG_H * scale)), Image.LANCZOS)
        img.save(OUT / "images" / f"{seq}_{scan:06d}.jpg", quality=82)
        if n % 50 == 0:
            print(f"images {n}/{len(keys)}")
    print(f"wrote {len(keys)} images to {OUT / 'images'}")


if __name__ == "__main__":
    main()
