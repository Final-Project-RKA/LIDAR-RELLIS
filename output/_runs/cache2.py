
import sys, time, os
sys.path.insert(0, "/marimo/rellis")
log = open("/marimo/rellis/output/_runs/cache.log", "a")
def P(*a):
    print(time.strftime("%T"), *a, file=log, flush=True)
while "DOWNLOAD_DONE" not in open("/marimo/rellis/output/_setup/download.log").read():
    time.sleep(10)
P("download done")
from src.harness import data as D
W = int(os.environ.get("W", 8))
for dbg in (1, 0):
    d = D.prepare(dict(root="/marimo/rellis", workers=W, debug=dbg), log=P)
    P("points", "debug" if dbg else "full", {s: (sp.n_frames, len(sp.y)) for s, sp in d.splits.items()})
    if dbg:
        D.camera_cache(d, log=P)
        P("CACHE_DONE debug")
P("PREPARE_FULL_DONE")
