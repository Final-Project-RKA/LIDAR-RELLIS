
import sys, time
sys.path.insert(0, "/marimo/rellis")
log = open("/marimo/rellis/output/_runs/cache.log", "a")
def P(*a): print(time.strftime("%T"), *a, file=log, flush=True)
from src.harness import data as D
if __name__ == "__main__":
    d = D.prepare(dict(root="/marimo/rellis", workers=8), log=P)
    D.camera_cache(d, log=P)
    P("CACHE_DONE full")
