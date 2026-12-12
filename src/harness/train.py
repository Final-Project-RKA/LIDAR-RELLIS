"""One runner for every scenario: builds the model named in CFG, trains 3 seeds with the
same budget rules, keeps the checkpoint with the best val mIoU, and predicts any split
(with optional TTA, branch masking and latent capture)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from .. import model as base
from . import data as D
from . import losses as L
from . import models as M

FRAME_MODELS = {"point_unet", "fusion", "salsanext"}


class Runner:
    def __init__(self, data: D.Data, cfg: dict, cams: dict | None = None, log=print):
        self.data, self.cfg, self.log = data, cfg, log
        self.kind = cfg["model"]
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.cols = D.ALL_COLS if cfg.get("use_rgb") else D.LIDAR_COLS
        self.mean = torch.as_tensor(data.mean, device=self.dev)
        self.std = torch.as_tensor(data.std, device=self.dev)
        self.g = {}
        for s, sp in data.splits.items():
            t = dict(Xr=torch.as_tensor(sp.X_raw, device=self.dev), y=torch.as_tensor(sp.y, device=self.dev),
                     ptr=sp.ptr)
            t["fov"] = t["Xr"][:, D.FOV] > 0.5
            if cams is not None:
                t["cam"] = torch.as_tensor(np.asarray(cams[s]), device=self.dev).float()
                pos = torch.full((len(sp.y),), -1, dtype=torch.long, device=self.dev)
                pos[t["fov"]] = torch.arange(int(t["fov"].sum()), device=self.dev)
                t["cam_pos"] = pos
            self.g[s] = t
        w = base.enet_weights(data["train"].y) if cfg["method"].get("loss") == "wce" else None
        if self.kind == "fusion":
            self.loss = L.FCMLoss(cfg["method"], w).to(self.dev)
        else:
            self.loss = L.SegLoss(w, lovasz=cfg["method"].get("lovasz", False)).to(self.dev)

    # ------------------------------------------------------------------ inputs
    def scale(self, Xr):
        X = (Xr[:, :14] - self.mean) / self.std
        fov = Xr[:, D.FOV] > 0.5
        X[:, 11:14] = torch.where(fov[:, None], X[:, 11:14], torch.zeros_like(X[:, 11:14]))
        return torch.cat([X, Xr[:, 14:15]], 1)

    def transform(self, Xr, theta=0.0, flip=False, scale=1.0):
        if theta == 0.0 and not flip and scale == 1.0:
            return Xr
        X = Xr.clone()
        c, s = np.cos(theta), np.sin(theta)
        x, y = X[:, 0].clone(), X[:, 1].clone()
        X[:, 0], X[:, 1] = c * x - s * y, s * x + c * y
        if flip:
            X[:, 1] = -X[:, 1]
        X[:, 0:3] *= scale
        X[:, 4] *= scale
        az = torch.atan2(X[:, 1], X[:, 0])
        X[:, 5], X[:, 6] = torch.sin(az), torch.cos(az)
        return X

    def batch(self, split, frames, tf=(0.0, False, 1.0)):
        t = self.g[split]
        idx = torch.cat([torch.arange(int(t["ptr"][i]), int(t["ptr"][i + 1]), device=self.dev) for i in frames])
        cnt = torch.as_tensor([int(t["ptr"][i + 1] - t["ptr"][i]) for i in frames], device=self.dev)
        b = torch.repeat_interleave(torch.arange(len(frames), device=self.dev), cnt)
        Xr = self.transform(t["Xr"][idx], *tf)
        out = dict(idx=idx, batch=b, xyz=Xr[:, :3].contiguous(), feats=self.scale(Xr)[:, self.cols],
                   y=t["y"][idx], fov=t["fov"][idx], X15=self.scale(Xr))
        if "cam" in t:
            out["cam"] = t["cam"][t["cam_pos"][idx[out["fov"]]]].float()
        return out

    # ------------------------------------------------------------------ model
    def build(self):
        k = self.kind
        if k == "mlp":
            return base.PointMLPNet(len(self.cols) if not self.cfg.get("camera_only") else D.CAM_DIM)
        if k == "point_unet":
            return M.PointUNet(len(self.cols))
        if k == "fusion":
            return M.GatedFusion(len(self.cols))
        if k == "salsanext":
            return M.SalsaNext(5)
        raise ValueError(k)

    def forward(self, model, b, **kw):
        if self.kind == "point_unet":
            z = model.embed(b["feats"], b["xyz"], b["batch"])
            return dict(F=model.head(z), zL=z)
        if self.kind == "fusion":
            return model(b["feats"], b["xyz"], b["batch"], b.get("cam"), b["fov"], **kw)
        if self.kind == "salsanext":
            X = b["X15"]
            f5 = torch.stack([X[:, 4], X[:, 0], X[:, 1], X[:, 2], X[:, 3]], 1)
            img, lab, pix = M.range_images(f5, b["xyz"], b["batch"], b["y"])
            emb = model.embed(img)
            logit_img = model.logits(emb)
            flat = logit_img.permute(0, 2, 3, 1).reshape(-1, logit_img.shape[1])
            z = emb.permute(0, 2, 3, 1).reshape(-1, emb.shape[1])[pix]
            return dict(F=flat[pix], zL=z, pix_logits=logit_img, pix_labels=lab)
        raise ValueError(self.kind)

    def compute_loss(self, out, b):
        if self.kind == "fusion":
            return self.loss(out, b["y"], b["fov"])
        if self.kind == "salsanext":
            lg = out["pix_logits"].permute(0, 2, 3, 1).reshape(-1, out["pix_logits"].shape[1])
            return self.loss(lg, out["pix_labels"].reshape(-1)), {}
        return self.loss(out["F"], b["y"]), {}

    # ------------------------------------------------------------------ training
    def fit(self, seed: int):
        cfg = self.cfg
        t0 = time.time()
        if self.kind == "gbdt":
            return self._fit_gbdt(seed)
        if self.kind == "mlp":
            return self._fit_mlp(seed)
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = self.build().to(self.dev)
        params = list(model.parameters()) + list(self.loss.parameters())
        opt = torch.optim.AdamW(params, lr=cfg.get("lr", 2e-3), weight_decay=cfg.get("weight_decay", 1e-4))
        nf = self.data["train"].n_frames
        B = cfg.get("batch_frames", 4)
        steps = cfg["epochs"] * ((nf + B - 1) // B)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.get("lr", 2e-3), total_steps=steps, pct_start=0.05)
        best, best_state, hist, bad = -1.0, None, [], 0
        for ep in range(cfg["epochs"]):
            te = time.time()
            model.train()
            perm = rng.permutation(nf)
            tot, parts_acc = 0.0, {}
            for i in range(0, nf, B):
                tf = (rng.uniform(0, 2 * np.pi), bool(rng.random() < 0.5), rng.uniform(0.95, 1.05))
                b = self.batch("train", perm[i : i + B], tf)
                kw = {}
                if self.kind == "fusion" and cfg["method"].get("moddrop") and rng.random() < cfg["method"]["moddrop"]:
                    b["fov"] = torch.zeros_like(b["fov"])
                    b["cam"] = b["cam"][:0]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = self.forward(model, b, **kw)
                loss, parts = self.compute_loss(out, b)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 10.0)
                opt.step()
                sched.step()
                tot += float(loss.detach())
                for k, v in parts.items():
                    parts_acc[k] = parts_acc.get(k, 0.0) + v
            nb = (nf + B - 1) // B
            probs, _ = self.predict(model, "val")
            m = base.metrics_from_cm(base.confusion(self.data["val"].y, probs.argmax(1)))
            hist.append(dict(epoch=ep + 1, train_loss=tot / nb, val_miou=m["miou"], val_oa=m["oa"],
                             sec=time.time() - te, **{f"loss_{k}": v / nb for k, v in parts_acc.items()}))
            if m["miou"] > best:
                best, bad = m["miou"], 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
            self.log(f"[{cfg['scenario']}] seed {seed} ep {ep + 1:02d} loss {tot / nb:.4f} val mIoU {m['miou']:.4f}"
                     f" ({time.time() - te:.0f}s)")
            if bad >= cfg.get("patience", 8):
                break
        model.load_state_dict(best_state)
        return dict(model=model, hist=hist, sec=time.time() - t0, seed=seed)

    def _fit_mlp(self, seed):
        t0 = time.time()
        if self.cfg.get("camera_only"):
            Xtr = self.g["train"]["cam"]
            ytr = self.g["train"]["y"][self.g["train"]["fov"]]
            Xva = self.g["val"]["cam"]
            yva = self.data["val"].y[self.data["val"].fov]
        else:
            Xtr = self.scale(self.g["train"]["Xr"])[:, self.cols]
            ytr = self.g["train"]["y"]
            Xva = self.scale(self.g["val"]["Xr"])[:, self.cols]
            yva = self.data["val"].y
        w = base.enet_weights(self.data["train"].y) if self.cfg["method"].get("loss") == "wce" else None
        model, hist = base.train_model(Xtr, ytr, Xva, yva, seed=seed, class_weights=w, epochs=self.cfg["epochs"],
                                       batch=self.cfg.get("batch", 8192), lr=self.cfg.get("lr", 1e-3),
                                       log=lambda s: self.log(f"[{self.cfg['scenario']}] {s}"))
        return dict(model=model, hist=hist, sec=time.time() - t0, seed=seed)

    def _fit_gbdt(self, seed):
        import xgboost as xgb

        t0 = time.time()
        Xtr = self.data["train"].X[:, self.cols]
        Xva = self.data["val"].X[:, self.cols]
        clf = xgb.XGBClassifier(
            n_estimators=self.cfg.get("n_estimators", 400), learning_rate=0.1, max_depth=8, subsample=0.8,
            colsample_bytree=0.8, tree_method="hist", device="cuda", max_bin=256, random_state=seed,
            early_stopping_rounds=30, eval_metric="mlogloss",
        )
        clf.fit(Xtr, self.data["train"].y, eval_set=[(Xva, self.data["val"].y)], verbose=False)
        ev = clf.evals_result()["validation_0"]["mlogloss"]
        hist = [dict(epoch=i + 1, val_logloss=v) for i, v in enumerate(ev)]
        return dict(model=clf, hist=hist, sec=time.time() - t0, seed=seed)

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def predict(self, model, split, tta=((0.0, False),), want=None, **kw):
        """Class probabilities (N, 14) float32 numpy; latents for `want` indices (dict of arrays)."""
        sp = self.data[split]
        n = len(sp.y)
        if self.kind == "gbdt":
            X = self.data[split].X[:, self.cols]
            probs = np.concatenate([model.predict_proba(X[i : i + 1_000_000]) for i in range(0, n, 1_000_000)])
            lat = {"zX": X[want]} if want is not None else {}
            return probs.astype(np.float32), lat
        if self.kind == "mlp":
            model.eval()
            probs = np.zeros((n, D.N_CLASSES), np.float32)
            lats = []
            for th, fl in tta:
                if self.cfg.get("camera_only"):
                    X = self.g[split]["cam"]
                    rows = np.flatnonzero(sp.fov)
                else:
                    X = self.scale(self.transform(self.g[split]["Xr"], th, fl))[:, self.cols]
                    rows = np.arange(n)
                p = base.predict(model, X, return_prob=True).float().cpu().numpy()
                probs[rows] += p / len(tta)
                if want is not None and not lats:
                    pos = np.searchsorted(rows, want)
                    ok = (pos < len(rows)) & (rows[np.minimum(pos, len(rows) - 1)] == want)
                    z = np.full((len(want), 128), np.nan, np.float32)
                    z[ok] = model.embed(X[torch.as_tensor(pos[ok], device=self.dev)]).float().cpu().numpy()
                    lats.append(z)
            if self.cfg.get("camera_only"):
                probs[~sp.fov] = 1.0 / D.N_CLASSES
            key = "zC" if self.cfg.get("camera_only") else "zL"
            return probs, ({key: lats[0]} if lats else {})
        model.eval()
        probs = np.zeros((n, D.N_CLASSES), np.float32)
        want_mask = np.zeros(n, bool)
        lat_rows = {}
        if want is not None:
            want_mask[want] = True
        B = self.cfg.get("batch_frames", 4)
        for th, fl in tta:
            for i in range(0, sp.n_frames, B):
                frames = list(range(i, min(sp.n_frames, i + B)))
                b = self.batch(split, frames, (th, fl, 1.0))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = self.forward(model, b, **kw)
                idx = b["idx"].cpu().numpy()
                probs[idx] += torch.softmax(out["F"].float(), 1).cpu().numpy() / len(tta)
                if want is not None and th == tta[0][0] and fl == tta[0][1]:
                    sel = want_mask[idx]
                    if sel.any():
                        for k in ("zL", "zC", "zF", "g"):
                            if k in out:
                                lat_rows.setdefault(k, []).append((idx[sel], out[k][torch.as_tensor(sel, device=self.dev)].float().cpu().numpy()))
        lats = {}
        for k, rows in lat_rows.items():
            order = np.concatenate([r[0] for r in rows])
            vals = np.concatenate([r[1] for r in rows])
            pos = np.argsort(order)
            lats[k] = vals[pos][np.searchsorted(order[pos], want)]
        return probs, lats

    def latency(self, model, n_frames=20):
        """Mean ms per scan (test frames, batch = 1 frame, after warm-up)."""
        n_frames = min(n_frames, self.data["test"].n_frames - 3)
        if self.kind == "gbdt":
            sp = self.data["test"]
            t0 = time.time()
            for i in range(n_frames):
                model.predict_proba(sp.X[sp.frame(i)][:, self.cols])
            return 1000 * (time.time() - t0) / n_frames
        model.eval()
        times = []
        for i in range(n_frames + 3):
            b = self.batch("test", [i])
            torch.cuda.synchronize()
            t0 = time.time()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                if self.kind == "mlp":
                    model(b["cam"] if self.cfg.get("camera_only") else b["feats"])
                else:
                    self.forward(model, b)
            torch.cuda.synchronize()
            if i >= 3:
                times.append(1000 * (time.time() - t0))
        return float(np.mean(times))

    def save(self, run, out_dir: Path):
        out_dir.mkdir(parents=True, exist_ok=True)
        if self.kind == "gbdt":
            run["model"].save_model(str(out_dir / f"seed{run['seed']}.json"))
        else:
            torch.save(run["model"].state_dict(), out_dir / f"seed{run['seed']}.pt")
