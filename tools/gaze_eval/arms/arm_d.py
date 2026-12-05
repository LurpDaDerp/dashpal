"""Arm (d), first float check (PROTOCOL 10.4, ADDENDUM_2 A4): the landmark arm plus two normalised 36 x 60 grey eye patches.

Data: the pooled float rows and folds of arms (b)/(c); patches from arms/patches.py, cut from the device-scale frame of the
float-cache image (only LBW, MPIIFaceGaze, SJTUgaze and Columbia have images and an adapter; MobilePoG, Gaze4HRI and RGBDGaze rows
have no patch and train / score the landmark path only, exactly as a dropped patch).

Model (one architecture; sizes a design choice for <= 100 KB of int8 weights and <= 6 ms for both eyes (orchestrator), Vela-checked in
arm_d_vela):
  - landmark branch: [392 features, H] -> 96 -> 96 (ReLU), head -> g_lm (ray frame);
  - eye branch, shared by both eyes (the left patch is mirrored, its output x negated): conv 3x3 stride 2 with 12, 24, 48, 48
    channels, ReLU, global mean -> 48 -> linear -> g_n, the gaze in that eye's normalised camera (PROTOCOL 10.4);
  - gate: [landmark hidden, both eye embeddings] -> 32 -> sigmoid alpha;
  - output (C, outside the graph): g_eye = Rn(ray) R_n^T g_n per eye, g_patch = unit(mean), g = unit(alpha g_patch + (1 - alpha)
    g_lm); without patches g = g_lm.
Training: models.Sampler augmentation for the landmark inputs (face size, head noise, focal jitter); patch dropout 0.3 per row
(design choice: the brief's "drop the patches at random"), brightness gain U(0.7, 1.3) and offset U(-0.1, 0.1) (design choice).
Loss: (1 - cos) of g, plus 0.5 x per-eye (1 - cos) of g_n against R_n g_label, plus 0.2 x (1 - cos) of g_lm (keeps the landmark
path usable alone). 4000 steps of 2048 rows, AdamW 2e-3, wd 1e-4, one-cycle.
Departure from 10.4 in this first check: the landmark features stay in the image frame (not the normalised frame). Label of all
numbers: host float. No device-path line (device frames are not cached).

Usage: flock <gpu.lock> memcap.sh $WT/.venv/bin/python -B -m tools.gaze_eval.arms.arm_d [--only cv0,...] [--steps N]
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from tools.gaze_eval import load_protocol
from tools.gaze_eval.arms import data as D
from tools.gaze_eval.arms import models as M
from tools.gaze_eval.arms import patches as PT
from tools.gaze_eval.arms.run import OUT, folds

P_DROP = 0.3
LM_W = 96                   # landmark body width (design choice: whole graph <= 100 KB int8 weights, orchestrator)
CH = (12, 24, 48, 48)       # eye-branch channels
STEPS, BATCH, LR = 4000, 2048, 2e-3


class EyeNet(nn.Module):
    def __init__(self):
        super().__init__()
        ch = (1,) + CH
        self.convs = nn.ModuleList(nn.Conv2d(a, b, 3, 2, 1) for a, b in zip(ch[:-1], ch[1:]))
        self.head = nn.Linear(CH[-1] + LM_W, 3)          # patch embedding with the landmark / head features beside it
        with torch.no_grad():
            self.head.bias.copy_(torch.tensor([0.0, 0.0, -1.0]))

    def forward(self, x, h):
        for c in self.convs:
            x = Fn.relu(c(x))
        z = x.mean((2, 3))
        return z, Fn.normalize(self.head(torch.cat([z, h], 1)), dim=-1)


class Hybrid(nn.Module):
    def __init__(self):
        super().__init__()
        self.lm = nn.Sequential(nn.Linear(401, LM_W), nn.ReLU(), nn.Linear(LM_W, LM_W), nn.ReLU())
        self.lm_head = nn.Linear(LM_W, 3)
        with torch.no_grad():
            self.lm_head.bias.copy_(torch.tensor([0.0, 0.0, -1.0]))
        self.eye = EyeNet()
        self.gate = nn.Sequential(nn.Linear(LM_W + 2 * CH[-1], 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x, patches, Rn, ray, has):
        """x (B, 401); patches (B, 2, 36, 60) float in [-0.5, 0.5]; Rn (B, 2, 3, 3); ray (B, 3); has (B,) bool.
        Returns g (ray frame), g_lm, g_n (B, 2, 3)."""
        h = self.lm(x)
        g_lm = Fn.normalize(self.lm_head(h), dim=-1)
        B = len(x)
        pr = patches[:, 0:1]
        pl = torch.flip(patches[:, 1:2], dims=[3])                 # mirror the left eye onto the right-eye layout
        z, gn = self.eye(torch.cat([pr, pl], 0), torch.cat([h, h], 0))
        flipx = torch.tensor([-1.0, 1.0, 1.0], device=x.device)
        gn = torch.stack([gn[:B], gn[B:] * flipx], 1)
        zz = torch.cat([z[:B], z[B:]], 1)
        alpha = torch.sigmoid(self.gate(torch.cat([h, zz], 1)))[:, 0] * has.float()
        Rr = M.ray_rot_t(ray)
        ge = (Rr[:, None] @ Rn.transpose(-1, -2) @ gn[..., None])[..., 0]   # each eye's gaze in the ray frame
        gp = Fn.normalize(ge.mean(1), dim=-1)
        g = Fn.normalize(alpha[:, None] * gp + (1 - alpha[:, None]) * g_lm, dim=-1)
        return g, g_lm, gn

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


class HybridV2(nn.Module):
    """Hybrid v2 (variant_log.json, the one repair): frozen ridge V6 base plus a patch correction.
    g = unit(g_ridge + has * c), c = mean over eyes of Rn(ray) R_n^T c_n (c_n from the shared eye branch, in that eye's normalised frame, with the
    landmark hidden beside it). The correction head starts at zero; without a usable patch (has = 0) g IS ridge V6 exactly."""

    def __init__(self, W):
        super().__init__()
        self.register_buffer("W", W)                       # (402, 3) ridge V6 of this training fold, frozen
        self.lm = nn.Sequential(nn.Linear(401, LM_W), nn.ReLU(), nn.Linear(LM_W, LM_W), nn.ReLU())
        self.eye = EyeNet()
        with torch.no_grad():
            self.eye.head.weight.zero_()
            self.eye.head.bias.zero_()

    def forward(self, x, patches, Rn, ray, has):
        g0 = Fn.normalize(torch.cat([x, torch.ones(len(x), 1, device=x.device)], 1) @ self.W, dim=-1)
        h = self.lm(x)
        B = len(x)
        pr = patches[:, 0:1]
        pl = torch.flip(patches[:, 1:2], dims=[3])
        hh = torch.cat([h, h], 0)
        y = torch.cat([pr, pl], 0)
        for c in self.eye.convs:
            y = Fn.relu(c(y))
        cn = self.eye.head(torch.cat([y.mean((2, 3)), hh], 1))          # unnormalised correction, normalised eye frame
        flipx = torch.tensor([-1.0, 1.0, 1.0], device=x.device)
        cn = torch.stack([cn[:B], cn[B:] * flipx], 1)
        Rr = M.ray_rot_t(ray)
        ce = (Rr[:, None] @ Rn.transpose(-1, -2) @ cn[..., None])[..., 0] * has.float()[:, None, None]
        g = Fn.normalize(g0 + ce.mean(1), dim=-1)
        g_eyes = Fn.normalize(g0[:, None] + ce, dim=-1)
        return g, g0, g_eyes

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


DEV_IOD = {"lbw": 91.0, "mpiifacegaze": 122.0, "sjtugaze": 38.9, "columbia": 27.1}   # device-scale IOD medians (M1 baseline_dev)
JIT_PX, JIT_SCALE, JIT_ROT_DEG = 1.5, 0.03, 2.0   # alignment jitter in patch px (design choice: eye-token landmark rms 0.011-0.028
                                                  # IOD units at IOD 120-45 px, results/a3/noise.json, x IOD_REF 91 px = 1-2.5 px)


def _patch_tensor(Pt, j, gen, augment, iod_dev=None, mask=False):
    """Patches as float. Augmentation (training): alignment jitter (affine: shift, scale, roll), face-size resolution loss to a
    target IOD u ~ log-uniform(40, 120) px (area down-sample by u / IOD_REF then bilinear up, only when u is below the row's own
    device IOD and IOD_REF), Gaussian noise SD U(0, 0.03), brightness gain U(0.7, 1.3) and offset U(-0.1, 0.1).
    mask: the glasses check, everything outside the central 40 x 18 px eye box set to the patch mean."""
    p = Pt[j.to(Pt.device)].to(j.device).float() / 255.0 - 0.5
    B = len(j)
    p = p.reshape(B * 2, 1, PT.PATCH_H, PT.PATCH_W)
    dev = p.device
    if augment:
        n = B * 2
        r = lambda *s: torch.rand(*s, generator=gen, device=dev)  # noqa: E731
        z = lambda *s: torch.randn(*s, generator=gen, device=dev)  # noqa: E731
        th = z(n) * np.radians(JIT_ROT_DEG)
        sc = 1 + z(n) * JIT_SCALE
        tx, ty = z(n) * JIT_PX * 2 / PT.PATCH_W, z(n) * JIT_PX * 2 / PT.PATCH_H
        A = torch.stack([torch.stack([sc * torch.cos(th), -sc * torch.sin(th) * PT.PATCH_H / PT.PATCH_W, tx], 1),
                         torch.stack([sc * torch.sin(th) * PT.PATCH_W / PT.PATCH_H, sc * torch.cos(th), ty], 1)], 1)
        grid = Fn.affine_grid(A, p.shape, align_corners=False)
        p = Fn.grid_sample(p, grid, padding_mode="border", align_corners=False)
        u = torch.exp(np.log(40.0) + r(B) * (np.log(120.0) - np.log(40.0)))
        f = torch.clamp(torch.minimum(u, iod_dev) / PT.IOD_REF, max=1.0).repeat_interleave(2)
        for lo, hi in ((0.25, 0.45), (0.45, 0.65), (0.65, 0.85), (0.85, 0.97)):
            m = (f >= lo) & (f < hi)
            if m.any():
                fm = 0.5 * (lo + hi)
                q = Fn.interpolate(p[m], scale_factor=fm, mode="area")
                p[m] = Fn.interpolate(q, size=(PT.PATCH_H, PT.PATCH_W), mode="bilinear", align_corners=False)
        p = p + z(*p.shape) * (r(n, 1, 1, 1) * 0.03)
        p = p * (0.7 + 0.6 * r(n, 1, 1, 1)) + (r(n, 1, 1, 1) - 0.5) * 0.2
    if mask:
        keep = torch.zeros(1, 1, PT.PATCH_H, PT.PATCH_W, device=dev, dtype=torch.bool)
        keep[..., 9:27, 10:50] = True
        p = torch.where(keep, p, p.mean((2, 3), keepdim=True))
    return p.reshape(B, 2, PT.PATCH_H, PT.PATCH_W)


V2_WD = 0.05               # v2 correction branch weight decay (design choice: keep the correction small, orchestrator)


def train_d(pool, Pt, Rnt, hast, iodt, train_mask, steps=STEPS, batch=BATCH, seed=D.SEED, log=None, W=None):
    dev = pool.dev
    torch.manual_seed(seed)
    net = (Hybrid() if W is None else HybridV2(W)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4 if W is None else V2_WD)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.05)
    smp = M.Sampler(pool, train_mask, seed, dev)
    for step in range(steps):
        x, H, y = smp.batch(batch)
        j, ray, gcam = smp.last
        has = hast[j] & (torch.rand(len(j), generator=smp.gen, device=dev) >= P_DROP)
        p = _patch_tensor(Pt, j, smp.gen, True, iodt[j])
        Rn = Rnt[j]
        if W is not None:                # v2: g and each eye's corrected output against the label (ray frame)
            g, _, ge = net(x, p, Rn, ray, has)
            loss = (1 - (g * y).sum(1)).mean() + 0.5 * (1 - (ge * y[:, None]).sum(-1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if log and (step + 1) % 1000 == 0:
                log(f"  step {step + 1}/{steps} loss {loss.item():.5f}")
            continue
        g, g_lm, gn = net(x, p, Rn, ray, has)
        tgt_n = (Rn @ gcam[:, None, :, None])[..., 0]
        eye_loss = ((1 - (gn * tgt_n).sum(-1)).mean(1) * hast[j].float()).sum() / hast[j].float().sum().clamp_min(1)
        loss = (1 - (g * y).sum(1)).mean() + 0.5 * eye_loss + 0.2 * (1 - (g_lm * y).sum(1)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if log and (step + 1) % 1000 == 0:
            log(f"  step {step + 1}/{steps} loss {loss.item():.5f}")
    return net.eval()


@torch.no_grad()
def predict_d(net, pool, Pt, Rnt, hast, idx, mode="full"):
    """mode: full; mask (patch outside the central eye box flattened: the glasses check); none (no patch: landmark path)."""
    out = []
    for i in range(0, len(idx), 32768):
        j = torch.as_tensor(idx[i:i + 32768], device=pool.dev)
        x = pool.inputs(pool.F[j], pool.H[j])
        has = hast[j] & (mode != "none")
        g, _, _ = net(x, _patch_tensor(Pt, j, None, False, mask=mode == "mask"), Rnt[j], pool.ray[j], has)
        out.append((M.ray_rot_t(pool.ray[j]).transpose(1, 2) @ g[..., None])[..., 0].cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--only", default="")
    ap.add_argument("--focal-jitter", type=float, default=0.0)      # V1 fix (arms/ablate.py): no label-only focal jitter
    ap.add_argument("--head-noise-mode", default="add")
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--v2", action="store_true")                     # hybrid v2: frozen ridge V6 base + patch correction
    ap.add_argument("--device", default="")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--lodo-lbw", action="store_true")   # glasses check: one extra fold with every LBW subject held out (not part of
                                                         # the LODO aggregate; own file, full / mask / no-patch predictions on LBW)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    M.FOCAL_JITTER, M.HEAD_NOISE_MODE = a.focal_jitter, a.head_noise_mode
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    d, _ = D.load_pool()
    D.check_pool(d, load_protocol())
    P, Rn, has = PT.load_for_pool(d)
    pool = M.Pool(d, dev)
    Pt = torch.as_tensor(P, device=dev)
    Rnt = torch.as_tensor(Rn, device=dev)
    hast = torch.as_tensor(has, device=dev)
    med_native = {s: float(np.median(d["iod"][d["set"] == s])) for s in DEV_IOD}
    iod_dev = np.array([d["iod"][i] * DEV_IOD[s] / med_native[s] if s in DEV_IOD else 0.0 for i, s in enumerate(d["set"])], np.float32)
    iodt = torch.as_tensor(iod_dev, device=dev)
    fl = folds(d)
    if a.lodo_lbw:
        fl = {"lodo_lbw": (d["set"] != "lbw", d["set"] == "lbw")}
    if a.only:
        fl = {k: v for k, v in fl.items() if k in a.only.split(",")}
    sfx = "_lodo_lbw" if a.lodo_lbw else ""
    path = OUT / (f"preds_arm_d2{sfx}.npz" if a.v2 else f"preds_arm_d{sfx}.npz" if a.lodo_lbw else "preds_arm_d.npz" if dev == "cuda" else "smoke_arm_d.npz")
    Wz = np.load(OUT / "W_ridge_v6.npz") if a.v2 else None
    n = len(d["F"])
    keys = ("cv", "loco", "lodo", "cv_mask", "cv_none")
    pr = dict(np.load(path)) if path.exists() else {k: np.full((n, 3), np.nan, np.float32) for k in keys}
    meta = dict(variant="v2" if a.v2 else "v1", device=dev, steps=a.steps, batch=a.batch, focal_jitter=a.focal_jitter, head_noise_mode=a.head_noise_mode, rows_with_patches={s: int(has[d["set"] == s].sum()) for s in D.TRAIN_SETS}, folds={})
    for fname, (tr, te) in fl.items():
        t0 = time.time()
        W = torch.as_tensor(Wz[fname], device=dev) if a.v2 else None
        net = train_d(pool, Pt, Rnt, hast, iodt, tr, steps=a.steps, batch=a.batch, log=lambda m: print(fname, m, flush=True), W=W)
        kind = "cv" if fname.startswith("cv") or a.lodo_lbw else fname.split("_")[0]
        pr[kind][te] = predict_d(net, pool, Pt, Rnt, hast, np.flatnonzero(te))
        if kind == "cv" or a.lodo_lbw:   # glasses check and landmark-path-only line, LBW and MPIIFaceGaze rows
            sel = np.flatnonzero(te & np.isin(d["set"], ["lbw", "mpiifacegaze"]))
            pr["cv_mask"][sel] = predict_d(net, pool, Pt, Rnt, hast, sel, "mask")
            pr["cv_none"][sel] = predict_d(net, pool, Pt, Rnt, hast, sel, "none")
        if fname == "cv0" and not a.lodo_lbw:
            torch.save(net.state_dict(), OUT / ("model_arm_d2_cv0.pt" if a.v2 else "model_arm_d_cv0.pt"))
            meta["params"] = net.n_params()
        meta["folds"][fname] = dict(train_rows=int(tr.sum()), test_rows=int(te.sum()), seconds=round(time.time() - t0, 1))
        print(fname, meta["folds"][fname], flush=True)
        np.savez(path, **pr)
        (OUT / (f"run_arm_d2{sfx}_meta.json" if a.v2 else f"run_arm_d{sfx}_meta.json")).write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
