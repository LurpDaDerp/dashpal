"""Arm models and the training engine (torch). Inputs are rebuilt from the face-normalised token positions F after augmentation.

Arms:
  (b) "fc_b<h>": MLP [392 features, 9 head-rotation numbers H (ray frame)] -> h -> h -> 3, output g_ray = unit(out);
  (c) "fc_c<h>": the same MLP body, output e = unit(out) (eye-in-head, head frame), g_ray = H e with H the head rotation fed to it
      (the device's own matrix head, so the device computes g = R e with its geometric R);
  ridge baselines "ridge_b" (g_ray from [features, H]) and "ridge_c" (e = H^T g_ray from [features, H], g = H e).
Hidden widths 128 / 256 / 512 give about 70 K / 170 K / 470 K parameters (int8: the same number of weight bytes).

Augmentation (training rows only; design choices, each with its reason):
  - face size (PROTOCOL 12.4): with probability 0.8 a target outer-corner IOD u ~ log-uniform(40, 120) px; a row whose native
    IOD is above u gets a paired residual (dF, dH) of a re-detection at the nearest sweep level (noise.py), dF scaled by
    sigma(u) / sigma(L) with sigma the measured rms per level interpolated in log-log (extrapolated below 45 px with the 45-60 slope);
  - head rotation noise about 3 deg (ADDENDUM_2 A3): a random rotation, per-axis sigma 1.75 deg (rms angle 3.0 deg);
  - focal jitter (the device lens is uncalibrated): the landmark ray's tangent scaled by 1 / (1 + d), d ~ U(-0.15, 0.15)
    (inside the protocol's +-20 % sweep); the target is the label in the jittered ray frame.
Sampling: each set is drawn with probability proportional to sqrt(rows) (design choice: big video sets do not drown the small
ones, small sets are not repeated hundreds of times).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from tools.gaze_eval.arms import data as D
from tools.gaze_eval.arms import noise as N

ROT_SIGMA_DEG = 1.75
FOCAL_JITTER = 0.15
P_SCALE = 0.8
IOD_RANGE = (40.0, 120.0)
HEAD_NOISE_MODE = "add"   # "add": 3 deg noise on every row (A3 first table); "either": only on rows without a sweep head residual
USE_DH = True             # apply the paired sweep head residual dH with the face-size residual


# ------------------------------------------------------------------------------------------------ torch geometry
def ray_rot_t(a):
    """Roll-free rotation taking unit ray a to +z (cside.ray_rotation), torch (N, 3) -> (N, 3, 3)."""
    a = Fn.normalize(a, dim=-1)
    v = torch.stack([a[:, 1], -a[:, 0], torch.zeros_like(a[:, 0])], -1)
    z = torch.zeros_like(a[:, 0])
    vx = torch.stack([torch.stack([z, -v[:, 2], v[:, 1]], -1), torch.stack([v[:, 2], z, -v[:, 0]], -1),
                      torch.stack([-v[:, 1], v[:, 0], z], -1)], 1)
    return torch.eye(3, device=a.device)[None] + vx + vx @ vx / (1.0 + a[:, 2])[:, None, None]


def small_rot(n, sigma_deg, gen, device):
    w = torch.randn(n, 3, generator=gen, device=device) * math.radians(sigma_deg)
    th = w.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    k = w / th
    z = torch.zeros(n, device=device)
    K = torch.stack([torch.stack([z, -k[:, 2], k[:, 1]], -1), torch.stack([k[:, 2], z, -k[:, 0]], -1),
                     torch.stack([-k[:, 1], k[:, 0], z], -1)], 1)
    s, c = torch.sin(th)[..., None], torch.cos(th)[..., None]
    return torch.eye(3, device=device)[None] + s * K + (1 - c) * K @ K


# ------------------------------------------------------------------------------------------------ models
class FC(nn.Module):
    def __init__(self, hidden=256, arm="b", n_in=392 + 9):
        super().__init__()
        self.arm, self.hidden = arm, hidden
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 3))
        with torch.no_grad():
            self.net[-1].bias.copy_(torch.tensor([0.0, 0.0, -1.0]))

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, x, H):
        o = Fn.normalize(self.net(x), dim=-1)
        if self.arm == "c":
            o = Fn.normalize((H.reshape(-1, 3, 3) @ o[..., None])[..., 0], dim=-1)
        return o


# ------------------------------------------------------------------------------------------------ engine
class Pool:
    """The pooled rows on the GPU plus the per-row metadata the folds need."""

    def __init__(self, d, device):
        self.d = d
        self.dev = device
        t = lambda a: torch.as_tensor(np.asarray(a), device=device)  # noqa: E731
        self.F = t(d["F"].astype(np.float32))
        self.H = t(d["H"].astype(np.float32))
        self.ray = t(d["ray"].astype(np.float32))
        self.label = t(d["label"].astype(np.float32))
        self.iod = t(d["iod"].astype(np.float32))
        self.key = np.char.add(np.char.add(d["set"].astype(str), ":"), d["subject"].astype(str))
        nz = N.load()
        self.levels = np.array(N.LEVELS, np.float64)
        self.noise = {L: dict(dF=t(v["dF"]), dH=t(v["dH"]), sub=v["sub"]) for L, v in nz.items()}
        rms = np.array([np.sqrt(np.mean(v["dF"].astype(np.float64) ** 2)) for v in nz.values()])
        self.sig_logL, self.sig_log = np.log(self.levels), np.log(rms)
        feat = D.features_from_F(d["F"][::20].astype(np.float64)).reshape(-1, 392)
        self.mu = t(feat.mean(0).astype(np.float32))
        self.sd = t((feat.std(0) + 1e-6).astype(np.float32))

    def sigma(self, u):
        lu = np.log(u)
        x, y = self.sig_logL, self.sig_log
        slope_lo = (y[1] - y[0]) / (x[1] - x[0])
        return np.exp(np.where(lu < x[0], y[0] + slope_lo * (lu - x[0]), np.interp(lu, x, y)))

    def inputs(self, F, H):
        f = D.features_from_F(F).reshape(len(F), 392)
        return torch.cat([(f - self.mu) / self.sd, H], 1)


class Sampler:
    def __init__(self, pool, train_mask, seed, device):
        self.pool = pool
        idx = np.flatnonzero(train_mask)
        sets = pool.d["set"][idx]
        w = np.zeros(len(idx))
        for s in np.unique(sets):
            m = sets == s
            w[m] = np.sqrt(m.sum()) / m.sum()
        self.idx = torch.as_tensor(idx, device=device)
        self.p = torch.as_tensor(w / w.sum(), device=device, dtype=torch.float32)
        allowed = set(pool.key[idx].tolist())
        self.nidx = {L: torch.as_tensor(np.flatnonzero(np.isin(v["sub"], list(allowed))), device=device)
                     for L, v in pool.noise.items()}
        self.gen = torch.Generator(device=device).manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.dev = device

    def landmark_noise(self, j, F):
        """Hook for extra landmark noise on the face-normalised coordinates (V9, amendment 7); identity here."""
        return F

    def batch(self, n, augment=True):
        P = self.pool
        j = self.idx[torch.multinomial(self.p, n, replacement=True, generator=self.gen)]
        F, H, ray, g = P.F[j].clone(), P.H[j].reshape(-1, 3, 3).clone(), P.ray[j], P.label[j]
        if augment:
            u = np.exp(self.rng.uniform(np.log(IOD_RANGE[0]), np.log(IOD_RANGE[1]), n))
            iod = P.iod[j].cpu().numpy()
            use = (self.rng.random(n) < P_SCALE) & (iod > u)
            lvl = np.abs(np.log(u)[:, None] - np.log(P.levels)[None]).argmin(1)
            for li, L in enumerate(N.LEVELS):
                m = np.flatnonzero(use & (lvl == li))
                if len(m) == 0 or len(self.nidx[L]) == 0:
                    continue
                k = self.nidx[L][torch.randint(len(self.nidx[L]), (len(m),), generator=self.gen, device=self.dev)]
                sc = torch.as_tensor(P.sigma(u[m]) / np.exp(P.sig_log[li]), device=self.dev, dtype=torch.float32)
                mt = torch.as_tensor(m, device=self.dev)
                F[mt] = F[mt] + P.noise[L]["dF"][k].float() * sc[:, None, None]
                if USE_DH:
                    H[mt] = P.noise[L]["dH"][k].float() @ H[mt]
            Rnz = small_rot(n, ROT_SIGMA_DEG, self.gen, self.dev)
            if HEAD_NOISE_MODE == "either" and USE_DH:
                got = torch.as_tensor(use & np.isin(lvl, [li for li, L in enumerate(N.LEVELS) if len(self.nidx[L])]), device=self.dev)
                Rnz[got] = torch.eye(3, device=self.dev)
            H = Rnz @ H
            d = (torch.rand(n, generator=self.gen, device=self.dev) * 2 - 1) * FOCAL_JITTER
            ray = torch.cat([ray[:, :2] / ray[:, 2:3] / (1 + d[:, None]), torch.ones(n, 1, device=self.dev)], 1)
            F = self.landmark_noise(j, F)
        y = (ray_rot_t(ray) @ g[..., None])[..., 0]
        self.last = (j, ray, g)          # row indices, (jittered) ray and camera-frame label of this batch (arm d uses them)
        return P.inputs(F, H.reshape(-1, 9)), H.reshape(-1, 9), y


def train_fc(pool, train_mask, configs, steps=12000, batch=2048, lr=2e-3, wd=1e-4, seed=D.SEED, log=None):
    """Train several FC models in lockstep on the same augmented batches. configs: {name: (arm, hidden)}."""
    dev = pool.dev
    torch.manual_seed(seed)
    models = {k: FC(h, a).to(dev) for k, (a, h) in configs.items()}
    opts = {k: torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd) for k, m in models.items()}
    scheds = {k: torch.optim.lr_scheduler.OneCycleLR(o, max_lr=lr, total_steps=steps, pct_start=0.05) for k, o in opts.items()}
    smp = Sampler(pool, train_mask, seed, dev)
    for step in range(steps):
        x, H, y = smp.batch(batch)
        for k, m in models.items():
            p = m(x, H)
            loss = (1 - (p * y).sum(1)).mean()
            opts[k].zero_grad(set_to_none=True)
            loss.backward()
            opts[k].step()
            scheds[k].step()
        if log and (step + 1) % 3000 == 0:
            log(f"  step {step + 1}/{steps} loss {loss.item():.5f}")
    for m in models.values():
        m.eval()
    return models


@torch.no_grad()
def predict_fc(model, pool, F, H, ray):
    """F (N, 98, 2), H (N, 9), ray (N, 3) numpy -> g_cam (N, 3) numpy (no augmentation)."""
    dev = pool.dev
    out = []
    for i in range(0, len(F), 65536):
        f = torch.as_tensor(np.asarray(F[i:i + 65536], np.float32), device=dev)
        h = torch.as_tensor(np.asarray(H[i:i + 65536], np.float32), device=dev)
        r = torch.as_tensor(np.asarray(ray[i:i + 65536], np.float32), device=dev)
        g = model(pool.inputs(f, h), h)
        out.append((ray_rot_t(r).transpose(1, 2) @ g[..., None])[..., 0].cpu().numpy())
    return np.concatenate(out).astype(np.float64)


# ------------------------------------------------------------------------------------------------ ridge (on augmented copies)
def train_ridge(pool, train_mask, copies=2, lam=1e-2, seed=D.SEED):
    """Closed-form ridge for arms b and c on [standardised features, H, 1], trained on `copies` augmented draws of the training
    rows (same augmentation as the FC arms). lam: on standardised inputs, times the row count (design choice: light shrinkage,
    the 401 inputs are far fewer than the rows)."""
    smp = Sampler(pool, train_mask, seed, pool.dev)
    n = int(train_mask.sum())
    dev = pool.dev
    XtX = torch.zeros(402, 402, device=dev, dtype=torch.float64)
    Xty = {a: torch.zeros(402, 3, device=dev, dtype=torch.float64) for a in "bc"}
    for _ in range(copies):
        for i in range(0, n, 65536):
            x, H, y = smp.batch(min(65536, n - i))
            X = torch.cat([x, torch.ones(len(x), 1, device=dev)], 1).double()
            XtX += X.T @ X
            e = (H.reshape(-1, 3, 3).transpose(1, 2) @ y[..., None])[..., 0]
            Xty["b"] += X.T @ y.double()
            Xty["c"] += X.T @ e.double()
    reg = lam * XtX.diagonal().mean() * torch.eye(402, device=dev, dtype=torch.float64)
    reg[-1, -1] = 0
    return {a: torch.linalg.solve(XtX + reg, Xty[a]).float() for a in "bc"}


class RidgeModel(nn.Module):
    def __init__(self, W, arm):
        super().__init__()
        self.W, self.arm = W, arm

    def forward(self, x, H):
        o = Fn.normalize(torch.cat([x, torch.ones(len(x), 1, device=x.device)], 1) @ self.W, dim=-1)
        if self.arm == "c":
            o = Fn.normalize((H.reshape(-1, 3, 3) @ o[..., None])[..., 0], dim=-1)
        return o
