#!/usr/bin/env python3
"""Distil a landmark student (R192 / P192) from the float FaceLandmarker v2 teacher, with quantisation-aware fine-tuning.

Data: the distillation cache (build_cache.py), merged once into memory-mapped arrays (<cache>/merged/). A monitor split of
whole distillation subjects (10 % per set, seeded; never gate-set or sealed subjects, which are not in the cache at all) gives
the training curves; the amendment-4 decision is the gate evaluation (gate_eval.py) on the gate set, not this split.

Student: graph.build_student (fresh init, every teacher weight copied). Loss (weights are design choices):
  lm     smooth-L1 on x, y of all 478 landmarks in units of the teacher's eye width (eye and iris points x 4, z x 0.25)
  pres   BCE of the presence logit against the teacher's sigmoid
  iris   iris-centre distance / teacher eye width (G1 quantity)
  lid    |eyelid gap share student - teacher| (G2 quantity)
  ear    |EAR student - EAR teacher| on the 6-point EAR (G3 proxy)
  rot    angle of the Procrustes rotation between student and teacher 3-D landmarks of a rigid set (G4 proxy)
Sampling: every sample weighted by 1 / count of its PROTOCOL 8 mount cell (teacher head yaw edges -30, -10, 10, 30; pitch
-20, -10, 10, 20), capped at 5 x the median weight, so all mount cells are seen. Online photometric augmentation (brightness,
contrast, gamma, noise) and grey-replicated input for 25 % of each batch (design choice, orchestrator: night mode and the
injected stills of the on-device check are grey): BT.601 luma copied to all three channels, which is what the device's
YUV -> RGB gives for U = V = 128; the input stays three channels.
QAT: `attach_fake_quant(net, prec)` with prec "int8" (int8 activations, int16 heads, as l2_candidates' int8) or "a16w8" (every
activation int16); weights per-output-channel symmetric int8, activations per-tensor (int8 asymmetric / int16 symmetric) with
EMA min / max ranges; straight-through rounding. The export (export.py, .venv-models) re-calibrates on cache crops and runs Vela.

Monitors per evaluation (host float or host fake-quant, monitor split): G1 iris share median / p95, G2 lid-gap median,
G3 open-call agreement (6-point EAR, engine rule), G4 head-rotation angle median / p95 (device measurement stage on the decoded
landmarks), G6 presence drop share. Logged to <run>/log.jsonl.

    flock /home/lurpd/DevelopmentWSL2/gaze-deploy/runs/gpu.lock /home/lurpd/DevelopmentWSL2/gaze-2/outputs/memcap/memcap.sh \\
        env PYTHONPATH=$WT .venv/bin/python -B tools/models/student/train.py --name R192 --run build_models/student/runs/r192
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import gates as GT  # noqa: E402
import graph  # noqa: E402

EYE_PTS = [33, 7, 163, 144, 145, 153, 154, 155, 133, 246, 161, 160, 159, 158, 157, 173,
           263, 249, 390, 373, 374, 380, 381, 382, 362, 466, 388, 387, 386, 385, 384, 398] + list(range(468, 478))
EAR_PTS = ((33, 160, 158, 133, 153, 144), (362, 385, 387, 263, 373, 380))
RIGID = [1, 4, 6, 10, 33, 133, 151, 152, 168, 197, 234, 263, 362, 454, 9, 8]      # nose, forehead, chin, eye corners, cheeks
GREY_SHARE = 0.25                       # design choice (orchestrator)
LUMA = (0.299, 0.587, 0.114)            # BT.601 (the device frame is BT.601 full range)
YAW_EDGES, PITCH_EDGES = (-30, -10, 10, 30), (-20, -10, 10, 20)
LOSS_W = {"lm": 1.0, "pres": 0.1, "iris": 2.0, "lid": 2.0, "ear": 1.0, "rot": 0.05}
FIELDS = ("crop", "lm_t192", "logit_t", "head_ypr_t", "head_R_t", "roi", "K_dev", "lm_t")


# ----------------------------------------------------------------------------- data
def merge(cache: Path) -> Path:
    """<cache>/merged/<field>.npy (memory-mapped) + meta.npz (set, subject) from the per-subject shards; idempotent."""
    out = cache / "merged"
    if (out / "done").exists():
        return out
    out.mkdir(exist_ok=True)
    files = sorted(cache.glob("*/*.npz"))
    files = [f for f in files if f.parent.name != "merged" and ".tmp." not in f.name]
    n = sum(len(np.load(f)["set"]) for f in files)
    mm = {}
    for f in files:
        z = np.load(f)
        for k in FIELDS:
            if k not in mm:
                mm[k] = np.lib.format.open_memmap(out / f"{k}.npy", "w+", z[k].dtype, (n,) + z[k].shape[1:])
    pos, sets, subs = 0, [], []
    for f in files:
        z = np.load(f)
        m = len(z["set"])
        for k in FIELDS:
            mm[k][pos:pos + m] = z[k]
        sets.append(z["set"])
        subs.append(z["subject"])
        pos += m
    for v in mm.values():
        v.flush()
    np.savez(out / "meta.npz", set=np.concatenate(sets), subject=np.concatenate(subs))
    (out / "done").write_text(str(n))
    return out


def load(cache: Path) -> dict:
    m = merge(cache)
    d = {k: np.load(m / f"{k}.npy", mmap_mode="r") for k in FIELDS}
    meta = np.load(m / "meta.npz")
    d["set"], d["subject"] = meta["set"].astype(str), meta["subject"].astype(str)
    return d


def monitor_split(sets, subjects, share=0.1, seed=20261205) -> np.ndarray:
    """Boolean mask of the monitor rows: share of each set's subjects (at least 1), seeded."""
    mask = np.zeros(len(sets), bool)
    for s in np.unique(sets):
        subs = np.unique(subjects[sets == s])
        k = max(1, int(round(share * len(subs))))
        pick = np.random.default_rng([seed, len(s)]).choice(subs, k, replace=False)
        mask |= (sets == s) & np.isin(subjects, pick)
    return mask


def mount_weights(ypr: np.ndarray, cap: float = 5.0) -> np.ndarray:
    yb = np.digitize(np.nan_to_num(ypr[:, 0]), YAW_EDGES)
    pb = np.digitize(np.nan_to_num(ypr[:, 1]), PITCH_EDGES)
    cell = yb * 10 + pb
    _, inv, cnt = np.unique(cell, return_inverse=True, return_counts=True)
    w = 1.0 / cnt[inv]
    w = np.minimum(w, cap * np.median(w))
    return w / w.sum()


def photometric(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """x: B x H x W x 3 in 0..1 on the device. Brightness / contrast +-20 %, gamma 0.7..1.4, noise 0..4 levels, then grey
    (BT.601 luma replicated to R, G, B) on a GREY_SHARE of the batch (exact count, random rows)."""
    B = x.shape[0]
    dev = x.device
    r = lambda lo, hi: (torch.rand(B, 1, 1, 1, generator=gen) * (hi - lo) + lo).to(dev)  # noqa: E731
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - m) * r(0.8, 1.2) + m * r(0.8, 1.2)
    x = x.clamp(1e-4, 1).pow(r(0.7, 1.4))
    x = (x + torch.randn(x.shape, generator=gen).to(dev) * r(0, 4.0 / 255)).clamp(0, 1)
    return to_grey(x, torch.randperm(B, generator=gen)[:int(round(GREY_SHARE * B))].to(dev))


def to_grey(x: torch.Tensor, rows=None) -> torch.Tensor:
    """BT.601 luma replicated to the three channels (U = V = 128 through the device's YUV -> RGB), on the given rows."""
    y = (x * torch.tensor(LUMA, device=x.device, dtype=x.dtype)).sum(-1, keepdim=True).expand_as(x)
    if rows is None:
        return y.contiguous()
    x = x.clone()
    x[rows] = y[rows]
    return x


# ----------------------------------------------------------------------------- derived quantities (torch, crop units)
def eye_width(lm):
    return torch.stack([(lm[:, 33, :2] - lm[:, 133, :2]).norm(dim=-1), (lm[:, 263, :2] - lm[:, 362, :2]).norm(dim=-1)], -1)


def iris_share(lm_s, lm_t):
    w = eye_width(lm_t)
    return torch.stack([(lm_s[:, 468, :2] - lm_t[:, 468, :2]).norm(dim=-1), (lm_s[:, 473, :2] - lm_t[:, 473, :2]).norm(dim=-1)], -1) / w


def lid_share(lm):
    w = eye_width(lm)
    return torch.stack([(lm[:, 159, :2] - lm[:, 145, :2]).norm(dim=-1), (lm[:, 386, :2] - lm[:, 374, :2]).norm(dim=-1)], -1) / w


def ear6(lm):
    out = []
    for p in EAR_PTS:
        P = lm[:, list(p), :2]
        out.append(((P[:, 1] - P[:, 5]).norm(dim=-1) + (P[:, 2] - P[:, 4]).norm(dim=-1)) / (2 * (P[:, 0] - P[:, 3]).norm(dim=-1)))
    return torch.stack(out, -1)


def procrustes_angle(a, b):
    """Rotation angle (rad) of the best rigid fit of b onto a, (B, N, 3) point sets."""
    a = a - a.mean(1, keepdim=True)
    b = b - b.mean(1, keepdim=True)
    H = b.transpose(1, 2) @ a
    U, S, Vh = torch.linalg.svd(H)
    d = torch.sign(torch.det(Vh.transpose(1, 2) @ U.transpose(1, 2)))
    D = torch.diag_embed(torch.stack([torch.ones_like(d), torch.ones_like(d), d], -1))
    R = Vh.transpose(1, 2) @ D @ U.transpose(1, 2)
    tr = R.diagonal(dim1=1, dim2=2).sum(-1)
    return torch.acos(((tr - 1) / 2).clamp(-1 + 1e-6, 1 - 1e-6))


def losses(lm_s, logit_s, lm_t, logit_t) -> dict:
    w = eye_width(lm_t).mean(-1).clamp(min=1.0)[:, None, None]
    wt = torch.ones(478, device=lm_s.device)
    wt[EYE_PTS] = 4.0
    d = Fn.smooth_l1_loss(lm_s[..., :2] / w, lm_t[..., :2] / w, reduction="none", beta=0.02).sum(-1)
    dz = Fn.smooth_l1_loss(lm_s[..., 2] / w[..., 0], lm_t[..., 2] / w[..., 0], reduction="none", beta=0.02)
    out = {"lm": ((d + 0.25 * dz) * wt).mean() / wt.mean(),
           "pres": Fn.binary_cross_entropy_with_logits(logit_s, torch.sigmoid(logit_t)),
           "iris": iris_share(lm_s, lm_t).mean(),
           "lid": (lid_share(lm_s) - lid_share(lm_t)).abs().mean(),
           "ear": (ear6(lm_s) - ear6(lm_t)).abs().mean()}
    sc = w[:, :, 0:1]
    out["rot"] = procrustes_angle(lm_t[:, RIGID] / sc, lm_s[:, RIGID] / sc).mean()
    out["total"] = sum(LOSS_W[k] * out[k] for k in LOSS_W)
    return out


# ----------------------------------------------------------------------------- QAT hooks
class _RoundSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch.round(x)

    @staticmethod
    def backward(ctx, g):
        return g


def fake_quant(x, lo, hi, bits):
    lo, hi = min(float(lo), 0.0), max(float(hi), 0.0)
    if bits == 16:
        s = max(-lo, hi, 1e-8) / 32767.0
        return torch.clamp(_RoundSTE.apply(x / s), -32768, 32767) * s
    s = max(hi - lo, 1e-8) / 255.0
    z = round(-128 - lo / s)
    return (torch.clamp(_RoundSTE.apply(x / s) + z, -128, 127) - z) * s


class FakeQuant:
    """Per-tensor activation fake quantisation with EMA ranges (observed in training mode), and per-channel int8 weights."""

    def __init__(self, net: graph.GraphNet, prec: str, momentum: float = 0.01):
        self.prec, self.mom, self.rng = prec, momentum, {}
        heads = self.head_tensors(net)
        self.bits = {}
        for o in net.ops:
            t = o["outputs"][0]
            self.bits[t] = 16 if (prec == "a16w8" or t in heads) else 8
        self.bits[net.spec["input"]] = 8          # u8 / 255 input, exact on int8 / int16 alike
        self.training = True

    @staticmethod
    def head_tensors(net) -> set:
        return set(net.spec["outputs"])

    def act(self, name):
        def h(y, op):
            if self.training:
                lo, hi = float(y.detach().min()), float(y.detach().max())
                if name in self.rng:
                    a, b = self.rng[name]
                    lo, hi = a + self.mom * (lo - a), b + self.mom * (hi - b)
                self.rng[name] = (lo, hi)
            lo, hi = self.rng.get(name, (float(y.min()), float(y.max())))
            return fake_quant(y, lo, hi, self.bits.get(name, 8))
        return h

    @staticmethod
    def weight(key, w, kind):
        if kind[0] != "conv_w":
            return w
        axis_dims = tuple(range(1, w.dim()))
        s = w.detach().abs().amax(dim=axis_dims, keepdim=True).clamp(min=1e-8) / 127.0
        return torch.clamp(_RoundSTE.apply(w / s), -127, 127) * s


def attach_fake_quant(net: graph.GraphNet, prec: str) -> FakeQuant:
    if prec not in ("int8", "a16w8"):
        raise ValueError(prec)
    fq = FakeQuant(net, prec)
    net.hooks = {o["outputs"][0]: fq.act(o["outputs"][0]) for o in net.ops}
    net.weight_hook = FakeQuant.weight
    return fq


def detach_fake_quant(net: graph.GraphNet) -> None:
    net.hooks, net.weight_hook = {}, None


# ----------------------------------------------------------------------------- monitors
def monitor(net, d, idx, device, bs=128, measure=True, grey=False) -> dict:
    """Gate quantities of the current student against the teacher targets on the monitor rows (host float / fake-quant)."""
    net.eval()
    lm_s, lg_s = [], []
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            j = idx[i:i + bs]
            x = torch.tensor(np.asarray(d["crop"][j]), device=device).float() / 255.0
            x = fit(x, getattr(net, "px", 192))
            y = net(to_grey(x) if grey else x)
            lm_s.append(y["Identity"].reshape(-1, 478, 3).cpu().numpy())
            lg_s.append(y["Identity_1"].reshape(-1).cpu().numpy())
    net.train()
    lm_s, lg_s = np.concatenate(lm_s) * (192.0 / getattr(net, "px", 192)), np.concatenate(lg_s)
    lm_t = np.asarray(d["lm_t192"][idx])
    g1 = GT.iris_share(lm_s, lm_t)
    g2 = GT.lid_gap_diff(lm_s, lm_t)
    ts, tt = torch.tensor(lm_s), torch.tensor(lm_t)
    groups = np.char.add(d["set"][idx], d["subject"][idx])
    out = {"G1_median": float(np.median(g1)), "G1_p95": float(np.quantile(g1, 0.95)), "G2_median": float(np.median(g2)),
           "G3_agree_ear6": GT.open_agreement(ear6(ts).numpy(), ear6(tt).numpy(), groups),
           "G6_drop": float(((1 / (1 + np.exp(-lg_s))) < 0.5)[np.asarray(d["logit_t"][idx]) > 0].mean())}
    if measure:
        import frontend as F
        ang = []
        for k, i in enumerate(idx[:400]):
            roi = tuple(float(v) for v in d["roi"][i])
            a, _ = F.decode(lm_s[k] * (256.0 / 192.0), float(lg_s[k]), roi)
            b, _ = F.decode(np.asarray(d["lm_t"][i]), float(d["logit_t"][i]), roi)
            ma, mb = F.measure(a, d["K_dev"][i]), F.measure(b, d["K_dev"][i])
            if ma is not None and mb is not None:
                ang.append(GT.rot_angle_deg(ma["head_R"][None], mb["head_R"][None])[0])
        out["G4_median"] = float(np.median(ang)) if ang else float("nan")
        out["G4_p95"] = float(np.quantile(ang, 0.95)) if ang else float("nan")
    return out


# ----------------------------------------------------------------------------- block feature matching
def fit(x: torch.Tensor, px: int) -> torch.Tensor:
    """B x H x W x 3 crops to px x px (bilinear); the cache stores 192 px crops."""
    if x.shape[1] == px:
        return x
    return torch.nn.functional.interpolate(x.permute(0, 3, 1, 2), size=(px, px), mode="bilinear",
                                           align_corners=False).permute(0, 2, 3, 1).contiguous()


def block_points(teacher: graph.GraphNet) -> list[str]:
    """The residual block outputs: every PReLU whose input is an ADD (the activation after each block), in graph order."""
    ty = {o["outputs"][0]: o["type"] for o in teacher.ops}
    return [o["outputs"][0] for o in teacher.ops if o["type"] == "PRELU" and ty.get(o["inputs"][0]) == "ADD"]


def graph_outputs(net: graph.GraphNet, T: dict) -> dict:
    out = {}
    for n in net.spec["outputs"]:
        y = T[n]
        out[n] = (y.permute(0, 2, 3, 1) if y.dim() == 4 else y).reshape(y.shape[0], -1)
    return out


def lean_capture(net: graph.GraphNet, x: torch.Tensor, keep: list[str], size: dict) -> dict:
    """Forward that frees each tensor after its last use and keeps only `keep`, resized to size[name] (H, W) on capture."""
    if not hasattr(net, "_last_use"):
        net._last_use = {}
        for i, o in enumerate(net.ops):
            for t in o["inputs"]:
                net._last_use[t] = i
    T = {net.spec["input"]: x.permute(0, 3, 1, 2).contiguous()}
    ks, out = set(keep), {}
    for i, o in enumerate(net.ops):
        n = o["outputs"][0]
        T[n] = net.run_op(o, T)
        if n in ks:
            y = T[n]
            hw = size[n]
            out[n] = y if tuple(y.shape[-2:]) == hw else torch.nn.functional.interpolate(
                y, size=hw, mode="bilinear", align_corners=False, antialias=True)
        for t in o["inputs"]:
            if net._last_use.get(t) == i:
                T.pop(t, None)
    return out


def feat_losses(Ts: dict, Tt: dict, pts: list[str]) -> torch.Tensor:
    """Per block: mean squared difference / mean square of the teacher map (scale-free); returns the vector over blocks."""
    return torch.stack([((Ts[n] - Tt[n]) ** 2).mean() / ((Tt[n] ** 2).mean() + 1e-6) for n in pts])


# ----------------------------------------------------------------------------- training
def run_phase(net, d, tr_idx, mon_idx, w, args, device, log, phase: str, epochs: int, lr: float, fq=None, ckpt=None,
              teacher=None, stop=None):
    """teacher: block feature matching (weight args.feat_w, cosine-decayed to 0 over the phase); stop(ep, rec) -> True ends
    the phase after that epoch."""
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)
    steps = max(1, epochs * len(tr_idx) // args.batch)
    if getattr(args, "sched", "onecycle") == "sgdr":
        per_ep = max(1, len(tr_idx) // args.batch)
        sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=args.restart_epochs * per_ep, T_mult=1,
                                                                     eta_min=lr * 0.01)
    else:
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    rng = np.random.default_rng(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    p = w[tr_idx] / w[tr_idx].sum()
    step, t0 = 0, time.time()
    px = getattr(net, "px", 192)
    pts = block_points(teacher) if teacher is not None and args.feat_w > 0 else []
    size = {}
    for ep in range(epochs):
        agg, fsum = {}, None
        for _ in range(len(tr_idx) // args.batch):
            j = np.sort(rng.choice(tr_idx, args.batch, p=p))
            x = torch.tensor(np.asarray(d["crop"][j]), device=device).float() / 255.0
            x = fit(photometric(x, gen), px)
            lm_t = torch.tensor(np.asarray(d["lm_t192"][j]), device=device) * (px / 192.0)
            lg_t = torch.tensor(np.asarray(d["logit_t"][j]), device=device).reshape(-1)
            fw = args.feat_w * 0.5 * (1.0 + math.cos(math.pi * min(1.0, step / steps))) if pts else 0.0
            if fw > 1e-4:
                Ts = net(x, return_all=True)
                if not size:
                    size = {n: tuple(Ts[n].shape[-2:]) for n in pts}
                with torch.no_grad():
                    Tt = lean_capture(teacher, fit(x, 256), pts, size)
                y = graph_outputs(net, Ts)
                fb = feat_losses(Ts, Tt, pts)
                del Ts, Tt
            else:
                y, fb = net(x), None
            L = losses(y["Identity"].reshape(-1, 478, 3) * (192.0 / px), y["Identity_1"].reshape(-1), lm_t * (192.0 / px), lg_t)
            if fb is not None:
                L["feat"] = fb.mean()
                L["total"] = L["total"] + fw * L["feat"]
                fsum = fb.detach() if fsum is None else fsum + fb.detach()
            opt.zero_grad(set_to_none=True)
            L["total"].backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            for k, v in L.items():
                agg[k] = agg.get(k, 0.0) + float(v.detach())
        n = max(1, len(tr_idx) // args.batch)
        fblk = None
        if fsum is not None:
            fblk = [round(float(v) / n, 5) for v in fsum.cpu()]
        if fq is not None:
            fq.training = False
        mon = monitor(net, d, mon_idx, device)
        mon.update({f"grey_{k}": v for k, v in monitor(net, d, mon_idx, device, measure=False, grey=True).items()})
        if fq is not None:
            fq.training = True
        rec = {"phase": phase, "epoch": ep + 1, "step": step, "s": round(time.time() - t0, 1),
               **{f"loss_{k}": v / n for k, v in agg.items()}, **{f"mon_{k}": v for k, v in mon.items()}}
        if fblk is not None:
            rec["feat_w"] = round(fw, 5)
            rec["loss_feat_blocks"] = fblk
        log(rec)
        if ckpt is not None and args.ckpt_every and (ep + 1) % args.ckpt_every == 0 and ep + 1 < epochs:
            ckpt(ep + 1)
        if stop is not None and stop(ep + 1, rec):
            log({"phase": phase, "stopped_after_epoch": ep + 1})
            break


def save_weights(net, path: Path, probe: np.ndarray, extra: dict | None = None) -> None:
    """TFLite-layout weights + the float outputs on a probe input (the exporter checks the written graph against them)."""
    st = net.tflite_state()
    with torch.no_grad():
        y = net(torch.tensor(probe, device=next(net.parameters()).device))
    arrays = {f"w:{k}": v for k, v in st.items()}
    arrays.update({f"probe_out:{k}": v.cpu().numpy() for k, v in y.items()}, probe_in=probe)
    if extra:
        arrays.update(extra)
    np.savez(path, **arrays)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="R192", choices=["R192", "P192", "R256", "M192", "M192t12", "K192"])
    ap.add_argument("--cache", default=str(WT / "build_models/student/cache"))
    ap.add_argument("--run", default=str(WT / "build_models/student/runs/r192"))
    ap.add_argument("--work", default=str(WT / "build_models/student/work"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--qat-epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--qat-lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--qat", nargs="*", default=["a16w8", "int8"])
    ap.add_argument("--dry", action="store_true", help="build everything, one tiny step per phase (smoke test)")
    ap.add_argument("--ckpt-every", type=int, default=5, help="float checkpoint every N epochs (<run>/float_epNN.npz)")
    ap.add_argument("--feat-w", type=float, default=0.0,
                    help="block feature matching weight (teacher at 256 on the same crop, maps resized to the student's; "
                         "cosine decay to 0 over the float phase); 0 = output distillation only")
    ap.add_argument("--screen-every", type=int, default=0,
                    help="stop rule: every N epochs compare the monitor-split G1 median with the previous screen; stop after "
                         "two screens in a row improve it by less than 10 %%")
    ap.add_argument("--sched", default="onecycle", choices=["onecycle", "sgdr"],
                    help="sgdr: cosine annealing with warm restarts every --restart-epochs (floor 1 %% of --lr)")
    ap.add_argument("--restart-epochs", type=int, default=50)
    ap.add_argument("--deadline", default=None,
                    help="local time HH:MM: stop after the first epoch that ends past it (float.npz is still written)")
    ap.add_argument("--init-max-hw", type=int, default=0,
                    help="with --init-npz: load only conv weights whose output map is larger than N x N (the rest keep the "
                         "teacher copy); parameters missing from the npz keep the copy")
    ap.add_argument("--init-npz", default=None, help="start from these train.py weights (e.g. float.npz) instead of the copy")
    a = ap.parse_args()
    import sources as S
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1.0, 8.0 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    d = load(Path(a.cache))
    S.assert_clean(d["set"], d["subject"])
    mon = monitor_split(d["set"], d["subject"])
    tr_idx, mon_idx = np.flatnonzero(~mon), np.flatnonzero(mon)
    if a.dry:
        tr_idx, mon_idx, a.epochs, a.qat_epochs = tr_idx[:2 * a.batch], mon_idx[:64], 1, 1
    w = mount_weights(np.asarray(d["head_ypr_t"]))
    logf = open(run / "log.jsonl", "a")

    def log(rec):
        print(json.dumps(rec), flush=True)
        logf.write(json.dumps(rec) + "\n")
        logf.flush()

    student, teacher, rep = graph.build_student(a.name, Path(a.work), seed=a.seed)
    student.px = int(student.spec["input_shape"][1])
    if a.feat_w > 0:
        teacher.to(device).eval()
        for q in teacher.parameters():
            q.requires_grad_(False)
    else:
        teacher = None
    if a.init_npz:
        z = np.load(a.init_npz)
        out_hw = {}
        for o in student.ops:
            if o["type"] in ("CONV_2D", "DEPTHWISE_CONV_2D"):
                for t in o["inputs"][1:]:
                    if t is not None:
                        out_hw[t] = student.spec["shapes"][o["outputs"][0]][1]
        loaded = kept = 0
        with torch.no_grad():
            for k, (kind, tname, dw) in student.kind.items():
                if f"w:{tname}" not in z.files or (a.init_max_hw and out_hw.get(tname, 0) <= a.init_max_hw):
                    kept += 1
                    continue
                v = z[f"w:{tname}"]
                student.p[k].copy_(torch.tensor(graph._conv_to_torch(v, dw) if kind == "conv_w" else v))
                loaded += 1
        rep["init_npz"] = {"file": a.init_npz, "loaded": loaded, "kept_teacher_copy": kept, "max_hw": a.init_max_hw}
    student.to(device).train()
    log({"phase": "init", "name": a.name, "copy": graph.copy_summary(rep), "init_npz": rep.get("init_npz"),
         "train_rows": int(len(tr_idx)),
         "monitor_rows": int(len(mon_idx)), "monitor_subjects": sorted(set(np.char.add(np.char.add(d["set"][mon_idx], ":"),
                                                                                       d["subject"][mon_idx]).tolist())),
         "device": device, "loss_w": LOSS_W, **{f"mon0_{k}": v for k, v in monitor(student, d, mon_idx, device).items()}})
    probe = np.random.default_rng(5).random((1, student.px, student.px, 3), dtype=np.float32)
    screens = []

    def stop(ep, rec):
        """Stop rule (written before the run): screen = monitor-split G1 median every --screen-every epochs; stop when two
        screens in a row each improve on the previous screen by less than 10 %."""
        if (run / "STOP").exists():          # external stop (gate-set screen watcher)
            return True
        if a.deadline:
            hh, mm = (int(v) for v in a.deadline.split(":"))
            now = time.localtime()
            if (now.tm_hour, now.tm_min) >= (hh, mm):
                return True
        if not a.screen_every or ep % a.screen_every:
            return False
        screens.append(rec["mon_G1_median"])
        if len(screens) < 3:
            return False
        gains = [1.0 - screens[i] / screens[i - 1] for i in (-2, -1)]
        return all(gn < 0.10 for gn in gains)

    if a.epochs > 0:
        run_phase(student, d, tr_idx, mon_idx, w, a, device, log, "float", a.epochs, a.lr,
                  ckpt=lambda ep: save_weights(student, run / f"float_ep{ep:02d}.npz", probe), teacher=teacher, stop=stop)
        save_weights(student, run / "float.npz", probe)
    float_state = {k: v.detach().clone() for k, v in student.state_dict().items()}
    for prec in a.qat:
        student.load_state_dict(float_state)
        fq = attach_fake_quant(student, prec)
        run_phase(student, d, tr_idx, mon_idx, w, a, device, log, f"qat_{prec}", a.qat_epochs, a.qat_lr, fq=fq)
        detach_fake_quant(student)
        save_weights(student, run / f"qat_{prec}.npz", probe)
    log({"phase": "done"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
