#!/usr/bin/env python3
"""Train the compact EYE model (the iris / eyelid refinement of the on-device pipeline) by
distillation from the MediaPipe mesh's eye landmarks, then fold, quantize (QAT) and export it as an
int8 .tflite.  Input: one eye crop (tools/student_data.eye_rects: 2 eye widths x 1, the right eye
mirrored), 32 x 64 RGB delivered space-to-depth 2 x 2 -> (16, 32, 12); output: the 16 lid and 5
iris points (x, y in crop pixels; z of eye points is masked in the gaze features) normalized per
coordinate, int8.

    python tools/student_train_eye.py --data /mnt/c/.../dms_student --out runs/eye_a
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
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from student_nets import DeployNet, LandmarkNet, NetConfig  # noqa: E402

EH, EW = 32, 64
N_PTS = 21
IRIS_CENTER, IRIS_RING = 16, [17, 18, 19, 20]


class EyeSource:
    def __init__(self, data: Path, name: str, heldout: bool | None = None, every: int = 1):
        meta = np.load(data / f"{name}_meta.npz", allow_pickle=False)
        ok = meta["ok"]
        if heldout is not None:
            ok = ok & (meta["heldout"] == heldout)
        idx = np.flatnonzero(ok)[::every]
        crops = np.load(data / f"{name}_crops.npy", mmap_mode="r")
        t0 = time.time()
        c = np.ascontiguousarray(crops[idx])                       # n, 2, 64, 128, 3
        self.crops = torch.from_numpy(c.reshape(-1, *c.shape[2:]))  # 2n eyes
        self.pts = torch.from_numpy(meta["points"][idx].reshape(-1, N_PTS, 2).astype(np.float32))
        rects = meta["rects"][idx].reshape(-1, 6)
        self.eye_w = rects[:, 2]                                   # source px per device-crop width
        self.ctx = float(meta["ctx"])
        self.csize = tuple(int(v) for v in meta["size"])           # (h, w)
        print(f"{name}{'' if heldout is None else (' held-out' if heldout else ' train')}: {len(self.crops)} eyes ({time.time() - t0:.0f} s)", flush=True)

    def __len__(self):
        return len(self.crops)


class EyeAugmenter:
    """Context eye crops (N, 64, 128, 3) + points (N, 21, 2) -> device-like inputs (N, 3, 32, 64) and targets in crop px."""

    def __init__(self, device, ctx: float, csize: tuple[int, int]):
        self.device = device
        self.ctx = ctx
        self.ch, self.cw = csize

    def __call__(self, crops, pts, train=True, offset=0.08, scale=(0.88, 1.12), rot_sd=4.0):
        dev = self.device
        n = crops.shape[0]
        img = crops.to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
        if train:
            d = (torch.rand(n, 2, device=dev) * 2 - 1) * offset           # in crop heights (H)
            s = torch.exp(torch.empty(n, device=dev).uniform_(math.log(scale[0]), math.log(scale[1])))
            th = torch.clamp(torch.randn(n, device=dev) * math.radians(rot_sd), -math.radians(12), math.radians(12))
        else:
            d = torch.zeros(n, 2, device=dev)
            s = torch.ones(n, device=dev)
            th = torch.zeros(n, device=dev)
        c, sn = torch.cos(th), torch.sin(th)
        # device pixel (u, v) -> physical offset in crop heights: ((u / EW - 0.5) * 2, v / EH - 0.5)
        u = (torch.arange(EW, device=dev, dtype=torch.float32) / EW - 0.5) * 2.0
        v = torch.arange(EH, device=dev, dtype=torch.float32) / EH - 0.5
        qx = u[None, None, :].expand(n, EH, EW)
        qy = v[None, :, None].expand(n, EH, EW)
        px = d[:, 0, None, None] + s[:, None, None] * (c[:, None, None] * qx - sn[:, None, None] * qy)
        py = d[:, 1, None, None] + s[:, None, None] * (sn[:, None, None] * qx + c[:, None, None] * qy)
        rx = (px / (2.0 * self.ctx) + 0.5) * self.cw
        ry = (py / self.ctx + 0.5) * self.ch
        grid = torch.stack([2 * rx / (self.cw - 1) - 1, 2 * ry / (self.ch - 1) - 1], dim=-1)
        x = F.grid_sample(img, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        p = pts.to(dev)
        X = (p[..., 0] / self.cw - 0.5) * 2.0 * self.ctx - d[:, None, 0]
        Y = (p[..., 1] / self.ch - 0.5) * self.ctx - d[:, None, 1]
        lx = (c[:, None] * X + sn[:, None] * Y) / s[:, None]
        ly = (-sn[:, None] * X + c[:, None] * Y) / s[:, None]
        tgt = torch.stack([(lx / 2.0 + 0.5) * EW, (ly + 0.5) * EH], dim=-1)
        if train:
            x = self.photometric(x)
        return x, tgt

    def photometric(self, x):
        # the face augmenter's photometric jitter (tools/student_train.py) at the eye crop's size
        dev = self.device
        n = x.shape[0]
        gain = torch.exp(torch.empty(n, 1, 1, 1, device=dev).uniform_(math.log(0.5), math.log(1.6)))
        x = x * gain
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        x = (x - mean) * torch.empty(n, 1, 1, 1, device=dev).uniform_(0.7, 1.3) + mean
        x = x.clamp(0, 1) ** torch.exp(torch.empty(n, 1, 1, 1, device=dev).uniform_(-0.35, 0.35))
        x = x * torch.exp(torch.randn(n, 3, 1, 1, device=dev) * 0.08)
        gray = x.mean(dim=1, keepdim=True)
        x = gray + (x - gray) * torch.empty(n, 1, 1, 1, device=dev).uniform_(0.4, 1.3)
        # softness: blur (a binned / far sensor) or a down-up resample (a small, far eye)
        sig = torch.empty(n, device=dev).uniform_(0.0, 1.2) * (torch.rand(n, device=dev) < 0.6)
        if (sig > 0.05).any():
            k = torch.arange(-3, 4, device=dev, dtype=torch.float32)
            ker = torch.exp(-(k[None, :] ** 2) / (2 * sig[:, None].clamp_min(0.05) ** 2))
            ker = ker / ker.sum(1, keepdim=True)
            xx = x.reshape(1, n * 3, EH, EW)
            xx = F.conv2d(F.pad(xx, (3, 3, 0, 0), mode="replicate"), ker.repeat_interleave(3, 0)[:, None, None, :], groups=n * 3)
            xx = F.conv2d(F.pad(xx, (0, 0, 3, 3), mode="replicate"), ker.repeat_interleave(3, 0)[:, None, :, None], groups=n * 3)
            x = xx.reshape(n, 3, EH, EW)
        down = torch.rand(n, device=dev) < 0.25
        if down.any():
            f = float(np.random.uniform(0.45, 0.8))
            small = F.interpolate(x[down], scale_factor=f, mode="area")
            x[down] = F.interpolate(small, size=(EH, EW), mode="bilinear", align_corners=False)
        x = x + torch.randn_like(x) * torch.empty(n, 1, 1, 1, device=dev).uniform_(0, 0.03)
        q = torch.round(x.clamp(0, 1) * 255)
        return torch.cat([torch.floor(q[:, 0:1] / 8) * 8, torch.floor(q[:, 1:2] / 4) * 4, torch.floor(q[:, 2:3] / 8) * 8], 1) / 255.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--qat-epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--stem", type=int, default=24)
    ap.add_argument("--blocks", default="48:1,64:2,64:1,128:2,128:1,128:2")
    ap.add_argument("--final", type=int, default=64)
    ap.add_argument("--s2d", type=int, default=2, help="space-to-depth block of the input (4: 48 input channels, the fast ESP-NN 1 x 1 path)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda")
    cfg = NetConfig(stem=args.stem, blocks=[tuple(int(v) for v in b.split(":")) for b in args.blocks.split(",")], final=args.final,
                    s2d=args.s2d, in_h=EH, in_w=EW, n_out=N_PTS * 2)
    print(f"config {cfg}: {cfg.macs() / 1e6:.2f} M MACs per eye", flush=True)
    train = [EyeSource(args.data, "lbw_eyes", heldout=False), EyeSource(args.data, "columbia_eyes")]
    held = EyeSource(args.data, "lbw_eyes", heldout=True, every=4)
    aug = EyeAugmenter(dev, train[0].ctx, train[0].csize)
    # target normalization (per coordinate)
    pick = torch.randint(0, len(train[0]), (8192,))
    _, t = aug(train[0].crops[pick], train[0].pts[pick])
    t = t.reshape(len(pick), -1)
    norm = (t.mean(0), t.std(0).clamp_min(0.25))
    torch.save({"mean": norm[0].cpu(), "std": norm[1].cpu()}, args.out / "norm.pt")
    w = torch.ones(N_PTS, device=dev)
    w[IRIS_CENTER] = 6.0
    w[IRIS_RING] = 2.0
    w = w / w.mean()
    sizes = np.array([len(s) for s in train], np.float64)
    probs = sizes / sizes.sum()
    steps = int(sizes.sum() // args.batch)
    log = open(args.out / "train.log", "a")

    def say(m):
        print(m, flush=True)
        log.write(m + "\n")
        log.flush()

    def batches():
        while True:
            src = train[np.random.choice(len(train), p=probs)]
            pick = torch.randint(0, len(src), (args.batch,))
            yield src.crops[pick], src.pts[pick]

    def loss_fn(model, crops, pts):
        x, tgt = aug(crops, pts)
        out = model(x)
        pred = (out * norm[1] + norm[0]).reshape(-1, N_PTS, 2)
        err = F.smooth_l1_loss(pred, tgt, reduction="none", beta=0.5).sum(-1)
        return (err * w).mean()

    def evaluate(model):
        errs = []
        with torch.no_grad():
            for i in range(0, len(held), 2048):
                x, tgt = aug(held.crops[i:i + 2048], held.pts[i:i + 2048], train=False)
                pred = (model(x) * norm[1] + norm[0]).reshape(-1, N_PTS, 2)
                e = torch.linalg.norm(pred - tgt, dim=-1)                                     # crop px
                ew = torch.as_tensor(held.eye_w[i:i + 2048], device=dev, dtype=torch.float32)
                errs.append((e * ew[:, None] / EW).cpu())                                      # source (800-px frame) px
        e = torch.cat(errs)
        return float(e.mean()), float(e[:, IRIS_CENTER].mean()), float(e[:, :16].mean())

    net = LandmarkNet(cfg).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps, pct_start=0.05, final_div_factor=200)
    it = batches()
    t0 = time.time()
    for ep in range(args.epochs):
        net.train()
        tot = 0.0
        for _ in range(steps):
            loss = loss_fn(net, *next(it))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sched.step()
            tot += loss.item()
        msg = f"epoch {ep} loss {tot / steps:.4f} ({time.time() - t0:.0f} s)"
        if ep % 10 == 9 or ep == args.epochs - 1:
            net.eval()
            a, ic, lid = evaluate(net)
            msg += f" | held-out px all {a:.3f} iris-centre {ic:.3f} lids {lid:.3f}"
        say(msg)
    torch.save(net.state_dict(), args.out / "float.pt")
    net.eval()
    dnet = DeployNet(net.deploy_layers(), cfg).to(dev)
    e_float = evaluate(net)
    say(f"folded: {evaluate(dnet)} vs training graph {e_float}")
    calib = [aug(*next(it))[0] for _ in range(16)]
    dnet.calibrate(calib)
    dnet.quant = True
    say(f"PTQ: {evaluate(dnet)}")
    opt = torch.optim.AdamW(dnet.parameters(), lr=1e-4, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.qat_epochs * steps, eta_min=1e-6)
    for ep in range(args.qat_epochs):
        for _ in range(steps):
            loss = loss_fn(dnet, *next(it))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(dnet.parameters(), 1.0)
            opt.step()
            sched.step()
        say(f"QAT epoch {ep}: {evaluate(dnet)}")
    torch.save(dnet.state_dict(), args.out / "qat.pt")
    q = dnet.export_tflite(args.out / "eye_landmarks_compact.tflite")
    e_q = evaluate(dnet)
    summary = {"config": {"stem": cfg.stem, "blocks": cfg.blocks, "final": cfg.final, "macs_per_eye": cfg.macs()}, "export": q,
               "heldout_float_px": {"all": e_float[0], "iris_centre": e_float[1], "lids": e_float[2]},
               "heldout_int8_px": {"all": e_q[0], "iris_centre": e_q[1], "lids": e_q[2]}}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    say(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
