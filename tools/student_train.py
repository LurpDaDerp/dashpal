#!/usr/bin/env python3
"""Train the compact face-landmark network (tools/student_nets.py) by distillation from the
MediaPipe mesh's landmarks (tools/student_data.py context crops), then fold, quantize (QAT) and
export it as an int8 .tflite.

    python tools/student_train.py --data /mnt/c/.../dms_student --out runs/lm_a --epochs 80

Every training input is drawn from a context crop with a random tracking-ROI error (shift,
scale, rotation), a random horizontal mirror (landmark identities permuted), photometric
jitter, blur, sensor noise and the camera's RGB565 quantization.  Held-out LBW drivers
(student_data.HELDOUT_LBW) are never trained on; the report gives their landmark error in the
800-px source frame next to the training subjects'.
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
from student_nets import N_LM, DeployNet, LandmarkNet, NetConfig  # noqa: E402

S = 128   # the student's input side (--size)

IRIS = np.arange(468, 478)


# ------------------------------------------------------------------------- data
LIMIT = 0


class Source:
    def __init__(self, data: Path, name: str, rows: np.ndarray | None = None, ram: bool = True):
        meta = np.load(data / f"{name}_meta.npz", allow_pickle=False)
        crops = np.load(data / f"{name}_crops.npy", mmap_mode="r")
        ok = meta["ok"]
        idx = np.flatnonzero(ok) if rows is None else rows[ok[rows]]
        if LIMIT:
            idx = idx[:: max(1, len(idx) // LIMIT)][:LIMIT]
        self.name = name
        self.ctx = float(meta["ctx"])
        self.size = int(meta["size"])
        t0 = time.time()
        self.crops = torch.from_numpy(np.ascontiguousarray(crops[idx])) if ram else crops
        self.idx = idx
        self.lm = torch.from_numpy(meta["landmarks"][idx].astype(np.float32))
        self.roi = meta["roi"][idx]
        self.positive = not name.startswith("negatives")
        print(f"{name}: {len(idx)} crops ({time.time() - t0:.0f} s)", flush=True)

    def __len__(self):
        return len(self.idx)


def lbw_rows(data: Path, heldout: bool) -> np.ndarray:
    meta = np.load(data / "lbw_meta.npz", allow_pickle=False)
    return np.flatnonzero(meta["heldout"] == heldout)


class Augmenter:
    """Context crop batch (uint8 N x C x C x 3, landmarks N x 478 x 3 in context px) -> student
    inputs (N x 3 x 128 x 128 in [0, 1]) and targets (N x 478 x 3 in student crop px)."""

    def __init__(self, mirror_perm: np.ndarray, device, ctx: float, csize: int):
        self.perm = torch.as_tensor(mirror_perm, device=device, dtype=torch.long)
        self.device = device
        self.ctx = ctx
        self.csize = csize

    def __call__(self, crops_u8, lm_ctx, train=True, offset_range=0.08, scale_range=(0.9, 1.12), rot_sd_deg=6.0,
                 far: torch.Tensor | None = None):
        dev = self.device
        n = crops_u8.shape[0]
        img = crops_u8.to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
        if train:
            d = (torch.rand(n, 2, device=dev) * 2 - 1) * offset_range
            s = torch.exp(torch.empty(n, device=dev).uniform_(math.log(scale_range[0]), math.log(scale_range[1])))
            th = torch.clamp(torch.randn(n, device=dev) * math.radians(rot_sd_deg), -math.radians(15), math.radians(15))
            flip = torch.rand(n, device=dev) < 0.5
            if far is not None:   # presence negatives: the face pushed out of the crop
                ang = torch.rand(n, device=dev) * 2 * math.pi
                rad = torch.empty(n, device=dev).uniform_(0.55, 0.8)
                d = torch.where(far[:, None], torch.stack([rad * torch.cos(ang), rad * torch.sin(ang)], 1), d)
        else:
            d = torch.zeros(n, 2, device=dev)
            s = torch.ones(n, device=dev)
            th = torch.zeros(n, device=dev)
            flip = torch.zeros(n, dtype=torch.bool, device=dev)
        c, sn = torch.cos(th), torch.sin(th)
        # student pixel u -> q = (u / S - 0.5) in ROI sides -> P = d + s R q -> context index (P / ctx + 0.5) * C
        u = torch.arange(S, device=dev, dtype=torch.float32) / S - 0.5
        qx = u[None, None, :].expand(n, S, S)
        qy = u[None, :, None].expand(n, S, S)
        px = d[:, 0, None, None] + s[:, None, None] * (c[:, None, None] * qx - sn[:, None, None] * qy)
        py = d[:, 1, None, None] + s[:, None, None] * (sn[:, None, None] * qx + c[:, None, None] * qy)
        rx = (px / self.ctx + 0.5) * self.csize
        ry = (py / self.ctx + 0.5) * self.csize
        grid = torch.stack([2 * rx / (self.csize - 1) - 1, 2 * ry / (self.csize - 1) - 1], dim=-1)
        x = F.grid_sample(img, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        # targets
        lm = lm_ctx.to(dev)
        P = (lm[..., :2] / self.csize - 0.5) * self.ctx - d[:, None, :]
        qxl = (c[:, None] * P[..., 0] + sn[:, None] * P[..., 1]) / s[:, None]
        qyl = (-sn[:, None] * P[..., 0] + c[:, None] * P[..., 1]) / s[:, None]
        tx = (qxl + 0.5) * S
        ty = (qyl + 0.5) * S
        tz = lm[..., 2] * self.ctx * S / (self.csize * s[:, None])
        tgt = torch.stack([tx, ty, tz], dim=-1)
        if train:
            fl = flip
            if fl.any():
                x[fl] = torch.flip(x[fl], dims=[3])
                t = tgt[fl][:, self.perm]
                t[..., 0] = (S - 1) - t[..., 0]
                tgt[fl] = t
            x = self.photometric(x)
        return x, tgt

    def photometric(self, x):
        dev = self.device
        n = x.shape[0]
        # exposure / contrast / gamma / white balance / saturation
        gain = torch.exp(torch.empty(n, 1, 1, 1, device=dev).uniform_(math.log(0.5), math.log(1.6)))
        x = x * gain
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        x = (x - mean) * torch.empty(n, 1, 1, 1, device=dev).uniform_(0.7, 1.3) + mean
        x = x.clamp(0, 1) ** torch.exp(torch.empty(n, 1, 1, 1, device=dev).uniform_(-0.35, 0.35))
        wb = torch.exp(torch.randn(n, 3, 1, 1, device=dev) * 0.08)
        x = x * wb
        gray = x.mean(dim=1, keepdim=True)
        x = gray + (x - gray) * torch.empty(n, 1, 1, 1, device=dev).uniform_(0.4, 1.3)
        # blur (the binned VGA sensor is soft) on ~half of the batch
        sig = torch.empty(n, device=dev).uniform_(0.0, 1.3) * (torch.rand(n, device=dev) < 0.6)
        if (sig > 0.05).any():
            k = torch.arange(-3, 4, device=dev, dtype=torch.float32)
            ker = torch.exp(-(k[None, :] ** 2) / (2 * sig[:, None].clamp_min(0.05) ** 2))
            ker = ker / ker.sum(1, keepdim=True)
            xx = x.reshape(1, n * 3, S, S)
            kh = ker.repeat_interleave(3, 0)[:, None, None, :]
            kv = ker.repeat_interleave(3, 0)[:, None, :, None]
            xx = F.conv2d(F.pad(xx, (3, 3, 0, 0), mode="replicate"), kh, groups=n * 3)
            xx = F.conv2d(F.pad(xx, (0, 0, 3, 3), mode="replicate"), kv, groups=n * 3)
            x = xx.reshape(n, 3, S, S)
        # sensor noise
        x = x + torch.randn_like(x) * torch.empty(n, 1, 1, 1, device=dev).uniform_(0, 0.03)
        x = x.clamp(0, 1)
        # the camera's RGB565, expanded without low-bit replication (mp_glue.c)
        q = torch.round(x * 255)
        r = torch.floor(q[:, 0:1] / 8) * 8
        g = torch.floor(q[:, 1:2] / 4) * 4
        b = torch.floor(q[:, 2:3] / 8) * 8
        return torch.cat([r, g, b], 1) / 255.0


# ------------------------------------------------------------------------- loss / metrics
def landmark_weights(eye98: np.ndarray, deploy: bool = False) -> torch.Tensor:
    w = np.ones(N_LM, np.float32)
    w[eye98] = 3.0
    w[IRIS] = 8.0
    if deploy:
        # the on-device pipeline: the eye model replaces the lid and iris points, so the face model's
        # weight goes to what only it provides - the eye crops' corners, the rest of the gaze
        # network's eye98 tokens and the head-pose Procrustes basis
        sys.path.insert(0, str(ROOT))
        from dms.compact_pipeline import LEFT_EYE_IDX, RIGHT_EYE_IDX
        from dms.face_geometry import PROCRUSTES_BASIS
        w[:] = 1.0
        w[eye98] = 3.0
        w[list(PROCRUSTES_BASIS)] = 3.0
        w[np.concatenate([LEFT_EYE_IDX, RIGHT_EYE_IDX])] = 0.5
        w[[33, 133, 263, 362]] = 4.0
    return torch.from_numpy(w / w.mean())


def compute_norm(aug: Augmenter, src: Source, device, n=4096):
    g = torch.Generator().manual_seed(0)
    pick = torch.randint(0, len(src), (n,), generator=g)
    _, tgt = aug(src.crops[pick], src.lm[pick], train=True)
    t = tgt.reshape(n, -1)
    return t.mean(0), t.std(0).clamp_min(0.5)


def evaluate(net_fn, aug: Augmenter, src: Source, norm, device, batch=512, train_mode=False):
    """Mean landmark error (all / eye98 / iris) in SOURCE-frame pixels at the canonical ROI."""
    errs = []
    with torch.no_grad():
        for i in range(0, len(src), batch):
            x, tgt = aug(src.crops[i:i + batch], src.lm[i:i + batch], train=train_mode)
            out = net_fn(x)
            pred = (out[:, :-1] * norm[1] + norm[0]).reshape(-1, N_LM, 3)
            e = torch.linalg.norm(pred[..., :2] - tgt[..., :2], dim=-1)          # student crop px
            side = torch.as_tensor(src.roi[i:i + batch, 2], device=device, dtype=torch.float32)
            errs.append((e * side[:, None] / S).cpu())                          # source px
    return torch.cat(errs)


def report(name, e, eye98):
    return {"set": name, "all": float(e.mean()), "eye98": float(e[:, eye98].mean()), "iris": float(e[:, IRIS].mean()),
            "p95": float(e.quantile(0.95)) if e.numel() < 16_000_000 else None, "frames": int(e.shape[0])}


# ------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--qat-epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--stem", type=int, default=32)
    ap.add_argument("--blocks", default="48:1,96:2,96:1,192:2,192:1,128:2")
    ap.add_argument("--final", type=int, default=64)
    ap.add_argument("--head-rank", type=int, default=0, help="> 0: a linear bottleneck of this width before the output layer")
    ap.add_argument("--columbia", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--neg-frac", type=float, default=0.08)
    ap.add_argument("--far-frac", type=float, default=0.04)
    ap.add_argument("--resume", type=Path, default=None, help="float checkpoint: skip to the QAT stage")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: at most this many rows per source")
    ap.add_argument("--size", type=int, default=128, help="input side in pixels (a multiple of 4 * the strides)")
    ap.add_argument("--deploy-weights", action="store_true",
                    help="loss weights for the on-device pipeline (the eye model supplies the lids and iris)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    global LIMIT, S
    LIMIT = args.limit
    S = args.size
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda")
    cfg = NetConfig(stem=args.stem, blocks=[tuple(int(v) for v in b.split(":")) for b in args.blocks.split(",")], final=args.final,
                    head_rank=args.head_rank, in_h=S, in_w=S)
    print(f"config {cfg} : {cfg.macs() / 1e6:.2f} M MACs", flush=True)
    eye98 = np.load(args.data / "eye98.npy")
    perm = np.load(ROOT / "models/mediapipe_mirror_permutation_478.npy")

    train_srcs = [Source(args.data, "lbw", lbw_rows(args.data, False))]
    if args.columbia:
        train_srcs.append(Source(args.data, "columbia"))
    neg = Source(args.data, "negatives")
    held = Source(args.data, "lbw", lbw_rows(args.data, True)[::4])
    tr_eval = Source(args.data, "lbw", lbw_rows(args.data, False)[::20])
    aug = Augmenter(perm, dev, train_srcs[0].ctx, train_srcs[0].size)
    norm = compute_norm(aug, train_srcs[0], dev)
    norm = (norm[0].to(dev), norm[1].to(dev))
    torch.save({"mean": norm[0].cpu(), "std": norm[1].cpu()}, args.out / "norm.pt")
    lw = landmark_weights(eye98, args.deploy_weights).to(dev)

    sizes = np.array([len(s) for s in train_srcs], np.float64)
    probs = sizes / sizes.sum()
    steps_per_epoch = int(sizes.sum() // args.batch)

    def batch_iter():
        n_neg = int(round(args.batch * args.neg_frac))
        n_pos = args.batch - n_neg
        while True:
            k = np.random.choice(len(train_srcs), p=probs)
            src = train_srcs[k]
            pick = torch.randint(0, len(src), (n_pos,))
            npick = torch.randint(0, len(neg), (n_neg,))
            yield src.crops[pick], src.lm[pick], neg.crops[npick]

    def run_batch(model_fn, crops, lm, negc):
        n_pos = crops.shape[0]
        far = torch.rand(n_pos, device=dev) < args.far_frac
        x, tgt = aug(crops, lm, train=True, far=far)
        xn, _ = aug(negc, torch.zeros(negc.shape[0], N_LM, 3), train=True)
        out = model_fn(torch.cat([x, xn]))
        pred = out[:n_pos, :-1] * norm[1] + norm[0]
        err = F.smooth_l1_loss(pred.reshape(n_pos, N_LM, 3), tgt, reduction="none", beta=1.0)
        err = (err[..., :2].sum(-1) + 0.25 * err[..., 2])        # crop px
        valid = (~far).float()
        loss_lm = ((err * lw).mean(1) * valid).sum() / valid.sum().clamp_min(1)
        presence_tgt = torch.cat([(~far).float(), torch.zeros(xn.shape[0], device=dev)])
        loss_p = F.binary_cross_entropy_with_logits(out[:, -1], presence_tgt)
        return loss_lm + 2.0 * loss_p, loss_lm.item(), loss_p.item()

    log = open(args.out / "train.log", "a")

    def say(msg):
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    net = LandmarkNet(cfg).to(dev)
    if args.resume:
        net.load_state_dict(torch.load(args.resume, map_location=dev, weights_only=True))
    else:
        opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
        total = args.epochs * steps_per_epoch
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total, pct_start=0.05, final_div_factor=200)
        it = batch_iter()
        t0 = time.time()
        for ep in range(args.epochs):
            net.train()
            acc = [0.0, 0.0, 0]
            for _ in range(steps_per_epoch):
                crops, lm, negc = next(it)
                loss, l1, lp = run_batch(net, crops, lm, negc)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                sched.step()
                acc[0] += l1
                acc[1] += lp
                acc[2] += 1
            msg = f"epoch {ep} lm {acc[0] / acc[2]:.3f} presence {acc[1] / acc[2]:.4f} ({time.time() - t0:.0f} s)"
            if ep % 10 == 9 or ep == args.epochs - 1:
                net.eval()
                e = evaluate(lambda x: net(x), aug, held, norm, dev)
                msg += f" | held-out px all {e.mean():.2f} eye98 {e[:, eye98].mean():.2f} iris {e[:, IRIS].mean():.2f}"
            say(msg)
        torch.save(net.state_dict(), args.out / "float.pt")

    # ---- fold, check, QAT
    net.eval()
    dnet = DeployNet(net.deploy_layers(), cfg).to(dev)
    e_float = evaluate(lambda x: net(x), aug, held, norm, dev)
    e_fold = evaluate(lambda x: dnet(x), aug, held, norm, dev)
    say(f"folded vs training graph: held-out all {e_float.mean():.3f} -> {e_fold.mean():.3f} px")
    calib = []
    it = batch_iter()
    for _ in range(24):
        crops, lm, negc = next(it)
        x, _ = aug(crops, lm, train=True)
        calib.append(x)
    dnet.calibrate(calib)
    dnet.quant = True
    e_ptq = evaluate(lambda x: dnet(x), aug, held, norm, dev)
    say(f"PTQ (fake-quant) held-out all {e_ptq.mean():.3f} eye98 {e_ptq[:, eye98].mean():.3f} iris {e_ptq[:, IRIS].mean():.3f}")
    if args.qat_epochs:
        opt = torch.optim.AdamW(dnet.parameters(), lr=1e-4, weight_decay=0.0)
        total = args.qat_epochs * steps_per_epoch
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total, eta_min=1e-6)
        for ep in range(args.qat_epochs):
            acc = [0.0, 0]
            for _ in range(steps_per_epoch):
                crops, lm, negc = next(it)
                loss, l1, _ = run_batch(dnet, crops, lm, negc)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(dnet.parameters(), 1.0)
                opt.step()
                sched.step()
                acc[0] += l1
                acc[1] += 1
            e = evaluate(lambda x: dnet(x), aug, held, norm, dev)
            say(f"QAT epoch {ep} lm {acc[0] / acc[1]:.3f} | held-out all {e.mean():.3f} eye98 {e[:, eye98].mean():.3f} iris {e[:, IRIS].mean():.3f}")
    torch.save(dnet.state_dict(), args.out / "qat.pt")
    q = dnet.export_tflite(args.out / "face_landmarks_compact.tflite")
    e_q = evaluate(lambda x: dnet(x), aug, held, norm, dev)
    e_tr = evaluate(lambda x: dnet(x), aug, tr_eval, norm, dev)
    summary = {"config": {"stem": cfg.stem, "blocks": cfg.blocks, "final": cfg.final, "head_rank": cfg.head_rank, "size": S, "macs": cfg.macs()},
               "export": q, "norm_file": "norm.pt",
               "heldout_float": report("held-out float", e_float, eye98), "heldout_int8": report("held-out int8 (fake-quant)", e_q, eye98),
               "train_int8": report("train subjects int8", e_tr, eye98)}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    say(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
