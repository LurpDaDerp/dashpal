"""Arm (a): the shipped two-stream model (GD control_s0, 0.81 M parameters, same graphs, no firmware change) fine-tuned on the
pooled real rows plus synthetic views.

- Start: GD runs/train/control_s0/model.pt (read-only), via tools/models/gaze/gz_torch_ref.load_net.
- Real rows: the same pooled float rows, folds and augmentation as arms (b) and (c) (models.Sampler; the head-rotation noise does
  not reach this model, which predicts its own head rotation from the landmarks). Loss: gaze angle (no head / eye truth).
- Synthetic views: 40 % of every batch (ADDENDUM_2 A3: 30-50 %), GD gen/eyeresp.py SynthEyeResp with response='fitted' (the
  recipe of GD runs/train/eyeresp_fit_s*; constants fitted on the 48 Columbia training meshes only, so no real-set label leaks),
  imported read-only from GD. Loss: GD two_stream_loss (gaze + eye-in-head + head rotation).
- Fine-tune: AdamW lr 2e-4 (design choice: a fifth of the original 1e-3, so the pretrained solution is moved, not replaced), weight
  decay 0.05, cosine, 3000 steps of 1024 rows, bf16 autocast, grad clip 1.0 (as GD train.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

from tools.gaze_eval.arms import data as D
from tools.gaze_eval.arms import models as M

GD = Path("/home/lurpd/DevelopmentWSL2/gaze-deploy")
SYNTH_SHARE = 0.4
STEPS, BATCH, LR, WD = 3000, 1024, 2e-4, 0.05


def _gd_imports():
    from gdref.model import angular_error, two_stream_loss
    import gz_torch_ref                     # tools/models/gaze (imported before GD joins sys.path: GD has its own modules)
    if str(GD) not in sys.path:
        sys.path.append(str(GD))
    from gen.eyeresp import SynthEyeResp  # noqa: E402  (read-only import from GD)
    return SynthEyeResp, angular_error, two_stream_loss, gz_torch_ref


class ArmA(nn.Module):
    """Wrapper with the FC arms' call signature: un-standardise the 392 features and run the two-stream net (g only)."""

    def __init__(self, net, mu, sd):
        super().__init__()
        self.net, self.mu, self.sd = net, mu, sd

    def forward(self, x, H):
        f = (x[:, :392] * self.sd + self.mu).reshape(-1, 98, 4)
        return self.net.forward_parts(f)[:, :3]


def train_arm_a(pool, train_mask, steps=STEPS, batch=BATCH, seed=D.SEED, log=None):
    SynthEyeResp, angular_error, two_stream_loss, ref = _gd_imports()
    dev = pool.dev
    torch.manual_seed(seed)
    net = ref.load_net(device=dev).train()
    synth = SynthEyeResp("train", seed=1_000_003 * (seed % 1000 + 1), device=dev, response="fitted")
    n_syn = int(round(SYNTH_SHARE * batch))
    n_real = batch - n_syn
    decay = [p for n, p in net.named_parameters() if p.ndim >= 2 and "token_id" not in n and "cls" not in n]
    other = [p for n, p in net.named_parameters() if not (p.ndim >= 2 and "token_id" not in n and "cls" not in n)]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=WD), dict(params=other, weight_decay=0.0)], lr=LR)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.05)
    smp = M.Sampler(pool, train_mask, seed, dev)
    xs = ys = None
    k = 0
    for step in range(steps):
        if xs is None or k + n_syn > len(xs):
            xs, ys = synth.sample(200 * n_syn, parts=True)
            k = 0
        x, _, y = smp.batch(n_real)
        f = (x[:, :392] * pool.sd + pool.mu).reshape(-1, 98, 4)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            pr = net.forward_parts(torch.cat([f, xs[k:k + n_syn]], 0))
        loss = angular_error(pr[:n_real, :3].float(), y).mean() * (n_real / batch) \
            + two_stream_loss(pr[n_real:].float(), ys[k:k + n_syn]) * (n_syn / batch)
        k += n_syn
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if log and (step + 1) % 1000 == 0:
            log(f"  step {step + 1}/{steps} loss {loss.item():.5f}")
    net.eval()
    return ArmA(net, pool.mu, pool.sd).eval()
