#!/usr/bin/env python3
"""The compact on-device face-landmark network (PyTorch side): training graph, fused deploy graph,
quantization-aware twin and the int8 TFLite export (tools/tflite_int8.py).

Design (every choice measured on the XIAO ESP32S3 with firmware/bench_s3, ESP-NN 1.4.1):
* input 128 x 128 RGB delivered space-to-depth by the device crop: (32, 32, 48), channel index
  (dy * 4 + dx) * 3 + c - a 3-channel stem convolution runs at ~5 cycles / MAC on ESP-NN, a 1 x 1
  convolution over 48 channels at < 1;
* MobileNet-V1 blocks (3 x 3 depthwise + 1 x 1 pointwise, ReLU), no PReLU (TFLM's reference
  kernel: ~90 cycles / element) and no residual ADD (ESP-NN: ~42 cycles / element) at inference;
  training uses MobileOne-style re-parameterisable branches (3 x 3 + 1 x 1 + identity, each with
  BatchNorm) that fold into the single deploy convolution;
* the last 4 x 4 x C map is flattened into one fully connected layer: 478 x 3 landmark
  coordinates (normalized per coordinate by the training mean / spread, so the int8 output grid is
  ~0.1 crop px) and the face-presence logit.

Coordinates: crop pixels of the 128 x 128 input in the MediaPipe crop convention (see
tools/student_data.py), z in the same pixel units.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

S = 128            # input side (pixels)
S2D = 4            # space-to-depth block
N_LM = 478
N_OUT = N_LM * 3 + 1


@dataclass
class NetConfig:
    # (out channels, stride) of the depthwise / pointwise blocks after the 1 x 1 input projection
    stem: int = 32
    blocks: list = field(default_factory=lambda: [(48, 1), (96, 2), (96, 1), (192, 2), (192, 1), (128, 2)])
    final: int = 64                # 1 x 1 to this width at the last resolution before the flatten
    s2d: int = S2D
    in_h: int = S                  # input pixels (the eye model: 32 x 64)
    in_w: int = S
    n_out: int = N_OUT
    head_rank: int = 0             # > 0: a linear bottleneck before the output layer (fewer weights to stream)

    def final_hw(self) -> tuple[int, int]:
        h, w = self.in_h // self.s2d, self.in_w // self.s2d
        for _, s in self.blocks:
            h, w = math.ceil(h / s), math.ceil(w / s)
        return h, w

    def macs(self) -> int:
        h, w = self.in_h // self.s2d, self.in_w // self.s2d
        c = 3 * self.s2d * self.s2d
        m = h * w * c * self.stem
        c = self.stem
        for co, s in self.blocks:
            h, w = math.ceil(h / s), math.ceil(w / s)
            m += h * w * c * 9 + h * w * c * co
            c = co
        flat = h * w * self.final
        m += h * w * c * self.final + (flat * self.head_rank + self.head_rank * self.n_out if self.head_rank else flat * self.n_out)
        return m


# ------------------------------------------------------------------------- TF SAME padding
def same_pad(x: torch.Tensor, k: int, s: int) -> torch.Tensor:
    h, w = x.shape[-2:]
    ph = max((math.ceil(h / s) - 1) * s + k - h, 0)
    pw = max((math.ceil(w / s) - 1) * s + k - w, 0)
    if ph == 0 and pw == 0:
        return x
    return F.pad(x, (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2))


def space_to_depth(x: torch.Tensor, r: int) -> torch.Tensor:
    """(N, 3, H, W) -> (N, r*r*3, H/r, W/r) with channel index (dy * r + dx) * 3 + c (the device layout)."""
    n, c, h, w = x.shape
    x = x.view(n, c, h // r, r, w // r, r)            # n c Y dy X dx
    x = x.permute(0, 3, 5, 1, 2, 4).contiguous()       # n dy dx c Y X
    return x.view(n, r * r * c, h // r, w // r)


# ------------------------------------------------------------------------- training graph
class ConvBN(nn.Module):
    def __init__(self, cin, cout, k, stride, groups):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, stride, 0, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.k, self.stride = k, stride

    def forward(self, x):
        return self.bn(self.conv(same_pad(x, self.k, self.stride)))

    def fused(self, k_target: int):
        """(weight (cout, cin/g, k_target, k_target), bias) of conv + BN, the kernel zero-padded to k_target."""
        w = self.conv.weight
        std = torch.sqrt(self.bn.running_var + self.bn.eps)
        w = w * (self.bn.weight / std).view(-1, 1, 1, 1)
        b = self.bn.bias - self.bn.running_mean * self.bn.weight / std
        p = (k_target - self.k) // 2
        if p:
            w = F.pad(w, (p, p, p, p))
        return w, b


class IdentityBN(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.bn = nn.BatchNorm2d(c)

    def forward(self, x):
        return self.bn(x)

    def fused(self, cin_per_group: int, k_target: int):
        c = self.bn.num_features
        w = torch.zeros(c, cin_per_group, k_target, k_target, device=self.bn.weight.device)
        idx = torch.arange(c)
        w[idx, idx % cin_per_group, k_target // 2, k_target // 2] = 1.0
        std = torch.sqrt(self.bn.running_var + self.bn.eps)
        w = w * (self.bn.weight / std).view(-1, 1, 1, 1)
        b = self.bn.bias - self.bn.running_mean * self.bn.weight / std
        return w, b


class RepConv(nn.Module):
    """k x k conv (+ 1 x 1 branch for k > 1, + identity when shapes allow), BN each, summed, ReLU."""

    def __init__(self, cin, cout, k, stride=1, depthwise=False, act=True):
        super().__init__()
        g = cin if depthwise else 1
        self.k, self.stride, self.groups, self.cin, self.cout, self.act = k, stride, g, cin, cout, act
        self.main = ConvBN(cin, cout, k, stride, g)
        self.scale = ConvBN(cin, cout, 1, stride, g) if k > 1 else None
        self.ident = IdentityBN(cout) if (stride == 1 and cin == cout) else None

    def forward(self, x):
        y = self.main(x)
        if self.scale is not None:
            y = y + self.scale(x)   # a strided 1 x 1 samples x[::s] = the top-left tap of the SAME k x k window
        if self.ident is not None:
            y = y + self.ident(x)
        return F.relu(y) if self.act else y

    @torch.no_grad()
    def fused(self):
        w, b = self.main.fused(self.k)
        if self.scale is not None:
            w2, b2 = self.scale.fused(self.k)
            # the 1 x 1 branch of a strided SAME conv samples x[::s] = the k x k window's top-left
            # (TF SAME pads the bottom / right only for even inputs) - its tap is (0, 0) for stride 2, centre for stride 1
            if self.stride > 1:
                w2 = torch.zeros_like(w2)
                w2[:, :, 0, 0] = self.scale.fused(1)[0][:, :, 0, 0]
            w, b = w + w2, b + b2
        if self.ident is not None:
            w3, b3 = self.ident.fused(self.cin // self.groups, self.k)
            w, b = w + w3, b + b3
        return w, b


class LandmarkNet(nn.Module):
    """Training graph.  forward(x) with x = (N, 3, 128, 128) in [0, 1] -> (N, 1435) normalized outputs."""

    def __init__(self, cfg: NetConfig):
        super().__init__()
        self.cfg = cfg
        cin = 3 * cfg.s2d * cfg.s2d
        layers = [RepConv(cin, cfg.stem, 1)]
        c = cfg.stem
        for co, s in cfg.blocks:
            layers.append(RepConv(c, c, 3, s, depthwise=True))
            layers.append(RepConv(c, co, 1))
            c = co
        layers.append(RepConv(c, cfg.final, 1))
        self.layers = nn.ModuleList(layers)
        fh, fw = cfg.final_hw()
        flat = cfg.final * fh * fw
        self.fc_low = nn.Linear(flat, cfg.head_rank) if cfg.head_rank else None
        self.fc = nn.Linear(cfg.head_rank or flat, cfg.n_out)
        nn.init.zeros_(self.fc.bias)
        nn.init.normal_(self.fc.weight, std=1e-3)

    def forward(self, x):
        x = space_to_depth(x, self.cfg.s2d)
        for layer in self.layers:
            x = layer(x)
        x = x.permute(0, 2, 3, 1).reshape(x.shape[0], -1)   # NHWC flatten (TFLite order)
        if self.fc_low is not None:
            x = self.fc_low(x)
        return self.fc(x)

    @torch.no_grad()
    def deploy_layers(self):
        """[(kind, weight, bias, stride, relu)] of the fused graph; weights in PyTorch layout."""
        out = []
        for layer in self.layers:
            w, b = layer.fused()
            kind = "dw" if layer.groups > 1 else "conv"
            out.append((kind, w.detach().clone(), b.detach().clone(), layer.stride, layer.act))
        if self.fc_low is not None:
            out.append(("fc", self.fc_low.weight.detach().clone(), self.fc_low.bias.detach().clone(), 1, False))
        out.append(("fc", self.fc.weight.detach().clone(), self.fc.bias.detach().clone(), 1, False))
        return out


# ------------------------------------------------------------------------- fused / QAT graph
def fake_quant(x: torch.Tensor, scale: torch.Tensor, zp: int, qmin=-128, qmax=127) -> torch.Tensor:
    q = torch.clamp(torch.round(x / scale) + zp, qmin, qmax)
    y = (q - zp) * scale
    return x + (y - x).detach()   # straight-through


def fake_quant_weight(w: torch.Tensor, axis: int = 0) -> torch.Tensor:
    dims = [d for d in range(w.dim()) if d != axis]
    s = w.detach().abs().amax(dim=dims, keepdim=True).clamp_min(1e-12) / 127.0
    q = torch.clamp(torch.round(w / s), -127, 127) * s
    return w + (q - w).detach()


class DeployNet(nn.Module):
    """The fused graph with trainable weights; ``quant`` switches int8 fake quantization on
    (activation ranges frozen by ``calibrate``)."""

    def __init__(self, layers, cfg: NetConfig):
        super().__init__()
        self.cfg = cfg
        self.kinds = [k for k, *_ in layers]
        self.strides = [s for _, _, _, s, _ in layers]
        self.relu = [r for *_, r in layers]
        self.w = nn.ParameterList([nn.Parameter(w.clone()) for _, w, _, _, _ in layers])
        self.b = nn.ParameterList([nn.Parameter(b.clone()) for _, _, b, _, _ in layers])
        self.register_buffer("act_lo", torch.zeros(len(layers)))
        self.register_buffer("act_hi", torch.ones(len(layers)))
        self.quant = False

    def act_params(self, i):
        lo, hi = float(min(self.act_lo[i], 0.0)), float(max(self.act_hi[i], 0.0))
        scale = max(hi - lo, 1e-8) / 255.0
        zp = int(round(-128 - lo / scale))
        return scale, max(-128, min(127, zp))

    def forward(self, x):
        x = space_to_depth(x, self.cfg.s2d)
        if self.quant:
            x = fake_quant(x, torch.tensor(1 / 255.0, device=x.device), -128)
        for i, kind in enumerate(self.kinds):
            w, b = self.w[i], self.b[i]
            if self.quant:   # per output channel; the FC per tensor (tflite_int8.fully_connected)
                w = fake_quant_weight(w, 0) if kind != "fc" else fake_quant_weight(w.reshape(1, -1), 0).reshape(w.shape)
            if kind == "fc":
                if x.dim() == 4:   # NHWC flatten (TFLite order) before the first FC
                    x = x.permute(0, 2, 3, 1).reshape(x.shape[0], -1)
                x = F.linear(x, w, b)
            elif kind == "dw":
                x = F.conv2d(same_pad(x, w.shape[-1], self.strides[i]), w, b, self.strides[i], groups=x.shape[1])
            else:
                x = F.conv2d(same_pad(x, w.shape[-1], self.strides[i]), w, b, self.strides[i])
            if self.relu[i]:
                x = F.relu(x)
            if self.quant:
                s, zp = self.act_params(i)
                x = fake_quant(x, torch.tensor(s, device=x.device), zp)
        return x

    @torch.no_grad()
    def calibrate(self, batches, percentile: float | None = 99.99):
        """Activation ranges: per layer the given percentile of |activations| over the batches
        (the outputs of the last layer: min / max)."""
        self.quant = False
        lows = [[] for _ in self.kinds]
        highs = [[] for _ in self.kinds]
        for xb in batches:
            x = space_to_depth(xb, self.cfg.s2d)
            for i, kind in enumerate(self.kinds):
                w, b = self.w[i], self.b[i]
                if kind == "fc":
                    x = F.linear(x.permute(0, 2, 3, 1).reshape(x.shape[0], -1) if x.dim() == 4 else x, w, b)
                elif kind == "dw":
                    x = F.conv2d(same_pad(x, w.shape[-1], self.strides[i]), w, b, self.strides[i], groups=x.shape[1])
                else:
                    x = F.conv2d(same_pad(x, w.shape[-1], self.strides[i]), w, b, self.strides[i])
                if self.relu[i]:
                    x = F.relu(x)
                flat = x.detach().flatten().float()
                if percentile is None or kind == "fc":
                    lows[i].append(flat.min().item())
                    highs[i].append(flat.max().item())
                else:
                    k = max(1, int(flat.numel() * percentile / 100.0))
                    sample = flat if flat.numel() <= 2_000_000 else flat[torch.randint(0, flat.numel(), (2_000_000,), device=flat.device)]
                    k = max(1, int(sample.numel() * percentile / 100.0))
                    highs[i].append(torch.kthvalue(sample.cpu(), k).values.item())
                    lows[i].append(min(0.0, sample.min().item()))
        for i in range(len(self.kinds)):
            self.act_lo[i] = float(np.min(lows[i]))
            self.act_hi[i] = float(np.max(highs[i]) if self.kinds[i] == "fc" else np.median(highs[i]) * 1.05)

    # ------------------------------------------------------------------ export
    @torch.no_grad()
    def export_tflite(self, path) -> dict:
        """Write the int8 graph; returns the output quantization (scale, zero point)."""
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from tflite_int8 import GraphBuilder

        g = GraphBuilder("dms landmarks (compact)")
        x = g.input("crop_s2d", (1, self.cfg.in_h // self.cfg.s2d, self.cfg.in_w // self.cfg.s2d, 3 * self.cfg.s2d ** 2), 1 / 255.0, -128)
        for i, kind in enumerate(self.kinds):
            w = self.w[i].detach().cpu().numpy().astype(np.float64)
            b = self.b[i].detach().cpu().numpy().astype(np.float64)
            s, zp = self.act_params(i)
            act = "RELU" if self.relu[i] else "NONE"
            if kind == "fc":
                if len(x.shape) == 4:
                    x = g.reshape(x, (1, int(np.prod(x.shape[1:]))), name="flatten")
                x = g.fully_connected(x, w, b, act, s, zp, name=f"fc{i}")
            elif kind == "dw":
                x = g.dwconv2d(x, np.transpose(w, (1, 2, 3, 0)), b, self.strides[i], "SAME", act, s, zp, name=f"dw{i}")
            else:
                x = g.conv2d(x, np.transpose(w, (0, 2, 3, 1)), b, self.strides[i], "SAME", act, s, zp, name=f"pw{i}")
        data = g.finish([x])
        Path(path).write_bytes(data)
        s, zp = self.act_params(len(self.kinds) - 1)
        return {"out_scale": s, "out_zero_point": zp, "bytes": len(data)}
