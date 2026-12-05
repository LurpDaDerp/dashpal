"""PyTorch twin of a TFLite float graph (track T9), built generically from spec.py's graph spec, with an optional
fake-quantised mode that follows TFLite's integer semantics as T1's quant.py writes them.

Float mode: the float graph's own weights, no quantisation. It must equal TFLite float (check_twin.py).

Fake-quant mode (TFLite int8 / 16x8 semantics):
  * conv / depthwise weights: per-output-channel symmetric int8, narrow range [-127, 127], scale s_w per channel
    (initialised from the int8 PTQ model; the weights are trained in units of s_w);
  * biases: rounded to the int32 (int8 ops) or int64 (16x8 ops) grid s_in * s_w;
  * activations: per-tensor, int8 asymmetric (scale (hi - lo) / 255, zero point round(-128 - lo / scale)) or int16
    symmetric (scale max(|lo|, |hi|) / 32767, zero point 0); one (lo, hi) per parameter group, so MAXIMUM, MINIMUM and
    CONCATENATION inputs and outputs share it and PAD / MAX_POOL_2D / RESHAPE keep their input's parameters;
  * where an int8 tensor feeds a 16x8 op (the output heads) it is re-quantised to int16 with scale
    max(|lo8|, |hi8|) / 32767, as quant.py's QUANTIZE op does;
  * the graph input is exact (u8 / 255 at 1/255, -128); LOGISTIC outputs and the landmark output (+-512 px) are fixed.
Rounding uses a straight-through estimator; ranges get LSQ-style gradients. Saturating pass-through channels of the
PReLU rewrite (bias +-1e4, weight 0) are frozen.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

BIG_BIAS = 1.0e3


class _FQ(torch.autograd.Function):
    """y = (clamp(round(x / s) + z, qmin, qmax) - z) * s, saving only x. Gradients: x straight-through inside the
    range; s and z as LSQ(+)."""

    @staticmethod
    def forward(ctx, x, s, z, qmin, qmax):
        v = x / s
        r = torch.round(v)
        q = torch.clamp(r + z, qmin, qmax)
        ctx.save_for_backward(x, s, z)
        ctx.qmin, ctx.qmax = qmin, qmax
        return (q - z) * s

    @staticmethod
    def backward(ctx, g):
        x, s, z = ctx.saved_tensors
        v = x / s
        r = torch.round(v)
        q = r + z
        inside = (q >= ctx.qmin) & (q <= ctx.qmax)
        qc = torch.clamp(q, ctx.qmin, ctx.qmax)
        gx = g * inside
        gs = gz = None
        if ctx.needs_input_grad[1]:
            gs = (g * torch.where(inside, r - v, qc - z)).sum().reshape(s.shape)
        if ctx.needs_input_grad[2]:
            gz = (g * torch.where(inside, torch.zeros_like(v), -s)).sum().reshape(z.shape)
        return gx, gs, gz, None, None


def round_ste(x):
    return x + (torch.round(x) - x).detach()


def act_params(lo, hi, bits: int):
    """(scale, zero point, qmin, qmax) for a real range, as quant.affine (lo <= 0 <= hi)."""
    lo = torch.clamp(lo, max=0.0)
    hi = torch.clamp(hi, min=0.0)
    if bits == 16:
        s = torch.clamp(torch.maximum(-lo, hi), min=1e-8) / 32767.0
        return s, torch.zeros_like(s), -32768.0, 32767.0
    s = torch.clamp(hi - lo, min=1e-8) / 255.0
    z = torch.clamp(round_ste(-128.0 - lo / s), -128.0, 127.0)
    return s, z, -128.0, 127.0


def _same_pad(n, k, s, d):
    out = -(-n // s)
    total = max((out - 1) * s + (k - 1) * d + 1 - n, 0)
    return total // 2, total - total // 2


class Twin(nn.Module):
    def __init__(self, spec_prefix: str | Path, fake_quant: bool = False, init: str = "ptq", learn_wscale: bool = False):
        """init: 'float' (the float graph's weights) or 'ptq' (the int8 PTQ model's weights = wq * ws)."""
        super().__init__()
        spec_prefix = str(spec_prefix)
        self.spec = json.loads(Path(spec_prefix + ".json").read_text())
        A = np.load(spec_prefix + ".npz")
        self.fq = fake_quant
        self.ops = self.spec["ops"]
        self.tensors = self.spec["tensors"]
        self.out_idx = self.spec["outputs"]
        self.in_idx = self.spec["inputs"][0]
        self.u = nn.ParameterDict()          # weights in units of the weight scale (fq) or plain weights (float)
        self.bd = nn.ParameterDict()         # bias offsets in units of the initial output scale (fq) or plain biases
        self.wscale_log = nn.ParameterDict()
        self.consts = {}
        self.meta = {}
        for o in self.ops:
            if o["type"] in ("CONV_2D", "DEPTHWISE_CONV_2D"):
                w, b = o["inputs"][1], o["inputs"][2] if len(o["inputs"]) > 2 else -1
                k = str(w)
                Wf = A[f"c{w}"].astype(np.float32)
                bf = A[f"c{b}"].astype(np.float32) if b >= 0 else np.zeros(Wf.shape[0 if o["type"] == "CONV_2D" else 3], np.float32)
                ws = A[f"ws{w}"].astype(np.float64)
                wq = A[f"wq{w}"].astype(np.float32)
                frozen = np.abs(bf) >= BIG_BIAS              # saturating pass-through channels
                if o["type"] == "CONV_2D":
                    to_t = lambda a: np.transpose(a, (0, 3, 1, 2))          # O,kh,kw,I -> O,I,kh,kw
                else:
                    to_t = lambda a: np.transpose(a, (3, 0, 1, 2))          # 1,kh,kw,C -> C,1,kh,kw
                self.register_buffer(f"wf_{k}", torch.tensor(to_t(Wf)))
                self.register_buffer(f"bf_{k}", torch.tensor(bf))
                self.register_buffer(f"ws_{k}", torch.tensor(ws, dtype=torch.float32))
                self.register_buffer(f"wmask_{k}", torch.tensor(~frozen, dtype=torch.float32))
                if fake_quant:
                    u0 = to_t(wq) if init == "ptq" else to_t(np.clip(np.round(Wf / ws.reshape([-1 if i == (0 if o["type"] == "CONV_2D" else 3) else 1 for i in range(4)])), -127, 127))
                    self.u[k] = nn.Parameter(torch.tensor(np.ascontiguousarray(u0), dtype=torch.float32))
                    self.bd[k] = nn.Parameter(torch.zeros(len(bf)))
                    if learn_wscale:
                        self.wscale_log[k] = nn.Parameter(torch.zeros(len(bf)))
                else:
                    self.u[k] = nn.Parameter(torch.tensor(np.ascontiguousarray(to_t(Wf))))
                    self.bd[k] = nn.Parameter(torch.tensor(bf))
                self.meta[k] = {"groups": Wf.shape[3] if o["type"] == "DEPTHWISE_CONV_2D" else 1}
            for t in o["const"]:
                if o["type"] not in ("CONV_2D", "DEPTHWISE_CONV_2D"):
                    self.consts[t] = torch.tensor(A[f"c{t}"])
        # activation ranges: hi = hi0 * exp(a), lo = lo0 * exp(b) (lo0 = 0 stays 0)
        G = self.spec["groups"]
        self.register_buffer("g_lo0", torch.tensor([g["lo"] for g in G], dtype=torch.float32))
        self.register_buffer("g_hi0", torch.tensor([g["hi"] for g in G], dtype=torch.float32))
        self.register_buffer("g_learn", torch.tensor([0.0 if g["fixed"] else 1.0 for g in G]))
        self.g_bits = [g["bits"] for g in G]
        self.g_fixed = [g["fixed"] for g in G]
        self.g_a = nn.Parameter(torch.zeros(len(G)))
        self.g_b = nn.Parameter(torch.zeros(len(G)))
        self.group_of = {k: t["group"] for k, t in enumerate(self.tensors)}
        self._bias_scale0 = {}
        for o in self.ops:
            if o["type"] in ("CONV_2D", "DEPTHWISE_CONV_2D"):
                gi = self.group_of[o["outputs"][0]]
                g = G[gi]
                self._bias_scale0[str(o["inputs"][1])] = g["scale"]

    # ----------------------------------------------------------------- parameters
    def group_range(self, gi):
        lo = self.g_lo0[gi] * torch.exp(self.g_b[gi] * self.g_learn[gi])
        hi = self.g_hi0[gi] * torch.exp(self.g_a[gi] * self.g_learn[gi])
        return lo, hi

    def group_qparams(self, gi):
        lo, hi = self.group_range(gi)
        return act_params(lo, hi, self.g_bits[gi])

    def weight_scale(self, k):
        s = getattr(self, f"ws_{k}")
        if k in self.wscale_log:
            s = s * torch.exp(self.wscale_log[k])
        return s

    def fq_tensor(self, x, t):
        gi = self.group_of[t]
        if gi < 0:
            return x
        if self.g_fixed[gi] == "input":
            return x
        s, z, qmin, qmax = self.group_qparams(gi)
        return _FQ.apply(x, s, z, qmin, qmax)

    def conv_weights(self, k, s_in, bits: int = 8):
        """(weight, bias) for conv k in torch layout; quantised in fake-quant mode."""
        m = getattr(self, f"wmask_{k}")
        if not self.fq:
            return self.u[k], self.bd[k]
        ws = self.weight_scale(k)
        shp = [-1, 1, 1, 1]
        u = self.u[k] * m.view(shp) + getattr(self, f"wq_frozen_{k}", self.u[k].detach()) * (1 - m.view(shp))
        uq = torch.clamp(round_ste(u), -127.0, 127.0)
        # straight-through only inside the clip
        uq = torch.where((u >= -127.5) & (u <= 127.5), uq, uq.detach())
        W = uq * ws.view(shp)
        b = getattr(self, f"bf_{k}") + self.bd[k] * m * self._bias_scale0[k]
        S = (s_in * ws).detach()
        bq = torch.round(b / S)
        if bits == 8:
            bq = torch.clamp(bq, -2.0 ** 31, 2.0 ** 31 - 1)       # int32 bias of int8 ops (16x8 ops: int64)
        b = b + (bq * S - b).detach()
        return W, b

    def freeze_snapshot(self):
        """Remember the frozen channels' starting weights so they never move."""
        for k in self.u.keys():
            self.register_buffer(f"wq_frozen_{k}", self.u[k].detach().clone())

    # ----------------------------------------------------------------- forward
    def run_op(self, o, T, ref):
        """One op on the tensors in T (NCHW), fake-quantised output in fake-quant mode."""
        ty = o["type"]
        out_t = o["outputs"][0]
        if ty in ("CONV_2D", "DEPTHWISE_CONV_2D"):
            xi = o["inputs"][0]
            x = T[xi]
            k = str(o["inputs"][1])
            s_in = None
            if self.fq:
                gi_in = self.group_of[xi]
                s_in, z_in, _, _ = self.group_qparams(gi_in)
                gi_out = self.group_of[out_t]
                if self.g_bits[gi_out] == 16 and self.g_bits[gi_in] == 8:   # QUANTIZE int8 -> int16 before a 16x8 head
                    lo8 = (-128.0 - z_in) * s_in
                    hi8 = (127.0 - z_in) * s_in
                    s16 = torch.maximum(-lo8, hi8) / 32767.0
                    x = _FQ.apply(x, s16, torch.zeros_like(s16), -32768.0, 32767.0)
                    s_in = s16
            W, b = self.conv_weights(k, s_in, self.g_bits[self.group_of[out_t]]) if self.fq else self.conv_weights(k, None)
            opt = o["opt"]
            kh, kw = W.shape[2], W.shape[3]
            sh, sw = opt["stride"]
            dh, dw = opt["dilation"]
            if opt["padding"] == "SAME":
                ph = _same_pad(x.shape[2], kh, sh, dh)
                pw = _same_pad(x.shape[3], kw, sw, dw)
                if any(ph) or any(pw):
                    x = Fn.pad(x, (pw[0], pw[1], ph[0], ph[1]))
            y = Fn.conv2d(x, W, b, stride=(sh, sw), dilation=(dh, dw), groups=self.meta[k]["groups"])
            if opt["fused"] == 1:
                y = torch.relu(y)
            elif opt["fused"] not in (0,):
                raise NotImplementedError(opt["fused"])
        elif ty == "MAXIMUM":
            a, b = [T[t] if t in T else self.consts[t].to(ref) for t in o["inputs"]]
            y = torch.maximum(a, b)
        elif ty == "MINIMUM":
            a, b = [T[t] if t in T else self.consts[t].to(ref) for t in o["inputs"]]
            y = torch.minimum(a, b)
        elif ty == "ADD":
            y = T[o["inputs"][0]] + T[o["inputs"][1]]
            if o["opt"]["fused"] == 1:
                y = torch.relu(y)
        elif ty == "MAX_POOL_2D":
            x = T[o["inputs"][0]]
            opt = o["opt"]
            fh, fw = opt["filter"]
            sh, sw = opt["stride"]
            if opt["padding"] == "SAME":
                ph = _same_pad(x.shape[2], fh, sh, 1)
                pw = _same_pad(x.shape[3], fw, sw, 1)
                if any(ph) or any(pw):
                    x = Fn.pad(x, (pw[0], pw[1], ph[0], ph[1]), value=-math.inf)
            y = Fn.max_pool2d(x, (fh, fw), (sh, sw))
        elif ty == "PAD":
            x = T[o["inputs"][0]]
            p = o["opt"]["paddings"]          # NHWC [[b0,b1],[h0,h1],[w0,w1],[c0,c1]]
            assert p[0] == [0, 0]
            y = Fn.pad(x, (p[2][0], p[2][1], p[1][0], p[1][1], p[3][0], p[3][1]))
        elif ty == "LOGISTIC":
            y = torch.sigmoid(T[o["inputs"][0]])
        elif ty == "RESHAPE":
            x = T[o["inputs"][0]]
            shp = o["opt"]["shape"]
            y = x.permute(0, 2, 3, 1).reshape([x.shape[0]] + shp[1:]) if x.dim() == 4 else x.reshape([x.shape[0]] + shp[1:])
            if y.dim() == 4:
                y = y.permute(0, 3, 1, 2)
        else:
            raise NotImplementedError(ty)
        if self.fq:
            y = self.fq_tensor(y, out_t)
        return y

    def _last_use(self):
        if not hasattr(self, "_lu"):
            lu = {}
            for k, o in enumerate(self.ops):
                for t in o["inputs"]:
                    if t >= 0:
                        lu[t] = k
            self._lu = lu
        return self._lu

    def forward(self, x_nhwc01, return_all: bool = False, keep: set | None = None):
        """x: B x 256 x 256 x 3, real input (u8 / 255). Returns {output name: B x ...} in TFLite layout (flattened).
        return_all: every tensor (NCHW); keep: with return_all, only these tensors plus the outputs are kept (the others
        are released after their last use, which bounds the memory of a no-grad teacher)."""
        T = {self.in_idx: x_nhwc01.permute(0, 3, 1, 2).contiguous()}
        lu = self._last_use()
        outs = set(self.out_idx)
        for k, o in enumerate(self.ops):
            T[o["outputs"][0]] = self.run_op(o, T, x_nhwc01)
            if keep is not None:
                for t in o["inputs"]:
                    if t >= 0 and lu.get(t) == k and t not in keep and t not in outs:
                        T.pop(t, None)
        if return_all:
            return T
        out = {}
        for t in self.out_idx:
            y = T[t]
            if y.dim() == 4:
                y = y.permute(0, 2, 3, 1)
            out[self.tensors[t]["name"]] = y.reshape(y.shape[0], -1)
        return out

    # ----------------------------------------------------------------- export
    def export_state(self) -> dict:
        """Trained values for the TFLite writer: float weights (= s_w * integer grid), biases, weight scales and the
        (lo, hi) range of every activation group, keyed by tensor name."""
        res = {"weights": {}, "biases": {}, "wscales": {}, "ranges": {}}
        names = [t["name"] for t in self.tensors]
        with torch.no_grad():
            for o in self.ops:
                if o["type"] not in ("CONV_2D", "DEPTHWISE_CONV_2D"):
                    continue
                k = str(o["inputs"][1])
                gi_in = self.group_of[o["inputs"][0]]
                gi_out = self.group_of[o["outputs"][0]]
                s_in, z_in, _, _ = self.group_qparams(gi_in)
                if self.g_bits[gi_out] == 16 and self.g_bits[gi_in] == 8:
                    s_in = torch.maximum((128.0 + z_in) * s_in, (127.0 - z_in) * s_in) / 32767.0
                W, b = self.conv_weights(k, s_in, self.g_bits[gi_out])
                W = W.detach().cpu().numpy().astype(np.float64)
                W = np.transpose(W, (0, 2, 3, 1)) if o["type"] == "CONV_2D" else np.transpose(W, (1, 2, 3, 0))
                res["weights"][names[o["inputs"][1]]] = W
                if len(o["inputs"]) > 2 and o["inputs"][2] >= 0:
                    bb = (getattr(self, f"bf_{k}") + self.bd[k] * getattr(self, f"wmask_{k}") * self._bias_scale0[k]).detach().cpu().numpy()
                    res["biases"][names[o["inputs"][2]]] = bb.astype(np.float64)
                res["wscales"][names[o["inputs"][1]]] = self.weight_scale(k).detach().cpu().numpy().astype(np.float64)
            for gi, g in enumerate(self.spec["groups"]):
                lo, hi = self.group_range(gi)
                res["ranges"][names[g["root"]]] = (min(float(lo), 0.0), max(float(hi), 0.0), g["bits"], g["fixed"])
        return res


def output_split(out: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """(landmarks B x 478 x 3, presence logit B) from the twin's outputs."""
    return out["Identity"].reshape(-1, 478, 3), out["Identity_1"].reshape(-1)
