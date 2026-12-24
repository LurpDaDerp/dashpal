"""Cross-layer per-channel equalisation (Nagel et al. 2019, data-driven variant) of a float graph,
exact in float. Adapted from the repo's tools/quantize_tflite.py `equalize`, extended to the
MAXIMUM / MINIMUM / DEPTHWISE pieces of the PReLU rewrites.

Every activation tensor channel c is replaced by t_c / s_c, propagated so the network function is
unchanged: CONV_2D absorbs the input scales into its weight columns and the output scales into its
rows and bias; DEPTHWISE_CONV_2D scales per channel (also the saturating BIG-bias convs: the bias
scales too, so the pass-through stays exact); PRELU, MAX_POOL_2D, PAD, RESHAPE, MAXIMUM, MINIMUM pass
scales through (positively homogeneous); ADD, MAXIMUM, MINIMUM force their inputs and output onto one
scale per channel; graph inputs and outputs keep scale 1. s_c = (activation max_c)^power / (weight
max of the consumer columns)^(1-power) is not used: the plain data-driven version s_c = act max_c^power
balances activation ranges, which also balances the head's weight columns (scaled by s_c).
"""
from __future__ import annotations

import numpy as np

import common as C

OP = C.OP


class _UF:
    def __init__(self):
        self.p = {}

    def f(self, k):
        self.p.setdefault(k, k)
        while self.p[k] != k:
            self.p[k] = self.p[self.p[k]]
            k = self.p[k]
        return k

    def u(self, a, b):
        ra, rb = self.f(a), self.f(b)
        if ra != rb:
            self.p[rb] = ra


def channel_max(float_path, inputs: np.ndarray) -> dict:
    it = C.interpreter(float_path, preserve=True)
    di = it.get_input_details()[0]
    det = it.get_tensor_details()
    acc = {}
    for x in inputs:
        it.set_tensor(di["index"], x[None].astype(np.float32))
        it.invoke()
        for d in det:
            try:
                v = it.get_tensor(d["index"])
            except ValueError:
                continue
            if v.dtype != np.float32 or v.ndim != 4:
                continue
            cm = np.abs(v).reshape(-1, v.shape[-1]).max(0)
            acc[d["index"]] = np.maximum(acc.get(d["index"], 0), cm)
    return acc


def equalize(src, dst, cmax: dict, power: float = 0.5, floor: float = 1e-2) -> dict:
    m = C.load(src)
    g = m.subgraphs[0]
    tens = g.tensors
    codes = [C.code_of(m, op) for op in g.operators]
    ch = lambda t: int(tens[t].shape[-1])
    uf = _UF()
    fixed = set()
    for t in g.inputs + g.outputs:
        for c in range(ch(t)):
            fixed.add((t, c))
    for i, op in enumerate(g.operators):
        code = codes[i]
        out = op.outputs[0]
        dyn = [t for t in op.inputs if t >= 0 and not C.is_const(m, tens[t])]
        if code in (OP.PRELU, OP.MAX_POOL_2D, OP.RESHAPE, OP.LOGISTIC):
            x = dyn[0]
            if len(tens[x].shape) == 4 and len(tens[out].shape) == 4 and ch(x) == ch(out) and code != OP.LOGISTIC:
                for c in range(ch(out)):
                    uf.u((x, c), (out, c))
            else:
                for t in (x, out):
                    for c in range(ch(t)):
                        fixed.add((t, c))
        elif code == OP.PAD:
            for c in range(ch(dyn[0])):
                uf.u((dyn[0], c), (out, c))
        elif code in (OP.ADD, OP.MAXIMUM, OP.MINIMUM):
            for t in dyn:
                if ch(t) == ch(out):
                    for c in range(ch(out)):
                        uf.u((t, c), (out, c))
        elif code in (OP.CONV_2D, OP.DEPTHWISE_CONV_2D):
            pass
        else:
            for t in dyn + [out]:
                for c in range(ch(t)):
                    fixed.add((t, c))
    roots_fixed = {uf.f(k) for k in fixed}
    cls_max = {}
    for t, cm in cmax.items():
        if t >= len(tens) or len(tens[t].shape) != 4:
            continue
        for c in range(min(len(cm), ch(t))):
            r = uf.f((t, c))
            cls_max[r] = max(cls_max.get(r, 0.0), float(cm[c]))

    def scale(t):
        s = np.ones(ch(t))
        for c in range(ch(t)):
            r = uf.f((t, c))
            if r not in roots_fixed and cls_max.get(r, 0) > 0:
                s[c] = cls_max[r] ** power
        return s

    n = 0
    for i, op in enumerate(g.operators):
        code = codes[i]
        if code not in (OP.CONV_2D, OP.DEPTHWISE_CONV_2D):
            continue
        x, w = op.inputs[0], op.inputs[1]
        b = op.inputs[2] if len(op.inputs) > 2 else -1
        s_in, s_out = scale(x), scale(op.outputs[0])
        s_in = np.maximum(s_in, floor * s_in.max())
        s_out = np.maximum(s_out, floor * s_out.max())
        W = C.arr(m, tens[w]).astype(np.float64)
        if code == OP.CONV_2D:
            W = W * s_in[None, None, None, :] / s_out[:, None, None, None]
        else:
            W = W * (s_in / s_out)[None, None, None, :]
        C.set_arr(m, tens[w], W.astype(np.float32))
        if b >= 0:
            C.set_arr(m, tens[b], (C.arr(m, tens[b]).astype(np.float64) / s_out).astype(np.float32))
        n += 1
    C.save(m, dst)
    return {"convs_scaled": n, "power": power}
