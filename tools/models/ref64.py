"""Float64 numpy evaluator for the float TFLite graphs of the landmark model and its PReLU rewrites.

TFLite runs float32, so two mathematically equal graphs can differ by float32 rounding (about 1 ulp,
3e-5 at 256 px). This evaluator runs both graphs in float64 so the rewrite's exactness can be checked
well below 1e-5. Ops: CONV_2D, DEPTHWISE_CONV_2D, ADD, PRELU, MAXIMUM, MINIMUM, MAX_POOL_2D, PAD,
LOGISTIC, RESHAPE, RELU, CONCATENATION (the ops these graphs use).
"""
from __future__ import annotations

import numpy as np

import common as C

OP = C.OP


def _pad_same(x, kh, kw, sh, sw):
    H, W = x.shape[:2]
    oh, ow = -(-H // sh), -(-W // sw)
    ph = max((oh - 1) * sh + kh - H, 0)
    pw = max((ow - 1) * sw + kw - W, 0)
    return np.pad(x, ((ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2), (0, 0)))


def _windows(x, kh, kw, sh, sw):
    s = np.lib.stride_tricks.sliding_window_view(x, (kh, kw), axis=(0, 1))   # oh, ow, C, kh, kw
    return s[::sh, ::sw]


def _act(y, a):
    if a == 1:
        return np.maximum(y, 0)
    if a == 3:
        return np.clip(y, 0, 6)
    if a == 2:
        return np.clip(y, -1, 1)
    return y


def run(path, x: np.ndarray) -> list[np.ndarray]:
    m = C.load(path)
    g = m.subgraphs[0]
    val = {g.inputs[0]: x.astype(np.float64)[0]}

    def get(t):
        if t in val:
            return val[t]
        return C.arr(m, g.tensors[t]).astype(np.float64)

    for op in g.operators:
        c = C.code_of(m, op)
        o = op.builtinOptions
        ins = [get(t) if t >= 0 else None for t in op.inputs]
        if c in (OP.CONV_2D, OP.DEPTHWISE_CONV_2D):
            a, W = ins[0], ins[1]
            b = ins[2] if len(ins) > 2 and ins[2] is not None else 0.0
            kh, kw = W.shape[1], W.shape[2]
            if o.padding == 0:
                a = _pad_same(a, kh, kw, o.strideH, o.strideW)
            win = _windows(a, kh, kw, o.strideH, o.strideW)                       # oh, ow, Cin, kh, kw
            if c == OP.CONV_2D:
                y = np.einsum("hwcij,oijc->hwo", win, W)
            else:
                y = np.einsum("hwcij,ijc->hwc", win, W[0])
            y = _act(y + b, o.fusedActivationFunction)
        elif c == OP.ADD:
            y = _act(ins[0] + ins[1], o.fusedActivationFunction)
        elif c == OP.PRELU:
            al = ins[1].reshape(-1)
            y = np.where(ins[0] >= 0, ins[0], ins[0] * al)
        elif c == OP.MAXIMUM:
            y = np.maximum(ins[0], ins[1])
        elif c == OP.MINIMUM:
            y = np.minimum(ins[0], ins[1])
        elif c == OP.RELU:
            y = np.maximum(ins[0], 0)
        elif c == OP.MAX_POOL_2D:
            a = ins[0]
            if o.padding == 0:
                a = _pad_same(a, o.filterHeight, o.filterWidth, o.strideH, o.strideW)
            y = _windows(a, o.filterHeight, o.filterWidth, o.strideH, o.strideW).max(axis=(3, 4))
        elif c == OP.PAD:
            p = ins[1].astype(int)[1:]
            y = np.pad(ins[0], [tuple(r) for r in p])
        elif c == OP.LOGISTIC:
            y = 1 / (1 + np.exp(-ins[0]))
        elif c == OP.RESHAPE:
            y = ins[0].reshape([int(v) for v in g.tensors[op.outputs[0]].shape][1:])
        elif c == OP.CONCATENATION:
            ax = o.axis if o.axis >= 0 else o.axis + 4
            y = np.concatenate(ins, axis=ax - 1)
        else:
            raise NotImplementedError(C.opname(m, op))
        val[op.outputs[0]] = y
    return [val[t] for t in g.outputs]


def max_diff(a_path, b_path, crops_u8: np.ndarray) -> dict:
    """Max abs difference of each output, float64 evaluation, inputs u8/255."""
    worst = None
    for x in crops_u8:
        f = x.astype(np.float64)[None] / 255.0
        ya, yb = run(a_path, f), run(b_path, f)
        d = [float(np.abs(u - v).max()) for u, v in zip(ya, yb)]
        worst = d if worst is None else [max(p, q) for p, q in zip(worst, d)]
    return {"outputs_max_abs_diff_f64": worst}
