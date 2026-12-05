#!/usr/bin/env python3
"""Post-training quantiser for the WE2 face models (float32 .tflite -> int8 / mixed int8+int16x8).

Standard TFLite integer scheme, as TFLM and Vela execute it:
  * activations per-tensor; int8 asymmetric, or int16 symmetric (zero point 0) on ops listed as int16;
  * CONV_2D / DEPTHWISE_CONV_2D weights per-output-channel symmetric int8 (narrow range +-127),
    bias int32 (int8 ops) or int64 (int16 ops) at scale s_in * s_w;
  * PRELU alpha per-tensor int8 (TFLite format), only for graphs that still contain PRELU;
  * PAD, MAX_POOL_2D, RESHAPE keep their input's parameters; MAXIMUM, MINIMUM and CONCATENATION
    share one set of parameters over all inputs and the output (Vela requires it for MAX/MIN);
  * LOGISTIC output fixed at 1/256, -128 (int8) or 1/32768, 0 (int16);
  * where an int8 tensor feeds an int16 op (or the reverse) a QUANTIZE op converts it;
  * graph input int8 (scale and zero point from --input-range: pixel u8 maps exactly);
  * the output heads (ops given by --head-ops) run as 16x8 and the graph outputs stay int16, so the
    whole graph is integer (no float island for Vela); --float-heads keeps them float32 instead.

Activation ranges from calibration (``--range``): minmax | pctl:<q> (q-th percentile of |values|
per side over a value sample of every image, e.g. pctl:99.99) | mse (clipping that minimises the
int8 or int16 quantisation MSE on the value sample, searched on a grid of fractions of the extremes).

usage (library): from quant import calibrate, quantize
"""
from __future__ import annotations

import collections
import copy
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from ai_edge_litert import schema_py_generated as schema  # noqa: E402

OP, T = C.OP, C.T
SAME = {OP.PAD, OP.MAX_POOL_2D, OP.RESHAPE}
TIED = {OP.MAXIMUM, OP.MINIMUM, OP.CONCATENATION}
VERS = {  # (int8, int16) builtin op versions
    OP.CONV_2D: (3, 4), OP.DEPTHWISE_CONV_2D: (3, 5), OP.ADD: (2, 3), OP.PAD: (2, 4), OP.MAX_POOL_2D: (2, 3),
    OP.PRELU: (1, 1), OP.RESHAPE: (1, 1), OP.CONCATENATION: (2, 3), OP.LOGISTIC: (2, 3), OP.MAXIMUM: (2, 4),
    OP.MINIMUM: (2, 4), OP.QUANTIZE: (2, 2), OP.DEQUANTIZE: (2, 3), OP.RELU: (2, 3),
}


# ----------------------------------------------------------------------------- calibration
def calibrate(float_path: Path, inputs: np.ndarray, sample: int = 2048, seed: int = 0) -> dict:
    """Run the float model on every input (already scaled float32, NHWC) and keep, per float
    activation tensor, the per-image min/max and a random value sample. Returns
    {tensor_index: {'min': [..], 'max': [..], 'v': float32 array}}."""
    it = C.interpreter(float_path, preserve=True)
    di = it.get_input_details()[0]
    det = [d for d in it.get_tensor_details()]
    rng = np.random.default_rng(seed)
    st = collections.defaultdict(lambda: {"min": [], "max": [], "v": []})
    for x in inputs:
        it.set_tensor(di["index"], x[None].astype(np.float32))
        it.invoke()
        for d in det:
            try:
                v = it.get_tensor(d["index"])
            except ValueError:
                continue
            if v.dtype != np.float32 or v.size == 0:
                continue
            s = st[d["index"]]
            s["min"].append(float(v.min()))
            s["max"].append(float(v.max()))
            f = v.reshape(-1)
            s["v"].append(f if f.size <= sample else f[rng.integers(0, f.size, sample)])
    for s in st.values():
        s["v"] = np.concatenate(s["v"]).astype(np.float32)
    return dict(st)


def choose_range(s: dict, mode: str, bits: int) -> tuple[float, float]:
    gmin, gmax = min(min(s["min"]), 0.0), max(max(s["max"]), 0.0)
    if mode == "minmax":
        return gmin, gmax
    v = s["v"]
    if mode.startswith("pctl:"):
        q = float(mode.split(":")[1])
        neg, pos = v[v < 0], v[v > 0]
        lo = -np.percentile(-neg, q) if neg.size else 0.0
        hi = np.percentile(pos, q) if pos.size else 0.0
        return float(min(lo, 0.0)), float(max(hi, 0.0))
    if mode == "mse":
        best = None
        fr = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.6, 0.5, 0.4, 0.3)
        for fl in fr:
            for fh in fr:
                a, b = gmin * fl, gmax * fh
                if bits == 16:
                    sc = max(abs(a), abs(b), 1e-8) / 32767.0
                    q = np.clip(np.round(v / sc), -32767, 32767) * sc
                else:
                    sc = max(b - a, 1e-8) / 255.0
                    z = np.round(-128 - a / sc)
                    q = (np.clip(np.round(v / sc) + z, -128, 127) - z) * sc
                e = float(np.mean((q - v) ** 2))
                if best is None or e < best[0]:
                    best = (e, a, b)
        return best[1], best[2]
    raise ValueError(mode)


def affine(lo: float, hi: float, bits: int) -> tuple[float, int]:
    lo, hi = min(lo, 0.0), max(hi, 0.0)
    if bits == 16:
        return max(abs(lo), abs(hi), 1e-8) / 32767.0, 0
    sc = max(hi - lo, 1e-8) / 255.0
    return sc, int(np.clip(np.round(-128.0 - lo / sc), -128, 127))


def qp(scales, zps, dim=0):
    q = schema.QuantizationParametersT()
    q.scale = [float(s) for s in np.atleast_1d(scales)]
    q.zeroPoint = [int(z) for z in np.atleast_1d(zps)]
    q.quantizedDimension = int(dim)
    return q


class UF:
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


# ----------------------------------------------------------------------------- quantise
def quantize(float_path: Path, out_path: Path, stats: dict, mode: str = "minmax", int16_ops: set | None = None,
             head_ops: set | None = None, float_heads: bool = False, input_range=(0.0, 1.0),
             mode_overrides: dict | None = None, weight_clip: str = "max", hess: dict | None = None,
             range_overrides: dict | None = None, weight_scales: dict | None = None) -> dict:
    """Quantise ``float_path``. ``int16_ops``: float-graph op indices run as 16x8. ``head_ops``:
    the output head convs (run as 16x8 with int16 outputs, or float if ``float_heads``).
    ``range_overrides``: {tensor name: (lo, hi)} fixed real ranges that replace the calibrated range of
    the tensor's whole parameter group (for example the detector logits clipped to +-100 as MediaPipe
    does, or a wide landmark output range so off-crop points are not clipped).
    ``weight_scales``: {weight tensor name: per-channel scales} that replace max|W|/127 for that layer (used by
    the quantisation-aware fine-tuning export, tools/models/qat/, whose trained weight grids are fixed)."""
    m = C.load(float_path)
    g = m.subgraphs[0]
    codes = [C.code_of(m, op) for op in g.operators]
    prod, cons = C.prod_cons(g)
    int16_ops = set(int16_ops or ())
    head_ops = set(head_ops or ())
    mode_overrides = mode_overrides or {}
    tens = g.tensors
    by_name = {C.tname(t): k for k, t in enumerate(tens)}
    rover = {}
    for name, r in (range_overrides or {}).items():
        if name not in by_name:
            raise KeyError(f"range override: no tensor named {name}")
        rover[by_name[name]] = (float(r[0]), float(r[1]))

    # 1. float region (float_heads): the heads and everything downstream
    float_ops = set()
    if float_heads:
        for i, op in enumerate(g.operators):
            if i in head_ops or any(prod.get(t) in float_ops for t in op.inputs if t >= 0):
                float_ops.add(i)
    else:
        int16_ops |= head_ops | _down(g, head_ops, prod)
    bits_op = {i: (16 if i in int16_ops else 8) for i in range(len(g.operators)) if i not in float_ops}

    # 2. tensor precision = producer's precision; tied groups follow their first input's producer
    act = {}  # tensor -> bits
    gin = g.inputs[0]
    act[gin] = 8
    for i, op in enumerate(g.operators):
        if i in float_ops:
            continue
        c = codes[i]
        if c in SAME | TIED:
            srcs = [t for t in op.inputs if t >= 0 and not C.is_const(m, tens[t])]
            b = act.get(srcs[0], bits_op[i])
            bits_op[i] = b
        for t in op.outputs:
            act[t] = bits_op[i]

    # 3. parameter groups
    uf = UF()
    for i, op in enumerate(g.operators):
        if i in float_ops:
            continue
        c = codes[i]
        dyn = [t for t in op.inputs if t >= 0 and not C.is_const(m, tens[t])]
        if c in SAME:
            uf.u(dyn[0], op.outputs[0])
        elif c in TIED:
            for t in dyn:
                uf.u(t, op.outputs[0])
    groups = collections.defaultdict(list)
    for t in act:
        groups[uf.f(t)].append(t)

    params = {}
    for root, members in groups.items():
        bits = act[root]
        fixed = None
        for t in members:
            p = prod.get(t)
            if p is not None and codes[p] == OP.LOGISTIC:
                fixed = (1 / 256.0, -128) if bits == 8 else (1 / 32768.0, 0)
        if gin in members:
            lo, hi = input_range
            sc = (hi - lo) / 255.0
            fixed = (sc, int(round(-128 - lo / sc)))
        over = [rover[t] for t in members if t in rover]
        if fixed is None and over:
            fixed = affine(min(r[0] for r in over), max(r[1] for r in over), bits)
        if fixed is None:
            lo, hi = 0.0, 0.0
            for t in members:
                if t not in stats or "/sat_" in C.tname(tens[t]):   # saturating pass-through convs
                    continue
                md = mode_overrides.get(t, mode)
                a, b = choose_range(stats[t], md, bits)
                lo, hi = min(lo, a), max(hi, b)
            # fused RELU producer: range starts at 0
            p = prod.get(root)
            if p is not None and getattr(g.operators[p].builtinOptions, "fusedActivationFunction", 0) == 1 and len(members) == 1:
                lo = max(lo, 0.0)
            fixed = affine(lo, hi, bits)
        for t in members:
            params[t] = fixed

    # 4. rewrite activation tensors
    for t, (sc, zp) in params.items():
        tens[t].type = T.INT16 if act[t] == 16 else T.INT8
        tens[t].quantization = qp([sc], [zp])

    # 5. weights / constants
    n_w = 0
    for i, op in enumerate(g.operators):
        if i in float_ops:
            continue
        c = codes[i]
        bits = bits_op[i]
        if c in (OP.CONV_2D, OP.DEPTHWISE_CONV_2D):
            x, w = op.inputs[0], op.inputs[1]
            b = op.inputs[2] if len(op.inputs) > 2 else -1
            s_in = params[x][0]
            wt = tens[w]
            W = C.arr(m, wt).astype(np.float64)
            axis = 0 if c == OP.CONV_2D else 3
            red = tuple(k for k in range(W.ndim) if k != axis)
            amax = np.abs(W).max(axis=red)
            if weight_clip == "mse":
                amax = _mse_clip(W, axis, amax)
            ws = np.where(amax > 0, amax, 1.0) / 127.0   # all-zero channels (saturating pass-through convs): unit grid
            if weight_scales is not None and C.tname(wt) in weight_scales:
                ws = np.asarray(weight_scales[C.tname(wt)], np.float64).reshape(-1)
                assert ws.shape == amax.shape and np.all(ws > 0), C.tname(wt)
            shp = [1] * W.ndim
            shp[axis] = -1
            if hess is not None and i in hess:
                import gptq
                q = gptq.quantize_weights(c, W, hess[i], ws)
            else:
                q = np.clip(np.round(W / ws.reshape(shp)), -127, 127).astype(np.int8)
            C.set_arr(m, wt, q, T.INT8)
            wt.quantization = qp(ws, np.zeros(len(ws), np.int64), axis)
            n_w += q.size
            if b >= 0:
                bt = tens[b]
                B = C.arr(m, bt).astype(np.float64)
                bs = s_in * ws
                if bits == 16:
                    C.set_arr(m, bt, np.round(B / bs).astype(np.int64), T.INT64)
                else:
                    C.set_arr(m, bt, np.clip(np.round(B / bs), -2**31, 2**31 - 1).astype(np.int32), T.INT32)
                bt.quantization = qp(bs, np.zeros(len(bs), np.int64), 0)
        elif c == OP.PRELU:
            at = tens[op.inputs[1]]
            A = C.arr(m, at).astype(np.float64)
            sc, zp = affine(float(A.min()), float(A.max()), 8)
            C.set_arr(m, at, np.clip(np.round(A / sc) + zp, -128, 127).astype(np.int8), T.INT8)
            at.quantization = qp([sc], [zp])
        elif c in TIED | {OP.ADD}:
            for t in op.inputs:
                if t >= 0 and C.is_const(m, tens[t]):   # scalar constants (MINIMUM with 0)
                    sc, zp = params[op.outputs[0]]
                    v = C.arr(m, tens[t]).astype(np.float64)
                    if act[op.outputs[0]] == 16:
                        C.set_arr(m, tens[t], np.round(v / sc).astype(np.int16), T.INT16)
                    else:
                        C.set_arr(m, tens[t], np.clip(np.round(v / sc) + zp, -128, 127).astype(np.int8), T.INT8)
                    tens[t].quantization = qp([sc], [zp])
        v = VERS.get(c)
        if v:
            oc = m.operatorCodes[op.opcodeIndex]
            oc.version = max(int(oc.version), v[1 if bits == 16 else 0])

    # 6. converters: QUANTIZE where precisions differ, DEQUANTIZE into the float region
    new_ops = []
    conv_cache = {}
    for i, op in enumerate(g.operators):
        c = codes[i]
        if i in float_ops:
            for k, t in enumerate(op.inputs):
                if t >= 0 and t in act and not C.is_const(m, tens[t]):
                    key = (t, "f")
                    if key not in conv_cache:
                        ft = C.new_tensor(g, tens[t].shape, T.FLOAT32, C.tname(tens[t]) + "_deq")
                        new_ops.append(C.new_op(m, OP.DEQUANTIZE, [t], [ft], version=VERS[OP.DEQUANTIZE][1 if act[t] == 16 else 0]))
                        conv_cache[key] = ft
                    op.inputs[k] = conv_cache[key]
            new_ops.append(op)
            continue
        want = bits_op[i]
        for k, t in enumerate(op.inputs):
            if t < 0 or t not in act or C.is_const(m, tens[t]):
                continue
            if c in (OP.CONV_2D, OP.DEPTHWISE_CONV_2D) and k > 0:
                continue
            if act[t] != want:
                key = (t, want)
                if key not in conv_cache:
                    lo_hi = _range_of(params[t], act[t])
                    nt = C.new_tensor(g, tens[t].shape, T.INT16 if want == 16 else T.INT8, C.tname(tens[t]) + f"_q{want}")
                    if want == 16:
                        st = stats.get(t)
                        sc = max(abs(lo_hi[0]), abs(lo_hi[1]), 1e-8) / 32767.0
                        tens[nt].quantization = qp([sc], [0])
                    else:
                        sc, zp = affine(lo_hi[0], lo_hi[1], 8)
                        tens[nt].quantization = qp([sc], [zp])
                    new_ops.append(C.new_op(m, OP.QUANTIZE, [t], [nt], version=VERS[OP.QUANTIZE][0]))
                    conv_cache[key] = nt
                    # bias scale follows the converted input
                op.inputs[k] = conv_cache[key]
                if c in (OP.CONV_2D, OP.DEPTHWISE_CONV_2D) and k == 0:
                    _rescale_bias(m, g, op, params[t][0], tens[conv_cache[key]].quantization.scale[0], want)
        new_ops.append(op)
    g.operators = new_ops
    # graph outputs: keep integer (int16 heads) unless float heads
    C.save(m, out_path)
    return {"int16_ops": sorted(int16_ops), "float_ops": sorted(float_ops), "weights_int8": int(n_w)}


def _down(g, start: set, prod) -> set:
    out = set()
    for i, op in enumerate(g.operators):
        if any(prod.get(t) in start | out for t in op.inputs if t >= 0):
            out.add(i)
    return out


def _range_of(p, bits):
    sc, zp = p
    if bits == 16:
        return -32767 * sc, 32767 * sc
    return (-128 - zp) * sc, (127 - zp) * sc


def _rescale_bias(m, g, op, s_old, s_new, bits):
    if len(op.inputs) < 3 or op.inputs[2] < 0:
        return
    bt = g.tensors[op.inputs[2]]
    wsc = np.asarray(g.tensors[op.inputs[1]].quantization.scale, np.float64)
    B = C.arr(m, bt).astype(np.float64) * (s_old * wsc)
    bs = s_new * wsc
    if bits == 16:
        C.set_arr(m, bt, np.round(B / bs).astype(np.int64), T.INT64)
    else:
        C.set_arr(m, bt, np.clip(np.round(B / bs), -2**31, 2**31 - 1).astype(np.int32), T.INT32)
    bt.quantization = qp(bs, np.zeros(len(bs), np.int64), 0)


def _mse_clip(W, axis, amax):
    """Per-channel symmetric clip that minimises the int8 weight quantisation MSE."""
    Wm = np.moveaxis(W, axis, 0).reshape(W.shape[axis], -1)
    best = amax.copy()
    err_best = np.full(len(amax), np.inf)
    for f in (1.0, 0.98, 0.95, 0.92, 0.9, 0.85, 0.8, 0.75, 0.7):
        a = np.maximum(amax * f, 1e-12)
        s = a / 127.0
        q = np.clip(np.round(Wm / s[:, None]), -127, 127) * s[:, None]
        e = ((q - Wm) ** 2).mean(1)
        better = e < err_best
        best[better] = a[better]
        err_best[better] = e[better]
    return best


def head_ops_of(float_path: Path) -> set:
    """Indices of the CONV_2D ops whose outputs reach graph outputs directly or only through
    LOGISTIC / RESHAPE / CONCATENATION."""
    m = C.load(float_path)
    g = m.subgraphs[0]
    prod, _ = C.prod_cons(g)
    heads, stack = set(), list(g.outputs)
    while stack:
        p = prod.get(stack.pop())
        if p is None:
            continue
        c = C.code_of(m, g.operators[p])
        if c in (OP.LOGISTIC, OP.RESHAPE, OP.CONCATENATION):
            stack += [t for t in g.operators[p].inputs if t >= 0 and not C.is_const(m, g.tensors[t])]
        elif c == OP.CONV_2D:
            heads.add(p)
    return heads
