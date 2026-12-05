#!/usr/bin/env python3
"""Exact PReLU rewrites of the FaceLandmarker v2 mesh (float graph), for the Ethos-U55.

The U55 has no PReLU unit. Vela lowers each per-channel PReLU into 3 to 5 element-wise passes
(MUL with a broadcast alpha tensor read from flash, MIN, RELU, ADD), which is 74 % of the mesh time.
This tool replaces each PReLU by an exactly equivalent sub-graph that the NPU runs cheaply.

Modes per PReLU (y = PReLU input, a = per-channel slope):
  vela    keep the PRELU op (Vela's own lowering).
  dwmax   PReLU(y) = max(y, a*y) for a <= 1 (a may be negative); for a > 1 the channel is negated
          on both sides, s*PReLU(y) = max(s*y, a*s*y) with s = -1, and the sign is absorbed into the
          producing conv (output row) and the consuming depthwise conv (input channel). a*y is a
          1x1 DEPTHWISE_CONV_2D. Needs producer CONV_2D/DEPTHWISE_CONV_2D without activation and a
          single consumer DEPTHWISE_CONV_2D (pattern "conv -> prelu -> dw").
  split   PReLU(y) = relu(y) - a*relu(-y): the producing conv outputs [y, -y] with a fused RELU
          (2C channels), the depthwise conv runs on both halves (bias on the first half only), and
          the 1x1 conv after it absorbs [W, -a*W]. No element-wise pass at all; costs extra MACs.
          Needs the pattern conv -> prelu -> dw(no act) -> conv(1x1).
  mindw   PReLU(y) = y + (a-1)*min(y, 0): MINIMUM with 0, 1x1 DEPTHWISE_CONV_2D, ADD. Any context.
  minmax  PReLU(y) = min(max(y, d1), d2) with two 1x1 depthwise convs: for a <= 1 channels
          d1 = a*y and d2 = +BIG (weight 0, bias BIG); for a > 1 channels d1 = -BIG and d2 = a*y.
          max(y, a*y) = PReLU for a <= 1, min(y, a*y) = PReLU for a >= 1, and max/min with -BIG/+BIG
          pass the value through (in int8 the BIG bias saturates to the end of the shared range).
          Layers whose channels are all a <= 1 (or all a >= 1) need only one depthwise + MAXIMUM
          (or MINIMUM). Any context, no ADD.
  addsplit  for a PReLU after a residual ADD whose conv branch can be negated: not used (see T1.md).

usage:
  prelu_rewrite.py --src lm_f32.tflite --out x.tflite --inner split --stream mindw
     --inner: mode for PReLUs of pattern conv -> prelu -> dw (34 of 69)
     --stream: mode for the other 35 (after the residual ADD, and the first one)
  prelu_rewrite.py --check a.tflite b.tflite      float outputs equal within 1e-5 on crops
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from ai_edge_litert import schema_py_generated as schema  # noqa: E402

OP = C.OP


def _alpha(m, g, op) -> np.ndarray:
    return C.arr(m, g.tensors[op.inputs[1]]).astype(np.float64).reshape(-1)


def _w(m, g, t):
    return C.arr(m, g.tensors[t]).astype(np.float64)


def _setw(m, g, t, a):
    tt = g.tensors[t]
    C.set_arr(m, tt, np.asarray(a, np.float32))
    tt.shape = list(np.asarray(a).shape)


def classify(m) -> list[dict]:
    """One entry per PRELU: index, pattern, producer and consumer op indices."""
    g = m.subgraphs[0]
    prod, cons = C.prod_cons(g)
    out = []
    for i, op in enumerate(g.operators):
        if C.code_of(m, op) != OP.PRELU:
            continue
        x, y = op.inputs[0], op.outputs[0]
        p = prod.get(x)
        pc = C.code_of(m, g.operators[p]) if p is not None else None
        cs = cons.get(y, [])
        inner = (pc in (OP.CONV_2D, OP.DEPTHWISE_CONV_2D) and len(cons[x]) == 1 and len(cs) == 1
                 and C.code_of(m, g.operators[cs[0]]) == OP.DEPTHWISE_CONV_2D
                 and getattr(g.operators[p].builtinOptions, "fusedActivationFunction", 0) == 0)
        a = _alpha(m, g, op)
        out.append({"op": i, "pattern": "inner" if inner else "stream", "producer": p, "consumers": cs,
                    "shape": [int(v) for v in g.tensors[x].shape], "alpha_min": float(a.min()), "alpha_max": float(a.max()),
                    "n_alpha_gt1": int((a > 1).sum()), "n_alpha_neg": int((a < 0).sum())})
    return out


def _dw_options(act=0):
    o = schema.DepthwiseConv2DOptionsT()
    o.padding = schema.Padding.VALID
    o.strideW = o.strideH = 1
    o.depthMultiplier = 1
    o.dilationWFactor = o.dilationHFactor = 1
    o.fusedActivationFunction = act
    return o


BIG = 1.0e4


def _add_dw1x1(m, g, x, scale, name, act=0, bias=None):
    c = len(scale)
    w = C.new_tensor(g, [1, 1, 1, c], C.T.FLOAT32, name + "/w", m, np.asarray(scale, np.float32).reshape(1, 1, 1, c))
    b = C.new_tensor(g, [c], C.T.FLOAT32, name + "/b", m, np.zeros(c, np.float32) if bias is None else np.asarray(bias, np.float32))
    y = C.new_tensor(g, list(g.tensors[x].shape), C.T.FLOAT32, name)
    op = C.new_op(m, OP.DEPTHWISE_CONV_2D, [x, w, b], [y], _dw_options(act), schema.BuiltinOptions.DepthwiseConv2DOptions, 1)
    return op, y


def _negate_producer_rows(m, g, pop, mask):
    """Negate output channels `mask` of a CONV_2D / DEPTHWISE_CONV_2D (weights and bias)."""
    w = _w(m, g, pop.inputs[1])
    s = np.where(mask, -1.0, 1.0)
    if C.code_of(m, pop) == OP.CONV_2D:
        w = w * s[:, None, None, None]
    else:
        w = w * s[None, None, None, :]
    _setw(m, g, pop.inputs[1], w)
    if len(pop.inputs) > 2 and pop.inputs[2] >= 0:
        _setw(m, g, pop.inputs[2], _w(m, g, pop.inputs[2]) * s)


def rewrite(src: Path, out: Path, inner: str, stream: str, only: set | None = None) -> dict:
    m = C.load(src)
    g = m.subgraphs[0]
    info = classify(m)
    plan = {e["op"]: (inner if e["pattern"] == "inner" else stream) for e in info}
    if only is not None:
        plan = {k: (v if k in only else "vela") for k, v in plan.items()}
    prod, cons = C.prod_cons(g)
    insert_after: dict[int, list] = {}
    remove = set()
    counts = {}
    for e in info:
        i, mode = e["op"], plan[e["op"]]
        op = g.operators[i]
        x, y = op.inputs[0], op.outputs[0]
        a = _alpha(m, g, op)
        nm = C.tname(g.tensors[y])
        if mode == "vela":
            counts["vela"] = counts.get("vela", 0) + 1
            continue
        if mode in ("dwmax", "split") and e["pattern"] != "inner":
            raise SystemExit(f"mode {mode} needs pattern inner (op {i})")
        if mode == "dwmax":
            s_neg = a > 1.0
            pop = g.operators[e["producer"]]
            if s_neg.any():
                _negate_producer_rows(m, g, pop, s_neg)
                dop = g.operators[e["consumers"][0]]
                wd = _w(m, g, dop.inputs[1])
                wd[..., s_neg] *= -1.0
                _setw(m, g, dop.inputs[1], wd)
            dw, v = _add_dw1x1(m, g, x, a, nm + "/alpha_y")
            mx = C.new_op(m, OP.MAXIMUM, [x, v], [y], None, 0, 1)
            insert_after[i] = [dw, mx]
            remove.add(i)
        elif mode == "split":
            pop = g.operators[e["producer"]]
            dop = g.operators[e["consumers"][0]]
            nxt = cons.get(dop.outputs[0], [])
            if (len(nxt) != 1 or C.code_of(m, g.operators[nxt[0]]) != OP.CONV_2D
                    or getattr(dop.builtinOptions, "fusedActivationFunction", 0) != 0):
                raise SystemExit(f"split: op {i} has no dw(no act) -> conv tail")
            cop = g.operators[nxt[0]]
            wc = _w(m, g, cop.inputs[1])
            if wc.shape[1] != 1 or wc.shape[2] != 1:
                raise SystemExit(f"split: tail conv of op {i} is not 1x1")
            cch = len(a)
            # producer: [W; -W] with fused relu
            wp = _w(m, g, pop.inputs[1])
            if C.code_of(m, pop) == OP.CONV_2D:
                wp2 = np.concatenate([wp, -wp], 0)
            else:
                if pop.builtinOptions.depthMultiplier != 1:
                    raise SystemExit("split: depthwise producer with multiplier != 1")
                raise SystemExit("split: depthwise producer not supported (input channels would double)")
            _setw(m, g, pop.inputs[1], wp2)
            if len(pop.inputs) > 2 and pop.inputs[2] >= 0:
                bp = _w(m, g, pop.inputs[2])
                _setw(m, g, pop.inputs[2], np.concatenate([bp, -bp]))
            pop.builtinOptions.fusedActivationFunction = schema.ActivationFunctionType.RELU
            shp = list(g.tensors[x].shape)
            shp[-1] = 2 * cch
            g.tensors[x].shape = shp
            g.tensors[x].shapeSignature = list(shp)
            # depthwise: duplicated kernels, bias on the first half
            wd = _w(m, g, dop.inputs[1])
            _setw(m, g, dop.inputs[1], np.concatenate([wd, wd], 3))
            if len(dop.inputs) > 2 and dop.inputs[2] >= 0:
                bd = _w(m, g, dop.inputs[2])
                _setw(m, g, dop.inputs[2], np.concatenate([bd, np.zeros_like(bd)]))
            dop.inputs[0] = x
            shp_d = list(g.tensors[dop.outputs[0]].shape)
            shp_d[-1] = 2 * cch
            g.tensors[dop.outputs[0]].shape = shp_d
            g.tensors[dop.outputs[0]].shapeSignature = list(shp_d)
            # tail conv absorbs [W, -a W]
            _setw(m, g, cop.inputs[1], np.concatenate([wc, -wc * a[None, None, None, :]], 3))
            remove.add(i)
        elif mode == "mindw":
            zero = C.new_tensor(g, [], C.T.FLOAT32, nm + "/zero", m, np.zeros((), np.float32))
            mn_t = C.new_tensor(g, list(g.tensors[x].shape), C.T.FLOAT32, nm + "/min0")
            mn = C.new_op(m, OP.MINIMUM, [x, zero], [mn_t], None, 0, 1)
            dw, v = _add_dw1x1(m, g, mn_t, a - 1.0, nm + "/am1_min")
            ao = schema.AddOptionsT()
            ao.fusedActivationFunction = 0
            ad = C.new_op(m, OP.ADD, [x, v], [y], ao, schema.BuiltinOptions.AddOptions, 1)
            insert_after[i] = [mn, dw, ad]
            remove.add(i)
        elif mode == "minmax":
            lo = a <= 1.0
            ops_new = []
            cur = x
            if lo.any():
                d1, v1 = _add_dw1x1(m, g, x, np.where(lo, a, 0.0), nm + ("/sat_d1" if not lo.all() else "/d1"),
                                    bias=np.where(lo, 0.0, -BIG))
                if lo.all():
                    ops_new += [d1, C.new_op(m, OP.MAXIMUM, [x, v1], [y], None, 0, 1)]
                    cur = None
                else:
                    t1 = C.new_tensor(g, list(g.tensors[x].shape), C.T.FLOAT32, nm + "/max")
                    ops_new += [d1, C.new_op(m, OP.MAXIMUM, [x, v1], [t1], None, 0, 1)]
                    cur = t1
            if cur is not None:
                d2, v2 = _add_dw1x1(m, g, x, np.where(lo, 0.0, a), nm + ("/sat_d2" if lo.any() else "/d2"),
                                    bias=np.where(lo, BIG, 0.0))
                ops_new += [d2, C.new_op(m, OP.MINIMUM, [cur, v2], [y], None, 0, 1)]
            insert_after[i] = ops_new
            remove.add(i)
        else:
            raise SystemExit(f"unknown mode {mode}")
        counts[mode] = counts.get(mode, 0) + 1
    ops = []
    for i, op in enumerate(g.operators):
        if i not in remove:
            ops.append(op)
        ops.extend(insert_after.get(i, []))
    g.operators = ops
    C.save(m, out)
    return {"counts": counts, "prelus": len(info)}


def to_custom(src: Path, out: Path, name: str = "DP_PRELU") -> int:
    """Integer graph: every PRELU becomes CUSTOM op `name` with the same inputs (x, alpha) and output.
    Vela does not know the op and leaves it on the CPU; the firmware registers a kernel for it."""
    m = C.load(src)
    g = m.subgraphs[0]
    idx = C.opcode_index(m, OP.CUSTOM, 1, name)
    n = 0
    for op in g.operators:
        if C.code_of(m, op) == OP.PRELU:
            op.opcodeIndex = idx
            op.builtinOptionsType = 0
            op.builtinOptions = None
            op.customOptions = None
            n += 1
    C.save(m, out)
    return n


def check(a: Path, b: Path, crops: np.ndarray) -> dict:
    ia, ib = C.interpreter(a), C.interpreter(b)
    worst = {}
    for x in crops:
        outs = []
        for it in (ia, ib):
            d = it.get_input_details()[0]
            it.set_tensor(d["index"], x.astype(np.float32)[None] / 255.0)
            it.invoke()
            outs.append({o["name"]: it.get_tensor(o["index"]).astype(np.float64) for o in it.get_output_details()})
        for k in outs[0]:
            kb = k if k in outs[1] else sorted(outs[1])[sorted(outs[0]).index(k)]
            worst[k] = max(worst.get(k, 0.0), float(np.abs(outs[0][k] - outs[1][kb]).max()))
    return worst


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--inner", default="vela", choices=("vela", "dwmax", "split", "mindw", "minmax"))
    ap.add_argument("--stream", default="vela", choices=("vela", "mindw", "minmax"))
    ap.add_argument("--check", nargs=2, type=Path)
    ap.add_argument("--crops", type=int, default=16)
    ap.add_argument("--classify", type=Path)
    ap.add_argument("--custom", nargs=2, type=Path, help="integer model in, model with DP_PRELU custom ops out")
    a = ap.parse_args()
    if a.custom:
        print("DP_PRELU ops:", to_custom(a.custom[0], a.custom[1]))
        return 0
    if a.classify:
        for e in classify(C.load(a.classify)):
            print(e)
        return 0
    if a.check:
        X = np.load(C.ROOT / "artifacts/heldout_crops.npz")["mesh_u8"][: a.crops]
        w = check(a.check[0], a.check[1], X)
        print(w)
        return 0 if max(w.values()) <= 1e-5 else 1
    print(rewrite(a.src, a.out, a.inner, a.stream))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
