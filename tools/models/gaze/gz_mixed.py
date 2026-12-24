"""Mixed precision: puts chosen ops of a 16x8 graph into int8 "islands" so the Ethos-U55 can run them (it runs BATCH_MATMUL and GELU
only with int8 inputs). Every island input gets a QUANTIZE (int16 -> int8) and every island output a QUANTIZE (int8 -> int16); both
run on the NPU. Tensors inside an island (for example scores -> SOFTMAX -> probabilities) become int8 directly.

int8 ranges come from the 16x8 graph's own activations on calibration frames (min/max, or a central percentile with --pct).
SOFTMAX int8 output uses TFLite's fixed scale 1/256, zero point -128.

Islands (--island, comma list): attn = both BATCH_MATMULs and the SOFTMAX between them; gelu = GELU.

Usage: $PY_TF tools/models/gaze/gz_mixed.py --src-tag ptq_tfc16 --island attn,gelu --tag mix_attn_gelu [--pct 100] [--n-calib 2000]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from ai_edge_litert import schema_py_generated as s
from ai_edge_litert.tools import flatbuffer_utils as fu

import cside
import pipeline
from paths import BUILD, out_path

QDIR = BUILD / "quant"
B = s.BuiltinOperator
ISLANDS = {"attn": (B.BATCH_MATMUL, B.SOFTMAX), "gelu": (B.GELU,)}


def opcode(m, op):
    oc = m.operatorCodes[op.opcodeIndex]
    return max(oc.builtinCode, oc.deprecatedBuiltinCode)


def code_idx(m, code):
    for i, oc in enumerate(m.operatorCodes):
        if max(oc.builtinCode, oc.deprecatedBuiltinCode) == code:
            return i
    oc = s.OperatorCodeT()
    oc.builtinCode = code
    oc.deprecatedBuiltinCode = min(code, 127)
    oc.version = 1
    m.operatorCodes.append(oc)
    return len(m.operatorCodes) - 1


def collect_ranges(path, feeds, tensor_ids, pct):
    """Per-tensor (lo, hi) of the dequantised activations over the feeds (TFLite reference kernels, no delegate)."""
    from ai_edge_litert.interpreter import Interpreter, OpResolverType
    it = Interpreter(model_path=str(path), experimental_preserve_all_tensors=True,
                     experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    it.allocate_tensors()
    vals = {t: [] for t in tensor_ids}
    for feed in feeds:
        for d in it.get_input_details():
            pipeline._set(it, d, feed[tuple(d["shape"])])
        it.invoke()
        for t in tensor_ids:
            td = it._get_tensor_details(t, 0)
            sc, zp = td["quantization"]
            vals[t].append(((it.get_tensor(t).astype(np.float64) - zp) * sc).ravel())
    out = {}
    for t, v in vals.items():
        v = np.concatenate(v)
        lo, hi = (v.min(), v.max()) if pct >= 100 else tuple(np.percentile(v, [100 - pct, pct]))
        out[t] = (float(min(lo, 0.0)), float(max(hi, 0.0)))
    return out


def int8_params(lo, hi):
    """Asymmetric int8 covering [lo, hi] (0 exactly representable), as TFLite's quantiser does."""
    sc = max(hi - lo, 1e-8) / 255.0
    zp = int(np.clip(np.round(-128 - lo / sc), -128, 127))
    return sc, zp


def set_q(t, sc, zp, ttype):
    q = s.QuantizationParametersT()
    q.scale = [float(sc)]
    q.zeroPoint = [int(zp)]
    t.quantization = q
    t.type = ttype


def make_mixed(src, dst, kinds, feeds, pct):
    m = fu.read_model(str(src))
    g = m.subgraphs[0]
    codes = {c for k in kinds for c in ISLANDS[k]}
    island = [k for k, op in enumerate(g.operators) if opcode(m, op) in codes]
    iset = set(island)
    prod = {o: k for k, op in enumerate(g.operators) for o in op.outputs}
    cons = {}
    for k, op in enumerate(g.operators):
        for i in op.inputs:
            if i >= 0:
                cons.setdefault(i, []).append(k)
    is_act = lambda t: g.tensors[t].buffer == 0 or m.buffers[g.tensors[t].buffer].data is None  # noqa: E731
    ins = sorted({i for k in island for i in g.operators[k].inputs if i >= 0 and is_act(i) and prod.get(i, -1) not in iset})
    internal = sorted({o for k in island for o in g.operators[k].outputs if cons.get(o) and all(c in iset for c in cons[o])})
    outs = sorted({o for k in island for o in g.operators[k].outputs if o not in internal})
    rng = collect_ranges(src, feeds, ins + internal + outs, pct)
    new_t = {}
    pre, post = {}, {}
    qcode = code_idx(m, B.QUANTIZE)

    def clone8(t, sc, zp, suffix):
        t8 = s.TensorT()
        t8.shape = list(g.tensors[t].shape)
        t8.name = g.tensors[t].name + suffix
        t8.buffer = 0
        set_q(t8, sc, zp, s.TensorType.INT8)
        g.tensors.append(t8)
        return len(g.tensors) - 1

    for t in ins:
        sc, zp = int8_params(*rng[t])
        t8 = clone8(t, sc, zp, b"_i8")
        new_t[t] = t8
        op = s.OperatorT()
        op.opcodeIndex = qcode
        op.inputs, op.outputs = [t], [t8]
        first = min(c for c in cons[t] if c in iset)
        pre.setdefault(first, []).append(op)
    for t in internal:
        is_softmax_out = opcode(m, g.operators[prod[t]]) == B.SOFTMAX
        sc, zp = (1.0 / 256.0, -128) if is_softmax_out else int8_params(*rng[t])
        set_q(g.tensors[t], sc, zp, s.TensorType.INT8)
    for t in outs:
        is_softmax_out = opcode(m, g.operators[prod[t]]) == B.SOFTMAX
        sc, zp = (1.0 / 256.0, -128) if is_softmax_out else int8_params(*rng[t])
        t8 = clone8(t, sc, zp, b"_o8")
        op = s.OperatorT()
        op.opcodeIndex = qcode
        op.inputs, op.outputs = [t8], [t]
        post.setdefault(prod[t], []).append(op)
        g.operators[prod[t]].outputs = [t8 if o == t else o for o in g.operators[prod[t]].outputs]
    for k in island:
        g.operators[k].inputs = [new_t.get(i, i) for i in g.operators[k].inputs]
    ops = []
    for k, op in enumerate(g.operators):
        ops += pre.get(k, []) + [op] + post.get(k, [])
    g.operators = ops
    fu.write_model(m, str(out_path(dst)))
    return dict(island_ops=len(island), quantize_in=len(ins), quantize_out=len(outs), internal=len(internal))


def feeds_for(graph, n):
    z = np.load(BUILD / "rows" / "calib.npz")
    x = z["features"][np.random.default_rng(11).choice(len(z["features"]), n, replace=False)]
    ht, et = cside.gather(x)
    if graph == "A":
        return [{(40, 2): h} for h in ht]
    R = pipeline.run_many(BUILD / "graphs" / "gaze_A_control_s0_f32.tflite", BUILD / "graphs" / "gaze_B_control_s0_f32.tflite", x, workers=8, chunk=250)["R"]
    return [{(62, 4): e, (1, 9): r.reshape(1, 9)} for e, r in zip(et, R)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-tag", default="ptq_tfc16")
    ap.add_argument("--island", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--pct", type=float, default=100.0)
    ap.add_argument("--n-calib", type=int, default=1000)
    ap.add_argument("--src-dir", default=str(QDIR))
    a = ap.parse_args()
    kinds = [k for k in a.island.split(",") if k]
    info = {}
    for gname in ("A", "B"):
        src = f"{a.src_dir}/gaze_{gname}_{a.src_tag}.tflite"
        info[gname] = make_mixed(src, QDIR / f"gaze_{gname}_{a.tag}.tflite", kinds, feeds_for(gname, a.n_calib), a.pct)
    out_path(QDIR / f"{a.tag}.json").write_text(json.dumps(dict(src_tag=a.src_tag, islands=kinds, pct=a.pct, n_calib=a.n_calib, info=info), indent=1))
    print(a.tag, info)


if __name__ == "__main__":
    main()
