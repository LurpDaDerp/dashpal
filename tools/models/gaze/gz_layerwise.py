"""Layer-by-layer comparison of a quantised graph against its float twin (tensors matched by name), on a few diff rows.
Prints, per op output in execution order, the relative RMS error |q - f| / |f|.

Usage: $PY_TF tools/models/gaze/gz_layerwise.py FLOAT.tflite QUANT.tflite A|B [--n 32]
"""
from __future__ import annotations

import argparse

import numpy as np
from ai_edge_litert.interpreter import Interpreter

import cside
import pipeline
from paths import BUILD


def tensors(path, feeds):
    from ai_edge_litert.interpreter import OpResolverType
    it = Interpreter(model_path=str(path), experimental_preserve_all_tensors=True,
                     experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    it.allocate_tensors()
    outs = []
    for feed in feeds:
        for d in it.get_input_details():
            x = feed[[k for k in feed if list(feed[k].shape) == list(d["shape"])][0]]
            pipeline._set(it, d, x)
        it.invoke()
        vals = {}
        for op in it._get_ops_details():
            for o in op["outputs"]:
                td = it._get_tensor_details(o, 0)
                v = it.get_tensor(o)
                s, z = td["quantization"]
                vals[td["name"]] = (op["op_name"], v.astype(np.float64) if td["dtype"] == np.float32 else (v.astype(np.float64) - z) * s)
        outs.append(vals)
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("float")
    ap.add_argument("quant")
    ap.add_argument("graph")
    ap.add_argument("--n", type=int, default=32)
    a = ap.parse_args()
    x = np.load(BUILD / "rows" / "diff2000.npz")["features"][:a.n]
    ht, et = cside.gather(x)
    fl = pipeline.Pipeline(BUILD / "graphs" / "gaze_A_control_s0_f32.tflite", BUILD / "graphs" / "gaze_B_control_s0_f32.tflite").run(x)
    feeds = [dict(h=h) for h in ht] if a.graph == "A" else [dict(e=e, r=r.reshape(1, 9)) for e, r in zip(et, fl["R"])]
    F, Q = tensors(a.float, feeds), tensors(a.quant, feeds)
    for name, (op, _) in F[0].items():
        if name not in Q[0]:
            continue
        f = np.concatenate([d[name][1].ravel() for d in F])
        q = np.concatenate([d[name][1].ravel() for d in Q])
        if f.shape != q.shape:
            continue
        rel = np.sqrt(np.mean((q - f) ** 2)) / max(np.sqrt(np.mean(f ** 2)), 1e-12)
        print(f"{op:20s} {rel:9.4f}  range[{f.min():9.3f},{f.max():9.3f}]  {name[:90]}")


if __name__ == "__main__":
    main()
