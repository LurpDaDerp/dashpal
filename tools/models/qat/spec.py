#!/usr/bin/env python3
"""TFLite side of the QAT tools (track T9): graph spec for the PyTorch twin, the int8 PTQ starting point,
the training / validation crops and TFLite reference outputs. Runs with .venv-models (ai_edge_litert).

    spec.py ptq        build the int8 PTQ candidates from T1's clean calibration (GPTQ weights + calibrated ranges),
                       score them on T1's validation slice, keep the best as build_models/qat/ptq_int8.tflite
    spec.py spec       write build_models/qat/spec.json + spec.npz from T1's float graph (rewrite + CLE) and the
                       int8 PTQ model (initial weights, weight scales and activation ranges)
    spec.py data       write build_models/qat/data/{train,val}.npz from T1's calibration sets (calibration people only)
    spec.py ref M OUT  run TFLite model M on the validation crops and write its outputs to OUT (npz)

The graph spec is generic over the ops of the rewritten FaceLandmarker graph: CONV_2D, DEPTHWISE_CONV_2D, MAXIMUM,
MINIMUM, ADD, MAX_POOL_2D, PAD, RESHAPE, LOGISTIC. Parameter groups follow T1's quant.py exactly: PAD, MAX_POOL_2D
and RESHAPE keep their input's parameters; MAXIMUM, MINIMUM and CONCATENATION share one set over all inputs and the
output; the graph input is fixed at 1/255, -128; LOGISTIC outputs are fixed; the landmark output is fixed at
+-512 px; the output heads (and everything after them) are int16 (16x8), everything else int8.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common as C  # noqa: E402
import quant as Q  # noqa: E402

OP = C.OP
QB = C.ROOT / "build_models" / "qat"
DATA = QB / "data"
FLOAT = C.WORK / "lm_f32_dwmax_minmax_cle50c.tflite"     # T1's float graph (PReLU rewrite dwmax/minmax + CLE 0.5)
STATS = C.WORK / "cache_lm_f32_dwmax_minmax_cle50c_minmax_clean.pkl"   # T1's clean statistics + GPTQ Hessians
PTQ = QB / "ptq_int8.tflite"
LM_OUT_RANGE = {"Identity": (-512.0, 512.0)}             # same as T1 (lm_calib.LM_OUT_RANGE)
SUPPORTED = {"CONV_2D", "DEPTHWISE_CONV_2D", "MAXIMUM", "MINIMUM", "ADD", "MAX_POOL_2D", "PAD", "RESHAPE", "LOGISTIC"}


# ----------------------------------------------------------------------------- PTQ starting point
def ptq_candidates() -> dict:
    """int8 activations everywhere except the 16x8 heads, GPTQ int8 weights, T1's clean statistics."""
    import calib_set
    st, hess = pickle.loads(STATS.read_bytes())
    lc = calib_set.landmark_calib(augment=False)
    val = lc["val"]
    ref = C.run_mesh(C.LANDMARK_SRC, val)["lm"]
    heads = Q.head_ops_of(FLOAT)
    res = {}
    for mode in ("minmax", "pctl:99.99", "pctl:99.9", "mse"):
        p = QB / f"ptq_int8_{mode.replace(':', '')}.tflite"
        Q.quantize(FLOAT, p, st, mode=mode, int16_ops=set(), head_ops=heads, hess=hess, range_overrides=LM_OUT_RANGE)
        f = C.fidelity(C.run_mesh(p, val)["lm"], ref)
        res[mode] = {"file": str(p), "val": f}
        print("ptq", mode, "eye+iris %.3f px, iris-in-eye p95 %.2f %%, all478 %.3f px" % (
            f["eye_iris_mean_px"], f["iris_rel_eye_p95_pct"], f["all478_mean_px"]), flush=True)
    best = min(res, key=lambda k: res[k]["val"]["eye_iris_mean_px"])
    PTQ.write_bytes(Path(res[best]["file"]).read_bytes())
    out = {"candidates": res, "best": best, "chosen_on": "T1 validation slice (96 calibration-people crops), eye + iris mean"}
    C.write_json(QB / "ptq_int8.json", out)
    print("best", best, flush=True)
    return out


# ----------------------------------------------------------------------------- graph spec
def _opts(m, g, op, name: str) -> dict:
    o = op.builtinOptions
    if name in ("CONV_2D", "DEPTHWISE_CONV_2D"):
        d = {"padding": "SAME" if o.padding == 0 else "VALID", "stride": [int(o.strideH), int(o.strideW)],
             "dilation": [int(o.dilationHFactor), int(o.dilationWFactor)], "fused": int(o.fusedActivationFunction)}
        if name == "DEPTHWISE_CONV_2D":
            d["depth_multiplier"] = int(o.depthMultiplier)
        return d
    if name == "MAX_POOL_2D":
        return {"padding": "SAME" if o.padding == 0 else "VALID", "stride": [int(o.strideH), int(o.strideW)],
                "filter": [int(o.filterHeight), int(o.filterWidth)], "fused": int(o.fusedActivationFunction)}
    if name == "ADD":
        return {"fused": int(o.fusedActivationFunction)}
    if name == "PAD":
        return {"paddings": C.arr(m, g.tensors[op.inputs[1]]).astype(int).tolist()}
    if name == "RESHAPE":
        return {"shape": [int(v) for v in g.tensors[op.outputs[0]].shape]}
    return {}


def build_spec(float_path: Path = FLOAT, quant_path: Path = PTQ, out: Path = QB / "spec") -> dict:
    m = C.load(float_path)
    g = m.subgraphs[0]
    tens = g.tensors
    prod, _ = C.prod_cons(g)
    names = [C.tname(t) for t in tens]
    arrays = {}
    ops = []
    for i, op in enumerate(g.operators):
        name = C.opname(m, op)
        if name not in SUPPORTED:
            raise SystemExit(f"op {i} {name} is not supported by the twin")
        dyn = [t for t in op.inputs if t >= 0 and not C.is_const(m, tens[t])]
        const = [t for t in op.inputs if t >= 0 and C.is_const(m, tens[t])]
        if name in ("PAD", "RESHAPE"):
            const = []          # their shape / padding constants go into the options
        for t in const:
            arrays[f"c{t}"] = C.arr(m, tens[t]).astype(np.float32)
        ops.append({"i": i, "type": name, "inputs": [int(t) for t in op.inputs], "dyn": dyn, "const": const,
                    "outputs": [int(t) for t in op.outputs], "opt": _opts(m, g, op, name)})
    # precision and parameter groups exactly as quant.quantize (no float heads)
    heads = Q.head_ops_of(float_path)
    int16_ops = set(heads) | Q._down(g, heads, prod)
    bits_op = {i: (16 if i in int16_ops else 8) for i in range(len(g.operators))}
    act = {g.inputs[0]: 8}
    for i, op in enumerate(g.operators):
        c = C.code_of(m, op)
        if c in Q.SAME | Q.TIED:
            srcs = [t for t in op.inputs if t >= 0 and not C.is_const(m, tens[t])]
            bits_op[i] = act.get(srcs[0], bits_op[i])
        for t in op.outputs:
            act[t] = bits_op[i]
    uf = Q.UF()
    for i, op in enumerate(g.operators):
        c = C.code_of(m, op)
        dyn = [t for t in op.inputs if t >= 0 and not C.is_const(m, tens[t])]
        if c in Q.SAME:
            uf.u(dyn[0], op.outputs[0])
        elif c in Q.TIED:
            for t in dyn:
                uf.u(t, op.outputs[0])
    group_of = {t: uf.f(t) for t in act}
    roots = sorted(set(group_of.values()))
    gidx = {r: k for k, r in enumerate(roots)}
    fixed = {}
    for t in act:
        p = prod.get(t)
        if p is not None and C.code_of(m, g.operators[p]) == OP.LOGISTIC:
            fixed[group_of[t]] = "logistic"
        if t == g.inputs[0]:
            fixed[group_of[t]] = "input"
        if names[t] in LM_OUT_RANGE:
            fixed[group_of[t]] = "landmark_out"
    # initial parameters from the int8 PTQ model (same tensor names)
    qm = C.load(quant_path)
    qg = qm.subgraphs[0]
    qby = {C.tname(t): t for t in qg.tensors}
    groups = []
    for r in roots:
        members = [t for t in act if group_of[t] == r]
        qt = qby[names[r]]
        sc, zp = float(qt.quantization.scale[0]), int(qt.quantization.zeroPoint[0])
        bits = act[r]
        for t in members:   # the whole group must carry the same parameters in the PTQ model
            q2 = qby[names[t]].quantization
            assert abs(float(q2.scale[0]) - sc) <= 1e-12 * sc and int(q2.zeroPoint[0]) == zp, names[t]
        lo, hi = Q._range_of((sc, zp), bits)
        groups.append({"root": int(r), "members": [int(t) for t in members], "bits": int(bits), "scale": sc, "zero_point": zp,
                       "lo": float(lo), "hi": float(hi), "fixed": fixed.get(r, ""),
                       "sat_only": all("/sat_" in names[t] for t in members)})
    weights = {}
    for o in ops:
        if o["type"] in ("CONV_2D", "DEPTHWISE_CONV_2D"):
            w = o["inputs"][1]
            qt = qby[names[w]]
            q = C.arr(qm, qt).astype(np.int8)
            s = np.asarray(qt.quantization.scale, np.float64)
            arrays[f"wq{w}"] = q
            arrays[f"ws{w}"] = s
            weights[str(w)] = {"name": names[w], "axis": 0 if o["type"] == "CONV_2D" else 3}
    spec = {"float": str(float_path), "float_sha256": C.sha256(float_path), "quant": str(quant_path), "quant_sha256": C.sha256(quant_path),
            "inputs": [int(t) for t in g.inputs], "outputs": [int(t) for t in g.outputs],
            "output_names": [names[t] for t in g.outputs],
            "tensors": [{"name": names[k], "shape": [int(v) for v in t.shape], "bits": act.get(k), "group": gidx.get(group_of.get(k), -1)}
                        for k, t in enumerate(tens)],
            "ops": ops, "groups": groups, "weights": weights, "head_ops": sorted(int(h) for h in heads)}
    out.parent.mkdir(parents=True, exist_ok=True)
    Path(str(out) + ".json").write_text(json.dumps(spec))
    np.savez(str(out) + ".npz", **arrays)
    print("spec", len(ops), "ops,", len(groups), "groups (", sum(1 for x in groups if x["fixed"]), "fixed ),", len(weights), "weight layers", flush=True)
    return spec


# ----------------------------------------------------------------------------- data
def build_data() -> dict:
    import calib_set
    lc = calib_set.landmark_calib(augment=False)
    z = np.load(calib_set.CALIB)
    val_idx, cal_idx = calib_set.val_split(len(z["mesh_u8"]))
    e = np.load(calib_set.EXTRA)
    keep = calib_set.extra_clean_mask(e["sessions"])
    tod = np.concatenate([z["tod"][cal_idx], np.array(["day"] * int(keep.sum()))])
    src = np.concatenate([z["src"][cal_idx], np.array(["lbw"] * int(keep.sum()))])
    person = np.concatenate([z["person"][cal_idx], np.array([f"Subject{calib_set.lbw_subject(s):02d}" for s in e["sessions"][keep]])])
    assert len(lc["cal"]) == len(tod)
    DATA.mkdir(parents=True, exist_ok=True)
    np.savez(DATA / "train.npz", mesh_u8=lc["cal"], tod=tod, src=src, person=person)
    np.savez(DATA / "val.npz", mesh_u8=lc["val"], tod=z["tod"][val_idx], src=z["src"][val_idx], person=z["person"][val_idx])
    held = set(map(str, np.load(calib_set.HELDOUT)["person"]))
    overlap = sorted(held & (set(map(str, person)) | set(map(str, z["person"][val_idx]))))
    info = {"train": int(len(tod)), "val": int(len(val_idx)), "counts": lc["counts"], "heldout_people_in_train_or_val": overlap}
    C.write_json(DATA / "data.json", info)
    print(info, flush=True)
    assert not overlap
    return info


def ref_outputs(model: Path, out: Path, crops: Path = DATA / "val.npz") -> None:
    X = np.load(crops)["mesh_u8"]
    r = C.run_mesh(model, X)
    np.savez(out, lm=r["lm"], presence=r["presence"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["ptq", "spec", "data", "ref"])
    ap.add_argument("args", nargs="*")
    a = ap.parse_args()
    QB.mkdir(parents=True, exist_ok=True)
    if a.cmd == "ptq":
        ptq_candidates()
    elif a.cmd == "spec":
        build_spec()
    elif a.cmd == "data":
        build_data()
    else:
        ref_outputs(Path(a.args[0]), Path(a.args[1]), Path(a.args[2]) if len(a.args) > 2 else DATA / "val.npz")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
