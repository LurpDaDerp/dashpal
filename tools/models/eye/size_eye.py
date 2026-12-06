#!/usr/bin/env python3
"""F4a sizing: random-weight slim eye-crop networks for the WE2 (Ethos-U55), before any training.

Track F4a of build_orch/ADDENDUM_3.md as changed by ADDENDUM_3B 1.5: a grey eye crop at native resolution (64 px or 48 px)
in, eye-contour and iris points out (42 values = the teacher's 16 eye-contour + 5 iris points, x and y; Park-style points
need 34, so the head is a slight over-estimate). Plain operators only: CONV_2D, DEPTHWISE_CONV_2D, ADD with fused RELU,
RESHAPE. Blocks as BlazeFace / the face mesh: depthwise 3x3 then pointwise 1x1, residual ADD, stride-2 depthwise to go down.

Per candidate: Keras float graph (random weights, He init, so activations are in a plausible range), float TFLite, then
tools/models/quant.py exactly as the shipped models (per-channel int8 weights, min/max activation ranges calibrated on
random grey crops in 0..1, graph input int8 for pixel u8):
  int8   every op int8, int8 output (head_ops empty);
  i8h16  int8 backbone, the landmark head conv 16x8 with an int16 output (quant.py's default for heads);
  a16w8  every op 16x8 (as the shipped face mesh).
Vela 5.2 with the firmware's settings (tools/models/gaze/vela/run_vela.sh: ethos-u55-64, Himax My_Sys_Cfg) in the
memory modes My_Mem_Mode_Parent (weights in flash) and WE2_Sram_Only (weights in SRAM). Every time is a Vela estimate.

--parts also writes the L0 probe's three-part split (tools/we2/l2_candidates.py: a = input -> first block cut, flash;
b = cut -> head input, SRAM2; h = head conv, SRAM), a candidate flash plan from 0x600000 and a dpv_l0_cand.h-format table
for build.sh DPV_L0_CAND_HDR (int8 and i8h16 only; the probe holds 6 candidates).

    .venv-models/bin/python -B tools/models/eye/size_eye.py --out build_models/eye [--parts] [--stock <iris_landmark.tflite>]

--probe-models f.tflite ...: only the probe split, plan and table for given (trained) quantised models.
--stock: the stock MediaPipe iris model as one data point (PReLU rewrite as the shipped mesh, int8 with int16 heads, Vela).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
sys.path.insert(0, str(WT / "tools" / "models"))
sys.path.insert(0, str(WT / "tools" / "we2"))
import common as C  # noqa: E402
import l2_candidates as L  # noqa: E402
import quant as Q  # noqa: E402

N_OUT = 42
# name: (input px, stage channels at 1/2, 1/4, 1/8, 1/16 of the input, residual blocks per stage)
CANDS = {
    "E64s": (64, (16, 24, 32, 48), (1, 1, 1, 1)),
    "E64m": (64, (24, 48, 64, 96), (1, 2, 2, 1)),
    "E64l": (64, (32, 64, 128, 128), (2, 2, 3, 2)),
    "E48m": (48, (24, 48, 64, 96), (1, 2, 2, 1)),
}
PREC = ("int8", "i8h16", "a16w8")
PROBE_PREC = ("int8", "i8h16")
PROBE_CANDS = ("E64s", "E64m", "E64l")


def keras_model(px: int, ch, nb, seed: int):
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""   # CPU only: the GPU belongs to the training jobs (gpu.lock)
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    K = tf.keras.layers
    init = tf.keras.initializers.HeNormal(seed)
    x_in = K.Input((px, px, 1), batch_size=1, name="eye")
    x = K.Conv2D(ch[0], 3, 2, "same", activation="relu", kernel_initializer=init)(x_in)
    for s, (c, n) in enumerate(zip(ch, nb)):
        if s > 0:   # down: depthwise stride 2, pointwise to the new width
            x = K.DepthwiseConv2D(3, 2, "same", depthwise_initializer=init)(x)
            x = K.Conv2D(c, 1, activation="relu", kernel_initializer=init)(x)
        for _ in range(n):
            y = K.DepthwiseConv2D(3, 1, "same", depthwise_initializer=init)(x)
            y = K.Conv2D(c, 1, kernel_initializer=tf.keras.initializers.HeNormal(seed + 1))(y)
            x = K.ReLU()(K.Add()([x, y]))
    hw = px // 16
    x = K.Conv2D(N_OUT, hw, 1, "valid", kernel_initializer=tf.keras.initializers.RandomNormal(0, 0.01, seed))(x)
    x = K.Reshape((N_OUT,), name="points")(x)
    model = tf.keras.Model(x_in, x)
    # distinct random values in every kernel and bias: the converter merges equal constants (zero biases, depthwise kernels
    # drawn with one seed), and quant.py rewrites a shared bias once per consumer, which breaks every op but the last
    rng = np.random.default_rng(seed)
    for layer in model.layers:
        ws = layer.get_weights()
        if not ws:
            continue
        k = ws[0]
        fan_in = int(np.prod(k.shape[:-1])) if isinstance(layer, K.Conv2D) else int(np.prod(k.shape[:2]))
        std = 0.01 if layer is model.layers[-2] else np.sqrt(2.0 / fan_in)
        new = [rng.normal(0, std, k.shape).astype(np.float32)]
        new += [rng.normal(0, 0.05, b.shape).astype(np.float32) for b in ws[1:]]
        layer.set_weights(new)
    return model


def to_tflite(model, dst: Path) -> None:
    import tensorflow as tf
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    dst.write_bytes(conv.convert())


def macs(fp: Path) -> int:
    m = C.load(fp)
    g = m.subgraphs[0]
    n = 0
    for op in g.operators:
        c = C.code_of(m, op)
        if c in (C.OP.CONV_2D, C.OP.DEPTHWISE_CONV_2D):
            w = g.tensors[op.inputs[1]].shape
            o = g.tensors[op.outputs[0]].shape
            k = int(w[1]) * int(w[2]) * (int(w[3]) if c == C.OP.CONV_2D else 1)
            n += int(np.prod(o)) * k
    return n


def params(fp: Path) -> int:
    m = C.load(fp)
    return int(sum(np.prod(t.shape) for t in m.subgraphs[0].tensors if C.is_const(m, t) and len(t.shape)))


def quantise(fp: Path, prec: str, out: Path, imgs: np.ndarray) -> dict:
    st = Q.calibrate(fp, imgs, sample=1024)
    n_ops = len(C.load(fp).subgraphs[0].operators)
    heads = Q.head_ops_of(fp)
    if prec == "a16w8":
        return Q.quantize(fp, out, st, mode="minmax", int16_ops=set(range(n_ops)), head_ops=heads)
    if prec == "i8h16":
        return Q.quantize(fp, out, st, mode="minmax", int16_ops=set(), head_ops=heads)
    return Q.quantize(fp, out, st, mode="minmax", int16_ops=set(), head_ops=set())


def host_check(fp: Path, q: Path, imgs: np.ndarray) -> dict:
    """Quantised against float on the calibration-like random crops (host): only shows that the graph runs and is sane."""
    itf, itq = C.interpreter(fp), C.interpreter(q)
    errs = []
    for x in imgs[:16]:
        di = itf.get_input_details()[0]
        itf.set_tensor(di["index"], x[None].astype(np.float32))
        itf.invoke()
        yf = itf.get_tensor(itf.get_output_details()[0]["index"]).reshape(-1)
        dq = itq.get_input_details()[0]
        itq.set_tensor(dq["index"], C.quantize_input(x[None], dq))
        itq.invoke()
        oq = itq.get_output_details()[0]
        yq = C.dequant(itq.get_tensor(oq["index"]), oq).reshape(-1)
        errs.append(np.abs(yq - yf).max() / max(np.abs(yf).max(), 1e-9))
    return {"rel_max_err_random_weights": float(np.max(errs))}


def run_vela(q: Path) -> dict:
    return {mode: L.vela_summary(L.vela(q, mode)) for mode in ("My_Mem_Mode_Parent", "WE2_Sram_Only")}


def split_parts(q: Path, pd: Path) -> dict:
    """a = input -> first block cut, b = cut -> head input, h = head conv (+ reshape)."""
    pd.mkdir(parents=True, exist_ok=True)
    key = q.stem
    m = C.load(q)
    g = m.subgraphs[0]
    heads = Q.head_ops_of(q)
    cut_h = C.tname(g.tensors[g.operators[next(iter(heads))].inputs[0]])
    outs = [C.tname(g.tensors[t]) for t in g.outputs]
    bb = pd / f"{key}_bb.tflite"
    L.subgraph(q, bb, None, [cut_h])
    cuts = L.block_cuts(bb)
    if not cuts:
        raise SystemExit(f"{key}: no block cut")
    cut_b = cuts[0][1]
    fa, fb, fh = pd / f"{key}_a.tflite", pd / f"{key}_b.tflite", pd / f"{key}_h.tflite"
    L.subgraph(q, fa, None, [cut_b])
    L.subgraph(q, fb, [cut_b], [cut_h])
    L.subgraph(q, fh, [cut_h], outs)
    return {"a": {"file": str(fa.relative_to(WT)), "vela": L.vela_summary(L.vela(fa, "My_Mem_Mode_Parent"))},
            "b": {"file": str(fb.relative_to(WT)), "vela": L.vela_summary(L.vela(fb, "WE2_Sram_Only"))},
            "h": {"file": str(fh.relative_to(WT)), "vela": L.vela_summary(L.vela(fh, "WE2_Sram_Only"))}}


def write_plan(rep: dict, out: Path) -> None:
    """Flash plan (64 KiB aligned from 0x600000) and probe table, as l2_candidates.cmd_plan."""
    off, plan, rows, cands = L.CAND_BASE, {}, [], []
    fd = out / "flash"
    fd.mkdir(exist_ok=True)
    for key in sorted(rep):
        e = rep[key]
        if "parts" not in e:
            continue
        idx = {}
        for p in ("a", "b", "h"):
            v = e["parts"][p]["vela"]
            dst = fd / f"{key}_{p}_vela.tflite"
            dst.write_bytes((WT / v["vela_file"]).read_bytes())
            n = dst.stat().st_size
            slot = (n + L.PART_ALIGN - 1) // L.PART_ALIGN * L.PART_ALIGN
            sha = C.sha256(dst)
            plan[f"{key}_{p}"] = {"file": str(dst.relative_to(WT)), "bytes": n, "sha256": sha, "flash_off": off,
                                  "flash_slot": slot, "vela_time_ms": v["time_ms"], "arena_estimate_bytes": v["arena_bytes"]}
            idx[p] = len(rows)
            rows.append((f"{key}_{p}", off, n, sha))
            off += slot
        cands.append((key, idx, max(e["parts"][p]["vela"]["arena_bytes"] for p in ("a", "b", "h"))))
    plan["_meta"] = {"base": L.CAND_BASE, "end": off, "flash_end": L.FLASH_END,
                     "note": "F4a eye-network sizing candidates (random weights); the shipped models' offsets are untouched"}
    C.write_json(out / "flash_plan_eye.json", plan)
    h = ["/* Generated by tools/models/eye/size_eye.py --parts from flash_plan_eye.json. Do not edit.",
         " * L0 probe build with DPV_L0_CAND=1 and DPV_L0_CAND_HDR only: F4a eye-network candidates, each in three parts. */",
         "#ifndef DPV_L0_CAND_H", "#define DPV_L0_CAND_H", "", "#include <stdint.h>", "",
         "typedef struct {", "    const char *name;", "    uint32_t flash_off;", "    uint32_t bytes;", "    uint8_t sha256[32];",
         "} dpv_l0_part_t;", "", "typedef struct {", "    const char *name;",
         "    uint8_t a, b, h;      /* indices into DPV_L0_PARTS: backbone head end, backbone tail, landmark heads */",
         "    uint32_t arena_est;   /* largest Vela arena estimate of the three parts */", "} dpv_l0_cand_t;", "",
         f"#define DPV_L0_N_PARTS {len(rows)}u", f"#define DPV_L0_N_CANDS {len(cands)}u", "",
         "static const dpv_l0_part_t DPV_L0_PARTS[DPV_L0_N_PARTS] = {"]
    for role, o, n, sha in rows:
        hb = ", ".join(f"0x{sha[i:i + 2]}" for i in range(0, 64, 2))
        h.append(f'    {{"{role}", 0x{o:06X}u, {n}u, {{{hb}}}}},')
    h += ["};", "", "static const dpv_l0_cand_t DPV_L0_CANDS[DPV_L0_N_CANDS] = {"]
    for key, idx, arena in cands:
        h.append(f'    {{"{key}", {idx["a"]}u, {idx["b"]}u, {idx["h"]}u, {arena}u}},')
    h += ["};", "", "#endif /* DPV_L0_CAND_H */", ""]
    (out / "dpv_l0_cand_eye.h").write_text("\n".join(h))
    print(f"plan 0x{L.CAND_BASE:X}..0x{off:X}, {len(rows)} parts, {len(cands)} candidates")


def stock(path: Path, out: Path, imgs_rgb: np.ndarray) -> dict:
    import prelu_rewrite as PR
    fp32 = out / "iris_f32.tflite"   # the stock file is float32 already
    rep = {"source_sha256": C.sha256(path)}
    fp32.write_bytes(path.read_bytes())
    fp = out / "iris_f32_rw.tflite"
    try:
        rep["prelu_rewrite"] = PR.rewrite(fp32, fp, inner="dwmax", stream="minmax")
    except (SystemExit, Exception) as e:   # noqa: BLE001
        rep["prelu_rewrite_error"] = str(e)[:300]
        fp = fp32
    rep["macs"], rep["params"] = macs(fp32), params(fp32)
    q = out / "iris_i8h16.tflite"
    st = Q.calibrate(fp, imgs_rgb, sample=512)
    Q.quantize(fp, q, st, mode="minmax", int16_ops=set(), head_ops=Q.head_ops_of(fp))
    rep["i8h16"] = {"bytes": q.stat().st_size, "vela": run_vela(q)}
    return rep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(WT / "build_models/eye"))
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--parts", action="store_true")
    ap.add_argument("--stock", type=Path)
    ap.add_argument("--probe-models", nargs="*", type=Path,
                    help="quantised .tflite files (e.g. trained ones): three-part split, flash plan and probe table only, in --out")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if a.probe_models:
        rep = {}
        for q in a.probe_models:
            q = q.resolve()
            rep[q.stem] = {"file": str(q), "bytes": q.stat().st_size, "vela": run_vela(q), "parts": split_parts(q, out / "parts")}
            print(q.stem, {p: v["vela"].get("time_ms") for p, v in rep[q.stem]["parts"].items()}, flush=True)
        C.write_json(out / "probe_models.json", rep)
        write_plan(rep, out)
        return 0
    rng = np.random.default_rng(20261205)
    repf = out / "sizing.json"
    rep = json.loads(repf.read_text()) if repf.exists() else {}
    if a.stock:
        imgs = rng.random((32, 64, 64, 3), np.float32)
        rep["_stock_iris"] = stock(a.stock, out, imgs)
        C.write_json(repf, rep)
    for name, (px, ch, nb) in CANDS.items():
        if a.only and name not in a.only:
            continue
        fp = out / f"{name}_f32.tflite"
        to_tflite(keras_model(px, ch, nb, 7), fp)
        # smooth random grey crops (blurred noise), so activations are not white noise only
        imgs = rng.random((64, px // 4, px // 4, 1), np.float32).repeat(4, 1).repeat(4, 2)
        base = {"px": px, "channels": ch, "blocks": nb, "macs": macs(fp), "params": params(fp),
                "float_ops": dict(__import__("collections").Counter(C.opname(C.load(fp), op) for op in C.load(fp).subgraphs[0].operators))}
        for prec in PREC:
            key = f"{name}_{prec}"
            q = out / f"{key}.tflite"
            e = {**base, "precision": prec, "quantise": quantise(fp, prec, q, imgs)}
            e.update(host_check(fp, q, imgs))
            e["bytes"] = q.stat().st_size
            e["vela"] = run_vela(q)
            if a.parts and name in PROBE_CANDS and prec in PROBE_PREC:
                e["parts"] = split_parts(q, out / "parts")
                e["split_time_ms_vela"] = round(sum(v["vela"].get("time_ms", 0) for v in e["parts"].values()), 3)
            rep[key] = e
            v = e["vela"]
            print(key, base["macs"], base["params"], e["bytes"], v["My_Mem_Mode_Parent"].get("time_ms"),
                  v["WE2_Sram_Only"].get("time_ms"), v["My_Mem_Mode_Parent"].get("arena_bytes"),
                  v["My_Mem_Mode_Parent"].get("cpu_ops"), e.get("split_time_ms_vela"), flush=True)
            C.write_json(repf, rep)
    if a.parts:
        write_plan({k: v for k, v in rep.items() if not k.startswith("_")}, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
