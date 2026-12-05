#!/usr/bin/env python3
"""Export a trained landmark student (train.py weights) to the WE2: float graph, a16w8 / int8 quantisation, Vela, three parts.

Same path as tools/we2/l2_candidates.py: the student's float graph is l2_candidates.float_student (head prune, PReLU -> ReLU for
R192, 192 px shapes with the tail pad); the trained weights are written into it by tensor name; P192 then gets the shipped
PReLU rewrite (dwmax / minmax). Quantisation is tools/models/quant.py exactly as l2_candidates.quantise ("a16w8": every op
16x8; "int8": int8 with int16 heads), but calibrated on real distillation-cache crops instead of random images. Vela:
whole graph in My_Mem_Mode_Parent (flash) and WE2_Sram_Only, then the three-part split of l2_candidates.cmd_parts (a = input
-> backbone cut, flash; b = cut -> head input, sized for SRAM2; h = the two head convs, always SRAM). The flash / SRAM
placement on the board is the firmware track's.

    .venv-models/bin/python -B tools/models/student/export.py --name R192 --weights build_models/student/runs/r192/qat_int8.npz \\
        --prec int8 --cache build_models/student/cache --out build_models/student/export

Every time is a Vela estimate. Writes <out>/<tag>.tflite, <out>/<tag>.json (check, sizes, Vela) and the parts.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
sys.path.insert(0, str(WT / "tools" / "models"))
sys.path.insert(0, str(WT / "tools" / "we2"))
import common as C  # noqa: E402
import l2_candidates as L  # noqa: E402
import prelu_rewrite as PR  # noqa: E402
import quant as Q  # noqa: E402


def write_weights(raw: Path, weights: dict, dst: Path) -> dict:
    """Copy {tflite tensor name: array} into the float graph; every named tensor must exist with the same shape."""
    m = C.load(raw)
    g = m.subgraphs[0]
    by = {C.tname(t): t for t in g.tensors}
    n = 0
    for name, a in weights.items():
        t = by.get(name)
        if t is None:
            raise SystemExit(f"{name}: not in {raw.name}")
        if [int(v) for v in t.shape] != list(a.shape):
            raise SystemExit(f"{name}: shape {list(a.shape)} vs graph {list(t.shape)}")
        C.set_arr(m, t, a.astype(np.float32), C.T.FLOAT32)
        n += 1
    C.save(m, dst)
    return {"tensors_written": n}


def calib_inputs(cache: Path, n: int, seed: int = 1234) -> np.ndarray:
    crops = np.load(cache / "merged" / "crop.npy", mmap_mode="r")
    idx = np.sort(np.random.default_rng(seed).choice(len(crops), min(n, len(crops)), replace=False))
    return np.asarray(crops[idx], np.float32) / 255.0


Q.SAME.add(C.OP.LEAKY_RELU)   # LEAKY_RELU output on its input's scale: exact for slopes in 0..1; Vela keeps it native at 16 bits


def quantise(fp: Path, prec: str, out: Path, imgs: np.ndarray, recipe: str = "plain") -> dict:
    """plain: min/max ranges, round-to-nearest weights (l2_candidates). shipped: the shipped landmark's recipe
    (tools/models/build_final.py / lm_calib.py): cross-layer equalisation power 0.5 on the float graph (exact up to float
    rounding), GPTQ int8 weights from Hessians on the calibration crops, min/max ranges, landmark output range fixed at
    +-512 px in 256 px units (scaled to the input size)."""
    info = {"recipe": recipe}
    hess, ro = None, None
    if recipe == "shipped":
        import equalize as E
        import gptq
        cle = out.with_name(out.stem + "_cle_f32.tflite")
        E.equalize(fp, cle, E.channel_max(fp, imgs[::2]), power=0.5)
        info["cle"] = cle.name
        info["cle_max_abs_diff"] = max(float(np.abs(L.run_float(fp, x[None])["Identity"] - L.run_float(cle, x[None])["Identity"]).max())
                                       for x in imgs[:4])
        fp = cle
        m = C.load(fp)
        convs = [i for i, op in enumerate(m.subgraphs[0].operators) if C.code_of(m, op) in (C.OP.CONV_2D, C.OP.DEPTHWISE_CONV_2D)]
        hess = gptq.hessians(fp, imgs, convs, per_image=64)
        px = int(m.subgraphs[0].tensors[m.subgraphs[0].inputs[0]].shape[1])
        ro = {"Identity": (-512.0 * px / 256.0, 512.0 * px / 256.0)}
    st = Q.calibrate(fp, imgs, sample=256 if recipe == "shipped" else 2048)
    n_ops = len(C.load(fp).subgraphs[0].operators)
    int16 = set(range(n_ops)) if prec == "a16w8" else set()
    Q.quantize(fp, out, st, mode="minmax", int16_ops=int16, head_ops=Q.head_ops_of(fp), hess=hess, range_overrides=ro)
    return info


def parts(q: Path, pd: Path) -> dict:
    """l2_candidates.cmd_parts for one model: earliest backbone cut whose tail fits SRAM2 after Vela."""
    pd.mkdir(parents=True, exist_ok=True)
    key = q.stem
    cut_h = L.head_cut(q)
    bb = pd / f"{key}_bb.tflite"
    L.subgraph(q, bb, None, [cut_h])
    fa, fb, fh = pd / f"{key}_a.tflite", pd / f"{key}_b.tflite", pd / f"{key}_h.tflite"
    for _k, cut_b, cb in [c for c in L.block_cuts(bb) if c[2] <= L.SRAM2_BYTES - 40000]:
        L.subgraph(q, fb, [cut_b], [cut_h])
        vb = L.vela_summary(L.vela(fb, "WE2_Sram_Only"))
        if vb.get("vela_bytes", 1 << 30) > L.SRAM2_BYTES - L.SRAM2_MARGIN:
            continue
        L.subgraph(q, fa, None, [cut_b])
        L.subgraph(q, fh, [cut_h], list(L.KEEP_OUTPUTS))
        return {"a": {"file": str(fa.relative_to(WT)), "cut_after": cut_b, "compiled": "My_Mem_Mode_Parent",
                      "vela": L.vela_summary(L.vela(fa, "My_Mem_Mode_Parent"))},
                "b": {"file": str(fb.relative_to(WT)), "cut_after": cut_h, "compiled": "WE2_Sram_Only", "vela": vb,
                      "const_bytes": cb},
                "h": {"file": str(fh.relative_to(WT)), "compiled": "WE2_Sram_Only",
                      "vela": L.vela_summary(L.vela(fh, "WE2_Sram_Only"))}}
    raise SystemExit(f"{key}: no cut fits SRAM2")


def float_check(fp: Path, w: dict) -> dict:
    """The written float graph against the trainer's own outputs on its probe input (host float)."""
    y = L.run_float(fp, w["probe_in"].astype(np.float32))
    return {k: float(np.abs(y[k].reshape(1, -1) - w[f"probe_out:{k}"].reshape(1, -1)).max()) for k in ("Identity", "Identity_1")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="R192", choices=["R192", "P192", "M192", "M192t12", "K192"])
    ap.add_argument("--weights", required=True)
    ap.add_argument("--prec", required=True, choices=["a16w8", "int8"])
    ap.add_argument("--cache", default=str(WT / "build_models/student/cache"))
    ap.add_argument("--out", default=str(WT / "build_models/student/export"))
    ap.add_argument("--work", default=str(WT / "build_models/student/work"))
    ap.add_argument("--calib", type=int, default=256)
    ap.add_argument("--no-parts", action="store_true")
    ap.add_argument("--recipe", default="plain", choices=["plain", "shipped"])
    a = ap.parse_args()
    out, work = Path(a.out).resolve(), Path(a.work).resolve()
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    if not (work / "teacher_f32.tflite").exists():
        C.to_float32(L.TEACHER, work / "teacher_f32.tflite")
    raw = work / f"{a.name}_f32_raw.tflite"
    if not raw.exists():
        import graph as GR
        GR.student_raw(a.name, work)
    z = np.load(a.weights)
    w = {k[2:]: z[k] for k in z.files if k.startswith("w:")}
    tag = f"{a.name}_{Path(a.weights).stem}_{a.prec}" + ("_sr" if a.recipe == "shipped" else "")
    fp_raw = out / f"{tag}_f32_raw.tflite"
    rep = {"name": a.name, "weights": a.weights, "precision": a.prec, **write_weights(raw, w, fp_raw)}
    rep["float_check_max_abs"] = float_check(fp_raw, dict(z))
    fp = fp_raw
    if a.name in ("P192", "M192", "M192t12"):
        fp = out / f"{tag}_f32.tflite"
        rep["prelu_rewrite"] = PR.rewrite(fp_raw, fp, inner="dwmax", stream="minmax")
    q = out / f"{tag}.tflite"
    rep["quantise"] = quantise(fp, a.prec, q, calib_inputs(Path(a.cache), a.calib), a.recipe)
    rep["file"], rep["bytes"] = str(q.relative_to(WT)), q.stat().st_size
    rep["calibration"] = f"{a.calib} distillation-cache crops (seed 1234), min/max"
    for mode in ("My_Mem_Mode_Parent", "WE2_Sram_Only"):
        rep[mode] = L.vela_summary(L.vela(q, mode))
    if not a.no_parts:
        rep["parts"] = parts(q, out / "parts")
        rep["split_time_ms_vela"] = round(sum(v["vela"].get("time_ms", 0) for v in rep["parts"].values()), 2)
    C.write_json(out / f"{tag}.json", rep)
    print(json.dumps({k: rep[k] for k in ("file", "bytes", "float_check_max_abs")}),
          rep["My_Mem_Mode_Parent"].get("time_ms"), rep["WE2_Sram_Only"].get("time_ms"), rep.get("split_time_ms_vela"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
