#!/usr/bin/env python3
"""L192 sizing (orchestrator): P192 with each per-channel PReLU replaced by a LEAKY_RELU with one slope per layer.

Slope per layer: "mean" = mean of the layer's PReLU slopes; "lsq" = least-squares fit on calibration activations: on the
negative side PReLU gives a_c x and the leaky ReLU a x, so the a minimising sum (a_c - a)^2 x^2 over negative inputs is
sum_c a_c S_c / sum_c S_c with S_c = sum of x^2 over the negative inputs of channel c (P192's own float graph on 64
distillation-cache crops at 192 px).

Writes <out>/L192_{mean,lsq}_f32.tflite, quantises each (a16w8 and int8, quant.py as l2_candidates, cache-crop calibration),
runs Vela (flash, SRAM, three-part split) and records the operator list Vela reports (NPU / CPU ops). Every time is a Vela
estimate. Runs in .venv-models.

    .venv-models/bin/python -B tools/models/student/l192.py --out build_models/student/l192
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(WT / "tools" / "models"))
sys.path.insert(0, str(WT / "tools" / "we2"))
import common as C  # noqa: E402
import export as EX  # noqa: E402
import l2_candidates as L  # noqa: E402
import prelu_rewrite as PR  # noqa: E402
import quant as Q  # noqa: E402
from ai_edge_litert import schema_py_generated as schema  # noqa: E402

OP = C.OP
Q.VERS.setdefault(OP.LEAKY_RELU, (1, 2))   # TFLite op versions: LEAKY_RELU int8 = 1, int16 = 2 (local, quant.py unchanged)


def slopes(raw: Path, imgs: np.ndarray) -> dict:
    m = C.load(raw)
    g = m.subgraphs[0]
    it = C.interpreter(raw, preserve=True)
    d = it.get_input_details()[0]
    prelus = [op for op in g.operators if C.code_of(m, op) == OP.PRELU]
    S = {i: 0.0 for i in range(len(prelus))}
    for x in imgs:
        it.set_tensor(d["index"], x[None].astype(np.float32))
        it.invoke()
        for i, op in enumerate(prelus):
            a = it.get_tensor(op.inputs[0]).reshape(-1, it.get_tensor(op.inputs[0]).shape[-1]).astype(np.float64)
            S[i] = S[i] + (np.minimum(a, 0.0) ** 2).sum(0)
    out = {}
    for i, op in enumerate(prelus):
        ac = C.arr(m, g.tensors[op.inputs[1]]).astype(np.float64).reshape(-1)
        s = np.asarray(S[i], np.float64).reshape(-1)
        out[C.tname(g.tensors[op.outputs[0]])] = {"mean": float(ac.mean()),
                                                   "lsq": float((ac * s).sum() / s.sum()) if s.sum() > 0 else float(ac.mean()),
                                                   "spread": [float(ac.min()), float(ac.max())]}
    return out


def leaky_graph(raw: Path, sl: dict, kind: str, dst: Path) -> int:
    m = C.load(raw)
    g = m.subgraphs[0]
    n = 0
    for i, op in enumerate(g.operators):
        if C.code_of(m, op) != OP.PRELU:
            continue
        o = schema.LeakyReluOptionsT()
        o.alpha = sl[C.tname(g.tensors[op.outputs[0]])][kind]
        g.operators[i] = C.new_op(m, OP.LEAKY_RELU, [op.inputs[0]], [op.outputs[0]], o,
                                  schema.BuiltinOptions.LeakyReluOptions)
        n += 1
    C.gc(m)
    C.save(m, dst)
    return n


def m192_graph(raw: Path, dst: Path, thr: int = 24, slope: float = 0.25) -> dict:
    """M192: every PReLU whose output map is larger than thr x thr becomes LEAKY_RELU(slope); the others stay PReLU."""
    m = C.load(raw)
    g = m.subgraphs[0]
    n_leaky = n_prelu = 0
    for i, op in enumerate(g.operators):
        if C.code_of(m, op) != OP.PRELU:
            continue
        if int(g.tensors[op.outputs[0]].shape[1]) > thr:
            o = schema.LeakyReluOptionsT()
            o.alpha = slope
            g.operators[i] = C.new_op(m, OP.LEAKY_RELU, [op.inputs[0]], [op.outputs[0]], o,
                                      schema.BuiltinOptions.LeakyReluOptions)
            n_leaky += 1
        else:
            n_prelu += 1
    C.gc(m)
    C.save(m, dst)
    return {"thr": thr, "slope": slope, "leaky": n_leaky, "prelu": n_prelu}


def vela_ops(od: Path) -> dict:
    """Operator placement from Vela's stdout and per-layer CSV: NPU / CPU op type counts."""
    txt = (od / "vela_stdout.txt").read_text() if (od / "vela_stdout.txt").exists() else ""
    cpu = collections.Counter(re.findall(r"CPU operator[^\n]*?(\b[A-Z_0-9]{3,}\b)", txt))
    res = {"cpu_operator_lines": txt.count("CPU operator"), "cpu_ops": dict(cpu)}
    per = next(od.glob("*_per-layer.csv"), None)
    if per is not None:
        import csv
        rows = list(csv.DictReader(open(per)))
        key = next((k for k in rows[0] if k.strip().lower() in ("tflite_operator", "tflite operator", "operator")), None) if rows else None
        if key:
            res["npu_op_types"] = dict(collections.Counter(r[key].strip() for r in rows))
    warn = [ln for ln in txt.splitlines() if "LEAKY" in ln.upper() or "not supported" in ln.lower()]
    res["leaky_or_unsupported_lines"] = warn[:20]
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(WT / "build_models/student/l192"))
    ap.add_argument("--work", default=str(WT / "build_models/student/work"))
    ap.add_argument("--cache", default=str(WT / "build_models/student/cache"))
    ap.add_argument("--kinds", nargs="*", default=["mean", "lsq"])
    ap.add_argument("--no-parts", action="store_true")
    ap.add_argument("--px", type=int, default=192, choices=[192, 256],
                    help="256: the pruned teacher at its own input (build_l2/lmk_float_pruned.tflite); kind 'exact' = the shipped "
                         "dwmax/minmax rewrite (C256 = T256); calibration crops upsampled 192 -> 256 (bilinear)")
    a = ap.parse_args()
    out, work = Path(a.out).resolve(), Path(a.work).resolve()
    out.mkdir(parents=True, exist_ok=True)
    pre = f"L{a.px}"
    if a.px == 192:
        raw = work / "P192_f32_raw.tflite"
        if not raw.exists():
            L.float_student("P192", work)
    else:
        raw = WT / "build_l2" / "lmk_float_pruned.tflite"
    imgs = EX.calib_inputs(Path(a.cache), 256)
    if a.px != imgs.shape[1]:
        import cv2
        imgs = np.stack([cv2.resize(x, (a.px, a.px), interpolation=cv2.INTER_LINEAR) for x in imgs]).astype(np.float32)
    sl = slopes(raw, imgs[:64])
    rep = {"slopes": sl}
    ref = [L.run_float(raw, x[None]) for x in imgs[:16]]
    for kind in a.kinds:
        fp = out / f"{pre}_{kind}_f32.tflite"
        if kind == "exact":
            r = {"prelu_rewrite": PR.rewrite(raw, fp, inner="dwmax", stream="minmax"), "file": str(fp.relative_to(WT))}
        else:
            r = {"leaky_ops": leaky_graph(raw, sl, kind, fp), "file": str(fp.relative_to(WT))}
        y = [L.run_float(fp, x[None]) for x in imgs[:16]]
        r["float_vs_P192copy_mean_abs_px"] = float(np.mean([np.abs(p["Identity"] - q["Identity"]).mean() for p, q in zip(y, ref)]))
        for prec in ("a16w8", "int8"):
            q = out / f"{pre}_{kind}_{prec}.tflite"
            EX.quantise(fp, prec, q, imgs)
            e = {"file": str(q.relative_to(WT)), "bytes": q.stat().st_size}
            for mode in ("My_Mem_Mode_Parent", "WE2_Sram_Only"):
                od = L.vela(q, mode)
                e[mode] = L.vela_summary(od)
                e[mode]["ops"] = vela_ops(od)
            if not a.no_parts:
                try:
                    e["parts"] = EX.parts(q, out / "parts")
                    e["split_time_ms_vela"] = round(sum(v["vela"].get("time_ms", 0) for v in e["parts"].values()), 2)
                except SystemExit as ex:
                    e["parts_error"] = str(ex)
            r[prec] = e
            print(kind, prec, e["My_Mem_Mode_Parent"].get("time_ms"), e["WE2_Sram_Only"].get("time_ms"), e.get("split_time_ms_vela"),
                  e["My_Mem_Mode_Parent"]["ops"]["cpu_operator_lines"], flush=True)
        rep[kind] = r
    C.write_json(out / f"{pre.lower()}.json", rep)
    return 0


if __name__ == "__main__":
    sys.exit(main())
