#!/usr/bin/env python3
"""F4a: post-training quantisation variants of a trained eye network (train_eye.py output), screened on the validation crops
placed by the shipped 256 model (x_dev; also placed like R192, x_jit, and by the labels, x_lab), errors in true eye widths (host LiteRT). Variants: int8 / a16w8 activations, ranges
min/max, percentile or MSE-optimal (tools/models/quant.py modes), weights round-to-nearest or per-channel MSE clip; int8 variants
keep the 16-bit head (i8h16). Calibration: 512 training crops.

    .venv-models/bin/python -B tools/models/eye/quant_eye.py --name E64m
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(WT / "tools" / "models"))
import common as C  # noqa: E402
import quant as Q  # noqa: E402
import size_eye as S  # noqa: E402
import train_eye as T  # noqa: E402

VARIANTS = {
    "i8h16_minmax": dict(prec="int8", mode="minmax"),
    "i8h16_mse": dict(prec="int8", mode="mse"),
    "i8h16_pctl9999": dict(prec="int8", mode="pctl:99.99"),
    "i8h16_mse_wmse": dict(prec="int8", mode="mse", weight_clip="mse"),
    "a16w8_minmax": dict(prec="a16w8", mode="minmax"),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="E64m")
    ap.add_argument("--dir", default=str(WT / "build_models/eye/train"))
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--folds", help="cross-fit: calibrate without the subjects of --fold (as the training)")
    ap.add_argument("--fold", type=int)
    a = ap.parse_args()
    d = Path(a.dir).resolve() / a.name
    fp = d / f"{a.name}_f32.tflite"
    z = dict(np.load(WT / "build_models/eye/data/train.npz"))
    if a.folds:
        z = T.fold_filter(z, a.folds, a.fold)
    rng = np.random.default_rng(6)
    cal = z["x"][rng.choice(len(z["x"]), 512, replace=False)][..., None].astype(np.float32) / 255.0
    v = np.load(WT / "build_models/eye/data/val.npz")
    sets = np.array([s.split(":")[0] for s in v["sub"]])
    st = Q.calibrate(fp, cal, sample=2048)
    n_ops = len(C.load(fp).subgraphs[0].operators)
    heads = Q.head_ops_of(fp)
    rep = {"float": T.summarise(T.errors(T.run_tflite(fp, v["x_dev"]), v["t_dev"]), sets)}
    for k, cfg in VARIANTS.items():
        if a.only and k not in a.only:
            continue
        q = d / f"{a.name}_{k}.tflite"
        i16 = set(range(n_ops)) if cfg["prec"] == "a16w8" else set()
        Q.quantize(fp, q, st, mode=cfg["mode"], int16_ops=i16, head_ops=heads, weight_clip=cfg.get("weight_clip", "max"))
        p = T.run_tflite(q, v["x_dev"])
        rep[k] = T.summarise(T.errors(p, v["t_dev"]), sets)
        rep[k]["closure"] = T.closure(p.reshape(-1, 21, 2), v["t_dev"])
        for place in ("jit", "lab"):   # crops placed like R192 (jitter model) and by the labels
            rep[k][f"placed_{place}"] = T.summarise(T.errors(T.run_tflite(q, v[f"x_{place}"]), v[f"t_{place}"]), sets)
        vs = S.run_vela(q)
        rep[k]["vela"] = {mm: {kk: vv.get(kk) for kk in ("time_ms", "arena_bytes", "vela_bytes")} for mm, vv in vs.items()}
        print(k, {g: (r["median"], r["p95"]) for g, r in rep[k].items() if g in T.GROUPS}, rep[k]["vela"]["WE2_Sram_Only"], flush=True)
    print("float", {g: (r["median"], r["p95"]) for g, r in rep["float"].items()})
    C.write_json(d / "quant_variants.json", rep)
    return 0


if __name__ == "__main__":
    sys.exit(main())
