#!/usr/bin/env python3
"""Export a QAT run to an int8 .tflite with T1's writer (tools/models/quant.py), then check that TFLite int8
reproduces the PyTorch fake-quant outputs (track T9). Runs with .venv-models.

The trained weights (already on their int8 grids), biases, per-channel weight scales and the (lo, hi) range of every
activation group are written into a copy of T1's float graph and quantised by quant.quantize with
``weight_scales`` and ``range_overrides`` for every group, so the writer applies exactly the trained parameters:
int8 activations, 16x8 heads, int16 outputs, landmark output +-512 px, input 1/255 / -128.

    export_qat.py --run build_models/qat/runs/qat8_a --out build_models/qat/runs/qat8_a/qat8.tflite
Writes <out> and <out stem>_export.json (fake-quant vs TFLite and float fidelity on the validation slice).
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import quant as Q  # noqa: E402
from spec import DATA, FLOAT, LM_OUT_RANGE, STATS  # noqa: E402


def export(run: Path, out: Path) -> dict:
    st_exp = pickle.loads((run / "best_export.pkl").read_bytes())
    m = C.load(FLOAT)
    g = m.subgraphs[0]
    by = {C.tname(t): t for t in g.tensors}
    n_w = n_b = 0
    for name, W in st_exp["weights"].items():
        t = by[name]
        assert tuple(t.shape) == W.shape, name
        C.set_arr(m, t, W.astype(np.float32))
        n_w += 1
    for name, b in st_exp["biases"].items():
        C.set_arr(m, by[name], b.astype(np.float32))
        n_b += 1
    tmp = run / "trained_float_graph.tflite"
    C.save(m, tmp)
    # float32 storage of s_w * k must round back to k: check before writing
    for name, W in st_exp["weights"].items():
        s = st_exp["wscales"][name]
        ax = 0 if W.shape[0] == len(s) and W.ndim == 4 and not (W.shape[0] == 1 and len(s) != 1) else 3
        shp = [1] * 4
        shp[ax] = -1
        k = np.round(W.astype(np.float32).astype(np.float64) / s.reshape(shp))
        assert np.abs(k).max() <= 127 and np.allclose(k * s.reshape(shp), W, rtol=0, atol=1e-6 * np.abs(W).max() + 1e-12), name
    ranges = {}
    for name, (lo, hi, bits, fixed) in st_exp["ranges"].items():
        if fixed in ("input", "logistic"):
            continue
        ranges[name] = LM_OUT_RANGE[name] if fixed == "landmark_out" else (lo, hi)
    st, _ = pickle.loads(STATS.read_bytes())
    info = Q.quantize(tmp, out, st, mode="minmax", int16_ops=set(), head_ops=Q.head_ops_of(tmp), hess=None,
                      range_overrides=ranges, weight_scales=st_exp["wscales"])
    return {"weights_written": n_w, "biases_written": n_b, "range_overrides": len(ranges), "quant": {k: (len(v) if isinstance(v, list) else v) for k, v in info.items()}}


def check(run: Path, out: Path) -> dict:
    X = np.load(DATA / "val.npz")["mesh_u8"]
    va = np.load(DATA / "val.npz")
    sub = np.array([s + "_" + t for s, t in zip(va["src"], va["tod"])])
    ref = C.run_mesh(C.LANDMARK_SRC, X)
    q = C.run_mesh(out, X)
    fq = np.load(run / "fq_val_outputs.npz")
    d = np.linalg.norm(q["lm"][..., :2] - fq["lm"][..., :2], axis=-1)
    res = {"tflite_vs_fakequant": {"all478_mean_px": float(d.mean()), "eye_iris_mean_px": float(d[:, C.EYE_IRIS].mean()),
                                   "max_px": float(d.max()), "p99_px": float(np.percentile(d, 99)),
                                   "presence_max_abs": float(np.abs(q["presence"] - fq["presence"]).max())},
           "tflite_vs_float": C.fidelity(q["lm"], ref["lm"]),
           "fakequant_vs_float": C.fidelity(fq["lm"], ref["lm"]),
           "tflite_vs_float_per_subset": {k: C.fidelity(q["lm"][sub == k], ref["lm"][sub == k]) for k in sorted(set(sub))},
           "n": int(len(X)), "set": "T1 validation slice (calibration people)"}
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    e = export(a.run, a.out)
    c = check(a.run, a.out)
    res = {"run": str(a.run), "file": str(a.out), "sha256": C.sha256(a.out), "export": e, **c}
    C.write_json(a.out.with_name(a.out.stem + "_export.json"), res)
    print({k: v for k, v in res.items() if k in ("tflite_vs_fakequant", "tflite_vs_float", "fakequant_vs_float")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
