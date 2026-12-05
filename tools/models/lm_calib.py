#!/usr/bin/env python3
"""Clean re-calibration of the landmark model (review fix): calibration people only (calib_set.py),
optionally with ROI-jitter and exposure crops, a fresh cross-layer equalisation from the same clean data,
and a wide landmark output range.

    lm_calib.py --tag clean      (no augmentation)
    lm_calib.py --tag cleanaug   (with augmentation)
Writes build_models_probe/t1/lm_f32_dwmax_minmax_cle50c.tflite (once), cache_<float>_minmax_<tag>.pkl
(calibration statistics + GPTQ Hessians), lmc_<tag>.tflite (all-int16 activations, GPTQ int8 weights,
landmark output range +-512 px) and lmc_<tag>.json (validation-slice fidelity). The held-out crops are not
read here.
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import quant as Q  # noqa: E402

OP = C.OP
# landmark output Identity (478 x 3 in 256-px crop units): +-512 px, step 0.0156 px, so points off the
# crop (large yaw, shifted or tracking ROIs) are not clipped at about 239.5 px as with the calibrated range
LM_OUT_RANGE = {"Identity": (-512.0, 512.0)}
REWRITE = C.WORK / "lm_f32_dwmax_minmax.tflite"
CLE_FLOAT = C.WORK / "lm_f32_dwmax_minmax_cle50c.tflite"


def make_cle(calf: np.ndarray, val: np.ndarray) -> dict:
    import equalize as E
    import prelu_rewrite as R
    if not CLE_FLOAT.exists():
        cm = E.channel_max(REWRITE, calf[::2])
        E.equalize(REWRITE, CLE_FLOAT, cm, power=0.5)
    return R.check(C.LANDMARK_SRC, CLE_FLOAT, val[:12])


def stats_for(fp: Path, calf: np.ndarray, tag: str):
    cache = C.WORK / f"cache_{fp.stem}_minmax_{tag}.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    import gptq
    st = Q.calibrate(fp, calf, sample=256)
    m = C.load(fp)
    convs = [i for i, op in enumerate(m.subgraphs[0].operators) if C.code_of(m, op) in (OP.CONV_2D, OP.DEPTHWISE_CONV_2D)]
    hess = gptq.hessians(fp, calf, convs, per_image=64)
    cache.write_bytes(pickle.dumps((st, hess)))
    return st, hess


def build(fp: Path, st, hess, out: Path) -> Path:
    n = len(C.load(fp).subgraphs[0].operators)
    Q.quantize(fp, out, st, mode="minmax", int16_ops=set(range(n)), head_ops=Q.head_ops_of(fp), hess=hess,
               range_overrides=LM_OUT_RANGE)
    return out


def main() -> int:
    import calib_set
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True, choices=["clean", "cleanaug"])
    a = ap.parse_args()
    lc = calib_set.landmark_calib(augment=a.tag == "cleanaug")
    print("calibration", lc["counts"], "dropped held-out-subject rows", lc["extra_dropped_heldout_subjects"], flush=True)
    calf = lc["cal"].astype(np.float32) / 255.0
    cle_check = make_cle(calf if a.tag == "clean" else calf[: sum(v for k, v in lc["counts"].items() if k != "augmented")], lc["val"])
    print("CLE float graph vs original (TFLite float32 max abs diff)", cle_check, flush=True)
    st, hess = stats_for(CLE_FLOAT, calf, a.tag)
    out = build(CLE_FLOAT, st, hess, C.WORK / f"lmc_{a.tag}.tflite")
    ref = C.run_mesh(C.LANDMARK_SRC, lc["val"])["lm"]
    f = C.fidelity(C.run_mesh(out, lc["val"])["lm"], ref)
    print(out.name, "validation slice", f, flush=True)
    C.write_json(C.WORK / f"lmc_{a.tag}.json", {"counts": lc["counts"], "dropped_heldout_subject_rows": lc["extra_dropped_heldout_subjects"],
                                                "cle_check_vs_original": cle_check, "val": f, "float": str(CLE_FLOAT),
                                                "aug_kinds": {k: sum(1 for x in lc["aug_info"] if x[1] == k) for k in ("jitter", "gain", "gamma")}})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
