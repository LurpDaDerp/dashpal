#!/usr/bin/env python3
"""How much an int8 landmark model's output depends on the integer kernel implementation (track T9 review).

Runs each landmark file with TFLite's optimised kernels and with its reference kernels, on T1's validation slice and on
every 4th held-out crop, and reports the eye + iris distance between the two kernel sets and each one's error against the
float original. Two correct integer implementations of the same file differ only in rounding; a large gap means the
model's output is sensitive to rounding, so a third implementation (the Ethos-U55 NPU) can be expected to differ by a
similar amount. Nothing here runs on the NPU. Runs with .venv-models.

    refkernels.py      -> build_models/qat/refkernels.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common as C  # noqa: E402

QB = C.ROOT / "build_models" / "qat"


def main() -> int:
    X = np.load(QB / "data" / "val.npz")["mesh_u8"]
    ho = np.load(C.ROOT / "build_models_probe" / "t1" / "data" / "crops_heldout.npz")["mesh_u8"][::4]
    fq = np.load(QB / "runs" / "qat8_a" / "fq_val_outputs.npz")
    res = {"sets": {"val": int(len(X)), "heldout_every_4th": int(len(ho))}}
    for name, p in (("qat8", C.OUT / "face_landmarks_v2_dp_qat8.tflite"), ("a16w8", C.OUT / "face_landmarks_v2_dp_a16w8.tflite")):
        for setn, XX in (("val", X), ("heldout_every_4th", ho)):
            a = C.run_mesh(C.interpreter(p), XX)
            b = C.run_mesh(C.interpreter(p, ref=True), XX)
            f = C.run_mesh(C.LANDMARK_SRC, XX)
            d = np.linalg.norm(a["lm"][..., :2] - b["lm"][..., :2], axis=-1)
            r = {"optimised_vs_reference_eye_iris_mean_px": float(d[:, C.EYE_IRIS].mean()), "optimised_vs_reference_max_px": float(d.max()),
                 "optimised_vs_float_eye_iris_px": C.fidelity(a["lm"], f["lm"])["eye_iris_mean_px"],
                 "reference_vs_float_eye_iris_px": C.fidelity(b["lm"], f["lm"])["eye_iris_mean_px"],
                 "reference_vs_float_iris_rel_p95_pct": C.fidelity(b["lm"], f["lm"])["iris_rel_eye_p95_pct"]}
            if name == "qat8" and setn == "val":
                d2 = np.linalg.norm(b["lm"][..., :2] - fq["lm"][..., :2], axis=-1)
                r["reference_vs_pytorch_fakequant_eye_iris_px"] = float(d2[:, C.EYE_IRIS].mean())
            res[f"{name}_{setn}"] = r
            print(name, setn, json.dumps(r), flush=True)
    C.write_json(QB / "refkernels.json", res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
