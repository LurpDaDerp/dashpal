#!/usr/bin/env python3
"""Gaze stages for the host comparisons (tools/we2/e2e_host.py, tools/we2/quant_scorecard.py).

  quant_gaze   the WE2 gaze stage in Python: track T2's int16 graphs A and B (LiteRT) with cside.py's C side, then
               ray_to_cam with the pinhole camera ray of the eye midpoint (as dpv_gaze.c / gaze_runner.c)
  float_gaze   gaze-deploy's float DriverMonitor.inputs() (control_s0 gaze model, head_R, lids), run READ-ONLY in a
               subprocess with gaze-deploy's own interpreter (tools/mpgraph/gd_inputs.py); nothing is written inside
               gaze-deploy (-B, PYTHONDONTWRITEBYTECODE, outputs under dashpal's build_we2app/)
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "tools" / "models" / "gaze", ROOT / "tools" / "we2"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

import cside  # noqa: E402
from frontend_ref import MODELS, interp  # noqa: E402

GAZE_DEPLOY = Path(os.environ.get("MPG_GAZE_DEPLOY", "/home/lurpd/DevelopmentWSL2/gaze-deploy"))
GD_PY = GAZE_DEPLOY / ".venv" / "bin" / "python"


def pinhole_ray(lm, lens, W, H):
    mid = 0.5 * (lm[33, :2].astype(np.float64) + lm[263, :2]) * [W, H]
    r = np.array([(mid[0] - lens.cx) / lens.fx, (mid[1] - lens.cy) / lens.fy, 1.0])
    return r / np.linalg.norm(r)


class QuantGaze:
    def __init__(self):
        self.A, self.B = interp(MODELS / "gaze_A_head.tflite"), interp(MODELS / "gaze_B_eye.tflite")
        self.da, self.oa = self.A.get_input_details()[0], self.A.get_output_details()[0]
        self.bt = [d for d in self.B.get_input_details() if list(d["shape"]) == [62, 4]][0]
        self.br = [d for d in self.B.get_input_details() if list(d["shape"]) == [1, 9]][0]
        self.ob = self.B.get_output_details()[0]

    def __call__(self, lm, lens, W, H):
        """Camera-frame gaze (3,) for one frame's landmarks (478 x 3, image-normalised), or None (validity rules a-d)."""
        A, B = self.A, self.B
        if not cside.landmarks_ok(lm, W, H):
            return None
        feat = cside.features_from_landmarks(lm, W, H)
        if not cside.inputs_in_range(feat):
            return None
        ht, et = cside.gather(feat)
        A.set_tensor(self.da["index"], cside.quantize(ht, *self.da["quantization"], np.int16).reshape(self.da["shape"]))
        A.invoke()
        a6 = cside.dequantize(A.get_tensor(self.oa["index"]), *self.oa["quantization"]).reshape(6)
        Rm = cside.rot6d(a6)
        B.set_tensor(self.bt["index"], cside.quantize(et, *self.bt["quantization"], np.int16).reshape(self.bt["shape"]))
        B.set_tensor(self.br["index"], cside.quantize(Rm.reshape(1, 9), *self.br["quantization"], np.int16))
        B.invoke()
        e3 = cside.dequantize(B.get_tensor(self.ob["index"]), *self.ob["quantization"]).reshape(3)
        if not (cside.rot6d_ok(a6) and cside.post_ok(Rm, e3)):
            return None
        _, g = cside.post(Rm, e3)
        return cside.ray_to_cam(g, pinhole_ray(lm, lens, W, H))


def quant_gaze(fe, lens, W, H, qg=None):
    qg = qg or QuantGaze()
    return [None if r is None else qg(r["lm"], lens, W, H) for r in fe]


def float_gaze(fe, lens, W, H, work: Path, tag: str):
    """gaze-deploy's DriverMonitor.inputs() on the rows that have landmarks: list of dicts (gaze, head_R, lid, ray) or None."""
    work.mkdir(parents=True, exist_ok=True)
    idx = [i for i, r in enumerate(fe) if r is not None]
    res = [None] * len(fe)
    if not idx:
        return res
    lm = np.stack([fe[i]["lm"] for i in idx]).astype(np.float32)
    mat = np.stack([fe[i]["matrix"] for i in idx]).astype(np.float32)
    inp, outp = work / f"{tag}_rows.npz", work / f"{tag}_gd.npz"
    np.savez(inp, lm=lm, matrix=mat, w=W, h=H)
    env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME")}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    lens_arg = ",".join(["pinhole"] + [repr(float(v)) for v in (lens.fx, lens.fy, lens.cx, lens.cy, 0.0, 0.0, 0.0)])
    subprocess.run([str(GD_PY), "-B", str(ROOT / "tools" / "mpgraph" / "gd_inputs.py"), "--gaze-deploy", str(GAZE_DEPLOY),
                    "--inp", str(inp), "--out", str(outp), "--lens", lens_arg], check=True, env=env, cwd=str(work),
                   capture_output=True)
    with np.load(outp) as f:
        z = {k: f[k] for k in ("ok", "gaze", "head_R", "lid", "ray")}
    for j, i in enumerate(idx):
        if z["ok"][j]:
            res[i] = {k: z[k][j] for k in ("gaze", "head_R", "lid", "ray")}
    return res
