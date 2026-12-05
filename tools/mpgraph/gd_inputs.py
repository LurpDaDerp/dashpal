#!/usr/bin/env python3
"""Reference measurements from gaze-deploy, run READ-ONLY with gaze-deploy's own interpreter, for the mpgraph parity tests.

  <gaze-deploy>/.venv/bin/python -B tools/mpgraph/gd_inputs.py --gaze-deploy <gaze-deploy repo> --inp rows.npz --out ref.npz

rows.npz: lm (N, 478, 3) float32 image-normalised, matrix (N, 4, 4) float32 (NaN rows = no matrix), w, h (ints).
ref.npz: for every row, DriverMonitor.inputs() (gaze, ray, head_R, lid, eye_ok, resid, r_drowsy, head_pitch, face_box, eye_px)
plus the pieces behind it (validity frame_features, the gaze-model tokens and its ray-frame output, matrix_head, head
euler angles: head_ypr = euler(ray_rotation(ray) @ head_R), the AIM angles, and head_ypr_cam = euler(head_R)) and the lens
used. NaN marks a value gaze-deploy returned as None.

--lens model,fx,fy,cx,cy,k1,k2,... passes a dms.lens.Lens as inputs(camera=...) (and to frame_features) instead of
gaze-deploy's default lens for the frame size (camera_for: Kannala-Brandt 140 degrees).

Nothing is written inside gaze-deploy: the interpreter runs with -B (no bytecode), DriverMonitor runs with log=False, and the
only output is --out (under dashpal's build_mpgraph/).
"""
from __future__ import annotations

import argparse
import sys

sys.dont_write_bytecode = True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gaze-deploy", required=True, help="the gaze-deploy repository (read-only reference)")
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lens", default="", help="model,fx,fy,cx,cy,k1,k2,... (default: gaze-deploy's camera_for(w, h))")
    a = ap.parse_args()
    sys.path.insert(0, a.gaze_deploy)        # the reference implementation itself, imported read-only
    import numpy as np
    from dms import head as Hd
    from dms import validity as V
    from dms.lens import Lens
    from dms.system import DriverMonitor
    from gaze2.geometry import ray_rotation

    z = np.load(a.inp)
    lm_all, mat_all, w, h = z["lm"], z["matrix"], int(z["w"]), int(z["h"])
    dm = DriverMonitor(log=False)
    if a.lens:
        f = a.lens.split(",")
        cam = Lens(f[0], w, h, *(float(v) for v in f[1:5]), dist=tuple(float(v) for v in f[5:]))
    else:
        cam = dm.camera_for(w, h)
    n = len(lm_all)
    nan = np.nan
    out = {k: np.full(s, nan) for k, s in dict(gaze=(n, 3), g_ray=(n, 3), ray=(n, 3), head_R=(n, 3, 3), lid=(n, 2), eye_ok=(n, 2),
                                               resid=(n,), r_drowsy=(n,), head_pitch=(n,), face_box=(n, 4), eye_px=(n, 2),
                                               vis=(n, 2), reasons=(n, 2), eye_w_px=(n, 2), lid_sep=(n, 2), ear=(n, 2), iod_px=(n,),
                                               R_fit=(n, 3, 3), head_ypr=(n, 3), head_ypr_cam=(n, 3), ok=(n,)).items()}
    out["tokens"] = np.full((n, 98, 4), nan, np.float32)
    for i in range(n):
        lm = lm_all[i]
        M = mat_all[i] if np.isfinite(mat_all[i]).all() else None
        r = dm.inputs(lm, w, h, matrix=M, camera=cam if a.lens else None)
        if r is None:
            out["ok"][i] = 0
            continue
        out["ok"][i] = 1
        for k in ("gaze", "ray", "head_R", "lid", "eye_ok", "face_box", "eye_px"):
            if r[k] is not None:
                out[k][i] = np.asarray(r[k], np.float64)
        for k in ("resid", "r_drowsy", "head_pitch"):
            if r[k] is not None:
                out[k][i] = float(r[k])
        out["tokens"][i] = dm.model.features(lm[None], w, h)[0]
        out["g_ray"][i] = dm.model.predict_ray(lm[None], w, h)[0]
        f = V.frame_features(lm[None], w, h, cam, eye_min_px=dm.cfg.system.eye_min_px, lid_cross_tol=dm.cfg.system.lid_cross_tol)
        for k in ("vis", "reasons", "eye_w_px", "lid_sep", "ear"):
            out[k][i] = f[k][0]
        out["iod_px"][i] = f["iod_px"][0]
        out["R_fit"][i] = f["R_fit"][0]
        if r["head_R"] is not None:
            hR = np.asarray(r["head_R"], np.float64)
            out["head_ypr_cam"][i] = np.array([float(v) for v in Hd.euler(hR)])
            out["head_ypr"][i] = np.array([float(v) for v in Hd.euler(ray_rotation(np.asarray(r["ray"], np.float64)) @ hR)])
    out["lens"] = np.array([cam.fx, cam.fy, cam.cx, cam.cy, cam.width, cam.height, *cam.dist], np.float64)
    out["lens_model"] = np.array(cam.model)
    np.savez(a.out, **out)
    print(f"gaze-deploy inputs(): {int(np.nansum(out['ok']))}/{n} rows, lens {cam.model} f={cam.fx:.4f} -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
