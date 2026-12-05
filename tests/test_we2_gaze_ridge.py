"""DPV_GAZE_RIDGE=1: the gaze stage runs the ridge head (dpv_gaze_ridge.c, weights dpv_gaze_ridge_w.h) in place of the int8
graphs, and the pipeline's gaze equals the host float fit on the same frames.

The host library is built with -DDPV_GAZE_RIDGE=1 into a temporary folder and driven by the device path (tools/gaze_eval/
devpath.py, the shipped front end) on MPIIFaceGaze validation rows, in a subprocess (the harness is a process singleton). Host
reference per frame, from the frame's own features, ray and head_R: z = (feat - mu) / sd, o = z A[:392] + (Rn(ray) head_R) A[392:]
+ b, g_ray = o / |o|, gaze = to_cam(g_ray, ray) (tools/gaze_eval/arms: ablate.to_cam, a1_ceiling.ray_rotation), in float64,
with the weights of the npz that dpv_gaze_ridge_w.h was generated from.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "firmware/we2/app/dashpal_vision"
W_H = APP / "dpv_gaze_ridge_w.h"

RUN = r'''
import json, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
from tools.gaze_eval import adapters as A
from tools.gaze_eval import devpath as D
d = A.load("mpiifacegaze", ["p10"])
keep = np.arange(0, len(d["subject"]), 25)[:40]
d = {k: (v[keep] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(d["subject"]) else v) for k, v in d.items()}
jobs, _ = D.plan_rows(d)
res = D.run_jobs(jobs, dict(D.SHIPPED, lib=sys.argv[2]), procs=1)
out = [{k: np.asarray(r[k]).tolist() for k in ("flags", "why", "gaze", "ray", "head_R", "feat") if k in r} for r in res]
print("JSON" + json.dumps(out))
'''


def _npz_of_header():
    m = re.search(r"from (\S+\.npz)", W_H.read_text())
    return ROOT / m[1]


@pytest.fixture(scope="module")
def rows(tmp_path_factory):
    if not W_H.exists():
        pytest.skip("dpv_gaze_ridge_w.h missing (tools/we2/ridge_weights.py)")
    npz = _npz_of_header()
    if not npz.exists():
        pytest.skip(f"{npz} missing")
    out = tmp_path_factory.mktemp("rg")
    subprocess.run(["make", "-s", "-C", str(APP / "host"), "lib", f"OUT={out}", "HOSTCC=gcc -DDPV_GAZE_RIDGE=1"], check=True)
    py = ROOT.parent.parent.parent / ".venv-models/bin/python"
    py = py if py.exists() else Path(sys.executable)
    r = subprocess.run([str(py), "-B", "-c", RUN, str(ROOT), str(out / "libdpv_host.so")], capture_output=True, text=True,
                       timeout=1800)
    line = [x for x in r.stdout.splitlines() if x.startswith("JSON")]
    if not line:
        if "No such file" in r.stderr or "not available" in r.stderr or "FileNotFound" in r.stderr:
            pytest.skip("MPIIFaceGaze frames not available")
        raise AssertionError(r.stderr[-3000:])
    return json.loads(line[0][4:]), np.load(npz)


def test_ridge_build_gaze_equals_host_float_fit(rows):
    sys.path.insert(0, str(ROOT))
    from tools.gaze_eval.a1_ceiling import ray_rotation
    from tools.gaze_eval.arms import ablate as AB
    res, w = rows
    mu, sd, A, b = (np.asarray(w[k], np.float64) for k in ("mu", "sd", "A", "b"))
    n_valid, worst = 0, 0.0
    for r in res:
        if "flags" not in r or not (int(r["flags"]) & 2):
            continue
        n_valid += 1
        feat = np.asarray(r["feat"], np.float64).reshape(392)
        ray = np.asarray(r["ray"], np.float64)
        H = (ray_rotation(ray[None]) @ np.asarray(r["head_R"], np.float64).reshape(1, 3, 3)).reshape(9)
        o = ((feat - mu) / sd) @ A[:392] + H @ A[392:] + b
        ref = AB.to_cam((o / np.linalg.norm(o))[None], ray[None])[0]
        g = np.asarray(r["gaze"], np.float64)
        ang = np.degrees(np.arccos(np.clip(ref @ g / np.linalg.norm(ref) / np.linalg.norm(g), -1, 1)))
        worst = max(worst, float(ang))
    print({"rows": len(res), "valid": n_valid, "max_deg": worst})
    assert n_valid >= 30
    assert worst <= 1e-3, worst


def test_ridge_switch_is_off_by_default():
    cfg = (APP / "dpv_config.h").read_text()
    assert "#define DPV_GAZE_RIDGE 0" in cfg and "#ifndef DPV_GAZE_RIDGE" in cfg
