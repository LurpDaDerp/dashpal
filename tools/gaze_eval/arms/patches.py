"""A4 preparation: normalised grey eye patches (PROTOCOL 10.4) cut from the device-scale frame of float-cache images.

Normalisation (the standard gaze data normalisation, Zhang et al. 2018 "Revisiting data normalization for appearance-based gaze
estimation"), per eye:
  - eye centre p (camera frame, mm): midpoint of that eye's corners (33/133 right, 263/362 left) in device pixels, back-projected at
    the depth Z = f_dev * 90 mm / IOD_px (PROTOCOL 4's outer-corner span; no other depth is available on the device);
  - virtual camera aimed at p: z = unit(p); roll cancelled with the geometric head rotation (device formula, head_R_cam =
    Rn(ray)^T H with H from the face matrix): y = unit(z x x_head), x = y x z, R_n = [x; y; z];
  - fixed distance D_N mm and virtual focal F_N px: scale S = diag(1, 1, D_N / |p|); homography W = C_n S R_n K_dev^-1, with
    C_n = [[F_N, 0, 30], [0, F_N, 18], [0, 0, 1]] for a 60 x 36 patch (PROTOCOL 10.4 / ADDENDUM_2 A4: 36 x 60);
  - the label in the virtual camera: g_n = R_n g_cam (the scale does not rotate); a prediction comes back as g_cam = R_n^T g_n.
Constants (design choice, to be recorded in PROTOCOL 10.4 by dashpal-impl before any training): D_N = 600 mm and
F_N = D_N * IOD_REF / 90 mm with IOD_REF = 91 px, the median device-scale outer-corner distance of the LBW validation renders
(results/m1/baseline_dev.json device_diagnostics.iod_px_median = 91.0): at the protocol near-mount scale the patch neither up- nor
down-samples, an eye (about 30 mm corner to corner) spans about 30 of the 60 columns, and at the far end (IOD 45-60 px) the
up-sampling stays at 1.5-2x.

Usage (CPU): PYTHONPATH=$WT $WT/.venv-models/bin/python -B -m tools.gaze_eval.arms.patches --set lbw --subject 10 [--stride 5]
Writes build_models/gaze/arms/patches/<set>/<subject>.npz: patches (n, 2, 36, 60) uint8 (right, left), R_n (n, 2, 3, 3),
g_n (n, 2, 3), row_index, subject, label. Label of anything scored from them: "host float" (float landmarks, device-scale image).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from tools.gaze_eval import geometry as G
from tools.gaze_eval.a1_ceiling import ray_rotation, unit
from tools.gaze_eval.arms import data as D

PATCH_W, PATCH_H = 60, 36
D_N = 600.0
IOD_REF = 91.0
F_N = D_N * IOD_REF / G.EYE_SPAN_MM
EYES = ((33, 133), (263, 362))
OUT = D.WT / "build_models/gaze/arms/patches"


def normalisers(px_dev, K_dev, head_R_cam, f_dev=G.DEV_F):
    """px_dev (478, 2) OpenCV device pixels, K_dev (fx, fy, cx, cy), head_R_cam (3, 3) -> (W (2, 3, 3), R_n (2, 3, 3))."""
    fx, fy, cx, cy = (float(v) for v in K_dev)
    Kd = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    iod = float(np.linalg.norm(px_dev[33] - px_dev[263]))
    Z = f_dev * G.EYE_SPAN_MM / iod
    Cn = np.array([[F_N, 0, PATCH_W / 2], [0, F_N, PATCH_H / 2], [0, 0, 1.0]])
    Ws, Rs = [], []
    for a, b in EYES:
        c = 0.5 * (px_dev[a] + px_dev[b])
        p = Z * np.array([(c[0] - cx) / fx, (c[1] - cy) / fy, 1.0])
        z = unit(p)
        y = unit(np.cross(z, head_R_cam[:, 0]))
        x = np.cross(y, z)
        Rn = np.stack([x, y, z])
        S = np.diag([1.0, 1.0, D_N / np.linalg.norm(p)])
        Ws.append(Cn @ S @ Rn @ np.linalg.inv(Kd))
        Rs.append(Rn)
    return np.stack(Ws), np.stack(Rs)


def cut(gray, W):
    return np.stack([cv2.warpPerspective(gray, w, (PATCH_W, PATCH_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                     for w in W])


def run_subject(set_name, subject, stride=1):
    from tools.gaze_eval import adapters as A
    from tools.gaze_eval import devpath as DP
    d = A.load(set_name, [subject])
    rows = np.arange(0, len(d["subject"]), stride)
    jobs, _ = DP.plan_rows(d, rows)
    rec_rows = d["row_index"][rows]
    # face matrix of the same rows (float record), for the device head formula
    import sys
    sys.path.insert(0, str(D.WT / "tools/models/gaze"))
    from gdref import records as R
    rec, _ = R.load_record(A.REC / f"{A.RECORD[set_name]}.npz", ["matrix", "subject"], roles=("open", "tune", "train"))
    pos = {int(r): i for i, r in enumerate(rec["row_index"])}
    out = dict(patches=[], R_n=[], g_n=[], row_index=[], label=[])
    for i, job in zip(rows, jobs):
        if job["lm_dev"] is None or job["skip"]:
            continue
        M = rec["matrix"][pos[int(d["row_index"][i])]][None]
        H = D.head_ray_from_matrix(M)[0]
        if not np.isfinite(H).all() or not np.isfinite(d["label"][i]).all():
            continue
        sim = G.Similarity(*job["sim"])
        Kd = sim.device_K(job["K"])
        frame = G.render(A.read_src(set_name, job["src"]), job["K"], job["dist"], sim)
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        px = job["lm_dev"][:, :2].astype(np.float64) * [G.DEV_W, G.DEV_H] - 0.5       # mpgraph -> OpenCV pixel convention
        mid = 0.5 * (px[33] + px[263])
        ray = unit(np.array([(mid[0] - Kd[2]) / Kd[0], (mid[1] - Kd[3]) / Kd[1], 1.0]))
        head_R_cam = ray_rotation(ray).T @ H
        W, Rn = normalisers(px, Kd, head_R_cam)
        out["patches"].append(cut(gray, W))
        out["R_n"].append(Rn)
        out["g_n"].append(Rn @ d["label"][i])
        out["row_index"].append(int(d["row_index"][i]))
        out["label"].append(d["label"][i])
    res = {k: np.asarray(v) for k, v in out.items()}
    res["patches"] = res["patches"].astype(np.uint8)
    path = OUT / set_name / f"{subject}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, subject=np.full(len(res["row_index"]), subject), rows_considered=len(rec_rows),
                        D_N=D_N, F_N=F_N, **res)
    return path, res


IMAGE_SETS = ("lbw", "mpiifacegaze", "sjtugaze", "columbia")   # sets with images on disk and a harness adapter


def _job(args):
    import os
    os.environ["OMP_NUM_THREADS"] = "1"
    cv2.setNumThreads(1)
    s, sub = args
    path = OUT / s / f"{sub}.npz"
    if path.exists():
        return str(path), -1
    p, res = run_subject(s, sub)
    return str(p), len(res["row_index"])


def cut_all(procs=8, sets=IMAGE_SETS):
    """Patches for every training-pool subject of the image sets (never a sealed one: adapters refuse them)."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    from tools.gaze_eval import load_protocol
    p = load_protocol()
    jobs = [(s, sub) for s in sets for sub in p["sets"][s]["subjects"]["train_pool"]]
    with ProcessPoolExecutor(procs, mp_context=get_context("spawn")) as ex:
        for path, n in ex.map(_job, jobs):
            print(path, n, flush=True)


def load_for_pool(d):
    """Patches and R_n aligned to the pooled rows: (patches (N, 2, 36, 60) uint8, R_n (N, 2, 3, 3) float32, has (N,) bool)."""
    n = len(d["F"])
    P = np.zeros((n, 2, PATCH_H, PATCH_W), np.uint8)
    Rn = np.tile(np.eye(3, dtype=np.float32), (n, 2, 1, 1))
    has = np.zeros(n, bool)
    for s in IMAGE_SETS:
        m = np.flatnonzero(d["set"] == s)
        pos = {(str(sub), int(r)): i for i, sub, r in zip(m, d["subject"][m], d["row_index"][m])}
        for f in sorted((OUT / s).glob("*.npz")):
            z = np.load(f)
            zp, zr = z["patches"], z["R_n"]          # decompress once per file (npz members re-read on every access)
            ii = np.array([pos.get((str(sub), int(r)), -1) for sub, r in zip(z["subject"], z["row_index"])], int)
            ok = ii >= 0
            if len(ii):
                P[ii[ok]], Rn[ii[ok]], has[ii[ok]] = zp[ok], zr[ok], True
    return P, Rn, has


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--set")
    ap.add_argument("--subject")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args(argv)
    if a.all:
        cut_all(a.procs)
        return
    path, res = run_subject(a.set, a.subject, a.stride)
    print(path, res["patches"].shape)


if __name__ == "__main__":
    main()
