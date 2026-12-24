#!/usr/bin/env python3
"""End-to-end check of the device front end: quantised detector + quantised landmark model against
float detector + float landmark model on full held-out frames (largest face, detector ROI as on the WE2),
plus the two half-quantised mixes so each model's share is visible.

Measures, per subset (LBW day, 100-Driver day, 100-Driver night), in face-normalised units:
  * eye contour + iris points: mean and p95 distance in % of the inter-ocular distance (IOD, points 33-263);
  * iris centre in its eye, per axis (the 2.7 % gate's measure: every eye and axis value pooled), p95;
  * eye aspect ratio (gaze-deploy dms/eyes.py points): absolute change p95, relative change p95 and max.
Then "same faces" on unfiltered held-out frames (frames build_crops.py did NOT keep, so faces the float
pipeline rejects are included): count of frames where the face count differs, with the scores of every
extra or missing detection and the float landmark model's presence on extra ROIs. Then, for the
architect, how often each detector finds a face on frames rotated by 90, 180 and 270 degrees.

    e2e_check.py --det firmware/we2/models/face_detector_dp_a16w8.tflite \
                 --mesh firmware/we2/models/face_landmarks_v2_dp_a16w8.tflite --out e2e.json
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import mpfront as F  # noqa: E402
from build_crops import D100, D100_INDEX, LBW, load_rgb  # noqa: E402


def pipe(rgb, det, mesh):
    faces, _ = F.detect(rgb, det)
    if not faces:
        return None
    f = max(faces, key=lambda f: (f[1][2] - f[1][0]) * (f[1][3] - f[1][1]))
    return F.landmarks(rgb, f[3], mesh)[2]


def face_metrics(A: list, B: list) -> dict:
    """A, B: lists of 478x2 landmark arrays in image pixels (reference, test)."""
    if not A:
        return {"n_frames": 0}
    A, B = np.array(A), np.array(B)
    iod = np.linalg.norm(A[:, 33] - A[:, 263], axis=1)
    d = np.linalg.norm(B[:, C.EYE_IRIS] - A[:, C.EYE_IRIS], axis=-1) / iod[:, None] * 100
    ri = np.abs(C.rel_iris(B) - C.rel_iris(A)).reshape(-1) * 100
    ri_frame_max = np.abs(C.rel_iris(B) - C.rel_iris(A)).reshape(len(A), -1).max(1) * 100
    ea, eb = C.ear(A), C.ear(B)
    eabs = np.abs(eb - ea)
    erel = eabs / np.maximum(ea, 1e-6) * 100
    return {"n_frames": int(len(A)), "eye_iris_mean_pct_iod": float(d.mean()), "eye_iris_p95_pct_iod": float(np.percentile(d, 95)),
            "iris_in_eye_p95_pct_pooled": float(np.percentile(ri, 95)), "iris_in_eye_mean_pct": float(ri.mean()),
            "iris_in_eye_p95_pct_frame_max": float(np.percentile(ri_frame_max, 95)),
            "ear_abs_p95": float(np.percentile(eabs, 95)), "ear_rel_p95_pct": float(np.percentile(erel, 95)),
            "ear_rel_max_pct": float(erel.max())}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--det", type=Path, required=True)
    ap.add_argument("--mesh", type=Path, required=True)
    ap.add_argument("--n", type=int, default=552, help="held-out frames for the end-to-end part")
    ap.add_argument("--n-unfiltered", type=int, default=400)
    ap.add_argument("--n-rot", type=int, default=120)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    dbytes, lbytes = F.task_models()
    FD, FM = F.TFLiteRunner(dbytes, "det"), F.TFLiteRunner(lbytes, "mesh")
    QD, QM = F.TFLiteRunner(a.det, "det"), F.TFLiteRunner(a.mesh, "mesh")
    z = np.load(C.WORK / "data" / "crops_heldout.npz")
    rng = np.random.default_rng(11)
    idx = rng.permutation(len(z["path"]))[: a.n]
    nrng = np.random.default_rng(5)

    class NoisyDet(F.TFLiteRunner):
        """Float detector fed its input plus uniform +-0.5 grey-level noise: how much the float front end itself moves."""

        def __call__(self, x):
            return super().__call__(x + nrng.uniform(-0.5, 0.5, x.shape).astype(np.float32))
    ND = NoisyDet(dbytes, "det")
    combos = {"qdet_qmesh": (QD, QM), "fdet_qmesh": (FD, QM), "qdet_fmesh": (QD, FM), "float_det_input_noise_fmesh": (ND, FM)}
    acc = {c: {k: ([], []) for k in ("lbw", "d100_day", "d100_night")} for c in combos}
    lost = {c: 0 for c in combos}
    for i in idx:
        rgb = load_rgb(str(z["path"][i]), str(z["src"][i]))
        a0 = pipe(rgb, FD, FM)
        if a0 is None:
            continue
        px = np.array([rgb.shape[1], rgb.shape[0]])
        k = "lbw" if z["src"][i] == "lbw" else f"d100_{z['tod'][i]}"
        for c, (d, m) in combos.items():
            b = pipe(rgb, d, m)
            if b is None:
                lost[c] += 1
                continue
            acc[c][k][0].append(a0[:, :2] * px)
            acc[c][k][1].append(b[:, :2] * px)
    out = {"det": str(a.det), "mesh": str(a.mesh), "det_sha256": C.sha256(a.det), "mesh_sha256": C.sha256(a.mesh), "e2e": {}}
    for c in combos:
        res = {k: face_metrics(*v) for k, v in acc[c].items()}
        res["all"] = face_metrics(sum((v[0] for v in acc[c].values()), []), sum((v[1] for v in acc[c].values()), []))
        res["faces_lost_vs_float"] = lost[c]
        out["e2e"][c] = res
        for k, r in res.items():
            if isinstance(r, dict) and r.get("n_frames"):
                print("e2e", c, k, {q: round(v, 2) for q, v in r.items()}, flush=True)
    # same faces on unfiltered held-out frames
    kept = set(map(str, z["path"]))
    zi = np.load(D100_INDEX)
    pn = np.array([int(p[1:]) for p in zi["person"]])
    cand = np.flatnonzero((pn >= 71) & np.isin(zi["cam"], ["Cam1", "Cam2", "Cam4"]))
    pool = [("d100", str(D100 / zi["path"][i])) for i in rng.permutation(cand)[: 4 * a.n_unfiltered]]
    lbw = sorted(p for s in LBW.iterdir() if s.name.split("_")[0] in {f"Subject{k}" for k in range(21, 29)} for p in (s / "face_ims").glob("*_face.png"))
    pool_l = [("lbw", str(lbw[j])) for j in rng.permutation(len(lbw))[: 2 * a.n_unfiltered]]
    unf = {}
    for name, items, want in (("d100", pool, a.n_unfiltered), ("lbw", pool_l, a.n_unfiltered // 2)):
        r = {"frames": 0, "count_diff": 0, "float_none_quant_face": 0, "float_face_quant_none": 0, "diffs": []}
        for src, path in items:
            if r["frames"] >= want:
                break
            if path in kept:
                continue
            rgb = load_rgb(path, src)
            if rgb is None:
                continue
            r["frames"] += 1
            fa, _ = F.detect(rgb, FD)
            fb, _ = F.detect(rgb, QD)
            r["float_none_quant_face"] += int(not fa and bool(fb))
            r["float_face_quant_none"] += int(bool(fa) and not fb)
            if len(fa) != len(fb):
                r["count_diff"] += 1
                r["diffs"].append({"path": path, "float_scores": [round(f[0], 4) for f in fa], "quant_scores": [round(f[0], 4) for f in fb],
                                   "float_mesh_presence_on_quant_rois": [round(F.landmarks(rgb, f[3], FM)[3], 4) for f in fb]})
        unf[name] = r
        print("unfiltered", name, {k: v for k, v in r.items() if k != "diffs"}, flush=True)
        for d in r["diffs"]:
            print("   ", d, flush=True)
    out["unfiltered_same_faces"] = unf
    rot = {k: {"frames": 0, "float_faces": 0, "quant_faces": 0, "disagree": 0} for k in (1, 2, 3)}
    for i in idx[: a.n_rot]:
        rgb = load_rgb(str(z["path"][i]), str(z["src"][i]))
        for k in (1, 2, 3):
            r = np.ascontiguousarray(np.rot90(rgb, k))
            fa, _ = F.detect(r, FD)
            fb, _ = F.detect(r, QD)
            rot[k]["frames"] += 1
            rot[k]["float_faces"] += int(bool(fa))
            rot[k]["quant_faces"] += int(bool(fb))
            rot[k]["disagree"] += int(bool(fa) != bool(fb))
    out["rotated_frames"] = {str(k * 90): v for k, v in rot.items()}
    print("rotated", out["rotated_frames"], flush=True)
    C.write_json(a.out, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
