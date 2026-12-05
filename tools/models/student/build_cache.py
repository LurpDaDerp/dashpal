#!/usr/bin/env python3
"""Distillation cache for the landmark students (R192 / P192): device-path crops and float-teacher targets.

Data plan (PROTOCOL 13.1; sets, subjects and licences in sources.py):
  * images: train_fit subjects of LBW, MPIIFaceGaze, SJTUgaze, Columbia, Gaze4HRI, RGBDGaze and the 100-Driver tune persons;
    never a sealed subject, never a section 2 validation (= gate-set) subject; rows need a float-cache face (the face box of
    the render). At most --per-subject rows per subject, evenly spaced.
  * two samples per row, both through the device front end (frontend.py: detector on every frame, its ROI on a hit, the
    tracking ROI on a miss; mpg_warp crop):
      A  protocol scale (PROTOCOL 4; 100-Driver without intrinsics: native view at 640 px wide), no augmentation;
      B  augmented: outer-corner IOD uniform in [40, 120] px (the brief's range), face centre offset uniform in
         +-160 x +-100 px before the minimal in-frame shift, in-plane roll uniform in +-15 deg (design choice: the head roll
         and mount roll a dash mount sees), and with probability 0.25 the tracking ROI instead of the detector's (the firmware
         uses it on detector misses; built from the float-cache landmarks mapped into the frame).
    Mount spread (PROTOCOL 8 cells: camera yaw -30..30, pitch -20..20 seen from the head) cannot be synthesised from a still:
    each sample stores the teacher's measured head yaw / pitch and the trainer re-weights over those cells.
  * targets: the float teacher (models/face_landmarks_detector.tflite widened to fp32) on the 256 px crop of the SAME ROI:
    all its outputs (Identity 478 x 3, Identity_1 presence logit, Identity_2), the landmarks also in student tensor units
    (x 192 / 256: the crop maps the ROI corners onto the tensor corners, so the scale is exact), plus the measurement stage's
    EAR, lid separation and head rotation of the teacher landmarks (for the gate monitors).
  * detector: the float BlazeFace of face_landmarker.task (25x faster on host than the shipped a16w8 graph; ROIs differ by about
    1 px). The gate evaluation uses the shipped detector.

    PYTHONPATH=$WT .venv/bin/python -B tools/models/student/build_cache.py --out build_models/student/cache --procs 6

Output: <out>/<set>/<subject>.npz and <out>/manifest.json (counts, subjects, licences, the exclusion check). Host only.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(WT))

PX_STUDENT = 192
IOD_RANGE = (40.0, 120.0)
OFFSET = (160.0, 100.0)
ROLL_DEG = 15.0
P_TRACK = 0.25
SEED = 20261205
BYTES_PER_SAMPLE = PX_STUDENT * PX_STUDENT * 3 + 478 * 3 * 4 * 2 + 512
FIELDS = ("crop", "lm_t", "lm_t192", "logit_t", "id2_t", "roi", "roi_src", "kind", "iod_px", "roll", "head_ypr_t", "head_R_t",
          "ear_t", "lid_t", "lm_dev_t", "K_dev", "src", "row")

_W = {}


def _init(work: str):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import cv2
    cv2.setNumThreads(1)
    import frontend as F
    det = Path(work) / "face_detector_float.tflite"
    if not det.exists():
        tmp = det.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_bytes(zipfile.ZipFile(WT / "models/face_landmarker.task").read("face_detector.tflite"))
        os.replace(tmp, det)
    _W.update(F=F, det=F.Detector(det), teacher=F.Mesh(Path(work) / "teacher_f32.tflite"))


def _sample(img, row, kind, rng, F):
    from tools.gaze_eval import geometry as G
    if kind == "A":
        iod, off, roll = None, (0.0, 0.0), 0.0
    else:
        iod = float(rng.uniform(*IOD_RANGE))
        off = (float(rng.uniform(-OFFSET[0], OFFSET[0])), float(rng.uniform(-OFFSET[1], OFFSET[1])))
        roll = float(rng.uniform(-ROLL_DEG, ROLL_DEG))
    plan = F.plan_similarity(row, iod, off)
    if plan[0] is None:
        return None
    sim, Kd, K, dist = plan
    lm_dev = G.device_landmarks(row["lm"], int(row["w"]), int(row["h"]), K, dist, sim)
    c = 0.5 * (lm_dev[:, :2].min(0) + lm_dev[:, :2].max(0)) * [G.DEV_W, G.DEV_H] - 0.5
    frame = F.device_frame(img, K, dist, sim, roll, centre=c)
    if roll:      # the float-cache landmarks follow the roll (about the same centre, mpgraph pixel = cv pixel + 0.5)
        a = np.radians(-roll)
        p = lm_dev[:, :2] * [G.DEV_W, G.DEV_H] - 0.5 - c
        p = p @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        lm_dev = lm_dev.copy()
        lm_dev[:, :2] = (p + c + 0.5) / [G.DEV_W, G.DEV_H]
    im = F.i420_image(frame)
    roi, _ = F.detect(im, _W["det"])
    src = 0
    if roi is None or (kind == "B" and rng.random() < P_TRACK):
        roi, src = F.track_roi(lm_dev), 1
    lm_t, logit = _W["teacher"].lm(F.crop(im, roi, 256))
    id2 = float(_W["teacher"].last.get("Identity_2", [np.nan])[0])
    lmn, pres = F.decode(lm_t, logit, roi)
    m = F.measure(lmn, Kd)
    px = lmn[:, :2] * [G.DEV_W, G.DEV_H]
    nan3 = np.full(3, np.nan)
    return dict(crop=(F.crop(im, roi, PX_STUDENT) * 255.0 + 0.5).clip(0, 255).astype(np.uint8), lm_t=lm_t,
                lm_t192=lm_t * (PX_STUDENT / 256.0), logit_t=np.float32(logit), id2_t=np.float32(id2),
                roi=np.array(roi, np.float32), roi_src=np.int8(src), kind=np.int8(kind == "B"),
                iod_px=np.float32(np.linalg.norm(px[33] - px[263])), roll=np.float32(roll),
                head_ypr_t=(m["head_ypr"] if m else nan3).astype(np.float32),
                head_R_t=(m["head_R"] if m else np.full((3, 3), np.nan)).astype(np.float32),
                ear_t=(m["ear"] if m else np.full(2, np.nan)).astype(np.float32),
                lid_t=(m["lid_sep"] if m else np.full(2, np.nan)).astype(np.float32),
                lm_dev_t=lmn.astype(np.float32), K_dev=np.asarray(Kd, np.float32))


def _job(job):
    """One subject: job = dict(set, subject, rows (dict of row arrays), out, seed)."""
    import sources as S
    F = _W["F"]
    t0 = time.time()
    d = job["rows"]
    rng = np.random.default_rng(job["seed"])
    acc = {k: [] for k in FIELDS}
    fails = {"read": 0, "place": 0}
    for i in range(len(d["src"])):
        row = {k: d[k][i] for k in ("K", "dist", "w", "h", "lm")}
        try:
            img = S.read_image(job["set"], str(d["src"][i]))
        except Exception:      # noqa: BLE001  unreadable frame: counted, skipped
            fails["read"] += 1
            continue
        for kind in ("A", "B"):
            r = _sample(img, row, kind, rng, F)
            if r is None:
                fails["place"] += 1
                continue
            r["src"], r["row"] = str(d["src"][i]), int(d["index"][i])
            for k in FIELDS:
                acc[k].append(r[k])
    out = Path(job["out"]) / job["set"]
    out.mkdir(parents=True, exist_ok=True)
    n = len(acc["crop"])
    if n:
        arr = {k: np.stack(v) if k not in ("src",) else np.array(v) for k, v in acc.items()}
        arr["set"] = np.full(n, job["set"])
        arr["subject"] = np.full(n, job["subject"])
        tmp = out / f"{job['subject']}.tmp.npz"
        np.savez(tmp, **arr)
        os.replace(tmp, out / f"{job['subject']}.npz")
    return dict(set=job["set"], subject=job["subject"], rows=len(d["src"]), samples=n, fails=fails, s=round(time.time() - t0, 1))


def plan_jobs(sets, per_subject, out, only_subjects=None):
    import sources as S
    jobs = []
    for s in sets:
        subs = S.distill_subjects(s)
        if only_subjects:
            subs = subs[:only_subjects]
        d = S.rows(s, subs)
        ok = np.isfinite(d["lm"][:, :, :2]).all(axis=(1, 2))
        S.assert_clean(d["set"], d["subject"])
        for j, sub in enumerate(subs):
            idx = np.flatnonzero((d["subject"] == sub) & ok)
            if not len(idx):
                continue
            sel = idx[S.subsample({"subject": d["subject"][idx]}, per_subject, SEED + j)]
            sel = sel[np.argsort(d["src"][sel], kind="stable")]       # video frames in file order
            rows = {k: d[k][sel] for k in ("src", "K", "dist", "w", "h", "lm")}
            rows["index"] = sel
            jobs.append(dict(set=s, subject=sub, rows=rows, out=str(out), seed=SEED + 7919 * len(jobs)))
    return jobs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(WT / "build_models/student/cache"))
    ap.add_argument("--work", default=str(WT / "build_models/student/work"))
    ap.add_argument("--sets", nargs="*", default=None)
    ap.add_argument("--per-subject", type=int, default=200)
    ap.add_argument("--only-subjects", type=int, default=0, help="first N subjects per set (smoke runs)")
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--min-free-gb", type=float, default=50.0)
    a = ap.parse_args()
    import sources as S
    import graph
    out = Path(a.out).resolve()
    if any(str(out).startswith(str(p)) for p in (WT / "tools", WT / "tests", WT / "firmware", WT / "docs", WT / "models")):
        raise SystemExit("the cache must not go inside a git-tracked path")
    graph.teacher_f32(Path(a.work))
    sets = a.sets or list(S.DISTILL_SETS)
    jobs = plan_jobs(sets, a.per_subject, out, a.only_subjects or None)
    n_rows = sum(len(j["rows"]["src"]) for j in jobs)
    need = 2 * n_rows * BYTES_PER_SAMPLE
    free = shutil.disk_usage(out.parent if out.parent.exists() else WT).free
    print(f"{len(jobs)} subjects, {n_rows} rows, about {need / 1e9:.1f} GB; free {free / 1e9:.0f} GB", flush=True)
    if free - need < a.min_free_gb * 1e9:
        raise SystemExit("not enough disk space")
    out.mkdir(parents=True, exist_ok=True)
    res = []
    with ProcessPoolExecutor(a.procs, mp_context=get_context("spawn"), initializer=_init, initargs=(a.work,)) as ex:
        for r in ex.map(_job, jobs):
            res.append(r)
            print(r, flush=True)
    counts = {}
    for r in res:
        c = counts.setdefault(r["set"], {"subjects": 0, "rows": 0, "samples": 0, "read_fail": 0, "place_fail": 0})
        c["subjects"] += 1
        c["rows"] += r["rows"]
        c["samples"] += r["samples"]
        c["read_fail"] += r["fails"]["read"]
        c["place_fail"] += r["fails"]["place"]
    man = {"sets": counts, "licences": {s: S.LICENCE[s] for s in counts}, "not_used": S.NOT_USED,
           "subjects": {s: sorted({r["subject"] for r in res if r["set"] == s}) for s in counts},
           "per_subject": a.per_subject, "seed": SEED, "iod_range_px": IOD_RANGE, "offset_px": OFFSET, "roll_deg": ROLL_DEG,
           "p_track_roi": P_TRACK, "student_px": PX_STUDENT, "teacher": "models/face_landmarks_detector.tflite (fp32)",
           "bytes": sum(f.stat().st_size for f in out.rglob("*.npz")),
           "exclusion_check": "sources.assert_clean: no sealed subject (splits.json), no section 2 validation / gate subject"}
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(counts), man["bytes"] / 1e9, "GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
