#!/usr/bin/env python3
"""Tracking ROI versus detector ROI, float models, real video sequences (read-only datasets).

For each sequence the landmark model runs twice per frame:
  D  detector ROI on every frame (what gaze-deploy validated: VIDEO mode with num_faces=2, note F);
  T  MediaPipe tracking ROI: the ROI of frame t comes from the landmarks of frame t-1 (box of the 478
     points, rotation 33->263, square_long, x1.5); the detector runs only on the first frame, and,
     for the refresh variants, again every k frames (its ROI replaces the tracked one).
The eye contour + iris landmarks of T are compared with those of D on the same frame, in
face-normalised units (% of the inter-ocular distance |p33 - p263| of D), and the iris position in
its eye (iris centre minus eye-corner midpoint, % of eye width, what the gaze model sees).
Differences are reported against the number of frames since the last detector run, to see drift.

Sequences: Look Both Ways held-out subjects 21-28 (face_ims, every 3rd frame of the drive video) and
100-Driver held-out persons P071-P100, Day and Night (near-infrared), runs of a clip with a constant
frame-number step of 1 to 4 (the step is the clip's most common one),
frames resized to 640 px wide. Frame spacing is 3 source frames (about 0.1 s at 30 fps), coarser
than the 15 fps target, so motion between frames is larger than on the device.

    track_check.py --out build_models_probe/t1/track_check.json
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import mpfront as F  # noqa: E402
from build_crops import LBW, D100, D100_INDEX, load_rgb  # noqa: E402

EYE = C.EYE_R + C.EYE_L + C.IRIS


def lbw_sequences(n_seq: int, length: int, rng) -> list:
    out = []
    sess = sorted(p for p in LBW.iterdir() if int(p.name[7:9]) >= 21)
    for s in rng.permutation(len(sess))[:n_seq]:
        fr = sorted((sess[s] / "face_ims").glob("*_face.png"))
        ids = np.array([int(f.name[:8]) for f in fr])
        # a run of `length` frames with constant gap 3
        ok = np.flatnonzero(np.convolve((np.diff(ids) == 3).astype(int), np.ones(length - 1, int), "valid") == length - 1)
        if len(ok) == 0:
            continue
        st = int(rng.choice(ok))
        out.append(("lbw", "day", [str(f) for f in fr[st: st + length]]))
    return out


def d100_sequences(tod: str, n_seq: int, length: int, rng) -> list:
    z = np.load(D100_INDEX)
    pn = np.array([int(p[1:]) for p in z["person"]])
    keep = (z["tod"] == ("Day" if tod == "day" else "Night")) & np.isin(z["cam"], ["Cam1", "Cam2", "Cam4"]) & (pn >= 71)
    clips = np.unique(z["clip"][keep])
    out = []
    for c in rng.permutation(clips):
        if len(out) >= n_seq:
            break
        idx = np.flatnonzero(z["clip"] == c)
        idx = idx[np.argsort(z["num"][idx])]
        nums = z["num"][idx]
        dif = np.diff(nums)
        if len(dif) < length:
            continue
        gap = int(np.bincount(np.clip(dif, 0, 100)).argmax())
        if gap < 1 or gap > 4:
            continue
        ok = np.flatnonzero(np.convolve((dif == gap).astype(int), np.ones(length - 1, int), "valid") == length - 1)
        if len(ok) == 0:
            continue
        st = int(rng.choice(ok))
        out.append(("d100", tod, [str(D100 / z["path"][i]) for i in idx[st: st + length]]))
    return out


def run_seq(frames, det, mesh, refresh_list):
    imgs = [load_rgb(p, "d100" if "100driver" in p else "lbw") for p in frames]
    H, W = imgs[0].shape[:2]
    D = []
    for im in imgs:
        faces, _ = F.detect(im, det)
        if not faces:
            D.append(None)
            continue
        f = max(faces, key=lambda f: (f[1][2] - f[1][0]) * (f[1][3] - f[1][1]))
        _, lt, lm, pr = F.landmarks(im, f[3], mesh)
        D.append((f[3], lm, pr))
    res = {}
    for k in refresh_list:
        T, since, roi = [], [], None
        last_det = -10 ** 9
        for t, im in enumerate(imgs):
            if roi is None or (k and t - last_det >= k):
                if D[t] is None:
                    T.append(None); since.append(-1); roi = None
                    continue
                roi = D[t][0]
                last_det = t
            _, lt, lm, pr = F.landmarks(im, roi, mesh)
            if pr < 0.5:
                T.append(None); since.append(-1); roi = None
                continue
            T.append(lm); since.append(t - last_det)
            roi = F.track_roi(lm, W, H)
        res[k] = (T, since)
    return D, res, (W, H)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-seq", type=int, default=12, help="sequences per source (lbw, d100 day, d100 night)")
    ap.add_argument("--length", type=int, default=40)
    ap.add_argument("--out", type=Path, default=C.WORK / "track_check.json")
    a = ap.parse_args()
    rng = np.random.default_rng(11)
    dbytes, lbytes = F.task_models()
    det, mesh = F.TFLiteRunner(dbytes, "det"), F.TFLiteRunner(lbytes, "mesh")
    seqs = lbw_sequences(a.n_seq, a.length, rng) + d100_sequences("day", a.n_seq, a.length, rng) + d100_sequences("night", a.n_seq, a.length, rng)
    refresh = [0, 5, 10, 15]          # 0 = never re-detect (pure tracking)
    rows = []   # (source, tod, k, since, eye_diff_iod_mean, eye_diff_iod_max, iris_rel_diff, track_lost)
    for si, (src, tod, frames) in enumerate(seqs):
        D, res, (W, H) = run_seq(frames, det, mesh, refresh)
        for k, (T, since) in res.items():
            for t in range(len(frames)):
                if D[t] is None or T[t] is None:
                    rows.append((src, tod, k, -1, np.nan, np.nan, np.nan, int(T[t] is None), np.full(4, np.nan)))
                    continue
                ld, lt = D[t][1], T[t]
                px = np.array([W, H])
                iod = np.linalg.norm((ld[33, :2] - ld[263, :2]) * px)
                d = np.linalg.norm((lt[EYE, :2] - ld[EYE, :2]) * px, axis=1) / iod * 100
                ri = np.abs(C.rel_iris((lt[None, :, :2] * px)) - C.rel_iris((ld[None, :, :2] * px)))[0] * 100
                rows.append((src, tod, k, since[t], float(d.mean()), float(d.max()), float(ri.max()), 0, ri.reshape(-1)))
        print("seq", si, src, tod, len(frames), flush=True)
    out = {"sequences": [(s, t, len(f), f[0]) for s, t, f in seqs], "refresh_frames": refresh, "length": a.length}
    arr = np.array([(r[2], r[3], r[4], r[5], r[6], r[7]) for r in rows], dtype=float)
    src = np.array([r[0] + "_" + r[1] for r in rows])
    ri4 = np.array([r[8] for r in rows], dtype=float)     # every eye and axis value: the 2.7 % gate's pooled measure
    summ = {}
    for k in refresh:
        for grp in ["all", "lbw_day", "d100_day", "d100_night"]:
            sel = (arr[:, 0] == k) & ((src == grp) if grp != "all" else True)
            ok = sel & (arr[:, 1] > 0)          # tracked frames only (since >= 1)
            if not ok.any():
                continue
            e = arr[ok]
            pooled = ri4[ok].reshape(-1)
            by = {}
            for s in sorted(set(e[:, 1].astype(int))):
                ee = e[e[:, 1] == s]
                by[int(s)] = {"n": int(len(ee)), "eye_mean_pct_iod": float(np.mean(ee[:, 2])), "eye_p95_pct_iod": float(np.percentile(ee[:, 2], 95)),
                              "iris_rel_p95_pct": float(np.percentile(ee[:, 4], 95))}
            summ[f"k{k}_{grp}"] = {"tracked_frames": int(ok.sum()), "lost_frames": int(arr[sel, 5].sum()),
                                   "eye_mean_pct_iod": float(e[:, 2].mean()), "eye_p95_pct_iod": float(np.percentile(e[:, 2], 95)),
                                   "eye_point_max_pct_iod_p95": float(np.percentile(e[:, 3], 95)),
                                   "iris_rel_mean_pct": float(e[:, 4].mean()), "iris_rel_p95_pct": float(np.percentile(e[:, 4], 95)),
                                   "iris_rel_p95_pct_note": "iris_rel_* = largest of the 4 values (2 eyes x 2 axes) per frame; *_pooled = all values pooled as in the 2.7 % gate",
                                   "iris_rel_mean_pct_pooled": float(pooled.mean()), "iris_rel_p95_pct_pooled": float(np.percentile(pooled, 95)),
                                   "by_frames_since_detection": by}
            print(k, grp, {kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in summ[f"k{k}_{grp}"].items() if kk != "by_frames_since_detection"}, flush=True)
    out["summary"] = summ
    C.write_json(a.out, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
