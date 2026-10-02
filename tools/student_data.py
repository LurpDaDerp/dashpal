#!/usr/bin/env python3
"""Training data for the compact on-device landmark model (the "student" of the MediaPipe mesh).

For every source frame with teacher landmarks (MediaPipe's mesh, mirror-averaged, as the
research extraction stores them) it writes one CONTEXT crop: the tracking ROI's rotated square
(bounding box of the 478 points x 1.5, eye line level - exactly dms.mcu_pipeline.landmarks_to_roi)
enlarged CTX times, resampled to C x C with area anti-aliasing, plus the landmarks in that crop's
pixel coordinates.  The trainer (tools/student_train.py) draws the student's 128-px input from it
with a random shift / scale / rotation, i.e. the tracking-ROI errors the device sees.

Coordinates follow the MediaPipe crop convention used everywhere here: crop coordinate r (pixels)
is the source point  c + R(rot) . ((r / S - 0.5) * extent)  and the pixel with index u is sampled
at r = u.  z is in the same pixel units as x.

    python tools/student_data.py lbw --out /mnt/c/.../dms_student --every 2
    python tools/student_data.py columbia --out ...
    python tools/student_data.py negatives --out ... --count 6000

Writes <name>_crops.npy (uint8 N x C x C x 3, memory-mappable) and <name>_meta.npz.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dms.mcu_pipeline import landmarks_to_roi  # noqa: E402

CTX = 1.75          # context extent in ROI sides
C = 224             # context crop pixels (the ROI itself covers C / CTX = 128 px)
LBW = Path("/home/lurpd/DevelopmentWSL2/Datasets/lbw/train")
LBW_ARCHIVE = Path("/home/lurpd/DevelopmentWSL2/distracted-driving-research/gaze-direct/artifacts/module1/lbw_dense_mesh15_track.npz")
COLUMBIA = Path("/home/lurpd/DevelopmentWSL2/Datasets/columbia_gaze_data_set/Columbia Gaze Data Set")
COLUMBIA_ARCHIVE = Path("/home/lurpd/DevelopmentWSL2/distracted-driving-research/gaze-direct/artifacts/module1/columbia_mesh15.npz")
HELDOUT_LBW = {"Subject03", "Subject07", "Subject11", "Subject15", "Subject19", "Subject23", "Subject27"}


def context_crop(image: np.ndarray, lm_norm: np.ndarray) -> tuple[np.ndarray, np.ndarray, tuple]:
    """(C x C x 3 uint8 crop, 478 x 3 landmarks in crop pixels, roi (cx, cy, side, rot) in source px)."""
    import cv2

    h, w = image.shape[:2]
    roi = landmarks_to_roi(lm_norm, w, h)
    extent = CTX * roi.w
    # area pre-shrink so the final bilinear warp never decimates by more than ~1.25x
    k = min(1.0, 1.25 * C / extent)
    if k < 1.0:
        small = cv2.resize(image, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA)
        kx, ky = small.shape[1] / w, small.shape[0] / h
    else:
        small, kx, ky = image, 1.0, 1.0
    c, s = math.cos(roi.rotation), math.sin(roi.rotation)
    a = extent / C
    # source = centre + R . ((u / C - 0.5) * extent) ;  R = [[c, -s], [s, c]]  (landmark projection's rotation)
    M = np.array([[c * a, -s * a, roi.cx - (c - s) * 0.5 * extent],
                  [s * a, c * a, roi.cy - (s + c) * 0.5 * extent]], dtype=np.float64)
    # into the shrunk image: cv2.resize maps source x to (x + 0.5) * k - 0.5
    M[0] *= kx
    M[1] *= ky
    M[0, 2] += 0.5 * kx - 0.5
    M[1, 2] += 0.5 * ky - 0.5
    crop = cv2.warpAffine(small, M, (C, C), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    p = lm_norm[:, :2] * (w, h) - (roi.cx, roi.cy)
    local = np.stack([c * p[:, 0] + s * p[:, 1], -s * p[:, 0] + c * p[:, 1]], axis=1)
    xy = (local / extent + 0.5) * C
    z = lm_norm[:, 2] * w * C / extent
    return crop, np.concatenate([xy, z[:, None]], axis=1).astype(np.float32), (roi.cx, roi.cy, roi.w, roi.rotation)


# --------------------------------------------------------------------------------- eyes
# The eye model's input (firmware: the same geometry in C): per eye a rotated rectangle centred on
# the midpoint of the eye corners, along the face roll (landmark 33 -> 263), EYE_SCALE eye widths
# wide (the eye width floored at a quarter of the outer-corner distance so a far, foreshortened eye
# keeps a usable crop), half as high, sampled to EYE_OUT; the subject's right eye is mirrored so
# both crops look like a left eye.  Output slot j is LEFT_EYE_IDX[j] (RIGHT_EYE_IDX[j] for the
# right eye: the mirror permutation of the left list).
EYE_SCALE = 2.0
EYE_OUT = (32, 64)          # device eye crop (h, w)
EYE_CTX = 2.0               # the context covers EYE_CTX x the device crop ...
EYE_C = (64, 128)           # ... at the same sampling density
LEFT_EYE_IDX = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466, 473, 474, 475, 476, 477]
RIGHT_EYE_IDX = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246, 468, 471, 470, 469, 472]


def eye_rects(lm_px: np.ndarray) -> list[tuple]:
    """[(cx, cy, w, h, rotation, flip, indices)] for the right then the left eye; lm_px (478, >= 2) in pixels."""
    p = lm_px[:, :2].astype(np.float64)
    iod = float(np.linalg.norm(p[263] - p[33]))
    rot = math.atan2(p[263, 1] - p[33, 1], p[263, 0] - p[33, 0])
    out = []
    for outer, inner, flip, idx in ((33, 133, True, RIGHT_EYE_IDX), (263, 362, False, LEFT_EYE_IDX)):
        c = 0.5 * (p[outer] + p[inner])
        w = EYE_SCALE * max(float(np.linalg.norm(p[outer] - p[inner])), 0.25 * iod)
        out.append((float(c[0]), float(c[1]), w, 0.5 * w, rot, flip, idx))
    return out


def warp_rect(image: np.ndarray, cx, cy, ext_w, ext_h, rot, out_w, out_h):
    """Area-anti-aliased crop of the rotated rectangle (extent ext_w x ext_h px) to out_w x out_h; returns (crop, to_crop) where
    to_crop maps source pixel points (N, 2) to crop coordinates (pixel u sampled at coordinate u, MediaPipe convention)."""
    import cv2

    h, w = image.shape[:2]
    k = min(1.0, 1.25 * max(out_w / ext_w, out_h / ext_h))
    if k < 1.0:
        small = cv2.resize(image, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA)
        kx, ky = small.shape[1] / w, small.shape[0] / h
    else:
        small, kx, ky = image, 1.0, 1.0
    c, s = math.cos(rot), math.sin(rot)
    ax, ay = ext_w / out_w, ext_h / out_h
    M = np.array([[c * ax, -s * ay, cx - 0.5 * (c * ext_w - s * ext_h)],
                  [s * ax, c * ay, cy - 0.5 * (s * ext_w + c * ext_h)]], dtype=np.float64)
    M[0] *= kx
    M[1] *= ky
    M[0, 2] += 0.5 * kx - 0.5
    M[1, 2] += 0.5 * ky - 0.5
    crop = cv2.warpAffine(small, M, (out_w, out_h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    def to_crop(pts):
        d = pts[:, :2] - (cx, cy)
        lx = c * d[:, 0] + s * d[:, 1]
        ly = -s * d[:, 0] + c * d[:, 1]
        return np.stack([(lx / ext_w + 0.5) * out_w, (ly / ext_h + 0.5) * out_h], axis=1)

    return crop, to_crop


def eye_context_crops(image: np.ndarray, lm_norm: np.ndarray):
    """Two (EYE_C, 3) uint8 context crops (right eye mirrored) and their (21, 2) landmarks in crop pixels, plus the eye rects."""
    h, w = image.shape[:2]
    px = lm_norm[:, :2] * (w, h)
    crops, pts, rects = [], [], []
    for (cx, cy, ew, eh, rot, flip, idx) in eye_rects(px):
        crop, to_crop = warp_rect(image, cx, cy, EYE_CTX * ew, EYE_CTX * eh, rot, EYE_C[1], EYE_C[0])
        q = to_crop(px[idx])
        if flip:
            crop = crop[:, ::-1]
            q[:, 0] = (EYE_C[1] - 1) - q[:, 0]
        crops.append(np.ascontiguousarray(crop))
        pts.append(q.astype(np.float32))
        rects.append((cx, cy, ew, eh, rot, float(flip)))
    return crops, pts, rects


def _lbw_eyes_job(args):
    import cv2

    session, fid, lm = args
    img = cv2.imread(str(LBW / session / "face_ims" / f"{fid:08d}_face.png"))
    if img is None:
        return None
    return eye_context_crops(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), lm)


def _columbia_eyes_job(args):
    import cv2

    fname, subject, lm, scale = args
    # the decode the landmarks were extracted at (normalized x * W is a pixel index at THAT resolution)
    img = cv2.imread(str(COLUMBIA / subject / fname), cv2.IMREAD_REDUCED_COLOR_4 if scale == 4 else cv2.IMREAD_COLOR)
    if img is None:
        return None
    return eye_context_crops(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), lm)


def write_eyes(out: Path, name: str, jobs, fn, meta: dict, workers: int) -> None:
    n = len(jobs)
    crops = np.lib.format.open_memmap(out / f"{name}_crops.npy", mode="w+", dtype=np.uint8, shape=(n, 2, EYE_C[0], EYE_C[1], 3))
    pts = np.full((n, 2, 21, 2), np.nan, np.float32)
    rects = np.full((n, 2, 6), np.nan, np.float64)
    ok = np.zeros(n, bool)
    with ProcessPoolExecutor(workers) as ex:
        for i, r in enumerate(ex.map(fn, jobs, chunksize=64)):
            if r is not None:
                crops[i] = np.stack(r[0])
                pts[i] = np.stack(r[1])
                rects[i] = np.asarray(r[2])
                ok[i] = True
            if i % 5000 == 0:
                print(f"{name}: {i}/{n}", flush=True)
    crops.flush()
    np.savez(out / f"{name}_meta.npz", points=pts, rects=rects, ok=ok, ctx=EYE_CTX, size=np.array(EYE_C), scale=EYE_SCALE, **meta)
    print(f"{name}: {ok.sum()} / {n} eye pairs -> {out}")


# --------------------------------------------------------------------------------- sources
def _lbw_job(args):
    import cv2

    session, fid, lm = args
    img = cv2.imread(str(LBW / session / "face_ims" / f"{fid:08d}_face.png"))
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return context_crop(img, lm)


def _columbia_job(args):
    import cv2

    fname, subject, lm, scale = args
    img = cv2.imread(str(COLUMBIA / subject / fname), cv2.IMREAD_REDUCED_COLOR_4 if scale == 4 else cv2.IMREAD_COLOR)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return context_crop(img, lm)


def _negative_job(args):
    import cv2

    path, seed = args
    img = cv2.imread(str(path))
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    rng = np.random.default_rng(seed)
    h, w = img.shape[:2]
    side = rng.uniform(0.25, 0.9) * min(h, w)
    cx, cy = rng.uniform(side / 2, w - side / 2), rng.uniform(side / 2, h - side / 2)
    rot = rng.uniform(-0.3, 0.3)
    # a fake "landmark set": a square of points, only to reuse context_crop's ROI path
    pts = np.array([[cx - side / 3, cy - side / 3], [cx + side / 3, cy + side / 3]] * 239, dtype=np.float64)
    lm = np.zeros((478, 3))
    lm[:, 0] = pts[:, 0] / w
    lm[:, 1] = pts[:, 1] / h
    lm[33, :2] = (cx - side / 4) / w, cy / h
    lm[263, :2] = (cx + side / 4 * math.cos(rot)) / w, (cy + side / 4 * math.sin(rot)) / h
    crop, _, roi = context_crop(img, lm)
    return crop, np.full((478, 3), np.nan, np.float32), roi


def write(out: Path, name: str, jobs, fn, meta: dict, workers: int) -> None:
    n = len(jobs)
    crops = np.lib.format.open_memmap(out / f"{name}_crops.npy", mode="w+", dtype=np.uint8, shape=(n, C, C, 3))
    lms = np.full((n, 478, 3), np.nan, np.float32)
    rois = np.full((n, 4), np.nan, np.float64)
    ok = np.zeros(n, bool)
    with ProcessPoolExecutor(workers) as ex:
        for i, r in enumerate(ex.map(fn, jobs, chunksize=64)):
            if r is not None:
                crops[i], lms[i], rois[i] = r
                ok[i] = True
            if i % 5000 == 0:
                print(f"{name}: {i}/{n}", flush=True)
    crops.flush()
    np.savez(out / f"{name}_meta.npz", landmarks=lms, roi=rois, ok=ok, ctx=CTX, size=C, **meta)
    print(f"{name}: {ok.sum()} / {n} crops -> {out}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", choices=["lbw", "columbia", "negatives", "lbw-eyes", "columbia-eyes"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--every", type=int, default=2, help="LBW: keep every Nth frame of each session")
    ap.add_argument("--count", type=int, default=6000, help="negatives: number of crops")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.source == "lbw-eyes":
        z = np.load(LBW_ARCHIVE)
        keep = np.flatnonzero(z["detected"])
        keep = keep[(z["frame_ids"][keep] // 3) % args.every == 0]
        sessions, fids, subjects = z["session_ids"][keep], z["frame_ids"][keep], z["subject_ids"][keep]
        lm = z["landmarks"][keep].astype(np.float64)
        jobs = [(str(s), int(f), l) for s, f, l in zip(sessions, fids, lm)]
        meta = {"session": sessions, "frame_id": fids, "subject": subjects, "heldout": np.isin(subjects, sorted(HELDOUT_LBW))}
        write_eyes(args.out, "lbw_eyes", jobs, _lbw_eyes_job, meta, args.workers)
    elif args.source == "columbia-eyes":
        z = np.load(COLUMBIA_ARCHIVE)
        keep = np.flatnonzero(z["detected"])
        lm = z["landmarks"][keep].astype(np.float64)
        jobs = [(str(f), str(s), l, int(z["jpeg_decode_scale"])) for f, s, l in zip(z["filenames"][keep], z["subject_ids"][keep], lm)]
        write_eyes(args.out, "columbia_eyes", jobs, _columbia_eyes_job, {"subject": z["subject_ids"][keep]}, args.workers)
    elif args.source == "lbw":
        z = np.load(LBW_ARCHIVE)
        keep = np.flatnonzero(z["detected"])
        keep = keep[(z["frame_ids"][keep] // 3) % args.every == 0]
        sessions, fids, subjects = z["session_ids"][keep], z["frame_ids"][keep], z["subject_ids"][keep]
        lm = z["landmarks"][keep].astype(np.float64)
        jobs = [(str(s), int(f), l) for s, f, l in zip(sessions, fids, lm)]
        meta = {"session": sessions, "frame_id": fids, "subject": subjects, "gaze": z["gaze_camera"][keep],
                "protocol_row": z["protocol_row"][keep], "landmarks_norm": lm.astype(np.float32),
                "heldout": np.isin(subjects, sorted(HELDOUT_LBW)), "image_wh": np.array([800, 800])}
        write(args.out, "lbw", jobs, _lbw_job, meta, args.workers)
    elif args.source == "columbia":
        z = np.load(COLUMBIA_ARCHIVE)
        keep = np.flatnonzero(z["detected"])
        lm = z["landmarks"][keep].astype(np.float64)
        jobs = [(str(f), str(s), l, int(z["jpeg_decode_scale"])) for f, s, l in zip(z["filenames"][keep], z["subject_ids"][keep], lm)]
        meta = {"filename": z["filenames"][keep], "subject": z["subject_ids"][keep], "landmarks_norm": lm.astype(np.float32)}
        write(args.out, "columbia", jobs, _columbia_job, meta, args.workers)
    else:
        scenes = sorted(LBW.glob("*/scene_ims/*_scene.png"))
        rng = np.random.default_rng(0)
        pick = rng.choice(len(scenes), min(args.count, len(scenes)), replace=False)
        jobs = [(scenes[i], int(i)) for i in pick]
        write(args.out, "negatives", jobs, _negative_job, {"path": np.array([str(scenes[i]) for i in pick])}, args.workers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
