#!/usr/bin/env python3
"""F4a eye-crop data: grey 64 px eye crops from device-scale renders, labelled with the float FaceLandmarker run on the dataset's own
(higher-resolution) image.

Labels: the float-cache landmarks (FaceLandmarker on the dataset image: MPIIFaceGaze 1280x720 full frames, Columbia at quarter
resolution, LBW frames; SJTUgaze only has 224 px crops on disk, so its labels are the teacher at about source scale) mapped into
the device frame with the same undistortion + similarity as the render (geometry.device_landmarks).

Image: geometry.render (area-averaged down-scale, one resampling) into 640 x 480, then the device's Y plane (BT.601 full range,
tests.mpgraph_ref.rgb_to_i420_full). Train rows: outer-corner IOD drawn log-uniform 25-140 px (the product's 55-77 px cells, the far Columbia / SJTUgaze protocol renders at 28-38 px and
the protocol scale of the open sets inside it), random placement in the frame, Gaussian blur sigma 0-0.8 px on the frame
(design choice: the device lens and the area-averaged render are both soft; no measured device PSF exists in the repo).
Validation rows: the protocol-scale render of the shipped device-path cache (build_models/gaze/devpath/shipped), so the shipped
256 model's device-path landmarks of the same frame are stored with them (the number to beat).

Eye crop (both eyes, one network): centre c = mid of the two corners, x axis along the corner line (image left -> right),
side S = 2.3 x the corner distance (MediaPipe's iris ROI), 64 x 64 bilinear (cv2.warpAffine). The right eye (points 33 / 133)
is mirrored so both eyes look like the left one. Targets: 21 points in units of the crop's assumed eye width (S / 2.3), origin c:
16 eye-contour points (common.EYE_L order, mirror pairs of EYE_R), iris centre, then the 4 iris-edge points sorted by angle
(+x, +y, -x, -y in the crop frame, so the order is the same for both eyes).

Crop placement for training: the label corners with jitter matched to the coarse mesh (R192 iris-centre error vs the teacher:
median 0.046, p95 0.171 eye widths, build_models/student/gates/r192_ep40.json; shipped 256: 0.008 / 0.025): centre offset
N(0, 0.06 w) per axis, with probability 0.15 N(0, 0.2 w); scale x exp(N(0, 0.08)); rotation N(0, 4 deg). K crops per eye.

    .venv-models/bin/python -B tools/models/eye/build_data.py train --out build_models/eye/data/train.npz
    .venv-models/bin/python -B tools/models/eye/build_data.py val --out build_models/eye/data/val.npz

Sealed subjects are refused by tools/gaze_eval/adapters.load.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np

WT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(WT))
sys.path.insert(0, str(WT / "tools" / "models"))
from tools.gaze_eval import adapters as A  # noqa: E402
from tools.gaze_eval import geometry as G  # noqa: E402
from tools.gaze_eval import load_protocol  # noqa: E402

PX = 64
ROI = 2.3
EYE_R = [33, 7, 163, 144, 145, 153, 154, 155, 133, 246, 161, 160, 159, 158, 157, 173]
EYE_L = [263, 249, 390, 373, 374, 380, 381, 382, 362, 466, 388, 387, 386, 385, 384, 398]
IRIS_A, IRIS_B = list(range(468, 473)), list(range(473, 478))
# corners, image left -> right: right eye (33 outer, 133 inner), left eye (362 inner, 263 outer)
CORNERS = {"R": (33, 133), "L": (362, 263)}
N_PTS = 21
TRAIN_SETS = ("mpiifacegaze", "columbia", "lbw", "sjtugaze")
ROWS_PER_SUBJECT = {"mpiifacegaze": 300, "columbia": 40, "lbw": 200, "sjtugaze": 150}


def iris_of(lm_px, side):
    """(centre, 4 edge points) of the iris nearer to this eye's corner midpoint."""
    a, b = CORNERS[side]
    mid = 0.5 * (lm_px[a] + lm_px[b])
    ia, ib = lm_px[IRIS_A], lm_px[IRIS_B]
    return ia if np.linalg.norm(ia[0] - mid) < np.linalg.norm(ib[0] - mid) else ib


def eye_frame(lm_px, side):
    """Centre, unit x axis (image left -> right along the corners), corner distance."""
    a, b = CORNERS[side]
    p, q = lm_px[a], lm_px[b]
    d = q - p
    w = float(np.linalg.norm(d))
    return 0.5 * (p + q), d / max(w, 1e-9), w


def crop(y_plane, c, ex, w, mirror):
    """64 x 64 crop, side ROI * w, x along ex; mirrored horizontally if `mirror`. Returns (crop, 2x3 crop->frame map)."""
    s = ROI * w / PX                                   # frame px per crop px
    ey = np.array([-ex[1], ex[0]])                     # +90 deg in image coordinates (down for an upright face)
    sx = -1.0 if mirror else 1.0
    # frame = c + ((j + 0.5 - 32) * sx * ex + (i + 0.5 - 32) * ey) * s   (pixel centres; OpenCV maps pixel j at j)
    M = np.zeros((2, 3))
    M[:, 0] = sx * ex * s
    M[:, 1] = ey * s
    M[:, 2] = c + (0.5 - PX / 2) * (sx * ex + ey) * s
    out = cv2.warpAffine(y_plane, M, (PX, PX), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    return out, M


def to_crop_units(pts, c, ex, w, mirror):
    """Frame px -> crop units (eye widths of the crop's assumed width w), origin c, mirrored x if `mirror`."""
    ey = np.array([-ex[1], ex[0]])
    d = pts - c
    u = d @ ex / w
    v = d @ ey / w
    if mirror:
        u = -u
    return np.stack([u, v], -1)


def targets(lm_px, side, c, ex, w):
    mirror = side == "R"
    contour = lm_px[EYE_R if side == "R" else EYE_L]
    ir = iris_of(lm_px, side)
    t_cont = to_crop_units(contour, c, ex, w, mirror)
    t_ir = to_crop_units(ir, c, ex, w, mirror)
    ang = np.arctan2(t_ir[1:, 1] - t_ir[0, 1], t_ir[1:, 0] - t_ir[0, 0])
    order = np.argsort(np.mod(ang + np.pi / 4, 2 * np.pi))   # +x, +y, -x, -y
    return np.concatenate([t_cont, t_ir[:1], t_ir[1:][order]], 0).astype(np.float32)


def jitter(c, ex, w, rng):
    sd = 0.2 if rng.random() < 0.15 else 0.06
    c2 = c + rng.normal(0, sd * w, 2)
    w2 = w * float(np.exp(rng.normal(0, 0.08)))
    a = np.deg2rad(rng.normal(0, 4.0))
    ca, sa = np.cos(a), np.sin(a)
    ex2 = np.array([ca * ex[0] - sa * ex[1], sa * ex[0] + ca * ex[1]])
    return c2, ex2, w2


def y_of(rgb):
    from tests.mpgraph_ref import rgb_to_i420_full
    return rgb_to_i420_full(rgb)[0]


# ------------------------------------------------------------------------------------------------ workers
_D = {}


def _init(d, mode):
    """Worker initializer: d is the parent's row subset (_rows_subset), so no worker loads the set record itself."""
    _D["d"] = d
    _D["mode"] = mode


def _rows_subset(d, jobs):
    """Copy of d holding only the rows the jobs use (every per-row array indexed by those rows; other entries as they are), and the
    jobs with their row index (first field) remapped into it. Workers receive this small dict instead of loading the whole record."""
    rows = sorted({int(j[0]) for j in jobs})
    pos = {i: n for n, i in enumerate(rows)}
    n = len(d["subject"])
    ix = np.asarray(rows, np.int64)
    sub = {k: (v[ix] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == n else v) for k, v in d.items()}
    return sub, [(pos[int(j[0])],) + tuple(j[1:]) for j in jobs]


def _save_npz(out: Path, **arrays) -> None:
    """np.savez to a temp name, then os.replace (a crash never leaves a half-written file under the final name)."""
    if out.suffix != ".npz":
        out = out.with_name(out.name + ".npz")          # what np.savez(path) does
    tmp = out.with_name(out.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, out)


def _row_train(args):
    i, seed, k = args
    d = _D["d"]
    rng = np.random.default_rng(seed)
    lm = d["lm"][i]
    if not np.isfinite(lm[:, :2]).all():
        return None
    K, dist = np.asarray(d["K"][i], np.float64), np.asarray(d["dist"][i], np.float64)
    w, h = int(d["w"][i]), int(d["h"][i])
    iod = float(np.exp(rng.uniform(np.log(25), np.log(140))))
    sim, _ = A_iod_similarity(d, i, iod)
    if sim is None:
        return None
    px = G.undistort_px(lm[:, :2].astype(np.float64) * [w, h], K, dist)
    pts = sim.apply(px)
    box = G.face_box(pts)
    # random placement: anywhere the face box stays inside the frame
    lo_x, hi_x = -box[0], G.DEV_W - box[2]
    lo_y, hi_y = -box[1], G.DEV_H - box[3]
    dx = rng.uniform(lo_x, hi_x) if hi_x > lo_x else 0.5 * (lo_x + hi_x)
    dy = rng.uniform(lo_y, hi_y) if hi_y > lo_y else 0.5 * (lo_y + hi_y)
    sim = sim.shifted(dx, dy)
    img = A.read_src(d["set"], str(d["src"][i]))
    frame = G.render(img, K, dist, sim)
    sig = rng.uniform(0, 0.8)
    if sig > 0.05:
        frame = cv2.GaussianBlur(frame, (0, 0), sig)
    yp = y_of(frame)
    lm_px = sim.apply(px)                                  # OpenCV frame px
    xs, ts, ws = [], [], []
    for side in ("R", "L"):
        c, ex, ew = eye_frame(lm_px, side)
        for _ in range(k):
            c2, ex2, w2 = jitter(c, ex, ew, rng)
            im, _ = crop(yp, c2, ex2, w2, side == "R")
            xs.append(im)
            ts.append(targets(lm_px, side, c2, ex2, w2))
            ws.append(ew / w2)                              # true eye width in crop units
    return dict(x=np.stack(xs), t=np.stack(ts), wr=np.array(ws, np.float32), iod=iod, sub=str(d["subject"][i]))


def A_iod_similarity(d, i, iod):
    from tools.gaze_eval import devpath as DP
    return DP.iod_similarity(d, i, iod)


def _row_val(args):
    """One cached device-path row: protocol render with the cached similarity; crops placed by the labels (with R192-like jitter)
    and by the shipped device-path landmarks; shipped points in the same crop units."""
    i, j, seed, sim_t, dev_lm = args
    d = _D["d"]
    rng = np.random.default_rng(seed)
    lm = d["lm"][i]
    if not np.isfinite(lm[:, :2]).all() or not np.isfinite(dev_lm[:, :2]).all():
        return None
    K, dist = np.asarray(d["K"][i], np.float64), np.asarray(d["dist"][i], np.float64)
    w, h = int(d["w"][i]), int(d["h"][i])
    sim = G.Similarity(*sim_t)
    img = A.read_src(d["set"], str(d["src"][i]))
    yp = y_of(G.render(img, K, dist, sim))
    lm_px = sim.apply(G.undistort_px(lm[:, :2].astype(np.float64) * [w, h], K, dist))
    dv_px = dev_lm[:, :2].astype(np.float64) * [G.DEV_W, G.DEV_H] - 0.5   # mpgraph -> OpenCV pixel convention
    out = {"x_lab": [], "t_lab": [], "x_dev": [], "t_dev": [], "s_dev": [], "x_jit": [], "t_jit": [], "w_true": [], "iod": []}
    for side in ("R", "L"):
        c, ex, ew = eye_frame(lm_px, side)
        # label frame: errors of any prediction are measured in the TRUE eye frame (true centre, axis, width)
        im, _ = crop(yp, c, ex, ew, side == "R")
        out["x_lab"].append(im)
        out["t_lab"].append(targets(lm_px, side, c, ex, ew))
        cd, exd, wd = eye_frame(dv_px, side)                # placed by the shipped 256 model
        im, _ = crop(yp, cd, exd, wd, side == "R")
        out["x_dev"].append(im)
        out["t_dev"].append(targets(lm_px, side, cd, exd, wd))
        out["s_dev"].append(targets(dv_px, side, c, ex, ew))   # shipped points, true eye frame
        c2, ex2, w2 = jitter(c, ex, ew, rng)                # placed like R192 (jitter model)
        im, _ = crop(yp, c2, ex2, w2, side == "R")
        out["x_jit"].append(im)
        out["t_jit"].append(targets(lm_px, side, c2, ex2, w2))
        out["w_true"].append(ew)
        out["iod"].append(float(np.linalg.norm(lm_px[33] - lm_px[263])))
    o = {k: np.stack(v) if k.startswith(("x_", "t_", "s_")) else np.array(v, np.float32) for k, v in out.items()}
    o["sub"] = str(d["subject"][i])
    o["row"] = int(j)
    return o


def subjects_of(set_name, role):
    p = load_protocol()["sets"][set_name]["subjects"]
    return p["train_fit"] if role == "train" else p["validation"]


def build_train(out: Path, procs: int, k: int) -> None:
    rows = []
    for si, set_name in enumerate(TRAIN_SETS):
        subs = subjects_of(set_name, "train")
        d = A.load(set_name, subs)
        rng = np.random.default_rng(1000 + si)
        jobs = []
        for s in subs:
            idx = np.flatnonzero((d["subject"] == s) & np.isfinite(d["lm"][:, 0, 0]))
            pick = rng.choice(idx, min(len(idx), ROWS_PER_SUBJECT[set_name]), replace=False) if len(idx) else []
            jobs += [(int(i), int(rng.integers(1 << 31)), k) for i in sorted(pick)]
        dsub, jobs = _rows_subset(d, jobs)
        del d
        t0 = time.time()
        with ProcessPoolExecutor(procs, mp_context=get_context("spawn"), initializer=_init, initargs=(dsub, "train")) as ex:
            res = [r for r in ex.map(_row_train, jobs, chunksize=8) if r is not None]
        print(set_name, len(subs), "subjects", len(jobs), "rows ->", len(res), f"{time.time() - t0:.0f} s", flush=True)
        for r in res:
            r["set"] = set_name
        rows += res
    x = np.concatenate([r["x"] for r in rows])
    t = np.concatenate([r["t"] for r in rows])
    wr = np.concatenate([r["wr"] for r in rows])
    n_per = len(rows[0]["x"])
    sub = np.repeat([f'{r["set"]}:{r["sub"]}' for r in rows], n_per)
    iod = np.repeat([r["iod"] for r in rows], n_per).astype(np.float32)
    out.parent.mkdir(parents=True, exist_ok=True)
    _save_npz(out, x=x, t=t, wr=wr, sub=sub, iod=iod)
    print("train crops", x.shape, "->", out)


def build_val(out: Path, procs: int) -> None:
    from tools.gaze_eval import devpath as DP
    parts = {}
    for set_name in TRAIN_SETS:
        subs = subjects_of(set_name, "val")
        d = A.load(set_name, subs)
        rmap = {(str(s), int(r)): i for i, (s, r) in enumerate(zip(d["subject"], d["row_index"]))}
        rng = np.random.default_rng(77)
        jobs = []
        for s in subs:
            p = DP.cache_path("shipped", set_name, s)
            if not p.exists():
                print("no shipped cache", set_name, s)
                continue
            # each array read once (indexing the lazy archive per row decompressed the whole array every time, and the kept lm
            # rows were views pinning every copy); kept rows are copied
            with np.load(p, allow_pickle=True) as z:
                fo, lmz, sz, rz, simz = z["frame_ok"], z["lm"], z["subject"], z["row_index"], z["sim"]
            ok = np.flatnonzero(fo.astype(bool) & np.isfinite(lmz[:, 0, 0]))
            pick = rng.choice(ok, min(len(ok), 150), replace=False)
            for j in sorted(pick):
                i = rmap.get((str(sz[j]), int(rz[j])))
                if i is None:
                    continue
                jobs.append((i, int(j), int(rng.integers(1 << 31)), tuple(float(v) for v in simz[j]), lmz[j].copy()))
            del fo, lmz, sz, rz, simz
        dsub, jobs = _rows_subset(d, jobs)
        del d, rmap
        t0 = time.time()
        with ProcessPoolExecutor(procs, mp_context=get_context("spawn"), initializer=_init, initargs=(dsub, "val")) as ex:
            res = [r for r in ex.map(_row_val, jobs, chunksize=8) if r is not None]
        print(set_name, "val rows", len(jobs), "->", len(res), f"{time.time() - t0:.0f} s", flush=True)
        for k in res[0]:
            if k in ("sub", "row"):
                parts.setdefault(k, []).extend([f"{set_name}:{r[k]}" if k == "sub" else r[k] for r in res for _ in range(2)])
            else:
                parts.setdefault(k, []).append(np.concatenate([r[k] for r in res]))
    out.parent.mkdir(parents=True, exist_ok=True)
    _save_npz(out, **{k: (np.concatenate(v) if isinstance(v[0], np.ndarray) else np.array(v)) for k, v in parts.items()})
    print("val ->", out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("which", choices=["train", "val"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--k", type=int, default=4, help="jittered crops per eye (train)")
    a = ap.parse_args()
    if a.which == "train":
        build_train(Path(a.out), a.procs, a.k)
    else:
        build_val(Path(a.out), a.procs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
