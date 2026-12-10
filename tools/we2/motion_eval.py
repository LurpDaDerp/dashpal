#!/usr/bin/env python3
"""Scene-motion level (firmware/we2/app/dashpal_vision/dpv_motion.c, run through the host library) on in-car video and on
synthetic sequences: the evidence behind the dpv_config.h DPV_MOT_* values.

Sets (read-only sources, one frame at a time; every frame becomes a 640 x 480 grey picture as the board's Y plane):
  lbw          Look Both Ways (Datasets/lbw/train): driver-facing cabin video recorded while driving, 800 x 800 crops of the
               cabin with side and rear windows; frames 3 apart (0.1 s at 30 fps) only; centre 800 x 600 -> 640 x 480.
               Face ROI from the dataset's MediaPipe landmarks (1.5 x their box).
  drivface     DrivFace (Datasets/DrivFace): 640 x 480 sequences recorded while driving (frame interval not documented);
               face ROI from its face boxes (1.5 x the box).
  100d         100-Driver (extracted copy, /mnt/c/gaze-datasets/deploy/100driver): Day / Night (near-infrared) x Cam1-4,
               drivers acting distracted; MOSTLY PARKED but some clips are driving (the view through the windows moves),
               so it is a mixed set, not a negative set; runs of consecutive frame numbers inside a class folder (Day
               files count by 1, Night by 5; the interval is not documented, 0.133 s assumed); centre 1440 x 1080 ->
               640 x 480; face ROI from the deploy records' landmarks. Cam4's burnt-in logo and clock are blanked.
  g4           gaze4hri sample: a person moving their head in a static room, 30 fps video taken every 2nd frame (the
               cleanest true negative available: real sensor noise, a real moving person, nothing else moving).
  static       synthetic: one frame of a parked set repeated, each copy with independent sensor noise (sigma in DN), and
               optionally drifting mains banding and auto-exposure steps.
Optional per-set sensor noise (--sigma) is added to every frame (the board's OV5647 at high gain: about 4.3 DN).

Per set: frames with a valid level, share at level >= 1 and >= 2, and the XIAO's rule over 3-s windows (moving when at least
half of the valid frames in the window have level >= 1): share of windows that say moving, and share of clips with at least
one such window (with the 30-s hold, one window is enough to enable alerts for 30 s).

  .venv/bin/python tools/we2/motion_eval.py --sets lbw,drivface,g4,100d,static [--sigma 0,4.3] [--json out.json]
"""
from __future__ import annotations

import argparse
import ctypes as C
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tests import we2app_lib as W  # noqa: E402

DATA = Path(os.environ.get("DPV_DATASETS", "/home/lurpd/DevelopmentWSL2/Datasets"))
D100 = Path(os.environ.get("DPV_100DRIVER", "/mnt/c/gaze-datasets/deploy/100driver"))
REC100 = Path(os.environ.get("DPV_100DRIVER_REC", "/mnt/c/gaze-datasets/deploy/records"))
FMT_GRAY8 = 1
INT_KEYS = ["thr_mul_q4", "thr_add", "thr_min", "thr_max", "act_pct", "l1", "l2", "l3", "min_cells", "row_min", "max_gap_ms",
            "hold_ms", "cell_min", "need_box"]
FLT_KEYS = ["head_hw", "head_top", "body_hw"]
DIAG = ["flags", "level", "ok", "active", "unmasked", "noise", "thr", "mask_lo", "mask_hi", "act_lo", "act_hi"]


class Mot:
    """The firmware's motion measure (one dpv_motion_t in the host library)."""

    def __init__(self):
        lib = W.load()
        u8p, f32p, u32p, i32p = C.POINTER(C.c_uint8), C.POINTER(C.c_float), C.POINTER(C.c_uint32), C.POINTER(C.c_int32)
        lib.dpvh_mot_params.argtypes = [i32p, f32p]
        lib.dpvh_mot_get_params.argtypes = [i32p, f32p]
        lib.dpvh_mot_frame.argtypes = [u8p, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int, f32p, C.c_uint32, f32p, u32p]
        lib.dpvh_mot_frame.restype = C.c_int
        lib.dpvh_luma_ref.argtypes = [u8p, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int]
        lib.dpvh_luma_ref.restype = C.c_float
        self.lib = lib
        self.reset()

    def reset(self) -> None:
        self.lib.dpvh_mot_reset()

    def invalidate(self) -> None:
        self.lib.dpvh_mot_invalidate()

    def params(self, **kw) -> dict:
        iv, fv = (C.c_int32 * len(INT_KEYS))(), (C.c_float * 3)()
        self.lib.dpvh_mot_get_params(iv, fv)
        cur = dict(zip(INT_KEYS, list(iv)), **dict(zip(FLT_KEYS, list(fv))))
        cur.update(kw)
        iv = (C.c_int32 * len(INT_KEYS))(*[int(cur[k]) for k in INT_KEYS])
        fv = (C.c_float * 3)(*[float(cur[k]) for k in FLT_KEYS])
        self.lib.dpvh_mot_params(iv, fv)
        return cur

    def frame(self, phys: np.ndarray, k: int, roi, t_ms: int, fmt: int = FMT_GRAY8) -> dict:
        a = np.ascontiguousarray(phys, np.uint8)
        h, w = a.shape[:2]
        r = None if roi is None else (C.c_float * 5)(*[float(v) for v in roi])
        luma = C.c_float()
        diag = (C.c_uint32 * 11)()
        self.lib.dpvh_mot_frame(a.ctypes.data_as(C.POINTER(C.c_uint8)), fmt, w, h, a.strides[0], k, r, t_ms & 0xFFFFFFFF,
                                C.byref(luma), diag)
        d = dict(zip(DIAG, list(diag)))
        d["luma"] = luma.value
        d["masked"] = d["mask_lo"] | (d["mask_hi"] << 32)
        d["act"] = d["act_lo"] | (d["act_hi"] << 32)
        return d

    def luma_ref(self, phys: np.ndarray, k: int, fmt: int = FMT_GRAY8) -> float:
        a = np.ascontiguousarray(phys, np.uint8)
        h, w = a.shape[:2]
        return self.lib.dpvh_luma_ref(a.ctypes.data_as(C.POINTER(C.c_uint8)), fmt, w, h, a.strides[0], k)


# ------------------------------------------------------------------------------------------------ orientation helpers
def to_physical(up: np.ndarray, k: int) -> np.ndarray:
    """The physical frame of quarter-turn k showing the upright picture up (mpgraph.h: physical = upright turned k x 90
    degrees clockwise)."""
    return np.ascontiguousarray(np.rot90(up, -k))


def roi_box(pts: np.ndarray, scale: float = 1.5):
    """MediaPipe-like ROI (cx, cy, w, h, rotation 0) from face points or a box: 1.5 x the box, square."""
    x0, y0 = np.nanmin(pts[:, 0]), np.nanmin(pts[:, 1])
    x1, y1 = np.nanmax(pts[:, 0]), np.nanmax(pts[:, 1])
    s = scale * max(x1 - x0, y1 - y0)
    return (0.5 * (x0 + x1), 0.5 * (y0 + y1), s, s, 0.0)


# ------------------------------------------------------------------------------------------------ sources
def _cv2():
    import cv2
    return cv2


def lbw_clips(max_seq: int = 75, run: int = 60, runs_per_seq: int = 3):
    """Runs of frames 3 apart; yields (name, [(grey640x480, roi, dt_ms)])."""
    cv2 = _cv2()
    root = DATA / "lbw" / "train"
    for seq in sorted(os.listdir(root))[:max_seq]:
        d = root / seq
        if not (d / "face_landmarks.npz").exists():
            continue
        z = np.load(d / "face_landmarks.npz")
        ids, det, lm = z["frame_ids"], z["detected"], z["landmarks"]
        starts, i, got = [], 0, 0
        while i < len(ids) - run and got < runs_per_seq:
            if np.all(np.diff(ids[i:i + run]) == 3):
                starts.append(i)
                got += 1
                i += run * 3
            else:
                i += 1
        for s0 in starts:
            frames = []
            for j in range(s0, s0 + run):
                im = cv2.imread(str(d / "face_ims" / f"{ids[j]:08d}_face.png"), cv2.IMREAD_GRAYSCALE)
                if im is None or im.shape != (800, 800):
                    break
                g = cv2.resize(im[100:700], (640, 480), interpolation=cv2.INTER_AREA)
                roi = None
                if det[j]:
                    p = lm[j][:, :2] * 800.0
                    p[:, 1] -= 100.0
                    roi = roi_box(p * 0.8)
                frames.append((g, roi, 100))
            if len(frames) >= 30:
                yield f"lbw/{seq}/{ids[s0]}", frames


def drivface_clips():
    cv2 = _cv2()
    root = DATA / "DrivFace" / "x"
    rows = [r.split(",") for r in (root / "DrivFace" / "drivPoints.txt").read_text(errors="replace").splitlines()[1:] if r]
    box = {r[0].strip(): [float(v) for v in r[5:9]] for r in rows}
    files = sorted(os.listdir(root / "DrivImages"))
    seqs: dict[str, list] = {}
    for f in files:
        seqs.setdefault(f[:11], []).append(f)
    for name, fs in seqs.items():
        frames, last = [], None
        for f in fs:
            num = int(f.split("_")[3])
            if last is not None and num != last + 1 and len(frames) >= 10:
                yield f"drivface/{name}/{len(frames)}", frames
                frames = []
            last = num
            im = cv2.imread(str(root / "DrivImages" / f), cv2.IMREAD_GRAYSCALE)
            b = box.get(Path(f).stem.strip())
            roi = None
            if b:
                x, y, w, h = b
                roi = roi_box(np.array([[x, y], [x + w, y + h]]))
            frames.append((im, roi, 200))   # interval not documented: 0.2 s assumed (only the gap rule uses it)
        if len(frames) >= 10:
            yield f"drivface/{name}/{len(frames)}", frames


def d100_clips(tod: str, cam: str, max_clips: int = 30, max_len: int = 60, seed: int = 0, min_len: int = 8):
    """Runs of consecutive frame numbers (a 100-Driver class folder holds several short runs; the frame interval is not
    documented) from up to max_clips randomly chosen class folders; yields (name, frames)."""
    cv2 = _cv2()
    z = np.load(REC100 / f"100driver__h_hyb__{tod}_{cam}.npz")
    src, clip, crop = z["src"], z["x_clip"], z["crop"]
    lm = z["lm"]   # normalised to the crop box (x0, y0, x1, y1) the landmark search ran on
    names = np.unique(clip)
    rng = np.random.default_rng(seed)
    pick = set(rng.choice(names, min(max_clips, len(names)), replace=False).tolist())
    i = 0
    while i < len(src):
        j = i
        step = frame_no(src[i + 1]) - frame_no(src[i]) if i + 1 < len(src) else 0   # Day files count 1, Night files 5
        while (j + 1 < len(src) and clip[j + 1] == clip[i] and step in (1, 5) and
               frame_no(src[j + 1]) == frame_no(src[j]) + step):
            j += 1
        if clip[i] in pick and j + 1 - i >= min_len:
            frames = []
            for q in range(i, min(j + 1, i + max_len)):
                im = cv2.imread(str(D100 / src[q]), cv2.IMREAD_GRAYSCALE)
                if im is None:
                    break
                h0, w0 = im.shape
                cw = h0 * 4 // 3
                x0 = (w0 - cw) // 2
                if cam == "Cam4":   # burnt-in logo (top left) and clock (bottom left)
                    im = im.copy()
                    im[: h0 // 9, : w0 // 8] = 0
                    im[h0 - h0 // 12:, : w0 // 2] = 0
                g = cv2.resize(im[:, x0:x0 + cw], (640, 480), interpolation=cv2.INTER_AREA)
                roi = None
                if np.isfinite(lm[q][:, :2]).all():
                    c = crop[q].astype(np.float64)
                    p = c[:2] + lm[q][:, :2].astype(np.float64) * (c[2:] - c[:2])
                    p = (p - np.array([x0, 0])) * (640.0 / cw)
                    roi = roi_box(p)
                frames.append((g, roi, 133))
            if len(frames) >= min_len:
                yield f"100d/{tod}/{cam}/{Path(str(src[i])).stem}", frames
        i = j + 1


def g4_clips():
    """gaze4hri sample (/mnt/c/gaze-datasets/_samples/gaze4hri): 5 s of 1920 x 1080 30 fps video of a seated person in a
    static room, real camera noise; every 2nd frame (66.7 ms, near the board's 73.5 ms); centre 1440 x 1080 -> 640 x 480;
    ROI from its head boxes."""
    cv2 = _cv2()
    root = Path(os.environ.get("DPV_G4HRI", "/mnt/c/gaze-datasets/_samples/gaze4hri"))
    for mp4 in sorted(root.glob("*rgb_video.mp4")):
        stem = mp4.name[: -len("rgb_video.mp4")]
        boxes = np.load(root / f"{stem}head_bboxes.npy") if (root / f"{stem}head_bboxes.npy").exists() else None
        cap = cv2.VideoCapture(str(mp4))
        frames, i = [], 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            if i % 2 == 0:
                g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
                h0, w0 = g.shape
                cw = h0 * 4 // 3
                x0 = (w0 - cw) // 2
                roi = None
                if boxes is not None and i < len(boxes):
                    b = boxes[i][:4].astype(np.float64)
                    p = (np.array([[b[0], b[1]], [b[2], b[3]]]) - np.array([x0, 0])) * (640.0 / cw)
                    roi = roi_box(p, 1.0)   # a head box is already about the ROI's size
                frames.append((cv2.resize(g[:, x0:x0 + cw], (640, 480), interpolation=cv2.INTER_AREA), roi, 67))
            i += 1
        cap.release()
        if frames:
            yield f"g4/{stem[:40]}", frames


def frame_no(src: str) -> int:
    """The frame number at the end of a 100-Driver file name (P001_V1_S9_0103017.jpg -> 103017); -2 if none."""
    tail = Path(str(src)).stem.split("_")[-1]
    return int(tail) if tail.isdigit() else -2


def static_clips(base_frames, n: int = 45, sigma: float = 4.3, banding: float = 0.0, ae_step: float = 0.0, seed: int = 0):
    """One real frame repeated n times with independent noise; banding = amplitude of a multiplicative row sinusoid (period
    160 rows, drifting 37 degrees a frame, as 100 Hz light read out by a rolling shutter); ae_step = gain change every
    15 frames (alternating up / down)."""
    rng = np.random.default_rng(seed)
    for name, g, roi in base_frames:
        frames = []
        rows = np.arange(480, dtype=np.float64)[:, None]
        gain = 1.0
        for i in range(n):
            f = g.astype(np.float64)
            if ae_step and i and i % 15 == 0:
                gain *= (1.0 + ae_step) if (i // 15) % 2 else 1.0 / (1.0 + ae_step)
            f = f * gain
            if banding:
                f = f * (1.0 + banding * np.sin(2 * np.pi * rows / 160.0 + np.deg2rad(37.0) * i))
            f = f + rng.normal(0.0, sigma, f.shape)
            frames.append((np.clip(np.rint(f), 0, 255).astype(np.uint8), roi, 74))
        yield f"static/{name}/s{sigma}/b{banding}/ae{ae_step}", frames


# ------------------------------------------------------------------------------------------------ evaluation
def run_clip(m: Mot, frames, sigma: float = 0.0, seed: int = 0, k: int = 0):
    rng = np.random.default_rng(seed)
    m.invalidate()
    out, t = [], 1000
    for g, roi, dt in frames:
        if sigma:
            g = np.clip(np.rint(g + rng.normal(0.0, sigma, g.shape)), 0, 255).astype(np.uint8)
        t += dt
        out.append(m.frame(to_physical(g, k), k, roi_rot(roi, k) if roi else None, t))
    return out


def roi_rot(roi, k):
    return roi   # ROIs stay in virtual (upright) pixels at every quarter-turn


def xiao_rule(levels, oks, fps: float, win_s: float = 3.0):
    n = max(1, int(round(win_s * fps)))
    wins = []
    for i in range(0, len(levels) - n + 1):
        ok = [lv for lv, o in zip(levels[i:i + n], oks[i:i + n]) if o]
        if len(ok) >= n // 2:
            wins.append(sum(1 for lv in ok if lv >= 1) * 2 >= len(ok))
    return wins


def summarise(name, results, fps):
    lv = [r["level"] for res in results for r in res if r["ok"]]
    n_all = sum(len(res) for res in results)
    wins, clips_any = [], 0
    for res in results:
        w = xiao_rule([r["level"] for r in res], [r["ok"] for r in res], fps)
        wins += w
        clips_any += any(w)
    a = np.array(lv) if lv else np.zeros(0)
    return dict(set=name, clips=len(results), frames=n_all, ok=len(lv), ge1=float((a >= 1).mean()) if len(a) else float("nan"),
                ge2=float((a >= 2).mean()) if len(a) else float("nan"), ge3=float((a >= 3).mean()) if len(a) else float("nan"),
                windows=len(wins), win_moving=float(np.mean(wins)) if wins else float("nan"),
                clips_moving=clips_any / max(1, len(results)),
                noise_med=float(np.median([r["noise"] for res in results for r in res if r["ok"]])) if lv else float("nan"),
                unmasked_med=float(np.median([r["unmasked"] for res in results for r in res if r["ok"]])) if lv else float("nan"))


def fmt_row(s):
    return (f"{s['set']:<34} clips {s['clips']:>3} frames {s['frames']:>5} ok {s['ok']:>5}  >=1 {s['ge1']:6.1%}  >=2 {s['ge2']:6.1%}"
            f"  >=3 {s['ge3']:6.1%}  3s-win moving {s['win_moving']:6.1%} ({s['windows']})  clips moving {s['clips_moving']:6.1%}"
            f"  noise {s['noise_med']:.0f} unmasked {s['unmasked_med']:.0f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", default="lbw,drivface,g4,100d,static")
    ap.add_argument("--sigma", default="0", help="comma list of extra sensor noise sigmas (DN) for the video sets")
    ap.add_argument("--lbw-seq", type=int, default=75)
    ap.add_argument("--d100-clips", type=int, default=30)
    ap.add_argument("--k", type=int, default=0, help="mount quarter-turn the frames are fed at")
    ap.add_argument("--param", action="append", default=[], help="name=value (dpv_motion_prm_t field)")
    ap.add_argument("--json")
    a = ap.parse_args()
    m = Mot()
    kw = {}
    for p in a.param:
        k, v = p.split("=")
        kw[k] = float(v) if k in FLT_KEYS else int(v)
    print("params", m.params(**kw), flush=True)
    sets = a.sets.split(",")
    sigmas = [float(s) for s in a.sigma.split(",")]
    rows = []

    def do(name, clips, fps):
        clips = list(clips) if not isinstance(clips, list) else clips
        for sg in sigmas:
            res = [run_clip(m, fr, sg, seed=i, k=a.k) for i, (_, fr) in enumerate(clips)]
            s = summarise(f"{name} +n{sg:g}", res, fps)
            rows.append(s)
            print(fmt_row(s), flush=True)

    if "lbw" in sets:
        do("lbw (driving)", list(lbw_clips(a.lbw_seq)), 10.0)
    if "drivface" in sets:
        do("drivface (driving)", list(drivface_clips()), 5.0)
    if "g4" in sets:
        do("gaze4hri (static room, person)", list(g4_clips()), 15.0)
    bases = []
    if "100d" in sets or "static" in sets:
        for tod in ("Day", "Night"):
            for cam in ("Cam1", "Cam2", "Cam3", "Cam4"):
                f = REC100 / f"100driver__h_hyb__{tod}_{cam}.npz"
                if not f.exists():
                    continue
                clips = list(d100_clips(tod, cam, a.d100_clips))
                if "100d" in sets:
                    do(f"100d {tod} {cam} (mixed)", clips, 7.5)
                for name, fr in clips[:3]:
                    bases.append((name.replace("/", "_"), fr[0][0], fr[0][1]))
    if "static" in sets:
        sig = sigmas
        sigmas = [0.0]
        for sg in (1.0, 2.5, 4.3, 6.0):
            do(f"static noise {sg}", list(static_clips(bases, sigma=sg)), 13.6)
        do("static 4.3 + banding 3%", list(static_clips(bases, sigma=4.3, banding=0.03)), 13.6)
        do("static 4.3 + banding 8%", list(static_clips(bases, sigma=4.3, banding=0.08)), 13.6)
        do("static 4.3 + AE step 10%", list(static_clips(bases, sigma=4.3, ae_step=0.10)), 13.6)
        do("static 4.3 + AE step 25%", list(static_clips(bases, sigma=4.3, ae_step=0.25)), 13.6)
        sigmas = sig
    if a.json:
        Path(a.json).write_text(json.dumps(dict(params=m.params(), rows=rows), indent=1))


if __name__ == "__main__":
    main()
