#!/usr/bin/env python3
"""Held-out face data rendered at real mount face sizes, for track T11 (front-end fidelity at mount conditions).

Sources (read-only): people held out of track T1's calibration AND in gaze-deploy's tune split, never its sealed split
(gaze-deploy docs/PROTOCOL.md section 2: LBW sealed drivers 01 03 06 11 12 15 17 19 20 28; 100-Driver sealed = person id
% 5 in {0, 1}). So: 100-Driver persons P071-P100 with id % 5 in {2, 3, 4} (18 persons) and LBW subjects 21-27.
  * 100-Driver (/mnt/c/gaze-datasets/deploy/100driver, index from gaze-deploy's cache/records/100driver_index.npz): real
    in-car frames, 1920 x 1080, day (RGB) and night (near-infrared), cameras Cam1, Cam2 and Cam4.
    Clips are labelled with the action (C1_Drive_Safe, C9_Look_Left, C10_Look_Right, C11_Look_Up, C12_Look_Down, ...).
  * LBW (/home/lurpd/DevelopmentWSL2/Datasets/lbw/train), subjects 21-27: 800 x 800 face-centred crops of driving
    recordings. The crop is tight, so a small rendered face is surrounded by replicated edge pixels (no real scene).

render_mount() makes the 640 x 480 frame the WE2 would see when the driver's outer-eye-corner distance (IOD, landmarks
33-263, the dp_link iod_px) is a chosen number of pixels: the source frame is scaled about its face and cropped or padded
(replicated edges) to 640 x 480 with the face centre at a chosen place. Downscaling uses INTER_AREA; a target larger than
the source face is never asked for here (the 1920 x 1080 sources carry 85-110 px faces, the LBW crops about 130 px).
yuv_round_trip() turns it into the WE2's planar I420 (BT.601 full range) and back, which is the colour path every
pipeline here sees.

locate_face() finds the driver in a source frame with MediaPipe's float models: detector on the whole frame and on
overlapping windows (faces in the 1920 x 1080 frames are too small for one 128 x 128 letterbox), largest face whose
landmark presence is >= 0.5, landmarks on the full-resolution frame. It is only used to place and scale the face; no
result is scored against it.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from tests import mpgraph_ref as R  # noqa: E402

LBW = Path("/home/lurpd/DevelopmentWSL2/Datasets/lbw/train")
D100 = Path("/mnt/c/gaze-datasets/deploy/100driver")
D100_INDEX = Path("/home/lurpd/DevelopmentWSL2/gaze-deploy/cache/records/100driver_index.npz")
W, H = 640, 480
D100_TUNE_MOD = (2, 3, 4)          # gaze-deploy tune persons (sealed: id % 5 in {0, 1})
LBW_SUBJECTS = tuple(range(21, 28))  # T1 held-out 21-28 without gaze-deploy's sealed driver 28
LOOKS = ("C1_Drive_Safe", "C9_Look_Left", "C10_Look_Right", "C11_Look_Up", "C12_Look_Down")


# ------------------------------------------------------------------------------------------------ sources
def d100_groups(cams=("Cam1", "Cam2", "Cam4"), tods=("Day", "Night"), classes=LOOKS, need=("C1_Drive_Safe",)) -> list:
    """Held-out 100-Driver recordings (one person, vehicle, session, camera, day/night), each with its clips of the given
    classes as ordered lists of frame paths. Only groups that have every class in `need` are kept."""
    with np.load(D100_INDEX) as f:       # every array read once (an NpzFile decompresses on each access)
        z = {k: f[k] for k in ("person", "cam", "tod", "cls", "clip", "num", "path")}
    pn = np.array([int(p[1:]) for p in z["person"]])
    keep = (pn >= 71) & np.isin(pn % 5, D100_TUNE_MOD) & np.isin(z["cam"], list(cams)) & np.isin(z["tod"], list(tods)) & np.isin(z["cls"], list(classes))
    idx = np.flatnonzero(keep)
    groups: dict = {}
    for i in idx:
        tod, cam, p, v, s, c = str(z["clip"][i]).split("|")
        groups.setdefault((tod, cam, p, v, s), {}).setdefault(c, []).append((int(z["num"][i]), str(D100 / z["path"][i])))
    out = []
    for key in sorted(groups):
        g = groups[key]
        if not all(n in g for n in need):
            continue
        out.append(dict(src="d100", tod=key[0].lower(), cam=key[1], person=key[2], key="|".join(key),
                        clips={c: [p for _, p in sorted(v)] for c, v in sorted(g.items())}))
    return out


def lbw_sequences(subjects=LBW_SUBJECTS) -> list:
    out = []
    for s in sorted(LBW.iterdir()):
        if int(s.name[7:9]) not in subjects:
            continue
        fr = sorted((s / "face_ims").glob("*_face.png"))
        if fr:
            out.append(dict(src="lbw", tod="day", cam="lbw", person=s.name.split("_")[0], key=s.name,
                            frames=[str(f) for f in fr], ids=[int(f.name[:8]) for f in fr]))
    return out


def load_rgb(path: str) -> np.ndarray | None:
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    return None if im is None else cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


# ------------------------------------------------------------------------------------------------ locating the face
def _detect_window(rgb, nets, win):
    """Float detector on the square window win = (cx, cy, side) of rgb (zero border outside), detections in rgb pixels."""
    Hs, Ws = rgb.shape[:2]
    roi = (float(win[0]), float(win[1]), float(win[2]), float(win[2]), 0.0)
    x = R.warp(rgb, *roi, 128, 128, cv2.BORDER_CONSTANT).astype(np.float32) / 127.5 - 1.0
    rb, rs = nets.detector(x)
    out = []
    for d in R.nms(R.decode(rb, rs)):
        p = R.project(d, roi, Ws, Hs)
        out.append(dict(s=float(p["s"]), box=p["box"] * [Ws, Hs, Ws, Hs], kp=p["kp"] * [Ws, Hs]))
    return out


def locate_face(rgb: np.ndarray, nets=None) -> dict | None:
    """Driver face in a source frame (float MediaPipe models): landmarks (478 x 3, pixels), presence, IOD (px)."""
    nets = nets or R.nets()
    Hs, Ws = rgb.shape[:2]
    side0 = max(Ws, Hs)
    wins = [(Ws / 2, Hs / 2, side0)]
    for side in (min(Ws, Hs), min(Ws, Hs) / 2):
        nx, ny = max(1, math.ceil(2 * Ws / side - 1)), max(1, math.ceil(2 * Hs / side - 1))
        for j in range(ny):
            for i in range(nx):
                cx = side / 2 + (Ws - side) * (i / max(1, nx - 1)) if nx > 1 else Ws / 2
                cy = side / 2 + (Hs - side) * (j / max(1, ny - 1)) if ny > 1 else Hs / 2
                wins.append((cx, cy, side))
    dets = []
    for w in wins:
        dets += _detect_window(rgb, nets, w)
    if not dets:
        return None
    best = None
    for d in sorted(dets, key=lambda d: -(d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1])):
        nd = dict(s=d["s"], box=d["box"] / [Ws, Hs, Ws, Hs], kp=d["kp"] / [Ws, Hs])
        roi = R.roi_from_detection(nd, Ws, Hs)
        raw, logit = nets.landmarks(R.landmark_input(rgb, roi))
        lm, p = R.landmarks_decode(raw, logit, roi, Ws, Hs)
        if p < 0.5:
            continue
        # one refinement on the landmark ROI, as the tracker would do on the next frame
        roi2 = R.roi_from_landmarks(lm, Ws, Hs)
        raw2, logit2 = nets.landmarks(R.landmark_input(rgb, roi2))
        lm2, p2 = R.landmarks_decode(raw2, logit2, roi2, Ws, Hs)
        if p2 >= 0.5:
            lm, p = lm2, p2
        px = lm[:, :2] * [Ws, Hs]
        cand = dict(lm_px=px, presence=float(p), iod=float(np.linalg.norm(px[33] - px[263])),
                    centre=px.min(0) / 2 + px.max(0) / 2, box=np.r_[px.min(0), px.max(0)])
        if best is None or (cand["box"][2] - cand["box"][0]) > (best["box"][2] - best["box"][0]):
            best = cand
        break   # the largest face that passes the presence check is the driver
    return best


# ------------------------------------------------------------------------------------------------ rendering
def render_mount(rgb: np.ndarray, centre, iod_src: float, iod_target: float, place=(0.5, 0.5)):
    """640 x 480 frame with the source face scaled so its IOD becomes iod_target and its centre lands at place (fractions
    of the frame). Returns (frame RGB uint8, (scale, ox, oy)) with output = scale * source + (ox, oy)."""
    s = float(iod_target) / float(iod_src)
    ww, wh = W / s, H / s
    x0 = int(round(centre[0] - place[0] * ww))
    y0 = int(round(centre[1] - place[1] * wh))
    x1, y1 = x0 + int(round(ww)), y0 + int(round(wh))
    Hs, Ws = rgb.shape[:2]
    pad = [max(0, -y0), max(0, y1 - Hs), max(0, -x0), max(0, x1 - Ws)]
    src = cv2.copyMakeBorder(rgb, *pad, cv2.BORDER_REPLICATE) if any(pad) else rgb
    crop = src[y0 + pad[0]:y1 + pad[0], x0 + pad[2]:x1 + pad[2]]
    interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR
    out = cv2.resize(crop, (W, H), interpolation=interp)
    sx, sy = W / crop.shape[1], H / crop.shape[0]
    return out, (0.5 * (sx + sy), -x0 * sx, -y0 * sy)


def map_points(px: np.ndarray, tf) -> np.ndarray:
    s, ox, oy = tf
    return px * s + [ox, oy]


def i420(rgb: np.ndarray) -> np.ndarray:
    y, u, v = R.rgb_to_i420_full(rgb)
    return np.concatenate([y.reshape(-1), u.reshape(-1), v.reshape(-1)])


def decoded_rgb(buf: np.ndarray, w: int = W, h: int = H) -> np.ndarray:
    y = buf[:w * h].reshape(h, w)
    u = buf[w * h:w * h + w * h // 4].reshape(h // 2, w // 2)
    v = buf[w * h + w * h // 4:].reshape(h // 2, w // 2)
    return np.clip(np.round(R.yuv420_to_rgb_image(y, u, v)), 0, 255).astype(np.uint8)


def yuv_round_trip(rgb: np.ndarray):
    """(I420 buffer, the RGB the WE2's exact YUV sampler sees)."""
    b = i420(rgb)
    return b, decoded_rgb(b, rgb.shape[1], rgb.shape[0])


# ------------------------------------------------------------------------------------------------ mount geometry
# MediaPipe's canonical face model (geometry pipeline, mpgraph tables): outer eye corners 33-263 are 8.89 cm apart.
CANONICAL_IOD_CM = 8.8917


def iod_px(fx: float, dist_m: float, yaw_deg: float = 0.0) -> float:
    """Outer-eye-corner distance in pixels for a pinhole focal length fx (px), the driver at dist_m, head turned yaw_deg
    away from the camera axis (foreshortening only)."""
    return fx * CANONICAL_IOD_CM / (dist_m * 100.0) * math.cos(math.radians(yaw_deg))
