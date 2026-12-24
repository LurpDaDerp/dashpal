"""Numpy re-implementation of the MediaPipe Face Landmarker front end (Tasks API, CPU path), as
documented and checked against MediaPipe in docs/rewrite/notes/F_mediapipe_internals.md (Appendix A):
letterboxed 128x128 BlazeFace input, 896 anchors, decode, weighted NMS (IoU 0.5), projection, detection
ROI (box x1.5, rotation from eye keypoints, no square_long), 256x256 rotated crop with
BORDER_REPLICATE and OpenCV's integer-coordinate convention, landmark un-projection, and the tracking
ROI from the previous landmarks (box of 478 points, rotation 33 -> 263, square_long, x1.5).

Model runners are callables so float TFLite, quantised TFLite or anything else can be plugged in.
"""
from __future__ import annotations

import math
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import common as C


def _anchors() -> np.ndarray:
    a = []
    for fm, n in ((16, 2), (8, 6)):
        a += [((xx + 0.5) / fm, (yy + 0.5) / fm) for yy in range(fm) for xx in range(fm) for _ in range(n)]
    return np.array(a, np.float64)


ANCHORS = _anchors()


def warp(src, cx, cy, w, h, rot, ow, oh, border):
    import cv2
    srcp = cv2.boxPoints(((cx, cy), (w, h), rot * 180 / math.pi)).astype(np.float32)
    M = cv2.getPerspectiveTransform(srcp, np.float32([[0, oh], [0, 0], [ow, 0], [ow, oh]]))
    return cv2.warpPerspective(src, M, (ow, oh), flags=cv2.INTER_LINEAR, borderMode=border, borderValue=0)


def roi_matrix(cx, cy, w, h, rot, iw, ih):
    a, b, c, d = w, h, math.cos(rot), math.sin(rot)
    return np.array([[a * c / iw, -b * d / iw, 0, (-0.5 * a * c + 0.5 * b * d + cx) / iw],
                     [a * d / ih, b * c / ih, 0, (-0.5 * b * c - 0.5 * a * d + cy) / ih], [0, 0, a / iw, 0], [0, 0, 0, 1]])


def norm_rad(a):
    return a - 2 * math.pi * math.floor((a + math.pi) / (2 * math.pi))


def letterbox(rgb: np.ndarray):
    """128x128 detector input (uint8 values as float32, zero border) and the letterbox ROI."""
    import cv2
    H, W = rgb.shape[:2]
    side = float(max(W, H))
    x = warp(rgb.astype(np.float32), W / 2, H / 2, side, side, 0.0, 128, 128, cv2.BORDER_CONSTANT)
    return x, (W / 2, H / 2, side, side)


def decode(reg: np.ndarray, logit: np.ndarray, thresh: float = 0.5):
    """reg 896x16, logit 896 -> list of dicts (score, box[4], kp[6,2]) in letterboxed-normalised coords, after NMS."""
    xc = reg[:, 0] / 128 + ANCHORS[:, 0]
    yc = reg[:, 1] / 128 + ANCHORS[:, 1]
    bw, bh = reg[:, 2] / 128, reg[:, 3] / 128
    kp = reg[:, 4:16].reshape(-1, 6, 2) / 128 + ANCHORS[:, None]
    sc = 1 / (1 + np.exp(-np.clip(logit, -100, 100)))
    dets = [dict(s=float(sc[i]), box=np.array([xc[i] - bw[i] / 2, yc[i] - bh[i] / 2, xc[i] + bw[i] / 2, yc[i] + bh[i] / 2]), kp=kp[i])
            for i in np.where((sc >= thresh) & (bw >= 0) & (bh >= 0))[0]]
    return nms(dets)


def iou(a, b):
    i = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0


def nms(dets, thr=0.5):
    rem, out = sorted(dets, key=lambda d: -d["s"]), []
    while rem:
        t = rem[0]
        cand = [t] + [d for d in rem[1:] if iou(d["box"], t["box"]) > thr]
        rest = [d for d in rem[1:] if iou(d["box"], t["box"]) <= thr]
        tw = sum(d["s"] for d in cand)
        out.append(dict(s=t["s"], box=sum(d["box"] * d["s"] for d in cand) / tw, kp=sum(d["kp"] * d["s"] for d in cand) / tw))
        if len(rest) == len(rem):
            break
        rem = rest
    return out


def det_to_roi(d, lb, W, H):
    """Detection (letterbox coords) -> image-normalised box, keypoints, and the landmark ROI (cx, cy, w, h px, rot)."""
    cx, cy, rw, rh = lb
    M = roi_matrix(cx, cy, rw, rh, 0.0, W, H)
    P = lambda p: np.array([M[0, 0] * p[0] + M[0, 1] * p[1] + M[0, 3], M[1, 0] * p[0] + M[1, 1] * p[1] + M[1, 3]])
    b = d["box"]
    cs = np.array([P(p) for p in [(b[0], b[1]), (b[2], b[1]), (b[2], b[3]), (b[0], b[3])]])
    box = np.r_[cs.min(0), cs.max(0)]
    kps = np.array([P(p) for p in d["kp"]])
    rot = norm_rad(-math.atan2(-(kps[1, 1] - kps[0, 1]) * H, (kps[1, 0] - kps[0, 0]) * W))
    ncx, ncy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    nw, nh = (box[2] - box[0]) * 1.5, (box[3] - box[1]) * 1.5
    return box, kps, (ncx * W, ncy * H, nw * W, nh * H, rot)


def track_roi(lm_norm: np.ndarray, W, H):
    """Next-frame ROI from 478 image-normalised landmarks (MediaPipe face_landmarks_detector_graph)."""
    x0, y0 = lm_norm[:, 0].min(), lm_norm[:, 1].min()
    x1, y1 = lm_norm[:, 0].max(), lm_norm[:, 1].max()
    p0, p1 = lm_norm[33], lm_norm[263]
    rot = norm_rad(-math.atan2(-(p1[1] - p0[1]) * H, (p1[0] - p0[0]) * W))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    long_px = max((x1 - x0) * W, (y1 - y0) * H) * 1.5
    return (cx * W, cy * H, long_px, long_px, rot)


def crop(rgb: np.ndarray, roi) -> np.ndarray:
    import cv2
    cx, cy, w, h, rot = roi
    return warp(rgb.astype(np.float32), cx, cy, w, h, rot, 256, 256, cv2.BORDER_REPLICATE)


def unproject(lm_t: np.ndarray, roi, W, H) -> np.ndarray:
    """478x3 landmarks in 256-px tensor units -> image-normalised (x/W, y/H, z/W)."""
    n = lm_t / 256.0
    R = roi_matrix(*roi, W, H)
    return np.c_[n[:, 0] * R[0, 0] + n[:, 1] * R[0, 1] + R[0, 3], n[:, 0] * R[1, 0] + n[:, 1] * R[1, 1] + R[1, 3],
                 n[:, 2] * math.hypot(R[0, 0], R[1, 0])]


class TFLiteRunner:
    """Float (or integer-input) TFLite runner for the detector or the mesh."""

    def __init__(self, path_or_bytes, kind: str):
        self.it = C.interpreter(path_or_bytes)
        self.kind = kind
        self.di = self.it.get_input_details()[0]
        self.do = self.it.get_output_details()

    def __call__(self, x_u8f: np.ndarray):
        """x_u8f: HxWx3 float32 with values 0..255."""
        if self.kind == "det":
            f = x_u8f / 127.5 - 1.0
        else:
            f = x_u8f / 255.0
        if self.di["dtype"] == np.int8:
            # integer models take pixel - 128 directly (mesh: 1/255, -128 is exact; detector: 2/255, 0
            # represents (u - 128)/127.5, half a pixel level below the float input u/127.5 - 1)
            q = np.clip(np.round(x_u8f) - 128, -128, 127).astype(np.int8)
            self.it.set_tensor(self.di["index"], q[None])
        else:
            self.it.set_tensor(self.di["index"], C.quantize_input(f[None].astype(np.float32), self.di))
        self.it.invoke()
        out = {d["name"]: C.dequant(self.it.get_tensor(d["index"]), d) for d in self.do}
        if self.kind == "det":
            reg = next(v for v in out.values() if v.size == 896 * 16).reshape(896, 16)
            cls = next(v for v in out.values() if v.size == 896).reshape(896)
            return reg, cls
        lm = next(v for v in out.values() if v.size == 1434).reshape(478, 3)
        pr = [v for k, v in sorted(out.items()) if v.size == 1]
        return lm, float(pr[0].ravel()[0])


def task_models():
    z = zipfile.ZipFile(C.TASK)
    return z.read("face_detector.tflite"), z.read("face_landmarks_detector.tflite")


@dataclass
class Face:
    score: float
    box: np.ndarray        # image-normalised x0, y0, x1, y1
    kps: np.ndarray        # 6x2 image-normalised
    roi: tuple             # cx, cy, w, h (px), rot
    crop: np.ndarray       # 256x256x3 float32 0..255
    lm: np.ndarray | None = None       # 478x3 image-normalised
    lm_t: np.ndarray | None = None     # 478x3 tensor px
    presence: float | None = None


def detect(rgb: np.ndarray, det) -> tuple[list, np.ndarray]:
    H, W = rgb.shape[:2]
    x, lb = letterbox(rgb)
    reg, cls = det(x)
    faces = []
    for d in decode(reg, cls):
        box, kps, roi = det_to_roi(d, lb, W, H)
        faces.append((d["s"], box, kps, roi))
    return faces, x


def landmarks(rgb: np.ndarray, roi, mesh) -> tuple:
    H, W = rgb.shape[:2]
    c = crop(rgb, roi)
    lm_t, logit = mesh(c)
    return c, lm_t, unproject(lm_t, roi, W, H), 1 / (1 + math.exp(-logit))
