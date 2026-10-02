"""Python twin of the firmware's compact landmark pipeline (firmware/xiao_esp32s3_sense/main/glue/mp_glue.c,
mp_crop_compact / mp_eye_rects): the crop that feeds the compact face and eye models, the eye
rectangles, and the projection of the models' outputs back to MediaPipe-normalized landmarks.

Crop (both models): output pixel (u, v) samples the source at
    c + R(rotation) . ((u' / out_w - 0.5) * w, (v / out_h - 0.5) * h),   u' = out_w - 1 - u when mirrored
(the MediaPipe crop convention: pixel u at coordinate u), bilinearly in 1/256-pixel fixed point,
zero outside the frame - no anti-aliasing pre-filter (a 2 x 2 box pre-filter measured 0.015 deg of
gaze error on held-out LBW drivers for ~13 ms per face crop on the chip).  The result is written
space-to-depth (block r: channel (dy * r + dx) * 3 + c) as int8 = pixel - 128.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

FACE_SIZE = 128        # the default; the firmware and tools/student_eval.py read it from the model input
FACE_S2D = 4
EYE_H, EYE_W = 32, 64
EYE_S2D = 4            # the models' default; the firmware and tools/student_eval.py read it from the model input
EYE_SCALE = 2.0
LEFT_EYE_IDX = np.array([263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466, 473, 474, 475, 476, 477])
RIGHT_EYE_IDX = np.array([33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246, 468, 471, 470, 469, 472])


@dataclass
class Rect:
    cx: float
    cy: float
    w: float
    h: float
    rotation: float = 0.0
    flip: bool = False


def rgb565_be_to_rgb(frame: np.ndarray) -> np.ndarray:
    """(H, W, 2) big-endian RGB565 bytes -> (H, W, 3) uint8 exactly as mp_glue.c expands them."""
    hb = frame[..., 0].astype(np.int32)
    lb = frame[..., 1].astype(np.int32)
    return np.stack([hb & 0xF8, ((hb & 0x07) << 5) | ((lb & 0xE0) >> 3), (lb & 0x1F) << 3], axis=-1).astype(np.uint8)


def quantize_rgb565(img: np.ndarray) -> np.ndarray:
    """An RGB888 image as the camera would deliver it (RGB565, expanded without low-bit replication)."""
    out = img.copy()
    out[..., 0] &= 0xF8
    out[..., 1] &= 0xFC
    out[..., 2] &= 0xF8
    return out


def crop(img: np.ndarray, r: Rect, out_w: int, out_h: int) -> np.ndarray:
    """(out_h, out_w, 3) uint8 crop (see the module docstring)."""
    H, W = img.shape[:2]
    src = img.astype(np.int64)
    c, s = np.float32(math.cos(r.rotation)), np.float32(math.sin(r.rotation))
    u = np.arange(out_w, dtype=np.float32)
    if r.flip:
        u = np.float32(out_w - 1) - u
    v = np.arange(out_h, dtype=np.float32)
    qx = (u / np.float32(out_w) - np.float32(0.5)) * np.float32(r.w)
    qy = (v / np.float32(out_h) - np.float32(0.5)) * np.float32(r.h)
    sx = np.float32(r.cx) + c * qx[None, :] - s * qy[:, None]
    sy = np.float32(r.cy) + s * qx[None, :] + c * qy[:, None]
    X = np.floor(sx * np.float32(256)).astype(np.int64)
    Y = np.floor(sy * np.float32(256)).astype(np.int64)
    x0, y0, fx, fy = X >> 8, Y >> 8, (X & 255)[..., None], (Y & 255)[..., None]

    def px(yy, xx):
        inside = ((xx >= 0) & (xx < W) & (yy >= 0) & (yy < H))[..., None]
        return src[np.clip(yy, 0, H - 1), np.clip(xx, 0, W - 1)] * inside

    top = px(y0, x0) * (256 - fx) + px(y0, x0 + 1) * fx
    bot = px(y0 + 1, x0) * (256 - fx) + px(y0 + 1, x0 + 1) * fx
    return ((top * (256 - fy) + bot * fy + 32768) >> 16).astype(np.uint8)


def space_to_depth_int8(img: np.ndarray, r: int) -> np.ndarray:
    """(H, W, 3) uint8 -> (1, H/r, W/r, r*r*3) int8 = pixel - 128."""
    h, w = img.shape[:2]
    x = img.reshape(h // r, r, w // r, r, 3).transpose(0, 2, 1, 3, 4).reshape(1, h // r, w // r, r * r * 3)
    return (x.astype(np.int16) - 128).astype(np.int8)


def face_rect(landmarks: np.ndarray, width: int, height: int) -> Rect:
    """The tracking ROI (dms.mcu_pipeline.landmarks_to_roi) as a Rect."""
    from .mcu_pipeline import landmarks_to_roi

    roi = landmarks_to_roi(landmarks, width, height)
    return Rect(roi.cx, roi.cy, roi.w, roi.h, roi.rotation, False)


def eye_rects(landmarks: np.ndarray, width: int, height: int) -> list[Rect]:
    """Right then left eye rectangles from MediaPipe-normalized landmarks (tools/student_data.eye_rects)."""
    p = landmarks[:, :2].astype(np.float64) * (width, height)
    iod = float(np.linalg.norm(p[263] - p[33]))
    rot = math.atan2(p[263, 1] - p[33, 1], p[263, 0] - p[33, 0])
    out = []
    for outer, inner, flip in ((33, 133, True), (263, 362, False)):
        c = 0.5 * (p[outer] + p[inner])
        w = EYE_SCALE * max(float(np.linalg.norm(p[outer] - p[inner])), 0.25 * iod)
        out.append(Rect(float(c[0]), float(c[1]), w, 0.5 * w, rot, flip))
    return out


def project_points(pts: np.ndarray, r: Rect, out_w: int, out_h: int, width: int, height: int) -> np.ndarray:
    """Crop-pixel points (N, 2) -> MediaPipe-normalized (N, 2) (the inverse of ``crop``'s mapping)."""
    x = pts[:, 0].astype(np.float64)
    if r.flip:
        x = (out_w - 1) - x
    qx = (x / out_w - 0.5) * r.w
    qy = (pts[:, 1] / out_h - 0.5) * r.h
    c, s = math.cos(r.rotation), math.sin(r.rotation)
    return np.stack([(r.cx + c * qx - s * qy) / width, (r.cy + s * qx + c * qy) / height], axis=1)


def project_face(raw: np.ndarray, r: Rect, width: int, height: int, size: int = FACE_SIZE) -> np.ndarray:
    """Face model output (478, 3) crop px (a size x size crop) -> normalized (x/W, y/H, z/W)."""
    out = np.empty((478, 3))
    out[:, :2] = project_points(raw[:, :2], r, size, size, width, height)
    out[:, 2] = raw[:, 2] / size * r.w / width
    return out


def merge_eyes(landmarks: np.ndarray, eyes: list[np.ndarray], rects: list[Rect], width: int, height: int) -> np.ndarray:
    """Replace the 2 x 21 eye points' x, y by the eye model's (right eye first)."""
    out = landmarks.copy()
    for pts, r, idx in zip(eyes, rects, (RIGHT_EYE_IDX, LEFT_EYE_IDX)):
        out[idx, :2] = project_points(pts, r, EYE_W, EYE_H, width, height)
    return out
