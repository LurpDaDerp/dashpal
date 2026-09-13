#!/usr/bin/env python3
"""Host parity of the firmware's C MediaPipe glue (main/glue/mp_glue.c) against the numpy
reference dms/mcu_pipeline.py on real Look Both Ways frames: anchors, letterbox / rotated-rect
crops (from RGB565 as the camera delivers it and from RGB888), detector decode + weighted NMS
on the int8 detector's LiteRT outputs, letterbox removal, detection -> ROI, mesh landmark
projection and the tracking ROI.  Builds firmware/host (libmp_glue.so) when needed.

    python tools/mcu_glue_parity.py --frames 50
"""

from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dms import mcu_pipeline as mp  # noqa: E402

HOST = ROOT / "firmware/host"
LIB = HOST / "build/libmp_glue.so"
MODELS = ROOT / "firmware/xiao_esp32s3_sense/models"
LBW = Path("/home/lurpd/DevelopmentWSL2/Datasets/lbw/train")


def find_cmake() -> str:
    import glob
    import shutil

    found = shutil.which("cmake")
    if found:
        return found
    candidates = sorted(glob.glob(str(Path.home() / ".espressif/tools/cmake/*/bin/cmake")))
    if candidates:
        return candidates[-1]
    raise RuntimeError("cmake not found (install cmake or the ESP-IDF tools)")


def build_lib() -> Path:
    if not LIB.is_file():
        cmake = find_cmake()
        subprocess.run([cmake, "-S", str(HOST), "-B", str(HOST / "build"), "-DCMAKE_BUILD_TYPE=Release"], check=True)
        subprocess.run([cmake, "--build", str(HOST / "build"), "--target", "mp_glue", "-j"], check=True)
    return LIB


class Roi(ctypes.Structure):
    _fields_ = [("cx", ctypes.c_double), ("cy", ctypes.c_double), ("w", ctypes.c_double), ("h", ctypes.c_double), ("rotation", ctypes.c_double)]


class Detection(ctypes.Structure):
    _fields_ = [("score", ctypes.c_float), ("box", ctypes.c_float * 4), ("kp", (ctypes.c_float * 2) * 6)]


class Image(ctypes.Structure):
    _fields_ = [("data", ctypes.POINTER(ctypes.c_uint8)), ("width", ctypes.c_int), ("height", ctypes.c_int), ("format", ctypes.c_int)]


def load_glue():
    lib = ctypes.CDLL(str(build_lib()))
    lib.mp_glue_init.restype = None
    lib.mp_anchors.restype = ctypes.POINTER(ctypes.c_float)
    lib.mp_letterbox_roi.restype = Roi
    lib.mp_letterbox_roi.argtypes = [ctypes.c_int] * 4
    lib.mp_crop_rotated_rect.argtypes = [ctypes.POINTER(Image), ctypes.POINTER(Roi), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int8)]
    lib.mp_decode_detections.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_float, ctypes.POINTER(Detection), ctypes.c_int]
    lib.mp_weighted_nms.argtypes = [ctypes.POINTER(Detection), ctypes.c_int, ctypes.c_float, ctypes.POINTER(Detection), ctypes.c_int]
    lib.mp_unletterbox.argtypes = [ctypes.POINTER(Detection), ctypes.POINTER(Roi), ctypes.c_int, ctypes.c_int]
    lib.mp_detection_to_roi.restype = Roi
    lib.mp_detection_to_roi.argtypes = [ctypes.POINTER(Detection), ctypes.c_int, ctypes.c_int]
    lib.mp_landmarks_to_roi.restype = Roi
    lib.mp_landmarks_to_roi.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int]
    lib.mp_project_landmarks.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(Roi), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
    lib.mp_glue_init()
    return lib


def to_rgb565_be(rgb: np.ndarray) -> np.ndarray:
    r, g, b = (rgb[..., k].astype(np.uint16) for k in range(3))
    v = ((r & 0xF8) << 8) | ((g & 0xFC) << 3) | (b >> 3)
    return np.stack([(v >> 8).astype(np.uint8), (v & 0xFF).astype(np.uint8)], axis=-1).reshape(rgb.shape[0], rgb.shape[1] * 2)


def quantize_565(rgb: np.ndarray) -> np.ndarray:
    out = rgb.copy()
    out[..., 0] &= 0xF8
    out[..., 1] &= 0xFC
    out[..., 2] &= 0xF8
    return out


def c_crop(lib, rgb: np.ndarray, roi: mp.Roi, size: int, fmt: str) -> np.ndarray:
    if fmt == "rgb565":
        data = np.ascontiguousarray(to_rgb565_be(rgb))
        img = Image(data.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), rgb.shape[1], rgb.shape[0], 0)
    else:
        data = np.ascontiguousarray(rgb)
        img = Image(data.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), rgb.shape[1], rgb.shape[0], 1)
    out = np.zeros((size, size, 3), dtype=np.uint8)
    out_i8 = np.zeros((size, size, 3), dtype=np.int8)
    r = Roi(roi.cx, roi.cy, roi.w, roi.h, roi.rotation)
    lib.mp_crop_rotated_rect(ctypes.byref(img), ctypes.byref(r), size, size, out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), out_i8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)))
    assert np.array_equal(out.astype(np.int16) - 128, out_i8.astype(np.int16)), "int8 output must be pixel - 128"
    return out


def sample_frames(n: int, seed: int = 0) -> list[Path]:
    sessions = sorted(p for p in LBW.iterdir() if p.is_dir())
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        s = sessions[rng.integers(len(sessions))]
        ims = sorted((s / "face_ims").glob("*.png"))
        out.append(ims[rng.integers(len(ims))])
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=50)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/mcu_glue_parity.json")
    args = parser.parse_args()
    import cv2

    lib = load_glue()
    # anchors
    anchors = np.ctypeslib.as_array(lib.mp_anchors(), shape=(896 * 2,)).reshape(896, 2)
    d_anchor = float(np.abs(anchors - mp.ANCHORS).max())
    det = mp.LiteRtBackend(MODELS / "face_detector_int8.tflite")
    mesh = mp.LiteRtBackend(MODELS / "face_landmarks_detector_int8.tflite")
    pipe = mp.McuFacePipeline(det, mesh, redetect_every=0)
    stats = {"anchors_max_abs": d_anchor, "frames": 0, "crop565_max": 0, "crop888_max": 0, "crop565_mean": 0.0,
             "decode_max": 0.0, "nms_count_mismatch": 0, "nms_max": 0.0, "roi_max": 0.0, "proj_max_px": 0.0, "track_roi_max": 0.0,
             "no_face": 0}
    frames = sample_frames(args.frames)
    for path in frames:
        rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        # letterbox crop: C (RGB565 bytes) vs numpy on the 565-quantized RGB, and C (RGB888) vs numpy exact
        pad = mp.letterbox_roi(w, h, 128, 128)
        ref_q = mp.crop_rotated_rect(quantize_565(rgb), pad, 128, 128)
        ref = mp.crop_rotated_rect(rgb, pad, 128, 128)
        c565 = c_crop(lib, rgb, pad, 128, "rgb565")
        c888 = c_crop(lib, rgb, pad, 128, "rgb888")
        stats["crop565_max"] = max(stats["crop565_max"], int(np.abs(c565.astype(int) - ref_q.astype(int)).max()))
        stats["crop565_mean"] += float(np.abs(c565.astype(int) - ref_q.astype(int)).mean())
        stats["crop888_max"] = max(stats["crop888_max"], int(np.abs(c888.astype(int) - ref.astype(int)).max()))
        # detector on the exact crop -> decode + NMS parity
        x = ref.astype(np.float32) * (2.0 / 255.0) - 1.0
        out = det.run(x[None])
        reg = mp._by_size(out, 896 * 16).astype(np.float32)
        sc = mp._by_size(out, 896).astype(np.float32)
        py_dets = mp.decode_detections(reg, sc)
        cand = (Detection * 32)()
        n = lib.mp_decode_detections(reg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), sc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 0.5, cand, 32)
        if n != min(len(py_dets), 32):
            stats["nms_count_mismatch"] += 1
        else:
            py_sorted = sorted(py_dets, key=lambda d: d.score, reverse=True)
            c_sorted = sorted([cand[i] for i in range(n)], key=lambda d: d.score, reverse=True)
            for a, b in zip(py_sorted, c_sorted):
                stats["decode_max"] = max(stats["decode_max"], float(np.abs(np.asarray(b.box) - a.box).max()), abs(a.score - b.score),
                                          float(np.abs(np.asarray([[b.kp[k][0], b.kp[k][1]] for k in range(6)]) - a.keypoints).max()))
        py_nms = mp.weighted_nms(py_dets)
        kept = (Detection * 32)()
        m = lib.mp_weighted_nms(cand, n, 0.3, kept, 32)
        if m != len(py_nms):
            stats["nms_count_mismatch"] += 1
        if not py_nms:
            stats["no_face"] += 1
            continue
        best_py = max(py_nms, key=lambda d: d.score)
        bi = max(range(m), key=lambda i: kept[i].score)
        stats["nms_max"] = max(stats["nms_max"], float(np.abs(np.asarray(kept[bi].box) - best_py.box).max()))
        lib.mp_unletterbox(ctypes.byref(kept[bi]), ctypes.byref(Roi(pad.cx, pad.cy, pad.w, pad.h, pad.rotation)), w, h)
        best_py = mp.unletterbox(best_py, pad, w, h)
        roi_py = mp.detection_to_roi(best_py, w, h)
        roi_c = lib.mp_detection_to_roi(ctypes.byref(kept[bi]), w, h)
        stats["roi_max"] = max(stats["roi_max"], max(abs(roi_c.cx - roi_py.cx), abs(roi_c.cy - roi_py.cy), abs(roi_c.w - roi_py.w), abs(roi_c.rotation - roi_py.rotation)))
        # mesh crop parity (565 path) and projection parity
        ref_m = mp.crop_rotated_rect(quantize_565(rgb), roi_py, 256, 256)
        c_m = c_crop(lib, rgb, roi_py, 256, "rgb565")
        stats["crop565_max"] = max(stats["crop565_max"], int(np.abs(c_m.astype(int) - ref_m.astype(int)).max()))
        raw = mp._by_size(mesh.run((mp.crop_rotated_rect(rgb, roi_py, 256, 256).astype(np.float32) / 255.0)[None]), 1434).astype(np.float32)
        lm_py = mp.project_landmarks(raw, roi_py, w, h)
        lm_c = np.zeros(1434, dtype=np.float32)
        lib.mp_project_landmarks(raw.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), ctypes.byref(Roi(roi_py.cx, roi_py.cy, roi_py.w, roi_py.h, roi_py.rotation)), w, h, lm_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        stats["proj_max_px"] = max(stats["proj_max_px"], float(np.abs(lm_c.reshape(478, 3)[:, :2] - lm_py[:, :2]).max() * w))
        troi_py = mp.landmarks_to_roi(lm_py, w, h)
        troi_c = lib.mp_landmarks_to_roi(lm_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), w, h)
        stats["track_roi_max"] = max(stats["track_roi_max"], max(abs(troi_c.cx - troi_py.cx), abs(troi_c.cy - troi_py.cy), abs(troi_c.w - troi_py.w), abs(troi_c.rotation - troi_py.rotation)))
        stats["frames"] += 1
    stats["crop565_mean"] /= max(1, len(frames))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
