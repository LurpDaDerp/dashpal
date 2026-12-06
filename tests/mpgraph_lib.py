"""ctypes binding of the mpgraph C library (firmware/we2/mpgraph) for the host parity tests (tests/test_mpgraph_*.py).

The shared object is built by `make -C firmware/we2/mpgraph host` into build_mpgraph/libmpgraph.so; load() builds it when it is
missing or older than a source file.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True   # never leave .pyc files next to read-only packages (mediapipe comes from another venv)

import ctypes as C  # noqa: E402
import os  # noqa: E402
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MPG_DIR = ROOT / "firmware" / "we2" / "mpgraph"
BUILD = ROOT / "build_mpgraph"
SO = BUILD / "libmpgraph.so"
# MPG_LIB selects the build: "" = the default (float-only warp set-up, MPG_NO_DOUBLE=1, what the M55 runs), "dp" = OpenCV's
# double-precision set-up (MPG_NO_DOUBLE=0), "mve" = the default plus the Helium warp path through the host MVE shim
VARIANT = os.environ.get("MPG_LIB", "")
VARIANTS = {"": ("host", "libmpgraph.so"), "dp": ("hostdp", "libmpgraph_dp.so"), "mve": ("hostmve", "libmpgraph_mve.so"),
            "mvefill": ("hostmvefill", "libmpgraph_mvefill.so")}
if VARIANT not in VARIANTS:
    raise SystemExit(f"MPG_LIB must be one of {sorted(VARIANTS)}")
SO = BUILD / VARIANTS[VARIANT][1]
EXACT_SETUP = VARIANT == "dp"     # OpenCV's double corner arithmetic: bit-exact with the classic warp model

NUM_ANCHORS, NUM_LM, NUM_TOK = 896, 478, 98
FMT_RGB888, FMT_GRAY8, FMT_YUV420 = 0, 1, 2
YUV_FULL, YUV_LIMITED = 0, 1
BORDER_ZERO, BORDER_REPLICATE = 0, 1
INTERP_FLOAT, INTERP_CV, INTERP_CV8U = 0, 1, 2
OUT_FLOAT, OUT_INT8 = 0, 1
LENS_PINHOLE, LENS_KB = 0, 1
FP = C.POINTER(C.c_float)


class Tensor(C.Structure):
    _fields_ = [("f", FP), ("q", C.POINTER(C.c_int8)), ("scale", C.c_float), ("zero_point", C.c_int32)]


class Roi(C.Structure):
    _fields_ = [("cx", C.c_float), ("cy", C.c_float), ("w", C.c_float), ("h", C.c_float), ("rotation", C.c_float)]

    def tuple(self):
        return (self.cx, self.cy, self.w, self.h, self.rotation)


class Detection(C.Structure):
    _fields_ = [("xmin", C.c_float), ("ymin", C.c_float), ("xmax", C.c_float), ("ymax", C.c_float),
                ("kp", (C.c_float * 2) * 6), ("score", C.c_float)]

    def box(self):
        return np.array([self.xmin, self.ymin, self.xmax, self.ymax], np.float64)

    def kps(self):
        return np.array([[self.kp[k][0], self.kp[k][1]] for k in range(6)], np.float64)


class Image(C.Structure):
    _fields_ = [("fmt", C.c_int), ("w", C.c_int), ("h", C.c_int), ("p0", C.POINTER(C.c_uint8)), ("stride0", C.c_int),
                ("u", C.POINTER(C.c_uint8)), ("v", C.POINTER(C.c_uint8)), ("stride_uv", C.c_int), ("uv_step", C.c_int),
                ("yuv_matrix", C.c_int), ("orient_k", C.c_int), ("yuv_fast", C.c_int)]


class WarpOpts(C.Structure):
    _fields_ = [("border", C.c_int), ("interp", C.c_int), ("out_type", C.c_int), ("alpha", C.c_float), ("beta", C.c_float),
                ("q_scale", C.c_float), ("q_zero_point", C.c_int32)]


class Lens(C.Structure):
    _fields_ = [("model", C.c_int), ("width", C.c_int), ("height", C.c_int), ("fx", C.c_float), ("fy", C.c_float),
                ("cx", C.c_float), ("cy", C.c_float), ("k", C.c_float * 4), ("theta_max", C.c_float), ("r_max", C.c_float)]


class MeasureOpts(C.Structure):
    _fields_ = [("eye_min_px", C.c_float), ("lid_cross_tol", C.c_float), ("compute_resid", C.c_int), ("fit_relief", C.c_float)]


class Measure(C.Structure):
    _fields_ = [("flags", C.c_uint32), ("ray", C.c_float * 3), ("head_R", C.c_float * 9), ("lid", C.c_float * 2),
                ("eye_ok", C.c_uint8 * 2), ("resid", C.c_float), ("r_drowsy", C.c_float), ("head_pitch_deg", C.c_float),
                ("face_box", C.c_float * 4), ("eye_px", C.c_float * 2), ("vis", C.c_uint8 * 2), ("reasons", C.c_uint8 * 2),
                ("eye_w_px", C.c_float * 2), ("lid_sep", C.c_float * 2), ("ear", C.c_float * 2), ("R_fit", C.c_float * 9),
                ("tokens", C.c_float * (NUM_TOK * 4)), ("iod_px", C.c_float), ("head_ypr_deg", C.c_float * 3),
                ("lm_box", C.c_float * 4), ("mar", C.c_float), ("mouth_w", C.c_float)]

    def as_dict(self):
        a = lambda x: np.array(x[:], np.float64)  # noqa: E731
        return dict(flags=int(self.flags), ray=a(self.ray), head_R=a(self.head_R).reshape(3, 3), lid=a(self.lid),
                    eye_ok=np.array(self.eye_ok[:], bool), resid=float(self.resid), r_drowsy=float(self.r_drowsy),
                    head_pitch=float(self.head_pitch_deg), face_box=a(self.face_box), eye_px=a(self.eye_px),
                    vis=np.array(self.vis[:], bool), reasons=np.array(self.reasons[:], np.uint8), eye_w_px=a(self.eye_w_px),
                    lid_sep=a(self.lid_sep), ear=a(self.ear), R_fit=a(self.R_fit).reshape(3, 3),
                    tokens=np.array(self.tokens[:], np.float32).reshape(NUM_TOK, 4), iod_px=float(self.iod_px),
                    head_ypr=a(self.head_ypr_deg), lm_box=a(self.lm_box), mar=float(self.mar), mouth_w=float(self.mouth_w))


class TrackOpts(C.Structure):
    _fields_ = [("min_presence", C.c_float), ("min_det_score", C.c_float), ("det_refresh_ms", C.c_uint32), ("det_every_frame", C.c_int),
                ("assoc_iou", C.c_float), ("track_only", C.c_int), ("redetect_ms", C.c_uint32), ("conf_presence", C.c_float),
                ("conf_frames", C.c_int), ("jump_size", C.c_float), ("jump_pos", C.c_float), ("drift_size", C.c_float),
                ("roi_mode", C.c_int), ("deq", C.c_float * 4)]


REDET_N = 6   # mpgraph.h MPG_REDET_N


class Tracker(C.Structure):
    _fields_ = [("opt", TrackOpts), ("has_roi", C.c_int), ("roi", Roi), ("roi_from_detector", C.c_int), ("t_last_det_ms", C.c_uint32),
                ("det_ever", C.c_int), ("det_score", C.c_float), ("redetect", C.c_int), ("low_run", C.c_int), ("ref_side", C.c_float),
                ("n_redet", C.c_uint32 * REDET_N), ("n_track_frames", C.c_uint32), ("n_det_frames", C.c_uint32),
                ("last_det_roi", Roi), ("have_det_roi", C.c_int)]


def _newest_source_mtime():
    files = list((MPG_DIR / "src").glob("*")) + list((MPG_DIR / "include").glob("*")) + [MPG_DIR / "Makefile"]
    return max(f.stat().st_mtime for f in files)


def build(variant=None):
    subprocess.run(["make", "-s", "-C", str(MPG_DIR), VARIANTS[VARIANT if variant is None else variant][0]], check=True)


def load_variant(variant):
    """A second build in the same process (for direct comparisons): "", "dp", "mve" or "mvefill"."""
    so = BUILD / VARIANTS[variant][1]
    if not so.exists() or so.stat().st_mtime < _newest_source_mtime():
        build(variant)
    L = C.CDLL(str(so))
    L.mpg_warp.restype = C.c_int
    L.mpg_warp.argtypes = [C.POINTER(Image), C.POINTER(Roi), C.c_int, C.c_int, C.POINTER(WarpOpts), C.c_void_p]
    return L


_LIB = None


def load():
    global _LIB
    if _LIB is not None:
        return _LIB
    if not SO.exists() or SO.stat().st_mtime < _newest_source_mtime():
        build()
    L = C.CDLL(str(SO))
    sig = {
        "mpg_anchors_blazeface_short": (None, [FP]),
        "mpg_detector_decode": (C.c_int, [C.POINTER(Tensor), C.POINTER(Tensor), FP, C.c_float, C.POINTER(Detection), C.c_int]),
        "mpg_nms_weighted": (C.c_int, [C.POINTER(Detection), C.c_int, C.c_float, C.POINTER(C.c_int), C.POINTER(Detection), C.c_int]),
        "mpg_letterbox_roi": (Roi, [C.c_int, C.c_int]),
        "mpg_detection_project": (None, [C.POINTER(Detection), C.POINTER(Roi), C.c_int, C.c_int, C.POINTER(Detection)]),
        "mpg_detection_largest": (C.c_int, [C.POINTER(Detection), C.c_int, C.c_int, C.c_int]),
        "mpg_roi_from_detection": (Roi, [C.POINTER(Detection), C.c_int, C.c_int]),
        "mpg_roi_from_landmarks": (Roi, [FP, C.c_int, C.c_int]),
        "mpg_roi_iou": (C.c_float, [C.POINTER(Roi), C.POINTER(Roi)]),
        "mpg_image_virtual_size": (None, [C.POINTER(Image), C.POINTER(C.c_int), C.POINTER(C.c_int)]),
        "mpg_warp": (C.c_int, [C.POINTER(Image), C.POINTER(Roi), C.c_int, C.c_int, C.POINTER(WarpOpts), C.c_void_p]),
        "mpg_warp_detector_input": (C.c_int, [C.POINTER(Image), C.c_int, C.c_float, C.c_int32, C.c_void_p, C.POINTER(Roi)]),
        "mpg_warp_landmark_input": (C.c_int, [C.POINTER(Image), C.POINTER(Roi), C.c_int, C.c_float, C.c_int32, C.c_void_p]),
        "mpg_orient_to_physical": (None, [C.c_int, C.c_int, C.c_int, C.c_float, C.c_float, FP, FP]),
        "mpg_orient_to_virtual": (None, [C.c_int, C.c_int, C.c_int, C.c_float, C.c_float, FP, FP]),
        "mpg_luma_mean": (C.c_float, [C.POINTER(Image), C.c_float, C.c_float, C.c_float, C.c_float, C.c_int]),
        "mpg_chroma_mean": (C.c_float, [C.POINTER(Image), C.c_float, C.c_float, C.c_float, C.c_float, C.c_int]),
        "mpg_landmarks_decode": (C.c_int, [C.POINTER(Tensor), C.POINTER(Tensor), C.POINTER(Roi), C.c_int, C.c_int, FP, FP]),
        "mpg_landmarks_decode_n": (C.c_int, [C.POINTER(Tensor), C.POINTER(Tensor), C.POINTER(Roi), C.c_int, C.c_int, C.c_int, FP, FP]),
        "mpg_warp_landmark_input_n": (C.c_int, [C.POINTER(Image), C.POINTER(Roi), C.c_int, C.c_int, C.c_float, C.c_int32,
                                                C.c_void_p]),
        "mpg_face_geometry": (C.c_int, [FP, C.c_int, C.c_int, FP]),
        "mpg_procrustes": (C.c_int, [FP, FP, FP, C.c_int, FP]),
        "mpg_svd3": (None, [FP, FP, FP, FP]),
        "mpg_lens_finish": (None, [C.POINTER(Lens)]),
        "mpg_lens_from_fov": (C.c_int, [C.POINTER(Lens), C.c_int, C.c_float, C.c_int, C.c_int, FP]),
        "mpg_lens_pixel_to_ray": (C.c_int, [C.POINTER(Lens), C.c_float, C.c_float, FP]),
        "mpg_lens_to_virtual": (None, [C.POINTER(Lens), C.c_int, C.POINTER(Lens)]),
        "mpg_ray_rotation": (None, [FP, FP]),
        "mpg_ray_to_cam": (None, [FP, FP, FP]),
        "mpg_gaze_tokens": (C.c_int, [FP, C.c_int, C.c_int, FP]),
        "mpg_measure_default_opts": (None, [C.POINTER(MeasureOpts)]),
        "mpg_measure": (C.c_int, [FP, C.c_int, C.c_int, FP, C.POINTER(Lens), C.POINTER(MeasureOpts), C.POINTER(Measure)]),
        "mpg_ear": (None, [FP, C.c_int, C.c_int, FP]),
        "mpg_matrix_head": (None, [FP, FP, FP]),
        "mpg_head_pitch_deg": (C.c_float, [FP]),
        "mpg_euler": (None, [FP, FP]),
        "mpg_mesh_fit": (C.c_int, [FP, C.c_int, C.c_int, C.POINTER(Lens), FP, FP, FP]),
        "mpg_mesh_fit_relief": (C.c_int, [FP, C.c_int, C.c_int, C.POINTER(Lens), C.c_float, FP, FP, FP]),
        "mpg_track_default_opts": (None, [C.POINTER(TrackOpts)]),
        "mpg_track_init": (None, [C.POINTER(Tracker), C.POINTER(TrackOpts)]),
        "mpg_track_need_detector": (C.c_int, [C.POINTER(Tracker), C.c_uint32]),
        "mpg_track_detections": (C.c_int, [C.POINTER(Tracker), C.POINTER(Detection), C.c_int, C.c_int, C.c_int, C.c_uint32]),
        "mpg_track_landmarks": (C.c_int, [C.POINTER(Tracker), FP, C.c_float, C.c_int, C.c_int]),
    }
    for name, (res, args) in sig.items():
        fn = getattr(L, name)
        fn.restype = res
        fn.argtypes = args
    _LIB = L
    return L


# ------------------------------------------------------------------------------------------------ numpy helpers
def fptr(a):
    assert a.dtype == np.float32 and a.flags["C_CONTIGUOUS"], (a.dtype, a.flags)
    return a.ctypes.data_as(FP)


def f32(a):
    return np.ascontiguousarray(np.asarray(a, np.float32))


def tensor_f(a):
    a = f32(a)
    t = Tensor(fptr(a), None, 0.0, 0)
    t._keep = a
    return t


def tensor_q(q, scale, zp):
    q = np.ascontiguousarray(np.asarray(q, np.int8))
    t = Tensor(None, q.ctypes.data_as(C.POINTER(C.c_int8)), float(scale), int(zp))
    t._keep = q
    return t


def image_rgb(rgb, k=0):
    rgb = np.ascontiguousarray(np.asarray(rgb, np.uint8))
    h, w = rgb.shape[:2]
    im = Image(FMT_RGB888, w, h, rgb.ctypes.data_as(C.POINTER(C.c_uint8)), w * 3, None, None, 0, 0, 0, k, 0)
    im._keep = rgb
    return im


def image_gray(g, k=0):
    g = np.ascontiguousarray(np.asarray(g, np.uint8))
    h, w = g.shape
    im = Image(FMT_GRAY8, w, h, g.ctypes.data_as(C.POINTER(C.c_uint8)), w, None, None, 0, 0, 0, k, 0)
    im._keep = g
    return im


def image_i420(buf, w, h, k=0, matrix=YUV_FULL, fast=False):
    """Planar I420 (Y W*H, U W*H/4, V W*H/4): the Himax WE2 SDK WDMA3 layout."""
    buf = np.ascontiguousarray(np.asarray(buf, np.uint8).ravel())
    base = buf.ctypes.data
    P = C.POINTER(C.c_uint8)
    im = Image(FMT_YUV420, w, h, C.cast(base, P), w, C.cast(base + w * h, P), C.cast(base + w * h + (w // 2) * (h // 2), P),
               w // 2, 1, matrix, k, int(fast))
    im._keep = buf
    return im


def image_nv12(buf, w, h, k=0, matrix=YUV_FULL, fast=False):
    buf = np.ascontiguousarray(np.asarray(buf, np.uint8).ravel())
    base = buf.ctypes.data
    P = C.POINTER(C.c_uint8)
    im = Image(FMT_YUV420, w, h, C.cast(base, P), w, C.cast(base + w * h, P), C.cast(base + w * h + 1, P), w, 2, matrix, k, int(fast))
    im._keep = buf
    return im


def roi(t):
    return Roi(*[float(v) for v in t])


def anchors():
    L = load()
    a = np.zeros((NUM_ANCHORS, 2), np.float32)
    L.mpg_anchors_blazeface_short(fptr(a))
    return a


def warp(img, r, ow, oh, border, interp, alpha, beta, out_type=OUT_FLOAT, q_scale=0.0, q_zp=0):
    L = load()
    out = np.zeros((oh, ow, 3), np.float32 if out_type == OUT_FLOAT else np.int8)
    o = WarpOpts(border, interp, out_type, alpha, beta, q_scale, q_zp)
    rc = L.mpg_warp(C.byref(img), C.byref(roi(r)), ow, oh, C.byref(o), out.ctypes.data_as(C.c_void_p))
    assert rc == 0, rc
    return out


def detector_input(img, interp=INTERP_CV8U):
    L = load()
    out = np.zeros((128, 128, 3), np.float32)
    r = Roi()
    rc = L.mpg_warp_detector_input(C.byref(img), interp, 0.0, 0, out.ctypes.data_as(C.c_void_p), C.byref(r))
    assert rc == 0
    return out, r


def landmark_input(img, r, interp=INTERP_CV8U, n=None):
    """The landmark crop; n: the n x n input of mpg_warp_landmark_input_n (None: mpg_warp_landmark_input, 256)."""
    L = load()
    out = np.zeros((n or 256, n or 256, 3), np.float32)
    rr = C.byref(r if isinstance(r, Roi) else roi(r))
    if n is None:
        rc = L.mpg_warp_landmark_input(C.byref(img), rr, interp, 0.0, 0, out.ctypes.data_as(C.c_void_p))
    else:
        rc = L.mpg_warp_landmark_input_n(C.byref(img), rr, n, interp, 0.0, 0, out.ctypes.data_as(C.c_void_p))
    assert rc == 0
    return out


def decode(reg, cls, anc, min_score=0.5):
    L = load()
    rt = reg if isinstance(reg, Tensor) else tensor_f(np.asarray(reg).reshape(-1))
    st = cls if isinstance(cls, Tensor) else tensor_f(np.asarray(cls).reshape(-1))
    out = (Detection * NUM_ANCHORS)()
    n = L.mpg_detector_decode(C.byref(rt), C.byref(st), fptr(anc), min_score, out, NUM_ANCHORS)
    assert n >= 0
    return out, n


def nms(dets, n, thr=0.5):
    L = load()
    idx = (C.c_int * max(n, 1))()
    out = (Detection * max(n, 1))()
    m = L.mpg_nms_weighted(dets, n, thr, idx, out, max(n, 1))
    return out, m


def project(det, r, w, h):
    L = load()
    o = Detection()
    L.mpg_detection_project(C.byref(det), C.byref(r if isinstance(r, Roi) else roi(r)), w, h, C.byref(o))
    return o


def roi_from_detection(det, w, h):
    return load().mpg_roi_from_detection(C.byref(det), w, h)


def roi_from_landmarks(lm, w, h):
    return load().mpg_roi_from_landmarks(fptr(f32(lm).reshape(-1)), w, h)


def landmarks_decode(raw, presence_logit, r, w, h, n=None):
    """mpg_landmarks_decode (256), or mpg_landmarks_decode_n for an n x n landmark input."""
    L = load()
    rt = raw if isinstance(raw, Tensor) else tensor_f(np.asarray(raw).reshape(-1))
    pt = presence_logit if isinstance(presence_logit, Tensor) else tensor_f(np.asarray(presence_logit).reshape(-1))
    lm = np.zeros((NUM_LM, 3), np.float32)
    p = C.c_float()
    rr = C.byref(r if isinstance(r, Roi) else roi(r))
    if n is None:
        rc = L.mpg_landmarks_decode(C.byref(rt), C.byref(pt), rr, w, h, fptr(lm), C.byref(p))
    else:
        rc = L.mpg_landmarks_decode_n(C.byref(rt), C.byref(pt), rr, w, h, n, fptr(lm), C.byref(p))
    assert rc == 0
    return lm, float(p.value)


def face_geometry(lm, w, h):
    M = np.zeros(16, np.float32)
    rc = load().mpg_face_geometry(fptr(f32(lm).reshape(-1)), w, h, fptr(M))
    return (M.reshape(4, 4) if rc == 0 else None), rc


def lens_from_fov(model, fov, w, h, k=(0, 0, 0, 0)):
    L = load()
    ln = Lens()
    kk = f32(k)
    rc = L.mpg_lens_from_fov(C.byref(ln), model, fov, w, h, fptr(kk))
    assert rc == 0
    return ln


def lens(model, w, h, fx, fy, cx, cy, k=(0, 0, 0, 0)):
    ln = Lens(model, w, h, fx, fy, cx, cy, (C.c_float * 4)(*k), 0.0, 0.0)
    load().mpg_lens_finish(C.byref(ln))
    return ln


def lens_to_virtual(ln, k):
    v = Lens()
    load().mpg_lens_to_virtual(C.byref(ln), k, C.byref(v))
    return v


def measure(lm, w, h, matrix, ln, compute_resid=True, fit_relief=1.0):
    L = load()
    o = MeasureOpts()
    L.mpg_measure_default_opts(C.byref(o))
    o.compute_resid = 1 if compute_resid else 0
    o.fit_relief = float(fit_relief)
    m = Measure()
    M = None if matrix is None else f32(matrix).reshape(-1)
    rc = L.mpg_measure(fptr(f32(lm).reshape(-1)), w, h, None if M is None else fptr(M), C.byref(ln), C.byref(o), C.byref(m))
    return m.as_dict(), rc


def ray_to_cam(g, ray):
    out = np.zeros(3, np.float32)
    load().mpg_ray_to_cam(fptr(f32(g)), fptr(f32(ray)), fptr(out))
    return out


def ray_rotation(ray):
    out = np.zeros(9, np.float32)
    load().mpg_ray_rotation(fptr(f32(ray)), fptr(out))
    return out.reshape(3, 3).astype(np.float64)


def euler(Rm):
    out = np.zeros(3, np.float32)
    load().mpg_euler(fptr(f32(Rm).reshape(-1)), fptr(out))
    return out.astype(np.float64)


def gaze_tokens(lm, w, h):
    t = np.zeros((NUM_TOK, 4), np.float32)
    rc = load().mpg_gaze_tokens(fptr(f32(lm).reshape(-1)), w, h, fptr(t))
    return t, rc


def to_virtual(k, W, H, x, y):
    a, b = C.c_float(), C.c_float()
    load().mpg_orient_to_virtual(k, W, H, x, y, C.byref(a), C.byref(b))
    return a.value, b.value


def to_physical(k, W, H, x, y):
    a, b = C.c_float(), C.c_float()
    load().mpg_orient_to_physical(k, W, H, x, y, C.byref(a), C.byref(b))
    return a.value, b.value
