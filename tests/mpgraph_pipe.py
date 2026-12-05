"""The C graph driven end to end on the host: every stage in the mpgraph C library, the two networks in litert (float).

c_image_mode(): MediaPipe IMAGE mode (detector on every call, highest-score face).
c_track(): the C tracker (mpg_track_*) over a frame sequence: MediaPipe VIDEO mode with one face when det_refresh_ms = 0, the
detector on every frame (gaze-deploy H_hyb) with det_every_frame.
"""
from __future__ import annotations

import ctypes as C

import numpy as np

import mpgraph_lib as M
import mpgraph_ref as R


def _detect(img, interp, n, pick="first"):
    L = M.load()
    vw, vh = C.c_int(), C.c_int()
    L.mpg_image_virtual_size(C.byref(img), C.byref(vw), C.byref(vh))
    W, H = vw.value, vh.value
    x, lb = M.detector_input(img, interp)
    rb, rs = n.detector(x)
    dets, nd = M.decode(rb.reshape(-1), rs, M.anchors())
    out, m = M.nms(dets, nd)
    proj = (M.Detection * max(m, 1))()
    for i in range(m):
        proj[i] = M.project(out[i], lb, W, H)
    return W, H, proj, m, dict(det_in=x, rb=rb, rs=rs, lb=lb)


def c_image_mode(img, interp=M.INTERP_CV8U, n=None):
    n = n or R.nets()
    W, H, proj, m, extra = _detect(img, interp, n)
    if m == 0:
        return None
    d = proj[0]
    roi = M.roi_from_detection(d, W, H)
    crop = M.landmark_input(img, roi, interp)
    raw, logit = n.landmarks(crop)
    lm, p = M.landmarks_decode(raw, np.array([logit], np.float32), roi, W, H)
    mat, rc = M.face_geometry(lm, W, H)
    return dict(det=d, roi=roi.tuple(), lm=lm, presence=p, matrix=mat, W=W, H=H, crop=crop, raw=raw, logit=logit, **extra)


def c_track(frames_imgs, t_ms, det_refresh_ms=0, interp=M.INTERP_CV8U, n=None, det_every_frame=False):
    """frames_imgs: list of mpgraph Image; returns per-frame dicts (lm or None, roi used, detector ran)."""
    n = n or R.nets()
    L = M.load()
    o = M.TrackOpts()
    L.mpg_track_default_opts(C.byref(o))
    o.det_refresh_ms = det_refresh_ms
    o.det_every_frame = int(det_every_frame)
    tr = M.Tracker()
    L.mpg_track_init(C.byref(tr), C.byref(o))
    res = []
    for img, t in zip(frames_imgs, t_ms):
        ran = bool(L.mpg_track_need_detector(C.byref(tr), int(t)))
        vw, vh = C.c_int(), C.c_int()
        L.mpg_image_virtual_size(C.byref(img), C.byref(vw), C.byref(vh))
        W, H = vw.value, vh.value
        if ran:
            W, H, proj, m, _ = _detect(img, interp, n)
            L.mpg_track_detections(C.byref(tr), proj, m, W, H, int(t))
        if not tr.has_roi:
            res.append(dict(lm=None, roi=None, det=ran, presence=float("nan")))
            continue
        roi = M.Roi(*tr.roi.tuple())
        raw, logit = n.landmarks(M.landmark_input(img, roi, interp))
        lm, p = M.landmarks_decode(raw, np.array([logit], np.float32), roi, W, H)
        ok = L.mpg_track_landmarks(C.byref(tr), M.fptr(lm.reshape(-1)), p, W, H)
        res.append(dict(lm=lm if ok else None, roi=roi.tuple(), det=ran, presence=p))
    return res
