#!/usr/bin/env python3
"""Python reference of the WE2 front end (detector, ROI choice, landmark model), shared by tools/we2/e2e_host.py and the
track T11 tools. It mirrors firmware/we2/app/dashpal_vision/dpv_pipe.c and firmware/we2/mpgraph's tracker.

Networks: IntNets runs track T1's shipped integer detector and landmark model with the WE2's input convention (int8 =
pixel - 128) and dequantised outputs; tests/mpgraph_ref.Nets runs MediaPipe's float models. Mixed pairs are allowed
(MixNets) for the one-stage-at-a-time ablations.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

MODELS = ROOT / "firmware" / "we2" / "models"


def interp(path):
    from ai_edge_litert.interpreter import Interpreter, OpResolverType
    it = Interpreter(model_path=str(path), experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    it.allocate_tensors()
    return it


class IntNets:
    """T1's integer detector and landmark model with the WE2's input convention (pixel - 128) and dequantised outputs."""

    def __init__(self, det=MODELS / "face_detector_dp_a16w8.tflite", lmk=MODELS / "face_landmarks_v2_dp_a16w8.tflite"):
        self.det = interp(det)
        self.lmk = interp(lmk)

    @staticmethod
    def _run(it, q):
        d = it.get_input_details()[0]
        it.set_tensor(d["index"], q[None].astype(np.int8))
        it.invoke()
        out = {}
        for o in it.get_output_details():
            sc, zp = o["quantization"]
            out[o["name"]] = (it.get_tensor(o["index"]).astype(np.float64) - zp) * sc
        return out

    def detector(self, x):                       # x in [-1, 1] from the uint8 letterbox: int8 = pixel - 128
        o = self._run(self.det, np.round((x + 1.0) * 127.5) - 128)
        return o["regressors"][0].astype(np.float32), o["classificators"][0, :, 0].astype(np.float32)

    def landmarks(self, x):                      # x in [0, 1]: int8 = pixel - 128
        o = self._run(self.lmk, np.round(x * 255.0) - 128)
        return o["Identity"].reshape(-1).astype(np.float32), float(o["Identity_1"].ravel()[0])


class MixNets:
    """Detector from one network set, landmark model from another (ablations)."""

    def __init__(self, det_nets, lmk_nets):
        self.d, self.m = det_nets, lmk_nets

    def detector(self, x):
        return self.d.detector(x)

    def landmarks(self, x):
        return self.m.landmarks(x)


# ------------------------------------------------------------------------------------------------ front end
def _detections(rgb, nets, roi, W, H):
    """Detector on the square ROI (cx, cy, side, side, 0) of the frame (zero border outside the frame, uint8 warp as the
    firmware's 8-bit sampler), detections projected to image-normalised coordinates."""
    import cv2

    from tests import mpgraph_ref as R
    x = R.warp(rgb, *roi, 128, 128, cv2.BORDER_CONSTANT).astype(np.float32) / 127.5 - 1.0
    rb, rs = nets.detector(x)
    return [R.project(d, roi, W, H) for d in R.nms(R.decode(rb, rs))]


def _largest(dets):
    return max(dets, key=lambda d: (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1])) if dets else None


# Acquisition and face-window policy (track T11), the same constants and order as firmware/we2/app/dashpal_vision/dpv_acq.c.
ACQ_WIN_PER_ROI = 2.4        # face window side = 2.4 x the tracked ROI side: the face then looks to the detector like a face
                             # with an IOD of about 90 px in the full frame (ROI side ~ 3.0 x IOD for a frontal face)
ACQ_WIN_MIN = 128.0          # smallest window side (px): no upsampling beyond 1:1 into the 128 x 128 detector input
ACQ_WIN_ENTER = 0.65         # face window used when its side < 0.65 x the frame's long side (ROI side < ~173 px) ...
ACQ_WIN_EXIT = 0.75          # ... and kept until its side >= 0.75 x the long side (hysteresis)
ACQ_TILES = (320.0, 213.0)   # acquisition tiles: 2x and 3x zoom grids (half-overlapping), after a centred 2x window
ACQ_LAST_MS = 2000           # a face lost less than this long ago: its last place is tried first
ACQ_REFRESH_MS = 1000        # while the face window is in use: the full frame is also searched this often (largest face)
ACQ_MIN_SIZE_RATIO = 0.6     # acquisition-window detections: ROI side >= 0.6 x the remembered driver ROI side ...
ACQ_SIZE_MEMORY_MS = 60000   # ... while the driver was tracked less than this long ago (back-seat passengers)


def tile_list(W, H):
    """Acquisition windows in order: centred 2x window, then the 2x grid, then the 3x grid, each grid nearest the frame
    centre first (31 windows at 640 x 480)."""
    out = [(W / 2, H / 2, ACQ_TILES[0])]
    for side in ACQ_TILES:
        nx = max(1, int(np.ceil(np.float32(2 * W / side - 1))))
        ny = max(1, int(np.ceil(np.float32(2 * H / side - 1))))
        grid = [(side / 2 + (W - side) * i / (nx - 1) if nx > 1 else W / 2,
                 side / 2 + (H - side) * j / (ny - 1) if ny > 1 else H / 2, side) for j in range(ny) for i in range(nx)]
        # nearest the centre first (stable); key in units of 16 px^2, rounded, as dpv_acq.c (symmetric tiles tie exactly)
        out += sorted(grid, key=lambda t: int(((t[0] - W / 2) ** 2 + (t[1] - H / 2) ** 2) / 16.0 + 0.5))
    return out


def window_side(roi):
    return max(ACQ_WIN_MIN, ACQ_WIN_PER_ROI * max(roi[2], roi[3]))


def face_window(roi, W, H, win_mode=False):
    """Detector window for a tracked face: centred on its ROI, side window_side(roi), used while that side is below
    ACQ_WIN_ENTER (ACQ_WIN_EXIT once in use) x the frame's long side. None = the full-frame letterbox (T10's behaviour)."""
    side = window_side(roi)
    if not side < (ACQ_WIN_EXIT if win_mode else ACQ_WIN_ENTER) * max(W, H):
        return None
    return (float(roi[0]), float(roi[1]), float(side))


def _roi_iou(a, b):
    """mpg_roi_iou: IoU of the two ROIs' axis-aligned boxes (centre, width, height; rotation ignored)."""
    ax0, ax1, ay0, ay1 = a[0] - a[2] / 2, a[0] + a[2] / 2, a[1] - a[3] / 2, a[1] + a[3] / 2
    bx0, bx1, by0, by1 = b[0] - b[2] / 2, b[0] + b[2] / 2, b[1] - b[3] / 2, b[1] + b[3] / 2
    iw, ih = max(0.0, min(ax1, bx1) - max(ax0, bx0)), max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


class FrontEnd:
    """The WE2 front end on RGB frames (dpv_pipe.c), one face, no orientation search.

    mode 'full'  (T10): the detector on the whole frame (letterbox) every frame, its ROI whenever it finds a face, the
                 tracking ROI of the previous landmarks on a miss.
    mode 'zoom'  (T11): as 'full', but while a face is tracked the detector runs on a face window (face_window) when the
                 face is small, plus the full frame every ACQ_REFRESH_MS; without a track, a full-frame miss is followed in
                 the same frame by up to `tiles` acquisition windows (last place, then tile_list cycling over frames),
                 whose detections must be at least ACQ_MIN_SIZE_RATIO of the last tracked face (driver-size rule).
    mode 'track' (MediaPipe VIDEO): the detector only without a track (full frame, then as 'zoom' when it misses), the
                 tracking ROI otherwise.
    assoc_iou (default 0.5, the firmware's DPV_TRACK_ASSOC_IOU, configuration C): while a face is tracked, a detection
                 whose ROI overlaps the tracked (landmark) ROI by IoU > assoc_iou (axis-aligned boxes, as mpg_roi_iou) keeps
                 the landmark ROI (roi_src 'assoc_<src>'); 0 = the detector ROI whenever it finds a face (H_hyb).
    step() returns dict(lm (478 x 3 image-normalised), matrix, presence, roi, roi_src, det_runs, windows) or None, and
    always sets self.last (the same fields plus det_runs for frames without a face)."""

    def __init__(self, nets, mode="zoom", W=640, H=480, tiles=2, geometry=True, assoc_iou=0.5):
        self.nets, self.mode, self.W, self.H, self.tiles, self.geometry = nets, mode, W, H, tiles, geometry
        self.assoc_iou = float(assoc_iou)
        self.tile_seq = tile_list(W, H)
        self.reset()

    def reset(self):
        self.roi = None           # tracked ROI (from the last landmarks)
        self.tile_i = 0
        self.last_roi, self.t_lost = None, None
        self.t_full = None
        self.win_mode = False
        self.wlast = None         # the last face-window detection
        self.size, self.t_size = None, None
        self.rejected = 0
        self.last = None

    def _size_ok(self, d, t_ms):
        if self.size is None or t_ms - self.t_size >= ACQ_SIZE_MEMORY_MS:
            return True
        from tests import mpgraph_ref as R
        r = R.roi_from_detection(d, self.W, self.H)
        if max(r[2], r[3]) >= ACQ_MIN_SIZE_RATIO * self.size:
            return True
        self.rejected += 1
        return False

    def _run(self, rgb, win):
        if win is None:
            from tests import mpgraph_ref as R
            roi = R.letterbox(self.W, self.H) + (0.0,)
        else:
            roi = (win[0], win[1], win[2], win[2], 0.0)
        self._runs.append("full" if win is None else win)
        return _detections(rgb, self.nets, roi, self.W, self.H)

    def _acquire(self, rgb, t_ms):
        """Full frame, then (zoom/track modes) up to self.tiles acquisition windows. Returns (detections, source)."""
        dets = self._run(rgb, None)
        if dets or self.mode == "full":
            return dets, "full"
        for _ in range(self.tiles):
            if self.last_roi is not None and self.t_lost is not None and t_ms - self.t_lost < ACQ_LAST_MS:
                side = window_side(self.last_roi)
                if not side < max(self.W, self.H):
                    side = ACQ_TILES[0]                  # a large face the full frame has just missed: a 2x window
                win = (float(self.last_roi[0]), float(self.last_roi[1]), side)
                self.last_roi = None                     # tried once
                src = "last"
            else:
                win = self.tile_seq[self.tile_i % len(self.tile_seq)]
                self.tile_i += 1
                src = "tile"
            dets = [d for d in self._run(rgb, win) if self._size_ok(d, t_ms)]   # driver-size rule
            if dets:
                return dets, src
        return [], "none"

    def step(self, rgb, t_ms=0):
        from tests import mpgraph_ref as R
        W, H = self.W, self.H
        self._runs = []
        det, src = None, "none"
        if self.roi is None:
            dets, src = self._acquire(rgb, t_ms)
            det = _largest(dets)
        elif self.mode == "full":
            det = _largest(self._run(rgb, None))
            src = "full"
        elif self.mode == "zoom":
            win = face_window(self.roi, W, H, self.win_mode)
            self.win_mode = win is not None
            if win is None:
                det, src = _largest(self._run(rgb, None)), "full"
                self.wlast = None
            elif self.t_full is None or t_ms - self.t_full >= ACQ_REFRESH_MS:
                # refresh: the full frame INSTEAD of the window; its face is taken only when it is another face larger
                # than the last window detection; the tracked face again (or a miss) keeps the landmarks' own ROI
                self.t_full = t_ms
                full, src = _largest(self._run(rgb, None)), "full"
                if full is not None and not _inside(full, self.roi, W, H) and (self.wlast is None or
                                                                                _switch(full, self.wlast, self.roi, W, H)):
                    det = full
            else:
                det, src = _largest(self._run(rgb, win)), "window"
                if det is not None:
                    self.wlast = det
        roi_src = "det_" + src if det is not None else ("track" if self.roi is not None else "none")
        if det is not None and self.roi is not None and self.assoc_iou > 0.0 and \
                _roi_iou(R.roi_from_detection(det, W, H), self.roi) > self.assoc_iou:
            roi, roi_src = self.roi, "assoc_" + src      # the detector sees the tracked face: the landmark ROI stays
        elif det is not None:
            roi = R.roi_from_detection(det, W, H)
        elif self.roi is not None:
            roi = self.roi
        else:
            self.last = dict(det_runs=len(self._runs), windows=self._runs, roi_src="none")
            return None
        raw, logit = self.nets.landmarks(R.landmark_input(rgb, roi, uint8_warp=True))
        lm, p = R.landmarks_decode(raw, logit, roi, W, H)
        if p < 0.5:
            if self.roi is not None:                     # a tracked face was lost: remember where it was last looked for
                self.last_roi, self.t_lost = roi, t_ms
            self.roi = None
            self.win_mode = False
            self.last = dict(det_runs=len(self._runs), windows=self._runs, roi_src=roi_src, presence=p, lost=True)
            return None
        if self.roi is None:
            self.tile_i = 0                              # acquired: the next acquisition starts with the centre again
            self.win_mode = False
            self.t_full = t_ms if src == "full" else None
        self.roi = R.roi_from_landmarks(lm, W, H)
        self.size, self.t_size = max(self.roi[2], self.roi[3]), t_ms
        out = dict(lm=lm.astype(np.float32), presence=p, roi=roi, roi_src=roi_src, det_runs=len(self._runs), windows=self._runs)
        if self.geometry:
            out["matrix"] = R.geometry(lm, W, H).astype(np.float32)
        self.last = out
        return out


def _inside(d, roi, W, H):
    c = ((d["box"][0] + d["box"][2]) / 2 * W, (d["box"][1] + d["box"][3]) / 2 * H)
    return abs(c[0] - roi[0]) <= roi[2] / 2 and abs(c[1] - roi[1]) <= roi[3] / 2


def _switch(full, det, roi, W, H):
    """Full-frame refresh: switch to the full-frame face when it is larger than the windowed one and is another face
    (its centre outside the tracked ROI)."""
    a = lambda d: (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1])  # noqa: E731
    c = ((full["box"][0] + full["box"][2]) / 2 * W, (full["box"][1] + full["box"][3]) / 2 * H)
    inside = abs(c[0] - roi[0]) <= roi[2] / 2 and abs(c[1] - roi[1]) <= roi[3] / 2
    return a(full) > a(det) and not inside
