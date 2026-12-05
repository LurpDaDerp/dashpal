"""Device front end up to the landmark crop, on host, shared by the distillation cache and the gate evaluation.

Crop rule (the firmware's, DPV_DET_EVERY_FRAME = 1): the detector runs on every frame; its largest detection with score >= 0.5
sets the ROI (box x 1.5, rotation from the two eye keypoints, no square_long: mpg_roi_from_detection); only on a detector miss
does the tracking ROI of the previous landmarks apply (box of the 478 points, square_long, x 1.5, rotation 33 -> 263:
mpg_roi_from_landmarks). The crop is mpg_warp (OpenCV-convention bilinear, BORDER_REPLICATE, u8 / 255) of that ROI to the
network's input size: 256 for the teacher and the shipped graph, 192 for the students. Every step runs in the firmware's own C
(build_mpgraph/libmpgraph.so through tests/mpgraph_lib.py) on the I420 frame (BT.601 full range, yuv_fast as on the device).

Dataset image -> device frame: PROTOCOL 4 (one similarity onto the 640 x 480 device lens, minimal shift to keep the 1.5 x face
box in frame) or the far-seat render at a given outer-corner IOD (PROTOCOL 12.4, devpath.iod_similarity), optionally with a
face offset and an in-plane roll for augmentation. Numbers produced from this are "host device-path".
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

WT = Path(__file__).resolve().parents[3]
for p in (WT, WT / "tests", WT / "tools" / "models"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import mpgraph_lib as M  # noqa: E402
from tools.gaze_eval import geometry as G  # noqa: E402

DET_SHIPPED = WT / "firmware/we2/models/face_detector_dp_a16w8.tflite"
LMK_SHIPPED = WT / "firmware/we2/models/face_landmarks_v2_dp_a16w8.tflite"
MIN_DET_SCORE = 0.5      # mpg_track_default_opts min_det_score
MIN_PRESENCE = 0.5       # mpg_track_default_opts min_presence
LMK_PX = 256             # MPG_LMK_SIZE: landmark tensor units the C decoder expects


class TFLiteNet:
    """A TFLite model with float or integer I/O: __call__(batch of float inputs) -> list of dequantised outputs by name."""

    def __init__(self, path, threads: int = 1):
        from ai_edge_litert.interpreter import Interpreter, OpResolverType
        self.path = str(path)
        self.it = Interpreter(model_path=self.path, num_threads=threads,
                              experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        self.it.allocate_tensors()
        self.di = self.it.get_input_details()[0]
        self.do = self.it.get_output_details()
        self.px = int(self.di["shape"][1])

    def __call__(self, x: np.ndarray) -> dict:
        import common as C
        self.it.set_tensor(self.di["index"], C.quantize_input(x[None].astype(np.float32), self.di))
        self.it.invoke()
        return {d["name"]: C.dequant(self.it.get_tensor(d["index"]), d).ravel() for d in self.do}


class Detector(TFLiteNet):
    def reg_cls(self, x):
        out = list(self(x).values())
        reg = next(v for v in out if v.size == 896 * 16)
        cls = next(v for v in out if v.size == 896)
        return reg, cls


class Mesh(TFLiteNet):
    """A 478-landmark net: crop (px x px x 3, 0..1) -> (478 x 3 in 256-px tensor units, presence logit)."""

    def lm(self, crop):
        out = self(crop)
        self.last = out
        lm = next(v for v in out.values() if v.size == 1434).reshape(478, 3) * (LMK_PX / self.px)
        pres = [v for k, v in sorted(out.items()) if v.size == 1 and k == "Identity_1"]
        return lm.astype(np.float32), float(pres[0][0]) if pres else float("nan")


# ------------------------------------------------------------------------------------------------ dataset image -> frame
def plan_similarity(row: dict, iod: float | None = None, offset=(0.0, 0.0)):
    """Similarity onto the device frame and the device K (cv convention). iod None = protocol scale (needs K); offset moves the
    face centre (px) before the minimal shift. Returns (Similarity, K_dev) or (None, None) when the row cannot be placed."""
    K = np.asarray(row["K"], np.float64)
    dist = np.asarray(row["dist"], np.float64)
    w, h = int(row["w"]), int(row["h"])
    lm = np.asarray(row["lm"], np.float64)
    if not np.isfinite(lm[:, :2]).all():
        return None, None
    if not np.isfinite(K).all():            # no intrinsics (100-Driver): a nominal pinhole with the image width as focal length
        K = np.array([w, w, (w - 1) / 2, (h - 1) / 2], np.float64)
        dist = np.zeros(5)
    px = G.undistort_px(lm[:, :2] * [w, h], K, dist)
    if iod is None:
        if not np.isfinite(np.asarray(row["K"], np.float64)).all():   # protocol scale undefined: native 640-wide view instead
            s = G.DEV_W / w
            sim = G.Similarity(s, G.DEV_C_CV[0] - s * (w - 1) / 2, G.DEV_C_CV[1] - s * (h - 1) / 2)
        else:
            sim = G.Similarity.for_lens(K)
    else:
        s = iod / float(np.linalg.norm(px[33] - px[263]))
        c = 0.5 * (px.min(0) + px.max(0))
        sim = G.Similarity(s, G.DEV_C_CV[0] - s * c[0], G.DEV_C_CV[1] - s * c[1])
    sim = sim.shifted(float(offset[0]), float(offset[1]))
    box = G.face_box(sim.apply(px))
    dx, dy = G.minimal_shift(box)
    sim = sim.shifted(dx, dy)
    return sim, sim.device_K(K), K, dist


def device_frame(img: np.ndarray, K, dist, sim, roll_deg: float = 0.0, centre=None) -> np.ndarray:
    import cv2
    fr = G.render(img, K, dist, sim)
    if roll_deg:
        c = centre if centre is not None else G.DEV_C_CV
        A = cv2.getRotationMatrix2D((float(c[0]), float(c[1])), float(roll_deg), 1.0)
        fr = cv2.warpAffine(fr, A, (G.DEV_W, G.DEV_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return fr


def i420_image(frame_rgb: np.ndarray, grey: bool = False):
    """The device's I420 frame; grey=True sets U = V = 128 (night mode / injected grey stills: the device's YUV -> RGB then
    gives luma in all three channels)."""
    from tests.we2app_lib import i420_from_rgb
    buf = i420_from_rgb(frame_rgb)
    if grey:
        buf[G.DEV_W * G.DEV_H:] = 128
    return M.image_i420(buf, G.DEV_W, G.DEV_H, 0, M.YUV_FULL, fast=True)


# ------------------------------------------------------------------------------------------------ front end
def detect(img, det: Detector):
    """(ROI tuple, score) of the largest detection with score >= 0.5, or (None, best score)."""
    x, lb = M.detector_input(img, M.INTERP_CV8U)
    reg, cls = det.reg_cls(x)
    dets, nd = M.decode(reg, cls, M.anchors())
    out, m = M.nms(dets, nd)
    best, area, sc = None, -1.0, 0.0
    for i in range(m):
        d = M.project(out[i], lb, G.DEV_W, G.DEV_H)
        sc = max(sc, d.score)
        if d.score < MIN_DET_SCORE:
            continue
        a = (d.xmax - d.xmin) * G.DEV_W * (d.ymax - d.ymin) * G.DEV_H
        if a > area:
            area, best = a, d
    if best is None:
        return None, sc
    return M.roi_from_detection(best, G.DEV_W, G.DEV_H).tuple(), float(best.score)


def crop(img, roi, px: int) -> np.ndarray:
    return M.warp(img, roi, px, px, M.BORDER_REPLICATE, M.INTERP_CV8U, 1.0 / 255.0, 0.0)


def decode(lm256: np.ndarray, logit: float, roi) -> tuple[np.ndarray, float]:
    """Tensor landmarks (256-px units) -> device-frame normalised landmarks (x / 640, y / 480) and presence (sigmoid)."""
    lm, p = M.landmarks_decode(np.asarray(lm256, np.float32).reshape(-1), np.array([logit], np.float32), roi, G.DEV_W, G.DEV_H)
    return lm, p


def track_roi(lm_norm: np.ndarray):
    return M.roi_from_landmarks(lm_norm, G.DEV_W, G.DEV_H).tuple()


def measure(lm_norm: np.ndarray, K_dev) -> dict | None:
    """The device measurement stage on device-frame landmarks: head rotation (head_R, head_ypr), EAR, lid separation, eye width."""
    Mx, rc = M.face_geometry(lm_norm, G.DEV_W, G.DEV_H)
    if Mx is None:
        return None
    lens = G.mpg_lens(np.asarray(K_dev, np.float64))
    ln = M.lens(M.LENS_PINHOLE, G.DEV_W, G.DEV_H, *[float(v) for v in lens[:4]])
    m, rc = M.measure(lm_norm, G.DEV_W, G.DEV_H, Mx, ln, compute_resid=False)
    return m if rc >= 0 else None


