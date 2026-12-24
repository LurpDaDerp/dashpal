"""Reference implementations for the mpgraph parity tests.

- A numpy port of docs/rewrite/notes/F_mediapipe_internals.md Appendix A (the re-implementation that matched MediaPipe to
  0.034 px): warps with cv2.warpPerspective, anchors, decode, weighted NMS, projection, ROI, landmark un-projection,
  the geometry pipeline (float64).
- The networks through ai_edge_litert in float (the C library does everything else).
- The real MediaPipe FaceLandmarker / FaceDetector (mediapipe 1.2.2) in IMAGE and VIDEO mode.
- A numpy one-euro filter with MediaPipe's face-landmarker settings (note F section 4), to compare a tracked sequence with
  VIDEO mode, which smooths its output landmarks when num_faces is 1.
"""
from __future__ import annotations

import math
import zipfile
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "models" / "face_landmarker.task"
BENCH = ROOT / "firmware" / "xiao_esp32s3_sense" / "models" / "bench_face.png"
GEOMETRY_MEMBER = "geometry_pipeline_metadata_landmarks.binarypb"


# ------------------------------------------------------------------------------------------------ networks (litert, float)
class Nets:
    def __init__(self, task=TASK):
        from ai_edge_litert.interpreter import Interpreter
        z = zipfile.ZipFile(task)

        def interp(name):
            it = Interpreter(model_content=z.read(name))
            it.allocate_tensors()
            return it
        self.det = interp("face_detector.tflite")
        self.lmk = interp("face_landmarks_detector.tflite")

    def detector(self, x):
        it = self.det
        it.set_tensor(it.get_input_details()[0]["index"], np.asarray(x, np.float32)[None])
        it.invoke()
        o = {d["name"]: it.get_tensor(d["index"]) for d in it.get_output_details()}
        return o["regressors"][0].astype(np.float32), o["classificators"][0, :, 0].astype(np.float32)

    def landmarks(self, x):
        it = self.lmk
        it.set_tensor(it.get_input_details()[0]["index"], np.asarray(x, np.float32)[None])
        it.invoke()
        o = {d["name"]: it.get_tensor(d["index"]) for d in it.get_output_details()}
        return o["Identity"].reshape(-1).astype(np.float32), float(o["Identity_1"].ravel()[0])


@lru_cache(maxsize=1)
def nets():
    return Nets()


def load_rgb(path=BENCH):
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


# ------------------------------------------------------------------------------------------------ Appendix A port
def warp(src, cx, cy, w, h, rot, ow, oh, border):
    """ImageToTensorOpenCvConverter: boxPoints of the rotated ROI -> destination corners, warpPerspective bilinear."""
    srcp = cv2.boxPoints(((cx, cy), (w, h), rot * 180 / math.pi)).astype(np.float32)
    M = cv2.getPerspectiveTransform(srcp, np.float32([[0, oh], [0, 0], [ow, 0], [ow, oh]]))
    return cv2.warpPerspective(src, M, (ow, oh), flags=cv2.INTER_LINEAR, borderMode=border, borderValue=0)


def roi_matrix(cx, cy, w, h, rot, iw, ih):
    a, b, c, d = w, h, math.cos(rot), math.sin(rot)
    return np.array([[a * c / iw, -b * d / iw, 0, (-0.5 * a * c + 0.5 * b * d + cx) / iw],
                     [a * d / ih, b * c / ih, 0, (-0.5 * b * c - 0.5 * a * d + cy) / ih], [0, 0, a / iw, 0], [0, 0, 0, 1]])


def letterbox(W, H):
    cx, cy, rw, rh = W / 2, H / 2, float(W), float(H)
    rw, rh = (rw, rw) if 1.0 > rh / rw else (rh, rh)
    return cx, cy, rw, rh


def detector_input(rgb_u8, uint8_warp=False):
    H, W = rgb_u8.shape[:2]
    cx, cy, rw, rh = letterbox(W, H)
    src = rgb_u8 if uint8_warp else rgb_u8.astype(np.float32)
    x = warp(src, cx, cy, rw, rh, 0.0, 128, 128, cv2.BORDER_CONSTANT).astype(np.float32) / 127.5 - 1.0
    return x, (cx, cy, rw, rh, 0.0)


def anchors():
    a = []
    for fm, n in ((16, 2), (8, 6)):
        a += [((xx + 0.5) / fm, (yy + 0.5) / fm) for yy in range(fm) for xx in range(fm) for _ in range(n)]
    return np.array(a)


def decode(rb, rs, A=None, thr=0.5):
    A = anchors() if A is None else A
    rb = rb.astype(np.float64)
    xc, yc, bw, bh = rb[:, 0] / 128 + A[:, 0], rb[:, 1] / 128 + A[:, 1], rb[:, 2] / 128, rb[:, 3] / 128
    kp = rb[:, 4:16].reshape(-1, 6, 2) / 128 + A[:, None]
    sc = 1 / (1 + np.exp(-np.clip(rs.astype(np.float64), -100, 100)))
    return [dict(i=int(i), s=sc[i], box=np.array([xc[i] - bw[i] / 2, yc[i] - bh[i] / 2, xc[i] + bw[i] / 2, yc[i] + bh[i] / 2]), kp=kp[i])
            for i in np.where((sc >= thr) & (bw >= 0) & (bh >= 0))[0]]


def iou(a, b):
    i = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0


def nms(dets, thr=0.5):
    rem, out = sorted(dets, key=lambda d: -d["s"]), []
    while rem:
        t = rem[0]
        cand = [d for d in rem if iou(d["box"], t["box"]) > thr]
        rest = [d for d in rem if iou(d["box"], t["box"]) <= thr]
        tw = sum(d["s"] for d in cand)
        out.append(dict(s=t["s"], box=sum(d["box"] * d["s"] for d in cand) / tw, kp=sum(d["kp"] * d["s"] for d in cand) / tw))
        if len(rest) == len(rem):
            break
        rem = rest
    return out


def project(d, roi, W, H):
    M = roi_matrix(*roi, W, H)
    P = lambda p: np.array([M[0, 0] * p[0] + M[0, 1] * p[1] + M[0, 3], M[1, 0] * p[0] + M[1, 1] * p[1] + M[1, 3]])  # noqa: E731
    b = d["box"]
    cs = np.array([P(p) for p in [(b[0], b[1]), (b[2], b[1]), (b[2], b[3]), (b[0], b[3])]])
    return dict(s=d["s"], box=np.r_[cs.min(0), cs.max(0)], kp=np.array([P(p) for p in d["kp"]]))


def nr(a):
    return a - 2 * math.pi * math.floor((a + math.pi) / (2 * math.pi))


def roi_from_detection(d, W, H):
    box, kps = d["box"], d["kp"]
    rot = nr(-math.atan2(-(kps[1, 1] - kps[0, 1]) * H, (kps[1, 0] - kps[0, 0]) * W))
    ncx, ncy, nw, nh = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2, (box[2] - box[0]) * 1.5, (box[3] - box[1]) * 1.5
    return (ncx * W, ncy * H, nw * W, nh * H, rot)


def roi_from_landmarks(lm, W, H):
    """face_landmarks_detector_graph.cc next-frame rect: 478-point box, rotation 33 -> 263, square_long, x1.5."""
    x0, y0 = lm[:, 0].min(), lm[:, 1].min()
    x1, y1 = lm[:, 0].max(), lm[:, 1].max()
    rot = nr(-math.atan2(-(lm[263, 1] - lm[33, 1]) * H, (lm[263, 0] - lm[33, 0]) * W))
    w, h = x1 - x0, y1 - y0
    ls = max(w * W, h * H)
    return ((x0 + w / 2) * W, (y0 + h / 2) * H, 1.5 * ls, 1.5 * ls, rot)


def landmark_input(rgb_u8, roi, uint8_warp=False):
    src = rgb_u8 if uint8_warp else rgb_u8.astype(np.float32)
    return warp(src, *roi, 256, 256, cv2.BORDER_REPLICATE).astype(np.float32) / 255.0


def landmarks_decode(raw, logit, roi, W, H):
    n = np.asarray(raw, np.float64).reshape(478, 3) / 256.0
    R = roi_matrix(*roi, W, H)
    lm = np.c_[n[:, 0] * R[0, 0] + n[:, 1] * R[0, 1] + R[0, 3], n[:, 0] * R[1, 0] + n[:, 1] * R[1, 1] + R[1, 3],
               n[:, 2] * math.hypot(R[0, 0], R[1, 0])]
    return lm, 1 / (1 + math.exp(-float(logit)))


@lru_cache(maxsize=1)
def canonical():
    """(canon 3 x 468 cm, weights 468) decoded from the task's geometry metadata (same decoder as the table generator)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("gen_tables", ROOT / "tools" / "mpgraph" / "gen_tables.py")
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    canon, _, basis = g.decode_geometry(zipfile.ZipFile(TASK).read(GEOMETRY_MEMBER))
    w = np.zeros(468)
    for lid, wt in basis:
        w[lid] = wt
    return canon.T.astype(np.float64), w


def weop(src, tgt, w):
    sw = np.sqrt(w)
    A_ = src * sw
    B_ = tgt * sw
    tot = (sw * sw).sum()
    Ac = A_ - ((A_ * sw).sum(1) / tot)[:, None] * sw[None]
    U, S, Vt = np.linalg.svd(B_ @ Ac.T)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        U[:, 2] *= -1
    Rm = U @ Vt
    s = ((Rm @ Ac) * B_).sum() / (Ac * A_).sum()
    t = ((B_ - s * Rm @ A_) * sw).sum(1) / tot
    T = np.eye(4)
    T[:3, :3] = s * Rm
    T[:3, 3] = t
    return T


def geometry(lm, W, H, fov=63.0, near=1.0):
    canon, wts = canonical()
    lm468 = np.asarray(lm, np.float64)[:468]
    hn = 2 * near * math.tan(0.5 * math.radians(fov))
    wn = W * hn / H
    Pm = lm468.T.copy()
    Pm[1] = 1 - Pm[1]
    Pm *= np.array([[wn], [hn], [wn]])
    Pm[0] -= wn / 2
    Pm[1] -= hn / 2
    depth = Pm[2].mean()

    def unproject(scale):
        Q = Pm.copy()
        Q[2] = (Q[2] - depth + near) / scale
        Q[0] *= Q[2] / near
        Q[1] *= Q[2] / near
        Q[2] *= -1
        return Q
    I = Pm.copy()  # noqa: E741
    I[2] *= -1
    s1 = np.linalg.norm(weop(canon, I, wts)[:3, 0])
    s2 = np.linalg.norm(weop(canon, unproject(s1), wts)[:3, 0])
    return weop(canon, unproject(s1 * s2), wts)


def image_mode(rgb_u8, uint8_warp=False, n=None):
    """Appendix A IMAGE-mode pipeline on one RGB frame -> dict (detection, roi, landmarks, presence, matrix)."""
    n = n or nets()
    H, W = rgb_u8.shape[:2]
    x, lb = detector_input(rgb_u8, uint8_warp)
    rb, rs = n.detector(x)
    dets = nms(decode(rb, rs))
    if not dets:
        return None
    d = project(dets[0], lb, W, H)
    roi = roi_from_detection(d, W, H)
    raw, logit = n.landmarks(landmark_input(rgb_u8, roi, uint8_warp))
    lm, p = landmarks_decode(raw, logit, roi, W, H)
    return dict(det=d, roi=roi, lm=lm, presence=p, matrix=geometry(lm, W, H), det_in=x, raw=raw, logit=logit, rb=rb, rs=rs)


# ------------------------------------------------------------------------------------------------ MediaPipe itself
class MediaPipe:
    """FaceLandmarker (num_faces 1, matrix on, blendshapes off) in IMAGE or VIDEO mode, and the FaceDetector."""

    def __init__(self, mode="image", num_faces=1):
        import mediapipe as mp
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision
        self.mp = mp
        rm = vision.RunningMode.IMAGE if mode == "image" else vision.RunningMode.VIDEO
        self.mode = mode
        opts = vision.FaceLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_buffer=TASK.read_bytes()), running_mode=rm,
                                            num_faces=num_faces, min_face_detection_confidence=0.5, min_face_presence_confidence=0.5,
                                            min_tracking_confidence=0.5, output_face_blendshapes=False,
                                            output_facial_transformation_matrixes=True)
        self.lmk = vision.FaceLandmarker.create_from_options(opts)

    def __call__(self, rgb_u8, t_ms=None):
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_u8))
        r = self.lmk.detect(img) if self.mode == "image" else self.lmk.detect_for_video(img, int(t_ms))
        if not r.face_landmarks:
            return None
        lm = np.array([[p.x, p.y, p.z] for p in r.face_landmarks[0]], np.float32)
        return dict(lm=lm, matrix=np.asarray(r.facial_transformation_matrixes[0], np.float32))

    def close(self):
        self.lmk.close()


def mediapipe_detector(rgb_u8):
    import mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision
    blob = zipfile.ZipFile(TASK).read("face_detector.tflite")
    opts = vision.FaceDetectorOptions(base_options=mpt.BaseOptions(model_asset_buffer=blob), min_detection_confidence=0.5,
                                      min_suppression_threshold=0.5)
    with vision.FaceDetector.create_from_options(opts) as fd:
        r = fd.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_u8)))
    out = []
    for d in r.detections:
        bb = d.bounding_box
        out.append(dict(score=d.categories[0].score, box_px=(bb.origin_x, bb.origin_y, bb.width, bb.height),
                        kp=np.array([[k.x, k.y] for k in d.keypoints])))
    return out


# ------------------------------------------------------------------------------------------------ one-euro (note F section 4)
class OneEuroLandmarks:
    """MediaPipe LandmarksSmoothingCalculator with the face landmarker's one-euro options (min_cutoff 0.05, beta 80,
    derivate_cutoff 1, frequency 30 initial, value scale 1 / object scale), applied to normalised (478, 3) landmarks."""

    def __init__(self, min_cutoff=0.05, beta=80.0, dcut=1.0, freq=30.0):
        self.min_cutoff, self.beta, self.dcut, self.freq0 = min_cutoff, beta, dcut, freq
        self.reset()

    def reset(self):
        self.freq = self.freq0
        self.last_ns = 0
        self.x_raw = self.x_st = self.d_st = None

    def _alpha(self, cutoff):
        te = 1.0 / self.freq
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / te)

    def __call__(self, lm, W, H, t_ms):
        if lm is None:
            self.reset()
            return None
        lm = np.asarray(lm, np.float64)
        px = lm * np.array([W, H, W])
        scale = 0.5 * ((lm[:, 0].max() - lm[:, 0].min()) * W + (lm[:, 1].max() - lm[:, 1].min()) * H)
        vs = 1.0 / scale
        ns = int(round(t_ms * 1e6))
        if self.last_ns >= ns:
            return lm
        if self.last_ns != 0 and ns != 0:
            self.freq = 1e9 / (ns - self.last_ns)
        self.last_ns = ns
        dv = np.zeros_like(px) if self.x_raw is None else (px - self.x_raw) * vs * self.freq
        a_d = self._alpha(self.dcut)
        self.d_st = dv if self.d_st is None else a_d * dv + (1 - a_d) * self.d_st
        cutoff = self.min_cutoff + self.beta * np.abs(self.d_st)
        a = 1.0 / (1.0 + (1.0 / (2 * math.pi * cutoff)) * self.freq)
        self.x_st = px if self.x_st is None else a * px + (1 - a) * self.x_st
        self.x_raw = px
        return self.x_st / np.array([W, H, W])


# ------------------------------------------------------------------------------------------------ test images
def augment(rgb, dx=0.0, dy=0.0, roll_deg=0.0, scale=1.0, gain=1.0, centre=None):
    """Affine copy of a frame (shift, roll about the centre, zoom) with an edge-replicated border, and a brightness gain."""
    H, W = rgb.shape[:2]
    c = centre if centre is not None else (W / 2, H / 2)
    M = cv2.getRotationMatrix2D(c, roll_deg, scale)
    M[:, 2] += (dx, dy)
    out = cv2.warpAffine(rgb, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if gain != 1.0:
        out = np.clip(out.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    return out


STILL_VARIANTS = [dict(), dict(dx=-60, dy=20), dict(roll_deg=12), dict(roll_deg=-20, dx=40), dict(scale=0.7), dict(scale=1.25, dy=-15),
                  dict(gain=0.55), dict(roll_deg=7, scale=0.85, dx=80, dy=-30)]


def stills():
    base = load_rgb()
    return [(f"bench{i}", augment(base, **v)) for i, v in enumerate(STILL_VARIANTS)]


def video_frames(n_hold0=8, n_move=24, n_hold1=10):
    """A short synthetic sequence from the bench frame: hold, smooth motion (shift, roll, zoom), hold."""
    base = load_rgb()
    frames = []
    for i in range(n_hold0 + n_move + n_hold1):
        u = min(max(i - n_hold0, 0), n_move) / n_move
        s = 0.5 - 0.5 * math.cos(math.pi * u)
        frames.append(augment(base, dx=50 * s, dy=-20 * s, roll_deg=10 * s, scale=1.0 - 0.15 * s))
    return frames


# ------------------------------------------------------------------------------------------------ classic OpenCV warp in numpy
def cv_classic_warp(src_u8, roi, ow, oh, border_replicate, u8=True):
    """numpy model of what MediaPipe's CPU ImageToTensor does with its bundled OpenCV: float32 cv::RotatedRect::points of
    the ROI (angle = rotation * 180.f / M_PI), the inverse affine map tensor -> source in float64, coordinates rounded to
    1/32 pixel (INTER_BITS 5), bilinear with OpenCV's tables: 15-bit integer weights and uint8 rounding for an 8-bit image
    (u8=True), float weights otherwise; BORDER_REPLICATE or BORDER_CONSTANT 0. Returns float64 (oh, ow, 3) in 0..255.
    (cv2 >= 4.11 re-implemented warpPerspective, so the cv2 in this venv is not this model.)"""
    cx, cy, w, h, rot = (np.float32(v) for v in roi)
    ang = np.float32(float(np.float32(rot * np.float32(180.0))) / math.pi)
    ar = float(ang) * math.pi / 180.0
    b = np.float32(np.float32(math.cos(ar)) * np.float32(0.5))
    a = np.float32(np.float32(math.sin(ar)) * np.float32(0.5))
    p0x = np.float32(np.float32(cx - a * h) - b * w)
    p0y = np.float32(np.float32(cy + b * h) - a * w)
    p1x = np.float32(np.float32(cx + a * h) - b * w)
    p1y = np.float32(np.float32(cy - b * h) - a * w)
    p2x = np.float32(np.float32(2.0) * cx - p0x)
    p2y = np.float32(np.float32(2.0) * cy - p0y)
    u, v = np.meshgrid(np.arange(ow, dtype=np.float64), np.arange(oh, dtype=np.float64))
    xs = float(p1x) + u * ((float(p2x) - float(p1x)) / ow) + v * ((float(p0x) - float(p1x)) / oh)
    ys = float(p1y) + u * ((float(p2y) - float(p1y)) / ow) + v * ((float(p0y) - float(p1y)) / oh)
    X = np.floor(xs * 32 + 0.5).astype(np.int64)
    Y = np.floor(ys * 32 + 0.5).astype(np.int64)
    x0, y0, fx, fy = X >> 5, Y >> 5, X & 31, Y & 31
    Hs, Ws = src_u8.shape[:2]
    img = np.asarray(src_u8).astype(np.int64 if u8 else np.float64)

    def tap(xx, yy):
        inside = (xx >= 0) & (yy >= 0) & (xx < Ws) & (yy < Hs)
        val = img[np.clip(yy, 0, Hs - 1), np.clip(xx, 0, Ws - 1)]
        return val if border_replicate else np.where(inside[..., None], val, 0)
    t00, t01, t10, t11 = tap(x0, y0), tap(x0 + 1, y0), tap(x0, y0 + 1), tap(x0 + 1, y0 + 1)
    if u8:
        w00 = ((32 - fx) * (32 - fy) * 32)[..., None]
        w01 = (fx * (32 - fy) * 32)[..., None]
        w10 = ((32 - fx) * fy * 32)[..., None]
        w11 = (fx * fy * 32)[..., None]
        acc = t00 * w00 + t01 * w01 + t10 * w10 + t11 * w11
        return np.minimum((acc + (1 << 14)) >> 15, 255).astype(np.float64)
    tx1, ty1 = (fx / 32.0)[..., None], (fy / 32.0)[..., None]
    return (t00 * (1 - ty1) * (1 - tx1) + t01 * (1 - ty1) * tx1 + t10 * ty1 * (1 - tx1) + t11 * ty1 * tx1)


def exact_bilinear_warp(src_u8, roi, ow, oh, border_replicate):
    """Bilinear at the exact (float64) warped coordinate: the C library's MPG_INTERP_FLOAT definition."""
    cx, cy, w, h, rot = roi
    c, s = math.cos(rot), math.sin(rot)
    u, v = np.meshgrid(np.arange(ow, dtype=np.float64), np.arange(oh, dtype=np.float64))
    du, dv = (u / ow - 0.5) * w, (v / oh - 0.5) * h
    xs, ys = cx + c * du - s * dv, cy + s * du + c * dv
    x0, y0 = np.floor(xs).astype(np.int64), np.floor(ys).astype(np.int64)
    ax, ay = (xs - x0)[..., None], (ys - y0)[..., None]
    Hs, Ws = src_u8.shape[:2]
    img = src_u8.astype(np.float64)

    def tap(xx, yy):
        inside = (xx >= 0) & (yy >= 0) & (xx < Ws) & (yy < Hs)
        val = img[np.clip(yy, 0, Hs - 1), np.clip(xx, 0, Ws - 1)]
        return val if border_replicate else np.where(inside[..., None], val, 0)
    return (tap(x0, y0) * (1 - ay) * (1 - ax) + tap(x0 + 1, y0) * (1 - ay) * ax + tap(x0, y0 + 1) * ay * (1 - ax)
            + tap(x0 + 1, y0 + 1) * ay * ax)


def yuv420_to_rgb_image(Y, U, V, full_range=True):
    """The RGB image the C library's YUV420 sampler sees: chroma sample (i, j) sits at luma (2i + 0.5, 2j + 0.5), upsampled
    bilinearly (weights 1/4, 3/4, edge replicate), BT.601 full (JPEG) or limited range, clamped to 0..255 (float64)."""
    Hh, Wh = U.shape
    H, W = Y.shape

    def up(P):
        P = P.astype(np.float64)
        xs = np.arange(W)
        i1 = xs >> 1
        i0 = np.where(xs & 1, i1, i1 - 1)
        wx1 = np.where(xs & 1, 0.25, 0.75)
        ia, ib = np.clip(i0, 0, Wh - 1), np.clip(i0 + 1, 0, Wh - 1)
        rows = P[:, ia] * (1 - wx1) + P[:, ib] * wx1
        ys = np.arange(H)
        j1 = ys >> 1
        j0 = np.where(ys & 1, j1, j1 - 1)
        wy1 = np.where(ys & 1, 0.25, 0.75)[:, None]
        ja, jb = np.clip(j0, 0, Hh - 1), np.clip(j0 + 1, 0, Hh - 1)
        return rows[ja] * (1 - wy1) + rows[jb] * wy1
    u, v = up(U) - 128.0, up(V) - 128.0
    y = Y.astype(np.float64)
    if full_range:
        r, g, b = y + 1.402 * v, y - 0.344136 * u - 0.714136 * v, y + 1.772 * u
    else:
        y = 1.164383 * (y - 16.0)
        r, g, b = y + 1.596027 * v, y - 0.391762 * u - 0.812968 * v, y + 2.017232 * u
    return np.clip(np.stack([r, g, b], -1), 0, 255)


def rgb_to_i420_full(rgb):
    """BT.601 full-range (JPEG) planar I420 with 2 x 2 box-averaged chroma (test input)."""
    x = rgb.astype(np.float64)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    u = -0.168736 * r - 0.331264 * g + 0.5 * b + 128
    v = 0.5 * r - 0.418688 * g - 0.081312 * b + 128
    H, W = y.shape
    box = lambda p: p.reshape(H // 2, 2, W // 2, 2).mean((1, 3))  # noqa: E731
    q = lambda p: np.clip(np.round(p), 0, 255).astype(np.uint8)  # noqa: E731
    return q(y), q(box(u)), q(box(v))
