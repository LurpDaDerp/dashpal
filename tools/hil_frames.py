#!/usr/bin/env python3
"""Frame sources for the hardware-in-the-loop replay, shaped like the XIAO's camera frame.

Sources
  * a Look Both Ways session: ``lbw:Subject03_1_data`` or the session directory (face_ims/*.png,
    face_landmarks.npz with frame ids, MediaPipe landmarks and the eye-tracker gaze).  Frame ids
    count 15 Hz frames (the release keeps every third, with gaps), so t = (id - id0) / 15.
    Label = diag(1, 1, -1) . gaze_dir (the stored convention, extract_lbw_dense.py), valid when
    finite with norm > 0.5.
  * a video file (t from its frame rate), or a folder of images (t = index / --fps).

Geometry (the source image -> the 640 x 480 device frame, black around it):
  * ``focal`` (LBW default): scaled so the canvas's focal length matches the device's
    front_end.focal_scale (fx / W, 0.770 for the XIAO lens) with the principal point kept at the
    centre: the gaze network sees the same camera geometry as the dataset's camera.  LBW
    (fx / W = 1.1614 at 800 px): x 0.530, the face's tracking ROI ~210-260 px - about the size the
    XIAO sees at the mount (~270).
  * ``roi``: scaled per session so the median tracking ROI is --roi-px (tools/student_eval.py's
    "face at the mount's size"), the median face centred; the canvas focal length then differs from
    the device's: the summary reports it (``focal_scale``), the host twin uses it, and the device
    needs ``set front_end.focal_scale <v>`` + reboot to match.
  * ``fit`` (video / images default): the whole image fitted into the canvas, centred.

Every device frame is the RGB565 truncation of the canvas (rgb_to_rgb565_be), what the camera
delivers; the JPEG codec encodes the canvas itself.
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

W, H = 640, 480
LBW_FOCAL = 1.1614
LBW_FRAME_HZ = 15.0
DEVICE_FOCAL = 0.770           # app_config.h APP_FOCAL_SCALE
LBW_ROOTS = [Path("/home/lurpd/DevelopmentWSL2/Datasets/lbw/train"),
             Path(r"\\wsl.localhost\Ubuntu\home\lurpd\DevelopmentWSL2\Datasets\lbw\train"),
             Path(r"\\wsl$\Ubuntu\home\lurpd\DevelopmentWSL2\Datasets\lbw\train")]
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def lbw_root() -> Path:
    env = os.environ.get("LBW_ROOT")
    for p in ([Path(env)] if env else []) + LBW_ROOTS:
        try:
            if p.is_dir():
                return p
        except OSError:
            continue
    raise FileNotFoundError("Look Both Ways not found (set LBW_ROOT to the directory holding SubjectNN_k_data)")


@dataclass
class Geometry:
    mode: str
    scale: float              # source pixels -> canvas pixels (cv2.resize factor actually applied, x)
    scale_y: float
    size: tuple[int, int]     # the resized image (w, h)
    offset: tuple[int, int]   # its top-left corner in the canvas (may be negative: cropped)
    focal_scale: float        # the canvas's fx / W
    src_size: tuple[int, int]

    def to_canvas(self, lm: np.ndarray) -> np.ndarray:
        """Normalized source landmarks (x/w, y/h, z/w) -> normalized canvas landmarks (pixel centres
        mapped like cv2.resize: (x + 0.5) k - 0.5)."""
        sw, sh = self.src_size
        o = np.array(lm, dtype=np.float64, copy=True)
        o[:, 0] = (((lm[:, 0] * sw + 0.5) * self.scale - 0.5) + self.offset[0]) / W
        o[:, 1] = (((lm[:, 1] * sh + 0.5) * self.scale_y - 0.5) + self.offset[1]) / H
        o[:, 2] = lm[:, 2] * sw * self.scale / W
        return o

    def as_dict(self) -> dict:
        return {"mode": self.mode, "scale": round(self.scale, 6), "size": list(self.size), "offset": list(self.offset),
                "focal_scale": round(self.focal_scale, 6), "src_size": list(self.src_size)}


def make_geometry(mode: str, src_w: int, src_h: int, src_focal: float, device_focal: float = DEVICE_FOCAL,
                  scale: float | None = None, centre: tuple[float, float] | None = None) -> Geometry:
    """mode focal: scale = device_focal * W / (src_focal * src_w), centred; fit: the whole image;
    roi: the given scale with the source point ``centre`` (pixels) at the canvas centre."""
    if mode == "focal":
        s = device_focal * W / (src_focal * src_w)
    elif mode == "fit":
        s = min(W / src_w, H / src_h)
    elif mode == "roi":
        if scale is None:
            raise ValueError("roi geometry needs a scale")
        s = scale
    else:
        raise ValueError(f"unknown geometry {mode!r}")
    nw, nh = max(1, round(src_w * s)), max(1, round(src_h * s))
    kx, ky = nw / src_w, nh / src_h
    if centre is None:
        ox, oy = (W - nw) // 2, (H - nh) // 2
    else:
        ox = int(round(W / 2 - ((centre[0] + 0.5) * kx - 0.5)))
        oy = int(round(H / 2 - ((centre[1] + 0.5) * ky - 0.5)))
    return Geometry(mode, kx, ky, (nw, nh), (ox, oy), src_focal * src_w * kx / W, (src_w, src_h))


def place(img: np.ndarray, g: Geometry) -> np.ndarray:
    """Source RGB (h, w, 3) -> the (480, 640, 3) uint8 canvas."""
    import cv2

    nw, nh = g.size
    small = img if (img.shape[1], img.shape[0]) == (nw, nh) else cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((H, W, 3), np.uint8)
    ox, oy = g.offset
    xs, ys = max(0, ox), max(0, oy)
    xe, ye = min(W, ox + nw), min(H, oy + nh)
    if xe > xs and ye > ys:
        canvas[ys:ye, xs:xe] = small[ys - oy: ye - oy, xs - ox: xe - ox]
    return canvas


@dataclass
class FrameMeta:
    index: int                     # position in the source (after start / stride)
    t: float                       # dataset time (s) from the source's start
    frame_id: int | None = None    # LBW frame id
    label: np.ndarray | None = None        # gaze label, stored-convention unit vector
    teacher: np.ndarray | None = None      # reference landmarks (MediaPipe, normalized to the canvas)
    path: str | None = None


@dataclass
class Source:
    """A frame source: ``read(i)`` -> source RGB image, ``metas[i]``, ``geometry``."""
    name: str
    kind: str
    metas: list[FrameMeta]
    geometry: Geometry
    reader: object = None
    info: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.metas)

    def read(self, i: int) -> np.ndarray:
        return self.reader(self.metas[i])

    def canvas(self, i: int) -> np.ndarray:
        return place(self.read(i), self.geometry)


def _imread_rgb(path: str) -> np.ndarray:
    import cv2

    import time

    for attempt in range(5):
        try:
            data = np.fromfile(path, np.uint8)   # works on \\wsl.localhost\ paths, unlike cv2.imread on some builds
            break
        except OSError:   # a \\wsl.localhost\ read can fail transiently while WSL is busy (lost a 25-min board replay)
            if attempt == 4:
                raise
            time.sleep(0.5 * (attempt + 1))
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"cannot read {path}")
    return np.ascontiguousarray(img[..., ::-1])


def _select(n: int, start: int, count: int | None, stride: int) -> range:
    stop = n if count is None else min(n, start + count * stride)
    return range(start, stop, max(1, stride))


def open_lbw(session: str, geometry: str = "focal", device_focal: float = DEVICE_FOCAL, roi_px: float = 270.0,
             start: int = 0, count: int | None = None, stride: int = 1, t_start: float | None = None, t_end: float | None = None) -> Source:
    p = Path(session)
    sdir = p if (p / "face_landmarks.npz").is_file() else lbw_root() / session
    z = np.load(sdir / "face_landmarks.npz")
    fids = z["frame_ids"].astype(np.int64)
    order = np.argsort(fids, kind="stable")
    fids = fids[order]
    lm = z["landmarks"][order].astype(np.float64)
    det = z["detected"][order].astype(bool) & np.isfinite(lm).all(axis=(1, 2))
    g = z["gaze_dir"][order].astype(np.float64)
    ok = np.isfinite(g).all(axis=1) & (np.linalg.norm(g, axis=1) > 0.5)
    labels = g * np.array([1.0, 1.0, -1.0])
    labels /= np.clip(np.linalg.norm(labels, axis=1, keepdims=True), 1e-9, None)
    t_all = (fids - fids[0]) / LBW_FRAME_HZ
    src_w = src_h = 800
    if geometry == "roi":
        from dms import compact_pipeline as cp

        widths = [cp.face_rect(l, src_w, src_h).w for l in lm[det][:: max(1, det.sum() // 200)]]
        centres = lm[det][:, :, :2].mean(axis=1) * (src_w, src_h)
        geo = make_geometry("roi", src_w, src_h, LBW_FOCAL, device_focal, scale=roi_px / float(np.median(widths)),
                            centre=tuple(np.median(centres, axis=0)))
    else:
        geo = make_geometry(geometry, src_w, src_h, LBW_FOCAL, device_focal)
    keep = np.ones(len(fids), bool)
    if t_start is not None:
        keep &= t_all >= t_start
    if t_end is not None:
        keep &= t_all <= t_end
    idx = np.flatnonzero(keep)
    metas = []
    for k in [idx[i] for i in _select(len(idx), start, count, stride)]:
        metas.append(FrameMeta(index=int(k), t=float(t_all[k]), frame_id=int(fids[k]), label=labels[k] if ok[k] else None,
                               teacher=geo.to_canvas(lm[k]) if det[k] else None,
                               path=str(sdir / "face_ims" / f"{int(fids[k]):08d}_face.png")))
    return Source(sdir.name, "lbw", metas, geo, lambda m: _imread_rgb(m.path),
                  {"session": sdir.name, "subject": sdir.name.split("_")[0], "frames_in_session": int(len(fids))})


def open_video(path: str, geometry: str = "fit", src_focal: float = DEVICE_FOCAL, device_focal: float = DEVICE_FOCAL,
               start: int = 0, count: int | None = None, stride: int = 1, fps: float | None = None) -> Source:
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"cannot open {path}")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    rate = fps or cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    geo = make_geometry("fit" if geometry == "roi" else geometry, w, h, src_focal, device_focal)
    metas = [FrameMeta(index=i, t=i / rate) for i in _select(n, start, count, stride)]
    state = {"cap": cap, "pos": 0}

    def read(m: FrameMeta) -> np.ndarray:
        if state["pos"] != m.index:
            state["cap"].set(cv2.CAP_PROP_POS_FRAMES, m.index)
            state["pos"] = m.index
        ok, img = state["cap"].read()
        state["pos"] += 1
        if not ok:
            raise IOError(f"{path}: frame {m.index} unreadable")
        return np.ascontiguousarray(img[..., ::-1])

    return Source(Path(path).stem, "video", metas, geo, read, {"fps": rate, "frames": n})


def open_images(folder: str, geometry: str = "fit", fps: float = 5.0, src_focal: float = DEVICE_FOCAL, device_focal: float = DEVICE_FOCAL,
                start: int = 0, count: int | None = None, stride: int = 1) -> Source:
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_EXT)
    if not files:
        raise IOError(f"no images in {folder}")
    first = _imread_rgb(str(files[0]))
    geo = make_geometry("fit" if geometry == "roi" else geometry, first.shape[1], first.shape[0], src_focal, device_focal)
    metas = [FrameMeta(index=i, t=i / fps, path=str(files[i])) for i in _select(len(files), start, count, stride)]
    return Source(Path(folder).name, "images", metas, geo, lambda m: _imread_rgb(m.path), {"fps": fps})


def open_source(spec: str, geometry: str | None = None, **kw) -> Source:
    """``lbw:<session>`` / an LBW session directory / a video file / an image folder."""
    p = Path(spec)
    if spec.startswith("lbw:"):
        return open_lbw(spec[4:], geometry or "focal", **{k: v for k, v in kw.items() if k in _LBW_KW})
    if p.is_dir() and (p / "face_landmarks.npz").is_file():
        return open_lbw(str(p), geometry or "focal", **{k: v for k, v in kw.items() if k in _LBW_KW})
    if p.is_dir():
        return open_images(str(p), geometry or "fit", **{k: v for k, v in kw.items() if k in _IMG_KW})
    if p.is_file():
        return open_video(str(p), geometry or "fit", **{k: v for k, v in kw.items() if k in _VID_KW})
    raise FileNotFoundError(spec)


_LBW_KW = {"device_focal", "roi_px", "start", "count", "stride", "t_start", "t_end"}
_VID_KW = {"src_focal", "device_focal", "start", "count", "stride", "fps"}
_IMG_KW = {"fps", "src_focal", "device_focal", "start", "count", "stride"}


def lbw_sessions() -> list[str]:
    return sorted(p.name for p in lbw_root().iterdir() if (p / "face_landmarks.npz").is_file())


def angles_deg(v: np.ndarray) -> tuple[float, float]:
    """Stored-convention unit vector -> (yaw, pitch) deg (dms.util.vector_to_angles)."""
    x, y, z = (float(c) for c in v[:3])
    return math.degrees(math.atan2(x, z)), math.degrees(math.atan2(-y, math.hypot(x, z)))
