"""Numpy reference of the MediaPipe FaceLandmarker pre/post-processing around the two raw
TFLite models (BlazeFace short-range detector + the 478-point attention mesh), written so
the firmware C code can port it line by line.  Every constant is annotated with its origin in
MediaPipe (tasks/cc/vision/face_detector/face_detector_graph.cc, face_landmarker/
face_landmarks_detector_graph.cc, the legacy modules/face_detection/*.pbtxt and
modules/face_landmark/*.pbtxt which the tasks graphs reproduce, calculators/tensor/
image_to_tensor_converter_opencv.cc, calculators/util/{detections_to_rects,
rect_transformation, landmark_projection}_calculator.cc).

Verified against MediaPipe 0.10.35 on the Look Both Ways frames (tools/mcu_pipeline_validate.py).

Pipeline
    frame (H, W, 3) uint8 RGB
      -> letterbox ROI = the frame padded to the tensor aspect (keep_aspect_ratio)   [detector only]
      -> crop_rotated_rect(...) : OpenCV warpPerspective conventions, 128x128 or 256x256
      -> detector: value range [-1, 1]; regressors (896, 16) + scores (896, 1)
      -> decode with the SSD anchors, sigmoid scores, min score 0.5, weighted NMS IoU 0.3
      -> ROI: box centre, box size, rotation from keypoints 0 -> 1 (eyes), square_long, x1.5
      -> mesh: value range [0, 1]; 1434 = 478 x (x, y, z) crop pixels + presence logit
      -> landmarks projected back through the rotated ROI: MediaPipe normalized (x/W, y/H, z/W)
    tracking (VIDEO mode): the next ROI comes from the previous landmarks (bbox, rotation from
    landmarks 33 -> 263, square_long, x1.5); the detector runs again only when the presence
    score drops below 0.5.

This is the float MediaPipe reference used to validate the models (num_faces 1: the highest score), not the board's
frame policy: the board picks the driver first on re-acquisition (glue/mp_glue.c mp_pick_face, mirrored by
tools/hil_twin.py).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

NUM_LANDMARKS = 478
DETECTOR_SIZE = 128        # BlazeFace short range input (face_detection_short_range.tflite)
MESH_SIZE = 256            # Face Mesh V2 input (face_landmarks_detector.tflite)
NUM_ANCHORS = 896
NUM_KEYPOINTS = 6          # right eye, left eye, nose tip, mouth centre, right ear tragion, left ear tragion
DETECTOR_MIN_SCORE = 0.5   # FaceDetectorOptions min_detection_confidence (default 0.5)
NMS_IOU = 0.3              # NonMaxSuppressionCalculator min_suppression_threshold
SCORE_CLIP = 100.0         # TensorsToDetectionsCalculator score_clipping_thresh
ROI_SCALE = 1.5            # RectTransformationCalculator scale_x = scale_y = 1.5, square_long = true
PRESENCE_MIN = 0.5         # FaceLandmarkerOptions min_face_presence_confidence (default 0.5)
REDETECT_EVERY = 5         # MCU policy (not MediaPipe): run the detector again after this many tracked frames
KP_RIGHT_EYE, KP_LEFT_EYE = 0, 1   # DetectionsToRectsCalculator rotation_vector_{start,end}_keypoint_index
LM_RIGHT_EYE_OUTER, LM_LEFT_EYE_OUTER = 33, 263   # landmarks-to-ROI rotation keypoints
INTER_BITS = 5             # OpenCV warpPerspective fixed-point sub-pixel resolution (1/32 px)
INTER_TAB_SIZE = 1 << INTER_BITS
INTER_REMAP_COEF_BITS = 15
INTER_REMAP_COEF_SCALE = 1 << INTER_REMAP_COEF_BITS


# --------------------------------------------------------------------------- SSD anchors
def ssd_anchors() -> np.ndarray:
    """``(896, 2)`` anchor centres (x, y) in [0, 1] of the 128 x 128 detector tensor.

    SsdAnchorsCalculator options of face_detection_short_range_common.pbtxt: num_layers 4,
    strides 8, 16, 16, 16, min_scale 0.1484375, max_scale 0.75, anchor_offset 0.5, aspect
    ratio 1.0, interpolated_scale_aspect_ratio 1.0, fixed_anchor_size true.  With
    fixed_anchor_size every anchor has width = height = 1, so only the centres matter: the
    stride-8 layer gives 16 x 16 cells x 2 anchors = 512, the three stride-16 layers are
    merged into 8 x 8 cells x (3 layers x 2 anchors) = 384.  Row-major over (y, x), anchors
    of one cell consecutive."""

    strides = (8, 16, 16, 16)
    anchors = []
    layer = 0
    while layer < len(strides):
        same = layer
        count = 0
        while same < len(strides) and strides[same] == strides[layer]:
            count += 2  # one scale + one interpolated scale per layer (aspect ratio 1.0)
            same += 1
        fm = int(math.ceil(DETECTOR_SIZE / strides[layer]))
        for y in range(fm):
            for x in range(fm):
                cx = (x + 0.5) / fm
                cy = (y + 0.5) / fm
                for _ in range(count):
                    anchors.append((cx, cy))
        layer = same
    out = np.asarray(anchors, dtype=np.float64)
    assert out.shape == (NUM_ANCHORS, 2)
    return out


ANCHORS = ssd_anchors()


# --------------------------------------------------------------------------- rotated-rect crop
@dataclass
class Roi:
    """A rotated rectangle in image PIXELS: centre, size and rotation (radians, image frame,
    positive = clockwise on screen, i.e. the eye line rotated so that it becomes horizontal)."""

    cx: float
    cy: float
    w: float
    h: float
    rotation: float = 0.0


def _bilinear_tab() -> np.ndarray:
    """OpenCV's fixed-point bilinear coefficient table ``(32, 32, 4)`` (initInterTab2D) so the
    resampling reproduces cv::warpPerspective(INTER_LINEAR) on uint8 bit for bit."""

    tab = np.zeros((INTER_TAB_SIZE, INTER_TAB_SIZE, 4), dtype=np.int32)
    lin = np.asarray([(1.0 - k / INTER_TAB_SIZE, k / INTER_TAB_SIZE) for k in range(INTER_TAB_SIZE)], dtype=np.float32)
    for i in range(INTER_TAB_SIZE):
        for j in range(INTER_TAB_SIZE):
            vals = []
            for k1 in range(2):
                for k2 in range(2):
                    v = np.float32(lin[i, k1] * lin[j, k2])
                    vals.append(int(np.int16(np.clip(np.rint(v * INTER_REMAP_COEF_SCALE), -32768, 32767))))
            isum = sum(vals)
            if isum != INTER_REMAP_COEF_SCALE:
                diff = isum - INTER_REMAP_COEF_SCALE
                # ksize 2: the 2x2 block starting at ksize/2 = 1 is just the last element
                idx = 3
                vals[idx] -= diff
            tab[i, j] = vals
    return tab


BILINEAR_TAB = _bilinear_tab()


def rotated_rect_corners(roi: Roi) -> np.ndarray:
    """The four corners in cv::RotatedRect::points order (bottom-left, top-left, top-right,
    bottom-right for rotation 0) — image_to_tensor_converter_opencv.cc maps them to
    (0, H), (0, 0), (W, 0), (W, H) of the output tensor."""

    b = math.cos(roi.rotation) * 0.5
    a = math.sin(roi.rotation) * 0.5
    p0 = (roi.cx - a * roi.h - b * roi.w, roi.cy + b * roi.h - a * roi.w)
    p1 = (roi.cx + a * roi.h - b * roi.w, roi.cy - b * roi.h - a * roi.w)
    p2 = (2 * roi.cx - p0[0], 2 * roi.cy - p0[1])
    p3 = (2 * roi.cx - p1[0], 2 * roi.cy - p1[1])
    return np.asarray([p0, p1, p2, p3], dtype=np.float64)


def crop_rotated_rect(image: np.ndarray, roi: Roi, out_w: int, out_h: int, border: str = "zero") -> np.ndarray:
    """Resample the rotated rectangle to ``(out_h, out_w, C)`` uint8 exactly as MediaPipe's
    OpenCV converter does: output pixel (u, v) samples the source at
    ``corner_top_left + u / out_w * (width vector) + v / out_h * (height vector)`` (no half-pixel
    offset), source coordinates rounded to 1/32 px, bilinear with OpenCV's integer coefficient
    table, rounded to uint8; ``border`` "zero" = cv::BORDER_CONSTANT(0), "replicate" =
    cv::BORDER_REPLICATE."""

    img = np.asarray(image)
    h, w = img.shape[:2]
    channels = img.shape[2] if img.ndim == 3 else 1
    flat = img.reshape(h, w, channels)
    p0, p1, p2, _ = rotated_rect_corners(roi)
    u = np.arange(out_w, dtype=np.float64)[None, :] / out_w
    v = np.arange(out_h, dtype=np.float64)[:, None] / out_h
    sx = p1[0] + u * (p2[0] - p1[0]) + v * (p0[0] - p1[0])
    sy = p1[1] + u * (p2[1] - p1[1]) + v * (p0[1] - p1[1])
    X = np.rint(sx * INTER_TAB_SIZE).astype(np.int64)
    Y = np.rint(sy * INTER_TAB_SIZE).astype(np.int64)
    x0 = X >> INTER_BITS
    y0 = Y >> INTER_BITS
    fx = X & (INTER_TAB_SIZE - 1)
    fy = Y & (INTER_TAB_SIZE - 1)
    coef = BILINEAR_TAB[fy, fx]  # (out_h, out_w, 4) for (y0,x0), (y0,x1), (y1,x0), (y1,x1)
    acc = np.zeros((out_h, out_w, channels), dtype=np.int64)
    for k, (dy, dx) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        xs = x0 + dx
        ys = y0 + dy
        if border == "replicate":
            vals = flat[np.clip(ys, 0, h - 1), np.clip(xs, 0, w - 1)].astype(np.int64)
        else:
            inside = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
            vals = flat[np.clip(ys, 0, h - 1), np.clip(xs, 0, w - 1)].astype(np.int64) * inside[..., None]
        acc += vals * coef[..., k][..., None]
    out = (acc + (1 << (INTER_REMAP_COEF_BITS - 1))) >> INTER_REMAP_COEF_BITS
    out = np.clip(out, 0, 255).astype(np.uint8)
    return out if img.ndim == 3 else out[..., 0]


def letterbox_roi(width: int, height: int, out_w: int, out_h: int) -> Roi:
    """ImageToTensorCalculator keep_aspect_ratio: the whole frame padded (centred) to the
    output tensor's aspect ratio.  Returns the padded rectangle in pixels."""

    scale = max(width / out_w, height / out_h)
    return Roi(width / 2.0, height / 2.0, out_w * scale, out_h * scale, 0.0)


# --------------------------------------------------------------------------- detector decode
@dataclass
class Detection:
    score: float
    box: np.ndarray        # (4,) xmin, ymin, xmax, ymax — normalized image coordinates
    keypoints: np.ndarray  # (6, 2) normalized image coordinates


def decode_detections(regressors: np.ndarray, scores_raw: np.ndarray, min_score: float = DETECTOR_MIN_SCORE) -> list[Detection]:
    """TensorsToDetectionsCalculator (num_coords 16, box_coord_offset 0, keypoint_coord_offset 4,
    num_keypoints 6, reverse_output_order true, x/y/w/h_scale 128, sigmoid_score true,
    score_clipping_thresh 100).  Coordinates come out normalized to the 128 x 128 tensor
    (= the letterboxed ROI)."""

    reg = np.asarray(regressors, dtype=np.float64).reshape(NUM_ANCHORS, 16)
    raw = np.asarray(scores_raw, dtype=np.float64).reshape(NUM_ANCHORS)
    scores = 1.0 / (1.0 + np.exp(-np.clip(raw, -SCORE_CLIP, SCORE_CLIP)))
    keep = np.flatnonzero(scores >= min_score)
    out = []
    for i in keep:
        ax, ay = ANCHORS[i]
        # reverse_output_order: (x_center, y_center, w, h); fixed anchors of size 1
        cx = reg[i, 0] / DETECTOR_SIZE + ax
        cy = reg[i, 1] / DETECTOR_SIZE + ay
        w = reg[i, 2] / DETECTOR_SIZE
        h = reg[i, 3] / DETECTOR_SIZE
        box = np.asarray([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
        kp = np.empty((NUM_KEYPOINTS, 2))
        for k in range(NUM_KEYPOINTS):
            kp[k, 0] = reg[i, 4 + 2 * k] / DETECTOR_SIZE + ax
            kp[k, 1] = reg[i, 5 + 2 * k] / DETECTOR_SIZE + ay
        out.append(Detection(float(scores[i]), box, kp))
    return out


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def weighted_nms(detections: list[Detection], iou_threshold: float = NMS_IOU) -> list[Detection]:
    """NonMaxSuppressionCalculator, algorithm WEIGHTED, overlap INTERSECTION_OVER_UNION: take
    the best remaining detection, gather every remaining one overlapping it above the
    threshold (itself included), replace its box and keypoints by their score-weighted mean
    (the score stays the best one's), drop the gathered ones, repeat."""

    remaining = sorted(detections, key=lambda d: d.score, reverse=True)
    out = []
    while remaining:
        best = remaining[0]
        candidates = [d for d in remaining if _iou(d.box, best.box) > iou_threshold]
        remaining = [d for d in remaining if _iou(d.box, best.box) <= iou_threshold]
        total = sum(d.score for d in candidates)
        box = sum(d.box * d.score for d in candidates) / total
        kp = sum(d.keypoints * d.score for d in candidates) / total
        out.append(Detection(best.score, box, kp))
    return out


def unletterbox(det: Detection, roi: Roi, width: int, height: int) -> Detection:
    """Tensor-normalized coordinates -> image-normalized coordinates (DetectionProjection /
    letterbox removal): the tensor spans the padded ROI."""

    def conv(p):
        q = np.asarray(p, dtype=np.float64).copy()
        q[..., 0] = ((q[..., 0] - 0.5) * roi.w + roi.cx) / width
        q[..., 1] = ((q[..., 1] - 0.5) * roi.h + roi.cy) / height
        return q

    box = np.concatenate([conv(det.box[:2]), conv(det.box[2:])])
    return Detection(det.score, box, conv(det.keypoints))


# --------------------------------------------------------------------------- ROI construction
def _rotation_from_points(x0: float, y0: float, x1: float, y1: float) -> float:
    """DetectionsToRectsCalculator::ComputeRotation with target angle 0:
    ``NormalizeRadians(0 - atan2(-(y1 - y0), x1 - x0))``."""

    rotation = -math.atan2(-(y1 - y0), x1 - x0)
    return rotation - 2 * math.pi * math.floor((rotation - (-math.pi)) / (2 * math.pi))


def _transform_rect(cx: float, cy: float, w: float, h: float, rotation: float) -> Roi:
    """RectTransformationCalculator: square_long (longest side in PIXELS) then scale 1.5."""

    side = max(w, h) * ROI_SCALE
    return Roi(cx, cy, side, side, rotation)


def detection_to_roi(det: Detection, width: int, height: int) -> Roi:
    """Detection (image-normalized) -> mesh ROI in pixels: centre and size of the box, rotation
    from keypoint 0 (right eye) to keypoint 1 (left eye)."""

    x0, y0 = det.keypoints[KP_RIGHT_EYE] * (width, height)
    x1, y1 = det.keypoints[KP_LEFT_EYE] * (width, height)
    cx = 0.5 * (det.box[0] + det.box[2]) * width
    cy = 0.5 * (det.box[1] + det.box[3]) * height
    return _transform_rect(cx, cy, (det.box[2] - det.box[0]) * width, (det.box[3] - det.box[1]) * height,
                           _rotation_from_points(x0, y0, x1, y1))


def landmarks_to_roi(landmarks: np.ndarray, width: int, height: int) -> Roi:
    """Tracking ROI (face_landmark_landmarks_to_roi.pbtxt / FaceLandmarkerGraph): the
    landmarks' bounding box, rotation from landmark 33 to 263, square_long, x1.5."""

    lm = np.asarray(landmarks, dtype=np.float64)
    xs = lm[:, 0] * width
    ys = lm[:, 1] * height
    x0, y0 = xs[LM_RIGHT_EYE_OUTER], ys[LM_RIGHT_EYE_OUTER]
    x1, y1 = xs[LM_LEFT_EYE_OUTER], ys[LM_LEFT_EYE_OUTER]
    xmin, xmax, ymin, ymax = xs.min(), xs.max(), ys.min(), ys.max()
    return _transform_rect(0.5 * (xmin + xmax), 0.5 * (ymin + ymax), xmax - xmin, ymax - ymin,
                           _rotation_from_points(x0, y0, x1, y1))


def project_landmarks(raw: np.ndarray, roi: Roi, width: int, height: int) -> np.ndarray:
    """Mesh output (1434,) crop pixels -> MediaPipe normalized landmarks (x/W, y/H, z/W).
    TensorsToLandmarksCalculator divides by the 256 px input; LandmarkProjectionCalculator
    rotates about the ROI centre, scales by the ROI size, and scales z by the ROI width."""

    lm = np.asarray(raw, dtype=np.float64).reshape(NUM_LANDMARKS, 3) / MESH_SIZE
    x = lm[:, 0] - 0.5
    y = lm[:, 1] - 0.5
    c, s = math.cos(roi.rotation), math.sin(roi.rotation)
    nx = c * x - s * y
    ny = s * x + c * y
    out = np.empty((NUM_LANDMARKS, 3))
    out[:, 0] = (nx * roi.w + roi.cx) / width
    out[:, 1] = (ny * roi.h + roi.cy) / height
    out[:, 2] = lm[:, 2] * roi.w / width
    return out


# --------------------------------------------------------------------------- model backends
class LiteRtBackend:
    """Runs one .tflite (float16 original, float32 or int8/16x8 quantized) through the LiteRT
    interpreter without XNNPACK, so the executed graph is the flatbuffer as the MCU sees it.
    ``run(x)`` takes the float tensor (values already in the model's declared range) and
    returns float outputs; integer models get quantized / dequantized here with the tensors'
    own (scale, zero_point) — exactly the QUANTIZE / DEQUANTIZE ops the MCU runs."""

    def __init__(self, path: Path | str, num_threads: int = 1) -> None:
        from ai_edge_litert.interpreter import Interpreter, OpResolverType

        self.path = Path(path)
        self.interp = Interpreter(model_path=str(self.path), num_threads=num_threads,
                                  experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        self.interp.allocate_tensors()
        self.inputs = self.interp.get_input_details()
        self.outputs = self.interp.get_output_details()
        assert len(self.inputs) == 1, "one input tensor expected"
        self.input = self.inputs[0]

    @property
    def input_shape(self) -> tuple[int, ...]:
        return tuple(int(v) for v in self.input["shape"])

    def run(self, x: np.ndarray) -> dict[str, np.ndarray]:
        d = self.input
        x = np.asarray(x, dtype=np.float32).reshape(d["shape"])
        if d["dtype"] in (np.int8, np.int16, np.uint8):
            scale, zero = d["quantization"]
            info = np.iinfo(d["dtype"])
            x = np.clip(np.rint(x / scale) + zero, info.min, info.max).astype(d["dtype"])
        self.interp.set_tensor(d["index"], x)
        self.interp.invoke()
        out = {}
        for o in self.outputs:
            v = self.interp.get_tensor(o["index"])
            if o["dtype"] in (np.int8, np.int16, np.uint8):
                scale, zero = o["quantization"]
                v = (v.astype(np.float32) - zero) * scale
            out[o["name"]] = np.asarray(v, dtype=np.float32)
        return out


def _by_size(outputs: dict[str, np.ndarray], size: int) -> np.ndarray:
    for v in outputs.values():
        if v.size == size:
            return v.reshape(-1)
    raise KeyError(f"no output of size {size}: {[(k, v.shape) for k, v in outputs.items()]}")


# --------------------------------------------------------------------------- the pipeline
@dataclass
class PipelineResult:
    landmarks: np.ndarray | None   # (478, 3) MediaPipe normalized, None when no face
    presence: float                # sigmoid(presence logit) of the mesh, 0 when no detection
    roi: Roi | None
    detection: Detection | None    # the detection used (None on tracked frames)
    tracked: bool                  # ROI came from the previous landmarks


class McuFacePipeline:
    """BlazeFace detector + attention mesh with MediaPipe's exact pre/post-processing.

    ``detector`` / ``mesh``: LiteRtBackend (or anything with ``run(x) -> dict``).  ``border``:
    the padding mode of both crops (MediaPipe's ImagePreprocessingGraph uses BORDER_ZERO)."""

    def __init__(self, detector, mesh, *, border: str = "zero", min_score: float = DETECTOR_MIN_SCORE,
                 presence_min: float = PRESENCE_MIN, redetect_every: int = REDETECT_EVERY) -> None:
        self.detector = detector
        self.mesh = mesh
        self.border = border
        self.min_score = float(min_score)
        self.presence_min = float(presence_min)
        # MediaPipe itself never re-runs the detector while the presence score stays above 0.5;
        # with an int8 mesh a bad landmark set can seed a bad tracking ROI on the next frame
        # (measured: tracked gaze error +0.51 deg vs +0.17 deg per-frame), so the MCU pipeline
        # re-detects every ``redetect_every`` frames (0 = never, MediaPipe's behaviour).
        self.redetect_every = int(redetect_every)
        self.previous: np.ndarray | None = None
        self.frames_since_detect = 0

    def reset(self) -> None:
        self.previous = None
        self.frames_since_detect = 0

    # -- stages --------------------------------------------------------------------
    def detect(self, frame: np.ndarray) -> tuple[Detection | None, Roi]:
        h, w = frame.shape[:2]
        pad = letterbox_roi(w, h, DETECTOR_SIZE, DETECTOR_SIZE)
        crop = crop_rotated_rect(frame, pad, DETECTOR_SIZE, DETECTOR_SIZE, self.border)
        x = crop.astype(np.float32) * (2.0 / 255.0) - 1.0    # output_tensor_float_range [-1, 1]
        out = self.detector.run(x[None])
        dets = decode_detections(_by_size(out, NUM_ANCHORS * 16), _by_size(out, NUM_ANCHORS), self.min_score)
        dets = weighted_nms(dets)
        if not dets:
            return None, pad
        best = max(dets, key=lambda d: d.score)   # num_faces 1: the highest score
        return unletterbox(best, pad, w, h), pad

    def run_mesh(self, frame: np.ndarray, roi: Roi) -> tuple[np.ndarray, float]:
        h, w = frame.shape[:2]
        crop = crop_rotated_rect(frame, roi, MESH_SIZE, MESH_SIZE, self.border)
        x = crop.astype(np.float32) * (1.0 / 255.0)             # output_tensor_float_range [0, 1]
        out = self.mesh.run(x[None])
        raw = _by_size(out, NUM_LANDMARKS * 3)
        logit = float(_by_size(out, 1)[0]) if any(v.size == 1 for v in out.values()) else 0.0
        presence = 1.0 / (1.0 + math.exp(-max(-SCORE_CLIP, min(SCORE_CLIP, logit))))
        return project_landmarks(raw, roi, w, h), presence

    def mesh_crop(self, frame: np.ndarray, roi: Roi) -> np.ndarray:
        """The uint8 256 x 256 crop (for calibration sets)."""

        return crop_rotated_rect(frame, roi, MESH_SIZE, MESH_SIZE, self.border)

    # -- per frame -----------------------------------------------------------------
    def process(self, frame: np.ndarray, track: bool = True) -> PipelineResult:
        h, w = frame.shape[:2]
        detection = None
        tracked = False
        stale = self.redetect_every > 0 and self.frames_since_detect >= self.redetect_every
        if track and self.previous is not None and not stale:
            roi = landmarks_to_roi(self.previous, w, h)
            tracked = True
            self.frames_since_detect += 1
        else:
            detection, _ = self.detect(frame)
            self.frames_since_detect = 0
            if detection is None:
                self.previous = None
                return PipelineResult(None, 0.0, None, None, False)
            roi = detection_to_roi(detection, w, h)
        landmarks, presence = self.run_mesh(frame, roi)
        if presence < self.presence_min:
            if tracked:
                # tracking lost: MediaPipe re-runs the detector on this frame
                self.previous = None
                return self.process(frame, track=False)
            self.previous = None
            return PipelineResult(None, presence, roi, detection, tracked)
        self.previous = landmarks if track else None
        return PipelineResult(landmarks, presence, roi, detection, tracked)


__all__ = [
    "ANCHORS", "Detection", "LiteRtBackend", "McuFacePipeline", "PipelineResult", "Roi",
    "crop_rotated_rect", "decode_detections", "detection_to_roi", "landmarks_to_roi", "letterbox_roi",
    "project_landmarks", "ssd_anchors", "unletterbox", "weighted_nms",
]
