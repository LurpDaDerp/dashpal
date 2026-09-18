"""Module 1 — the ROI-framed attention mesh, mirror-averaged (gaze-direct log §46).

The face mesh is run on a square ROI 1.5x the PREVIOUS frame's landmark bounding box, rotated so
the outer-eye-corner line is horizontal and resampled to 256 px — MediaPipe's own tracking-mode
crop, but built here so the scale, the rotation and the resampling are ours.  The BlazeFace
detector (``SinglePassLandmarker``) only seeds the first frame and re-acquisitions.  Each frame is
read twice, as captured and horizontally flipped; the flipped cloud is un-mirrored with the
validated permutation and averaged with the direct one.

Why (measured on the 75 Look Both Ways sessions with the promoted gaze net, log §46): the mirror
PAIR of mesh passes costs 5.9 ms per 800 px frame on one CPU thread against the task graph's 5.3 ms
for a SINGLE pass, and reads 6.303 deg against 6.583 (five paired seeds, -0.245 +- 0.010).  A single
mesh pass is *worse* than a single task-graph pass (+0.064): mirror averaging is what turns the
better framing into accuracy, and the cheaper pass is what makes the pair affordable here.

The research twin is ``gaze-direct/gaze_direct/module1.py`` (``Module1Recipe(strategy="mesh:1.5")``);
``tests/test_mesh_roi.py`` checks this port against the archive that recipe produced.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .landmarks import NUM_LANDMARKS, LandmarkFrame

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
MESH_NAME = "face_landmarks_detector.tflite"
PERMUTATION_NAME = "mediapipe_mirror_permutation_478.npy"
OUTER_EYE_CORNERS = (33, 263)
ROI_SCALE = 1.5
ROI_SIDE = 256
PRESENCE_THRESHOLD = 0.5


def eye_line_angle(lm_px: np.ndarray) -> float:
    """Degrees to rotate the crop by so the outer-eye-corner line is horizontal."""

    d = lm_px[OUTER_EYE_CORNERS[1]] - lm_px[OUTER_EYE_CORNERS[0]]
    return float(np.degrees(np.arctan2(d[1], d[0])))


def roi_affine(lm_px: np.ndarray, scale: float, angle_deg: float, out_side: int):
    """``(M, canvas px per original px)``: original pixels -> a square ``out_side`` canvas holding the
    landmark bbox centred, rotated by ``-angle_deg``, with side ``scale x max(bbox width, height)``."""

    import cv2

    lo, hi = lm_px.min(0), lm_px.max(0)
    centre = 0.5 * (lo + hi)
    side = float(scale) * float(max(hi[0] - lo[0], hi[1] - lo[1]))
    s = out_side / side
    M = cv2.getRotationMatrix2D((float(centre[0]), float(centre[1])), float(angle_deg), s)
    M[0, 2] += out_side / 2.0 - centre[0]
    M[1, 2] += out_side / 2.0 - centre[1]
    return M, s


class MeshRoiLandmarker:
    """``detect(frame_rgb, t_ms) -> LandmarkFrame`` with mirror-averaged ROI mesh passes.

    ``seed`` is any object with ``detect(frame_rgb, t_ms) -> LandmarkFrame`` (the deployment passes a
    ``SinglePassLandmarker``); it runs only when there is no usable prior cloud.  ``mirror=False``
    keeps the single ROI pass, which is measured WORSE than the task graph — it exists for the parity
    tests and for a device that cannot afford the second pass.
    """

    def __init__(self, seed, *, models_dir: Path = MODELS_DIR, mirror: bool = True, threads: int = 1) -> None:
        self.seed = seed
        self.models_dir = Path(models_dir)
        self.mirror = bool(mirror)
        self.threads = max(1, int(threads))
        self._mesh = None
        self._perm = None
        self.prior: np.ndarray | None = None  # last accepted cloud, normalized (x/W, y/H, z/W)
        self.seeded = 0  # how many frames needed the detector

    # ---------------------------------------------------------------- models
    def _mesh_model(self):
        if self._mesh is None:
            from ai_edge_litert.interpreter import Interpreter

            path = self.models_dir / MESH_NAME
            if not path.is_file():
                raise FileNotFoundError(f"{path} is missing; copy the attention mesh into models/")
            it = Interpreter(model_path=str(path), num_threads=self.threads)
            it.allocate_tensors()
            outs = it.get_output_details()
            landmarks = [o["index"] for o in outs if int(np.prod(o["shape"])) == NUM_LANDMARKS * 3]
            flags = [o["index"] for o in outs if int(np.prod(o["shape"])) == 1]
            if not landmarks or not flags:
                raise RuntimeError(f"{path} does not look like the 478-point attention mesh")
            self._mesh = (it, it.get_input_details()[0]["index"], landmarks[0], flags[0])
        return self._mesh

    def _permutation(self) -> np.ndarray:
        if self._perm is None:
            perm = np.load(self.models_dir / PERMUTATION_NAME).astype(np.int64)
            if perm.shape != (NUM_LANDMARKS,) or not np.array_equal(perm[perm], np.arange(NUM_LANDMARKS)):
                raise RuntimeError("mirror permutation must be a 478-point involution")
            self._perm = perm
        return self._perm

    # ---------------------------------------------------------------- passes
    def _run_mesh(self, canvas_rgb: np.ndarray):
        it, inp, out, flag = self._mesh_model()
        x = np.ascontiguousarray(canvas_rgb, dtype=np.float32)[None] / 255.0
        it.set_tensor(inp, x)
        it.invoke()
        score = float(it.get_tensor(flag).reshape(-1)[0])
        return it.get_tensor(out).reshape(NUM_LANDMARKS, 3).astype(np.float64), score

    def _pass(self, frame_rgb: np.ndarray, M, s: float):
        """One (direct + mirrored) ROI read -> (cloud normalized to the frame, presence score) or (None, score)."""

        import cv2

        canvas = cv2.warpAffine(frame_rgb, M, (ROI_SIDE, ROI_SIDE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        direct, score = self._run_mesh(canvas)
        if score < PRESENCE_THRESHOLD:
            return None, score
        clouds = [direct]
        if self.mirror:
            flipped, score_m = self._run_mesh(np.ascontiguousarray(canvas[:, ::-1]))
            if score_m >= PRESENCE_THRESHOLD:
                un = flipped[self._permutation()].copy()
                un[:, 0] = ROI_SIDE - un[:, 0]
                clouds.append(un)
        canvas_cloud = np.mean(clouds, axis=0)

        h, w = frame_rgb.shape[:2]
        Minv = cv2.invertAffineTransform(M)
        xy = canvas_cloud[:, :2] @ Minv[:, :2].T + Minv[:, 2]
        z = canvas_cloud[:, 2] / s
        return np.concatenate([xy, z[:, None]], axis=1) / np.asarray([w, h, w], dtype=np.float64), score

    # ---------------------------------------------------------------- API
    def detect(self, frame_rgb: np.ndarray, t_ms: float) -> LandmarkFrame:
        h, w = frame_rgb.shape[:2]
        prior = self.prior
        if prior is None or not np.isfinite(prior).all():
            seeded = self.seed.detect(frame_rgb, t_ms)
            self.seeded += 1
            if not seeded.face_present or seeded.landmarks is None:
                self.prior = None
                return seeded
            prior = np.asarray(seeded.landmarks, dtype=np.float64)

        prior_px = prior[:, :2] * np.asarray([w, h], dtype=np.float64)
        M, s = roi_affine(prior_px, ROI_SCALE, eye_line_angle(prior_px), ROI_SIDE)
        cloud, score = self._pass(frame_rgb, M, s)
        if cloud is None or not np.isfinite(cloud).all():
            self.prior = None  # tracking lost: the next frame re-seeds with the detector
            return LandmarkFrame(t=float(t_ms) / 1000.0, landmarks=None, width=w, height=h, face_present=False, score=score)
        self.prior = cloud
        return LandmarkFrame(t=float(t_ms) / 1000.0, landmarks=cloud.astype(np.float32), width=w, height=h,
                             face_present=True, score=score)

    def close(self) -> None:
        close = getattr(self.seed, "close", None)
        if callable(close):
            close()
        self._mesh = None


__all__ = ["MeshRoiLandmarker", "build_landmarker", "eye_line_angle", "roi_affine", "ROI_SCALE", "ROI_SIDE"]


def build_landmarker(config=None, *, models_dir: Path = MODELS_DIR, mode: str = "video", threads: int = 1):
    """The extractor the configuration asks for.

    ``"mesh_roi"`` (the default since log §46) wraps a ``SinglePassLandmarker`` — which then runs only to
    seed the tracker — in ``MeshRoiLandmarker``; ``"task_graph"`` returns the plain single-pass landmarker.
    """

    from .config import DmsConfig
    from .landmarks import SinglePassLandmarker

    cfg = config or DmsConfig()
    seed = SinglePassLandmarker(Path(models_dir) / "face_landmarker.task", mode=mode)
    # getattr: a configuration written before section 46 simply gets the promoted extraction
    if getattr(cfg.front_end, "extraction", "mesh_roi") == "task_graph":
        return seed
    return MeshRoiLandmarker(seed, models_dir=models_dir, threads=threads)
