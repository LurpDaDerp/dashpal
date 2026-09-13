"""Single-pass MediaPipe Face Landmarker wrapper (ONE detection per frame, no flipped pass).

``mediapipe`` is imported lazily: the replay tools, the tests and the firmware-parity paths
never need it, and the package must import without it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading

import numpy as np

NUM_LANDMARKS = 478


@dataclass
class LandmarkFrame:
    """One camera frame's landmark result.

    ``t`` seconds (monotonic), ``landmarks`` ``(478, 3)`` float32 MediaPipe-normalized
    ``(x/W, y/H, z/W)`` or ``None`` when no face was detected, ``width`` / ``height`` in
    pixels, ``score`` the face-presence confidence (0 when absent)."""

    t: float
    landmarks: np.ndarray | None
    width: int
    height: int
    face_present: bool
    score: float = 0.0


class SinglePassLandmarker:
    """``detect(frame_rgb, t_ms) -> LandmarkFrame`` with exactly one detector pass per frame.

    ``mode``: ``"video"`` (synchronous ``detect_for_video``, the deployment default),
    ``"live"`` (``detect_async`` with a mailbox: ``detect`` submits the frame and returns the
    latest completed result, which may belong to an earlier frame), or ``"image"``."""

    def __init__(self, task_path: str | Path, mode: str = "video", *, min_detection_confidence: float = 0.5,
                 min_presence_confidence: float = 0.5, min_tracking_confidence: float = 0.5) -> None:
        import mediapipe as mp  # lazy
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        self._vision = vision
        if mode not in ("video", "live", "image"):
            raise ValueError("mode must be 'video', 'live' or 'image'")
        self.mode = mode
        self._last_ms: int | None = None
        running = {"video": vision.RunningMode.VIDEO, "live": vision.RunningMode.LIVE_STREAM, "image": vision.RunningMode.IMAGE}[mode]
        self._lock = threading.Lock()
        self._latest: LandmarkFrame | None = None
        self._size = (0, 0)
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(task_path)),
            running_mode=running,
            num_faces=1,
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            result_callback=self._callback if mode == "live" else None,
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)

    def close(self) -> None:
        self.landmarker.close()

    @staticmethod
    def _to_frame(result, t_ms: int, width: int, height: int) -> LandmarkFrame:
        if result is None or not result.face_landmarks:
            return LandmarkFrame(t_ms / 1000.0, None, width, height, False, 0.0)
        pts = np.asarray([(p.x, p.y, p.z) for p in result.face_landmarks[0]], dtype=np.float32)
        if pts.shape != (NUM_LANDMARKS, 3) or not np.isfinite(pts).all():
            return LandmarkFrame(t_ms / 1000.0, None, width, height, False, 0.0)
        return LandmarkFrame(t_ms / 1000.0, pts, width, height, True, 1.0)

    def _callback(self, result, image, t_ms: int) -> None:
        frame = self._to_frame(result, t_ms, image.width, image.height)
        with self._lock:
            self._latest = frame

    def detect(self, frame_rgb: np.ndarray, t_ms: int) -> LandmarkFrame:
        """``frame_rgb`` ``(H, W, 3)`` uint8 RGB; ``t_ms`` monotonically increasing milliseconds."""

        height, width = frame_rgb.shape[:2]
        t_ms = int(t_ms)
        if self._last_ms is not None and t_ms <= self._last_ms:
            if self.mode == "live":
                # the same frame again (the render loop lapped the camera): nothing new to submit
                with self._lock:
                    latest = self._latest
                return latest if latest is not None else LandmarkFrame(t_ms / 1000.0, None, width, height, False, 0.0)
            t_ms = self._last_ms + 1   # MediaPipe requires strictly increasing timestamps
        self._last_ms = t_ms
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame_rgb))
        if self.mode == "video":
            return self._to_frame(self.landmarker.detect_for_video(image, int(t_ms)), int(t_ms), width, height)
        if self.mode == "image":
            return self._to_frame(self.landmarker.detect(image), int(t_ms), width, height)
        self.landmarker.detect_async(image, int(t_ms))
        with self._lock:
            latest = self._latest
        return latest if latest is not None else LandmarkFrame(t_ms / 1000.0, None, width, height, False, 0.0)
