#!/usr/bin/env python3
"""Manual check of the eye / mouth rules on a webcam: prints EAR, openness, MAR, blink and
closure events.  Needs ``mediapipe`` and ``opencv-python`` (imported lazily; never imported by
the tests).  Usage: ``python tools/webcam_drowsiness_check.py [--camera 0] [--focal-scale 0.75]``.
Press ``q`` in the preview window to quit."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dms.config import DmsConfig  # noqa: E402
from dms.drowsiness import DrowsinessTracker  # noqa: E402
from dms.features import compute_features, empty_features  # noqa: E402
from dms.gaze_inputs import camera_context, landmark_validity, weak3d_cloud  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--focal-scale", type=float, default=0.75)
    parser.add_argument("--no-model", action="store_true", help="skip the gaze network (no head rotation)")
    args = parser.parse_args()
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    landmarker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(ROOT / "models/face_landmarker.task")),
        running_mode=vision.RunningMode.VIDEO, num_faces=1))
    model = None
    if not args.no_model:
        from dms.gaze_model import GazeModel
        model = GazeModel(tta=False)
    tracker = DrowsinessTracker(DmsConfig())
    cap = cv2.VideoCapture(args.camera)
    t0 = time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            print("camera read failed")
            return 1
        t = time.perf_counter() - t0
        h, w = frame.shape[:2]
        result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), int(t * 1000))
        if result.face_landmarks:
            lm = np.asarray([(p.x, p.y, p.z) for p in result.face_landmarks[0]], dtype=np.float64)
            cloud = weak3d_cloud(lm, w, h)
            validity = landmark_validity(lm)
            rotation = None
            if model is not None:
                ctx = np.concatenate([camera_context(lm, w, h, args.focal_scale), model.stats_training_mean])
                rotation = model.predict(cloud, ctx, validity)[1]
            feat = compute_features(t, lm, w, h, cloud, validity, rotation)
        else:
            feat = empty_features(t)
        st = tracker.update(t, feat, None)
        for e in st.events:
            print(f"{t:8.2f}s  {e.type.value:18s} value={e.value:.3f} {e.detail}")
        text = (f"EAR {feat.ear:.3f} open {st.openness:.2f} base {st.ear_open_baseline or 0:.3f} MAR {feat.mar:.2f} "
                f"PERCLOS {st.perclos if st.perclos is not None else float('nan'):.2f} blinks/min {st.blink_rate_per_min:.1f} "
                f"score {st.score:.0f} {st.level}")
        cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.imshow("drowsiness check", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
