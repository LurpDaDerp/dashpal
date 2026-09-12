"""dms.mcu_pipeline: MediaPipe parity of the numpy reference and sanity of the MCU models."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dms.mcu_pipeline import (  # noqa: E402
    ANCHORS, DETECTOR_SIZE, MESH_SIZE, NUM_ANCHORS, Detection, LiteRtBackend, McuFacePipeline, Roi,
    crop_rotated_rect, decode_detections, detection_to_roi, landmarks_to_roi, letterbox_roi, project_landmarks,
    weighted_nms,
)

MODELS = ROOT / "firmware/xiao_esp32s3_sense/models"
DENSE = Path("/home/lurpd/DevelopmentWSL2/distracted-driving-research/gaze-direct/artifacts/lbw_dense/lbw_dense_mponly_v10_avg.npz")
LBW = Path("/home/lurpd/DevelopmentWSL2/Datasets/lbw/train")


class GeometryTest(unittest.TestCase):
    def test_anchors(self):
        self.assertEqual(ANCHORS.shape, (NUM_ANCHORS, 2))
        self.assertTrue(np.allclose(ANCHORS[0], (0.5 / 16, 0.5 / 16)))
        self.assertTrue(np.allclose(ANCHORS[512], (0.5 / 8, 0.5 / 8)))
        self.assertTrue(np.allclose(ANCHORS[-1], (7.5 / 8, 7.5 / 8)))
        self.assertEqual(len(np.unique(ANCHORS[:512], axis=0)), 256)
        self.assertEqual(len(np.unique(ANCHORS[512:], axis=0)), 64)

    def test_crop_matches_cv2(self):
        import cv2

        rng = np.random.default_rng(0)
        img = rng.integers(0, 256, size=(300, 400, 3), dtype=np.uint8)
        roi = Roi(180.3, 140.7, 220.0, 220.0, 0.31)
        mine = crop_rotated_rect(img, roi, 256, 256)
        src = cv2.boxPoints(((roi.cx, roi.cy), (roi.w, roi.h), roi.rotation * 180 / math.pi)).astype(np.float32)
        dst = np.array([[0, 256], [0, 0], [256, 0], [256, 256]], np.float32)
        ref = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (256, 256), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        diff = np.abs(mine.astype(int) - ref.astype(int))
        # cv2 5.x interpolates with a finer sub-pixel grid than MediaPipe's bundled OpenCV; the
        # landmark-level parity test below is the real check
        self.assertLess(diff.mean(), 2.0)
        self.assertEqual(mine.shape, (256, 256, 3))

    def test_letterbox_pads_with_zeros(self):
        img = np.full((240, 320, 3), 200, dtype=np.uint8)
        pad = letterbox_roi(320, 240, DETECTOR_SIZE, DETECTOR_SIZE)
        crop = crop_rotated_rect(img, pad, DETECTOR_SIZE, DETECTOR_SIZE)
        self.assertEqual(int(crop[:15].max()), 0)
        self.assertEqual(int(crop[-15:].max()), 0)
        self.assertEqual(int(crop[64].min()), 200)

    def test_decode_and_nms(self):
        reg = np.zeros((NUM_ANCHORS, 16), dtype=np.float32)
        scores = np.full(NUM_ANCHORS, -10.0, dtype=np.float32)
        for i in (100, 101):  # two anchors of the same cell -> one merged detection
            reg[i, :4] = (4.0, -4.0, 40.0, 40.0)
            reg[i, 4:6] = (-8.0, -2.0)
            reg[i, 6:8] = (8.0, -2.0)
            scores[i] = 3.0 if i == 100 else 2.0
        dets = weighted_nms(decode_detections(reg, scores))
        self.assertEqual(len(dets), 1)
        d = dets[0]
        self.assertAlmostEqual(d.score, 1 / (1 + math.exp(-3.0)))
        cx = 4.0 / 128 + ANCHORS[100, 0]
        self.assertAlmostEqual(0.5 * (d.box[0] + d.box[2]), cx, places=6)
        self.assertAlmostEqual(d.box[2] - d.box[0], 40.0 / 128, places=6)
        self.assertLess(d.keypoints[0, 0], d.keypoints[1, 0])  # right eye left of left eye

    def test_roi_rotation_and_projection_roundtrip(self):
        det = Detection(0.9, np.array([0.3, 0.3, 0.7, 0.8]), np.array([[0.4, 0.5], [0.6, 0.55], [0.5, 0.6], [0.5, 0.7], [0.3, 0.5], [0.7, 0.5]]))
        roi = detection_to_roi(det, 800, 800)
        self.assertGreater(roi.rotation, 0.0)  # left eye lower -> positive rotation
        self.assertAlmostEqual(roi.w, 0.5 * 800 * 1.5)
        self.assertEqual(roi.w, roi.h)
        # a crop-space point at the crop centre projects to the ROI centre
        raw = np.zeros(478 * 3)
        raw[0::3] = MESH_SIZE / 2
        raw[1::3] = MESH_SIZE / 2
        lm = project_landmarks(raw, roi, 800, 800)
        self.assertAlmostEqual(float(lm[0, 0]) * 800, roi.cx, places=6)
        self.assertAlmostEqual(float(lm[0, 1]) * 800, roi.cy, places=6)
        # the tracking ROI of a level face has zero rotation and 1.5 x the bbox
        pts = np.zeros((478, 3))
        pts[:, 0] = np.linspace(0.3, 0.7, 478)
        pts[:, 1] = np.linspace(0.4, 0.6, 478)
        pts[33] = (0.35, 0.5, 0)
        pts[263] = (0.65, 0.5, 0)
        t = landmarks_to_roi(pts, 800, 800)
        self.assertAlmostEqual(t.rotation, 0.0)
        self.assertAlmostEqual(t.w, 0.4 * 800 * 1.5)


@unittest.skipUnless((MODELS / "face_landmarks_detector.tflite").is_file(), "MCU models missing")
class ModelTest(unittest.TestCase):
    @unittest.skipUnless(DENSE.is_file() and LBW.is_dir(), "LBW not available")
    def test_image_mode_matches_mediapipe_release(self):
        import cv2

        with np.load(DENSE, allow_pickle=False) as z:
            sessions, fids, lms = z["session_ids"], z["frame_ids"], z["landmarks_direct"]
        rng = np.random.default_rng(0)
        rows = rng.choice(len(fids), 8, replace=False)
        pipe = McuFacePipeline(LiteRtBackend(MODELS / "face_detector.tflite"), LiteRtBackend(MODELS / "face_landmarks_detector.tflite"))
        errs = []
        for i in rows:
            img = cv2.imread(str(LBW / str(sessions[i]) / "face_ims" / f"{int(fids[i]):08d}_face.png"))
            frame = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            r = pipe.process(frame, track=False)
            self.assertIsNotNone(r.landmarks)
            errs.append(np.linalg.norm((r.landmarks[:, :2] - lms[i][:, :2]) * 800, axis=1).mean())
        self.assertLess(float(np.mean(errs)), 0.1)  # measured 0.013 px mean over 200 frames

    @unittest.skipUnless((MODELS / "face_landmarks_detector_int8.tflite").is_file() and DENSE.is_file() and LBW.is_dir(), "int8 mesh or LBW missing")
    def test_int8_mesh_accuracy_on_heldout_crops(self):
        """The shipped int8 mesh against the float mesh on 16 held-out driver crops (crop pixels)."""

        import cv2

        with np.load(DENSE, allow_pickle=False) as z:
            sessions, fids = z["session_ids"], z["frame_ids"]
        rows = np.random.default_rng(11).choice(len(fids), 16, replace=False)
        pipe = McuFacePipeline(LiteRtBackend(MODELS / "face_detector.tflite"), LiteRtBackend(MODELS / "face_landmarks_detector.tflite"))
        q = LiteRtBackend(MODELS / "face_landmarks_detector_int8.tflite")
        errs, agree = [], 0
        for i in rows:
            img = cv2.imread(str(LBW / str(sessions[i]) / "face_ims" / f"{int(fids[i]):08d}_face.png"))
            frame = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            r = pipe.process(frame, track=False)
            self.assertIsNotNone(r.landmarks)
            crop = pipe.mesh_crop(frame, r.roi).astype(np.float32) / 255.0
            a, b = pipe.mesh.run(crop[None]), q.run(crop[None])
            la = [v for v in a.values() if v.size == 1434][0].reshape(478, 3)
            lb = [v for v in b.values() if v.size == 1434][0].reshape(478, 3)
            errs.append(float(np.linalg.norm(la[:, :2] - lb[:, :2], axis=1).mean()))
            pa = [v for v in a.values() if v.size == 1][0].reshape(-1)[0]
            pb = [v for v in b.values() if v.size == 1][0].reshape(-1)[0]
            agree += int((pa > 0) == (pb > 0))
        self.assertLess(float(np.mean(errs)), 2.5)   # measured 1.2-1.4 px for the shipped model
        self.assertGreaterEqual(agree, 15)

    @unittest.skipUnless((MODELS / "face_landmarks_detector_int8.tflite").is_file(), "int8 mesh missing")
    def test_int8_models_load_and_agree(self):
        f = LiteRtBackend(MODELS / "face_landmarks_detector.tflite")
        q = LiteRtBackend(MODELS / "face_landmarks_detector_int8.tflite")
        self.assertEqual(q.input["dtype"], np.int8)
        scale, zero = q.input["quantization"]
        self.assertAlmostEqual(scale, 1.0 / 255.0, places=9)
        self.assertEqual(zero, -128)
        rng = np.random.default_rng(1)
        x = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8).astype(np.float32) / 255.0
        a, b = f.run(x[None]), q.run(x[None])
        la = [v for v in a.values() if v.size == 1434][0]
        lb = [v for v in b.values() if v.size == 1434][0]
        self.assertEqual(la.shape, lb.shape)
        self.assertTrue(np.isfinite(lb).all())
        d = LiteRtBackend(MODELS / "face_detector_int8.tflite")
        self.assertEqual(d.input["dtype"], np.int8)
        out = d.run(rng.uniform(-1, 1, size=(1, 128, 128, 3)).astype(np.float32))
        self.assertEqual(sorted(v.size for v in out.values()), [896, 896 * 16])


if __name__ == "__main__":
    unittest.main()
