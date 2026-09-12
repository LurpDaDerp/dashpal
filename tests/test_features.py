"""Landmark features on real driver frames and synthetic rotations."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dms.features import compute_features, empty_features, head_angles, head_turn_deg  # noqa: E402
from dms.gaze_inputs import camera_context, landmark_validity, weak3d_cloud  # noqa: E402

DENSE = Path("/home/lurpd/DevelopmentWSL2/distracted-driving-research/gaze-direct/artifacts/lbw_dense/lbw_dense_mponly_v10_avg.npz")


def rot_z(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.asarray([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rot_y(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.asarray([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rot_x(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.asarray([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


class FeatureTest(unittest.TestCase):
    @unittest.skipUnless(DENSE.is_file() and (ROOT / "models/gaze_direct.onnx").is_file(), "archives / bundle missing")
    def test_real_frames_are_plausible(self):
        from dms.gaze_model import GazeModel

        model = GazeModel(tta=False)
        with np.load(DENSE, allow_pickle=False) as z:
            idx = np.sort(np.random.default_rng(0).choice(len(z["frame_ids"]), 100, replace=False))
            lm = z["landmarks_direct"][idx].astype(np.float64)
        for k in range(len(lm)):
            cloud = weak3d_cloud(lm[k], 800, 800)
            validity = landmark_validity(lm[k])
            ctx = np.concatenate([camera_context(lm[k], 800, 800, 1.1614), model.stats_training_mean])
            _, rotation = model.predict(cloud, ctx, validity)
            f = compute_features(k / 5.0, lm[k], 800, 800, cloud, validity, rotation)
            self.assertTrue(f.face_present)
            for name in ("ear_right", "ear_left", "ear", "mar", "iris_x_in_eye", "iris_y_in_aperture", "aperture", "iod", "head_yaw", "head_pitch", "head_roll"):
                self.assertTrue(math.isfinite(getattr(f, name)), name)
            self.assertTrue(0.1 <= f.ear <= 0.5, f.ear)
            self.assertLess(f.mar, 1.0)
            self.assertTrue(abs(f.head_yaw) <= 60 and abs(f.head_pitch) <= 60 and abs(f.head_roll) <= 60)
            self.assertTrue(np.isfinite(f.stats).all() and np.isfinite(f.eye_center).all())
            self.assertTrue(0.0 <= f.in_frame_fraction <= 1.0)
            self.assertAlmostEqual(float(np.linalg.norm(f.head_dir)), 1.0, places=6)

    def test_head_angles_signs(self):
        d, yaw, pitch, roll = head_angles(np.eye(3))
        self.assertAlmostEqual(yaw, 0.0); self.assertAlmostEqual(pitch, 0.0); self.assertAlmostEqual(roll, 0.0)
        np.testing.assert_allclose(d, [0.0, 0.0, 1.0])
        # rotation about the camera axis by +10 deg: the head's up axis leans toward image right
        _, yaw, pitch, roll = head_angles(rot_z(10.0))
        self.assertAlmostEqual(roll, 10.0, places=6); self.assertAlmostEqual(yaw, 0.0, places=6)
        _, _, _, roll = head_angles(rot_z(-25.0))
        self.assertAlmostEqual(roll, -25.0, places=6)
        # a pure yaw / pitch leaves the roll at zero, and the sign of the yaw follows the stored convention
        _, yaw, pitch, roll = head_angles(rot_y(20.0))
        self.assertAlmostEqual(roll, 0.0, places=6); self.assertAlmostEqual(abs(yaw), 20.0, places=6); self.assertAlmostEqual(pitch, 0.0, places=6)
        _, yaw, pitch, roll = head_angles(rot_x(15.0))
        self.assertAlmostEqual(roll, 0.0, places=6); self.assertAlmostEqual(abs(pitch), 15.0, places=6); self.assertAlmostEqual(yaw, 0.0, places=6)

    def test_empty_and_head_turn(self):
        e = empty_features(3.0)
        self.assertFalse(e.face_present); self.assertTrue(math.isnan(e.ear)); self.assertIsNone(e.head_dir)
        self.assertIsNone(head_turn_deg(e, np.asarray([0.0, 0.0, 1.0])))
        e.head_dir = np.asarray([0.0, 0.0, 1.0])
        self.assertAlmostEqual(head_turn_deg(e, np.asarray([0.0, 0.0, 1.0])), 0.0)
        self.assertAlmostEqual(head_turn_deg(e, np.asarray([1.0, 0.0, 0.0])), 90.0)
        self.assertIsNone(head_turn_deg(e, None))


if __name__ == "__main__":
    unittest.main()
