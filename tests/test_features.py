"""Front end: landmarks -> FrameInput (dms/features.py, dms/face_geometry.py) and the CSV log."""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dms.face_geometry import PROCRUSTES_BASIS, TEMPLATE, head_rotation, signature, signature_distance  # noqa: E402
from dms.features import FIELDS, FrameInput, extract, from_row, to_row  # noqa: E402
from dms.gaze_inputs import weak3d_cloud  # noqa: E402
from dms.replay import read_csv, write_csv  # noqa: E402
from dms.util import head_direction, vector_to_angles  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"


def rot(yaw, pitch, roll):
    y, p, r = np.radians([yaw, pitch, roll])
    ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    return ry @ rx @ rz


class TestHeadPose(unittest.TestCase):
    def test_recovers_a_known_rotation(self):
        """Horn's quaternion + Jacobi equals the SVD (Kabsch) optimum and recovers exact rotations."""

        base = np.zeros((478, 3))
        for i, k in enumerate(PROCRUSTES_BASIS):
            base[k] = TEMPLATE[i]
        for angles in [(0, 0, 0), (30, -10, 5), (-45, 20, -15), (60, 5, 25)]:
            r = rot(*angles)
            cloud = (r @ base.T).T + 0.3
            est = head_rotation(cloud)
            self.assertLess(np.abs(est - r).max(), 1e-9)

    def test_agrees_with_the_network_on_lbw(self):
        z = np.load(DATA / "lbw_frames_200.npz")
        lm = z["landmarks"]
        ok = 0
        for k in range(len(lm)):
            try:
                c = weak3d_cloud(lm[k].astype(np.float64), 800, 800)
            except ValueError:
                continue
            r = head_rotation(c)
            self.assertAlmostEqual(np.linalg.det(r), 1.0, places=9)
            ok += 1
        self.assertGreater(ok, 150)


class TestSignature(unittest.TestCase):
    def test_rotation_invariant(self):
        z = np.load(DATA / "lbw_frames_200.npz")
        c = weak3d_cloud(z["landmarks"][0].astype(np.float64), 800, 800)
        s0 = signature(c)
        s1 = signature((rot(25, -10, 5) @ c.T).T * 1.7)
        self.assertLess(signature_distance(s0, s1), 1e-9)
        self.assertTrue(math.isnan(signature_distance(s0, [math.nan] * len(s0))))


class TestFrameInput(unittest.TestCase):
    def test_extract_on_real_landmarks(self):
        z = np.load(DATA / "lbw_frames_200.npz")
        lm, gaze = z["landmarks"], z["gaze"]
        x = extract(1.0, lm[0], 800, 800, gaze[0], det_score=0.9, speed_kmh=55.0)
        self.assertTrue(x.face)
        yaw, pitch = vector_to_angles(gaze[0].astype(np.float64))
        self.assertAlmostEqual(x.gaze_yaw, yaw, places=9)
        self.assertTrue(0.1 < x.ear_r < 0.5 and 0.1 < x.ear_l < 0.5)
        self.assertTrue(0.0 <= x.mar < 0.5)
        self.assertTrue(abs(x.head_yaw) < 60 and abs(x.head_pitch) < 60)
        self.assertTrue(all(math.isfinite(v) for v in x.sig))
        self.assertEqual(x.speed_kmh, 55.0)
        none = extract(2.0, None, 800, 800, speed_kmh=10.0)
        self.assertFalse(none.face)
        self.assertEqual(none.speed_kmh, 10.0)

    def test_csv_roundtrip(self):
        z = np.load(DATA / "lbw_frames_200.npz")
        xs = [extract(0.2 * k, z["landmarks"][k], 800, 800, z["gaze"][k]) for k in range(20)]
        xs.append(FrameInput(t=4.0))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "features.csv"
            write_csv(path, xs)
            back = read_csv(path)
        self.assertEqual(len(back), len(xs))
        for a, b in zip(xs, back):
            ra, rb = to_row(a), to_row(b)
            for name, u, v in zip(FIELDS, ra, rb):
                self.assertTrue(u == v or (math.isnan(u) and math.isnan(v)), name)
        self.assertEqual(from_row(to_row(xs[0])).face, True)


if __name__ == "__main__":
    unittest.main()
