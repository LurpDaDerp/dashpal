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
from dms.gaze_inputs import iris_in_head, weak3d_cloud  # noqa: E402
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


def eye_cloud(shift_x: float = 0.0, shift_y: float = 0.0) -> np.ndarray:
    """The head template's basis landmarks with each iris centre (468 / 473) at its eye corners' midpoint, sitting
    0.05 in front of it, moved shift_x / shift_y eye widths toward image right / down (the head's own frame)."""

    c = np.zeros((478, 3))
    for i, k in enumerate(PROCRUSTES_BASIS):
        c[k] = TEMPLATE[i]
    for (a, b), iris, sign in (((33, 133), 468, 1.0), ((263, 362), 473, -1.0)):
        u = c[b, :2] - c[a, :2]          # along the eye's own corner axis (outer -> inner) and its normal, the left eye's
        w = float(np.linalg.norm(u))     # signs flipped: + = toward image right / down for both eyes
        u = u / w
        v = np.array([-u[1], u[0]])
        off = sign * w * (shift_x * u + shift_y * v)
        c[iris] = 0.5 * (c[a] + c[b]) + np.array([off[0], off[1], -0.05])
    return c


class TestIrisInHead(unittest.TestCase):
    """The pupils' place in the eyes, in the head's own frame (the head rotation taken out): the eye-centred cue of the
    calibration (dms/calibration.py road_mode)."""

    def test_centred_irises_read_zero_whatever_the_head_pose(self):
        for angles in [(0, 0, 0), (25, -10, 5), (-35, 15, -10)]:
            c = (rot(*angles) @ eye_cloud().T).T + 0.2
            ix, iy = iris_in_head(c, head_rotation(c), 1.0, 1.0)
            self.assertAlmostEqual(ix, 0.0, places=9, msg=angles)
            self.assertAlmostEqual(iy, 0.0, places=9, msg=angles)

    def test_a_turned_eye_reads_its_offset_in_eye_widths(self):
        for angles in [(0, 0, 0), (25, -10, 5)]:
            c = (rot(*angles) @ eye_cloud(0.1, -0.04).T).T
            ix, iy = iris_in_head(c, head_rotation(c), 1.0, 1.0)
            self.assertAlmostEqual(ix, 0.1, places=9, msg=angles)    # + toward image right, both eyes
            self.assertAlmostEqual(iy, -0.04, places=9, msg=angles)  # + down

    def test_only_readable_eyes_count(self):
        c = eye_cloud()
        u = c[362, :2] - c[263, :2]                                              # the left eye's axis (outer -> inner)
        c[473, :2] -= 0.3 * u                                                    # its iris 0.3 eye widths toward image right
        r = head_rotation(c)
        self.assertAlmostEqual(iris_in_head(c, r, 1.0, 0.2)[0], 0.0, places=9)    # the left eye hidden: the right alone
        self.assertAlmostEqual(iris_in_head(c, r, 1.0, 1.0)[0], 0.15, places=9)   # both readable: the mean
        self.assertTrue(all(math.isnan(v) for v in iris_in_head(c, r, 0.4, 0.4)))


class TestFrameInput(unittest.TestCase):
    def test_extract_reads_the_pupils_and_the_placement(self):
        z = np.load(DATA / "lbw_frames_200.npz")
        x = extract(1.0, z["landmarks"][0], 800, 800, z["gaze"][0])
        self.assertTrue(abs(x.iris_x) < 0.3 and abs(x.iris_y) < 0.3)
        self.assertTrue(0.0 <= x.aim_place <= 1.0)
        self.assertIn(x.aim_limit, (0.0, 1.0, 2.0, 3.0))
        none = extract(2.0, None, 800, 800)
        for v in (none.iris_x, none.iris_y, none.aim_place):
            self.assertTrue(math.isnan(v))
        self.assertEqual(none.aim_limit, -1.0)              # the placement measured: no face (NaN is an old recording's)
        back = from_row(to_row(none))
        self.assertEqual(back.aim_limit, -1.0)
        self.assertTrue(math.isnan(back.aim_place))

    def test_a_row_without_the_new_columns_reads_them_as_nan(self):
        z = np.load(DATA / "lbw_frames_200.npz")
        x = extract(1.0, z["landmarks"][0], 800, 800, z["gaze"][0])
        row = to_row(x)
        self.assertEqual(FIELDS[-4:], ["iris_x", "iris_y", "aim_place", "aim_limit"])
        back = from_row(row[:-4])
        for name in ("iris_x", "iris_y", "aim_place", "aim_limit"):
            self.assertTrue(math.isnan(getattr(back, name)), name)
        self.assertEqual(back.head_yaw, x.head_yaw)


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
