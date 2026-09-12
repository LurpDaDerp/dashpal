"""Drowsiness rules on synthetic streams and on real (awake) Look Both Ways drivers."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from dms.alerts import EventType, Severity  # noqa: E402
from dms.config import DmsConfig  # noqa: E402
from dms.drowsiness import DrowsinessTracker  # noqa: E402
from dms.features import compute_features, head_turn_deg  # noqa: E402
from dms.gaze_inputs import camera_context, landmark_validity, weak3d_cloud  # noqa: E402
from dms.util import angles_to_vector  # noqa: E402
import synth_streams as S  # noqa: E402

DENSE = Path("/home/lurpd/DevelopmentWSL2/distracted-driving-research/gaze-direct/artifacts/lbw_dense/lbw_dense_mponly_v10_avg.npz")
FIXTURE = Path("/tmp/claude-1000/-home-lurpd-DevelopmentWSL2-distracted-driving-research/8c9b323f-0158-4490-90ce-87df08aedfb8/scratchpad/baseline/lbw_single_pass_fixture.npz")
AUDIBLE = (Severity.WARNING, Severity.CRITICAL)


def run(stream, head_turn=None):
    tracker = DrowsinessTracker(DmsConfig())
    states, events = [], []
    for f in stream:
        turn = None if head_turn is None else head_turn(f)
        s = tracker.update(f.t, f, turn)
        states.append(s)
        events.extend(s.events)
    return tracker, states, events


def of(events, etype):
    return [e for e in events if e.type == etype]


class SyntheticDrowsinessTest(unittest.TestCase):
    def test_normal_driving_is_quiet(self):
        _, states, events = run(S.normal_driving(30.0, 180.0))
        audible = [e for e in events if e.severity in AUDIBLE]
        self.assertEqual(audible, [], [e.to_dict() for e in audible[:5]])
        rate = states[-1].blink_rate_per_min
        self.assertTrue(10.0 <= rate <= 20.0, rate)
        self.assertTrue(states[-1].perclos_valid)
        self.assertLess(states[-1].perclos, 0.05)
        self.assertEqual(states[-1].level, "ALERT")
        self.assertGreater(np.mean([s.eyes_open for s in states]), 0.9)

    def test_drowsy_stream_flags_drowsiness_and_yawning(self):
        stream = S.drowsy(30.0, 320.0)
        _, states, events = run(stream)
        drowsy = of(events, EventType.DROWSY) + of(events, EventType.SEVERE_DROWSY)
        self.assertTrue(drowsy and drowsy[0].t <= 90.0, [e.to_dict() for e in drowsy[:2]])
        yawns = of(events, EventType.YAWN)
        self.assertGreaterEqual(len(yawns), 3, [e.to_dict() for e in yawns])
        frequent = of(events, EventType.FREQUENT_YAWNING)
        self.assertTrue(frequent, "FREQUENT_YAWNING missing")
        self.assertGreaterEqual(frequent[0].t, yawns[2].t)
        self.assertLess(frequent[0].t, yawns[2].t + 0.2)
        self.assertGreaterEqual(states[-1].perclos, 0.15)
        self.assertGreaterEqual(len(of(events, EventType.HEAD_NOD)), 2)

    def test_microsleep_timing(self):
        _, _, events = run(S.microsleep(30.0, closure_s=4.0))
        prolonged = of(events, EventType.PROLONGED_CLOSURE)
        self.assertTrue(prolonged)
        self.assertAlmostEqual(prolonged[0].t, 20.5, delta=0.25)
        self.assertAlmostEqual(prolonged[0].value, 0.5, delta=0.25)
        micro = of(events, EventType.MICROSLEEP)
        self.assertTrue(micro)
        self.assertAlmostEqual(micro[0].t, 21.5, delta=0.25)
        sleep = of(events, EventType.SLEEP)
        self.assertEqual(len(sleep), 1)
        self.assertAlmostEqual(sleep[0].t, 23.0, delta=0.25)
        self.assertEqual(of(events, EventType.EYES_CLOSED), [])
        _, _, events8 = run(S.microsleep(30.0, closure_s=8.0))
        self.assertEqual(len(of(events8, EventType.EYES_CLOSED)), 1)
        self.assertAlmostEqual(of(events8, EventType.EYES_CLOSED)[0].t, 26.0, delta=0.25)
        # the microsleep alert repeats every 2 s while the eyes stay closed: 21.5, 23.5, 25.5, 27.5 s
        micro8 = of(events8, EventType.MICROSLEEP)
        self.assertEqual(len(micro8), 4, [e.t for e in micro8])
        np.testing.assert_allclose([e.t for e in micro8], [21.5, 23.5, 25.5, 27.5], atol=0.25)

    def test_sunglasses_produce_nothing(self):
        _, states, events = run(S.sunglasses(30.0, 90.0))
        self.assertEqual([e for e in events if e.type != EventType.BLINK], [])
        self.assertEqual(of(events, EventType.BLINK), [])
        self.assertIsNone(states[-1].perclos)
        self.assertFalse(states[-1].perclos_valid)
        self.assertTrue(states[-1].eyes_open)

    def test_head_turn_closure_is_ignored(self):
        stream = S.head_turn_closure(30.0)
        _, _, events = run(stream, head_turn=lambda f: abs(f.head_yaw))
        for etype in (EventType.PROLONGED_CLOSURE, EventType.MICROSLEEP, EventType.SLEEP, EventType.EYES_CLOSED):
            self.assertEqual(of(events, etype), [], etype)
        self.assertEqual([e for e in of(events, EventType.BLINK) if 10.0 <= e.t <= 13.5], [])
        # the same closure without the head-turn information IS a microsleep (sanity of the fixture)
        _, _, events2 = run(stream)
        self.assertTrue(of(events2, EventType.MICROSLEEP))

    def test_low_frame_rate_has_no_false_prolonged_closures(self):
        _, states, events = run(S.normal_driving(5.0, 300.0, seed=5))
        self.assertEqual(of(events, EventType.PROLONGED_CLOSURE), [])
        self.assertEqual([e for e in events if e.severity in AUDIBLE], [])
        self.assertLess(states[-1].perclos, 0.05)

    def test_closed_from_the_first_frame(self):
        stream = [S.make_features(k / 30.0, S.EAR_CLOSED, S.MAR_REST) for k in range(30 * 8)]
        _, _, events = run(stream)
        self.assertTrue(of(events, EventType.MICROSLEEP))
        self.assertTrue(of(events, EventType.EYES_CLOSED))

    def test_first_blink_is_caught(self):
        stream = S.normal_driving(30.0, 5.0, seed=7, blink_rate_per_min=0.0)
        # inject one blink at 0.4 s, before the running baseline has any mass to speak of
        for f in stream:
            if 0.4 <= f.t <= 0.55:
                f.ear = f.ear_near = f.ear_right = f.ear_left = S.EAR_OPEN - (S.EAR_OPEN - S.EAR_CLOSED) * S._dip((f.t - 0.4) / 0.15)
        _, _, events = run(stream)
        blinks = of(events, EventType.BLINK)
        self.assertEqual(len(blinks), 1, [e.to_dict() for e in blinks])


class RealDriverTest(unittest.TestCase):
    @unittest.skipUnless(DENSE.is_file(), "LBW dense archive missing")
    def test_awake_drivers_stay_alert(self):
        with np.load(DENSE, allow_pickle=False) as z:
            sess, fid, lm = z["session_ids"], z["frame_ids"], z["landmarks_direct"]
        rot_all = np.load(FIXTURE)["rotation"] if FIXTURE.is_file() else None
        model = None
        if rot_all is None:
            from dms.gaze_model import GazeModel
            model = GazeModel(tta=False, threads=4)
        sessions = sorted(np.unique(sess))[:10]
        report = []
        for s in sessions:
            idx = np.flatnonzero(sess == s)
            idx = idx[np.argsort(fid[idx])]
            tracker = DrowsinessTracker(DmsConfig())
            feats, rots = [], []
            for i in idx:
                cloud = weak3d_cloud(lm[i].astype(np.float64), 800, 800)
                validity = landmark_validity(lm[i])
                if rot_all is not None:
                    rotation = rot_all[i]
                else:
                    ctx = np.concatenate([camera_context(lm[i], 800, 800, 1.1614), model.stats_training_mean])
                    rotation = model.predict(cloud, ctx, validity)[1]
                feats.append(compute_features(float(fid[i]) / 15.0, lm[i], 800, 800, cloud, validity, rotation))
            # the session's resting head pose (offline median) stands in for the live head mode
            mode = angles_to_vector(float(np.median([f.head_yaw for f in feats])), float(np.median([f.head_pitch for f in feats])))
            events, perclos = [], []
            for f in feats:
                st = tracker.update(f.t, f, head_turn_deg(f, mode))
                events.extend(st.events)
                if st.perclos_valid:
                    perclos.append(st.perclos)
            counts = {k: len(of(events, k)) for k in (EventType.BLINK, EventType.PROLONGED_CLOSURE, EventType.MICROSLEEP,
                                                     EventType.SLEEP, EventType.EYES_CLOSED, EventType.YAWN, EventType.DROWSY, EventType.SEVERE_DROWSY, EventType.HEAD_NOD)}
            line = (f"{s}: frames {len(idx)} perclos median/max {np.median(perclos) if perclos else float('nan'):.3f}/"
                    f"{max(perclos) if perclos else float('nan'):.3f} " + " ".join(f"{k.value}={v}" for k, v in counts.items()))
            report.append(line)
            self.assertEqual(counts[EventType.MICROSLEEP], 0, line)
            self.assertEqual(counts[EventType.SLEEP], 0, line)
            self.assertEqual(counts[EventType.EYES_CLOSED], 0, line)
            self.assertLessEqual(counts[EventType.YAWN], 2, line)
            self.assertEqual(counts[EventType.SEVERE_DROWSY], 0, line)
        print("\n" + "\n".join(report))


if __name__ == "__main__":
    unittest.main()
