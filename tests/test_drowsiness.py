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
from dms.util import BucketWindowSum, angles_to_vector, relative_angles  # noqa: E402
import synth_streams as S  # noqa: E402

DENSE = Path("/home/lurpd/DevelopmentWSL2/distracted-driving-research/gaze-direct/artifacts/lbw_dense/lbw_dense_mponly_v10_avg.npz")
FIXTURE = Path(__file__).resolve().parents[1] / "tests/data/lbw_single_pass_fixture.npz"
AUDIBLE = (Severity.WARNING, Severity.CRITICAL)
CLOSURE_EVENTS = (EventType.PROLONGED_CLOSURE, EventType.MICROSLEEP, EventType.SLEEP, EventType.EYES_CLOSED)


def run(stream, head_turn=None, head_pitch=False):
    """``head_pitch``: pass the head pitch deviation of the PREVIOUS frame, as the monitor does
    (the synthetic resting pose is pitch 0, so ``f.head_pitch`` is the deviation)."""

    tracker = DrowsinessTracker(DmsConfig())
    states, events = [], []
    prev_pitch = None
    for f in stream:
        turn = None if head_turn is None else head_turn(f)
        s = tracker.update(f.t, f, turn, head_pitch_dev=prev_pitch) if head_pitch else tracker.update(f.t, f, turn)
        prev_pitch = f.head_pitch
        states.append(s)
        events.extend(s.events)
    return tracker, states, events


def of(events, etype):
    return [e for e in events if e.type == etype]


def audible(events):
    """Events that would sound (PROLONGED_CLOSURE carries ``audible: False``)."""

    return [e for e in events if e.severity in AUDIBLE and (e.extra or {}).get("audible", True)]


def raw_drowsy(s, d=DmsConfig().drowsiness):
    return ((s.perclos is not None and s.perclos >= d.perclos_drowsy and s.perclos_long is not None
             and s.perclos_long >= d.perclos_long_drowsy) or s.score >= d.score_drowsy)


def raw_severe(s, d=DmsConfig().drowsiness):
    return (s.perclos is not None and s.perclos >= d.perclos_severe) or s.score >= d.score_severe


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
        # this stream's 2-s droops are microsleeps: the microsleep score raises the level early
        # (~23 s); the PERCLOS path alone waits for the 180-s PERCLOS (test_drowsy_then_recover_hysteresis)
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


class BehaviourGuardTest(unittest.TestCase):
    """D1-D5 of the behaviour rework (docs/DESIGN.md §6); every stream runs at 30 and 5 Hz."""

    def test_look_down_lowered_lids_are_not_drowsiness(self):
        for fps in (30.0, 5.0):
            for lids in ((0.55, 0.75), 0.35):
                with self.subTest(fps=fps, lids=lids):
                    _, states, events = run(S.look_down_lowered_lids(fps, lid_fraction=lids), head_pitch=True)
                    for etype in CLOSURE_EVENTS:
                        self.assertEqual(of(events, etype), [], etype)
                    self.assertEqual([e for e in events if e.severity in AUDIBLE], [])
                    self.assertLess(max(s.perclos for s in states if s.perclos is not None), 0.05)
                    self.assertLess(max(s.perclos_long for s in states if s.perclos_long is not None), 0.05)
                    self.assertTrue(all(s.level == "ALERT" for s in states))
        # sanity of the fixture: the 0.35 lids without the head pose read as closed eyes
        _, _, events = run(S.look_down_lowered_lids(30.0, lid_fraction=0.35))
        self.assertTrue(of(events, EventType.MICROSLEEP))

    def test_lowered_lids_without_head_pose_do_not_escalate(self):
        # 30 Hz: at 5 Hz the short blinks teach the closed-eye level too slowly for these lids to
        # read at openness 0.2-0.3 in the first episodes (they read as closed eyes there)
        stream = S.look_down_lowered_lids(30.0, lid_fraction=0.44)
        _, states, events = run(stream)
        down = [s.openness for f, s in zip(stream, states) if f.head_pitch <= -15.0]
        self.assertTrue(0.2 <= float(np.median(down)) <= 0.3, float(np.median(down)))
        self.assertTrue(of(events, EventType.PROLONGED_CLOSURE))   # silent: allowed
        for etype in (EventType.MICROSLEEP, EventType.SLEEP, EventType.EYES_CLOSED):
            self.assertEqual(of(events, etype), [], etype)
        self.assertEqual(audible(events), [])

    def test_nodding_off_keeps_its_closure(self):
        for fps in (30.0, 5.0):
            with self.subTest(fps=fps):
                _, _, events = run(S.nodding_off(fps), head_pitch=True)
                micro, sleep = of(events, EventType.MICROSLEEP), of(events, EventType.SLEEP)
                self.assertTrue(micro and sleep)
                self.assertAlmostEqual(micro[0].t, 31.5, delta=0.35)   # eyes close at 30 s, head drops at 30.7 s
                self.assertAlmostEqual(sleep[0].t, 33.0, delta=0.35)

    def test_head_nods_need_closed_eyes(self):
        for fps in (30.0, 5.0):
            for pitch in (True, False):
                with self.subTest(fps=fps, pitch=pitch):
                    _, states, events = run(S.open_eye_head_dips(fps), head_pitch=pitch)
                    self.assertEqual(of(events, EventType.HEAD_NOD), [])
                    self.assertEqual([e for e in events if e.severity in AUDIBLE], [])
                    self.assertTrue(all(s.level == "ALERT" for s in states))
            _, _, events = run(S.drowsy(fps, 320.0))
            self.assertGreaterEqual(len(of(events, EventType.HEAD_NOD)), 2)   # the drowsy stream's nods close the eyes

    def test_single_bad_minute_is_not_drowsiness(self):
        for fps in (30.0, 5.0):
            with self.subTest(fps=fps):
                _, states, events = run(S.single_bad_minute(fps), head_pitch=True)
                self.assertGreaterEqual(max(s.perclos for s in states if s.perclos is not None), 0.18)
                self.assertLess(max(s.perclos_long for s in states if s.perclos_long is not None), 0.10)
                self.assertEqual(of(events, EventType.DROWSY) + of(events, EventType.SEVERE_DROWSY), [])
                self.assertTrue(all(s.level == "ALERT" for s in states))

    def test_drowsy_then_recover_hysteresis(self):
        d = DmsConfig().drowsiness
        for fps in (30.0, 5.0):
            with self.subTest(fps=fps):
                stream = S.drowsy_then_recover(fps)
                _, states, events = run(stream, head_pitch=True)
                # the long PERCLOS reports from perclos_long_min_usable_s of usable time
                first_long = next(f.t for f, s in zip(stream, states) if s.perclos_long_valid)
                self.assertAlmostEqual(first_long, d.perclos_long_min_usable_s, delta=1.0)
                self.assertTrue(all(s.perclos_long is None for s in states if not s.perclos_long_valid))
                # PERCLOS path: DROWSY once the 180-s PERCLOS is valid (droops from 5 s -> <= 100 s)
                drowsy = of(events, EventType.DROWSY)
                self.assertTrue(drowsy and drowsy[0].t <= 100.0, [e.t for e in drowsy[:2]])
                self.assertEqual(of(events, EventType.SEVERE_DROWSY), [])
                # repeats only while the entry condition holds; nothing during the recovery hold
                for e in drowsy:
                    s = states[next(i for i, f in enumerate(stream) if f.t >= e.t - 1e-9)]
                    self.assertTrue(raw_drowsy(s), e.to_dict())
                t_raw_off = max(f.t for f, s in zip(stream, states) if raw_drowsy(s))
                self.assertLess(t_raw_off, 300.0)
                self.assertTrue(all(e.t <= t_raw_off for e in drowsy))
                rec = of(events, EventType.DROWSINESS_RECOVERED)
                self.assertEqual(len(rec), 1)
                self.assertEqual(rec[0].severity, Severity.INFO)
                self.assertGreaterEqual(rec[0].t - t_raw_off, d.level_recovery_s)
                s_rec = states[next(i for i, f in enumerate(stream) if f.t >= rec[0].t - 1e-9)]
                self.assertLess(s_rec.perclos_long, d.perclos_recover)
                self.assertTrue(all(s.level == "DROWSY" for f, s in zip(stream, states) if drowsy[0].t <= f.t < rec[0].t))
                self.assertEqual(states[-1].level, "ALERT")

    def test_severe_falls_one_step_at_a_time(self):
        d = DmsConfig().drowsiness
        for fps in (30.0, 5.0):
            with self.subTest(fps=fps):
                stream = S.drowsy_then_recover(fps, severe=True)
                _, states, events = run(stream, head_pitch=True)
                changes = [(f.t, s.level) for i, (f, s) in enumerate(zip(stream, states)) if i == 0 or s.level != states[i - 1].level]
                self.assertEqual([c[1] for c in changes], ["ALERT", "SEVERE", "DROWSY", "ALERT"], changes)
                t_severe_off = max(f.t for f, s in zip(stream, states) if raw_severe(s))
                self.assertGreaterEqual(changes[2][0] - t_severe_off, d.level_recovery_s)
                self.assertGreaterEqual(changes[3][0] - changes[2][0], d.level_recovery_s)   # one step, then a fresh wait
                self.assertTrue(all(e.t <= t_severe_off for e in of(events, EventType.SEVERE_DROWSY)))
                self.assertEqual(of(events, EventType.DROWSY), [])   # no new warning on the way down
                self.assertEqual(len(of(events, EventType.DROWSINESS_RECOVERED)), 1)

    def test_bucket_window_sum(self):
        w = BucketWindowSum(180.0, 1.0)
        self.assertEqual(len(w.keys), 181)   # bounded ring, whatever the frame rate
        dt = 1.0 / 30.0
        for k in range(int(400 / dt)):
            t = k * dt
            w.push(t, dt if t >= 300.0 else 0.0, dt)
        closed, usable = w.totals(400.0 - dt)
        self.assertAlmostEqual(usable, 180.0, delta=1.0)
        self.assertAlmostEqual(closed, 100.0, delta=0.1)
        self.assertEqual(w.totals(1000.0), (0.0, 0.0))   # everything expired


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
            prev_pitch = None   # the monitor passes the previous frame's head pitch deviation
            for f in feats:
                st = tracker.update(f.t, f, head_turn_deg(f, mode), head_pitch_dev=prev_pitch)
                prev_pitch = relative_angles(f.head_dir, mode)[1] if f.head_dir is not None else None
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
            self.assertEqual(counts[EventType.DROWSY], 0, line)   # awake drivers: every drowsiness warning is a false positive
        print("\n" + "\n".join(report))


if __name__ == "__main__":
    unittest.main()
