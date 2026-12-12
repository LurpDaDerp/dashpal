"""End to end on the host: the XIAO app (main.cpp with the dms_engine wrapper, the vision-board link, the Bluetooth link
cores; firmware/host/xiao_sim) fed by a dp_link FRAME stream, with the Python phone of tests/dp_phone.py on the other end.
The phone must receive exactly the EVENT and STATUS sequence that dms (the Python reference) gives for the same engine
calls, and no ALERT frame; the buzzer must play the alerts dms gives (tests/xiao_sim_harness.py). Recorded drives: the T4 replay streams (LBW tune drives); a synthetic drive
reaches the critical, face-out-of-view (silent) and button paths; another the re-aim flag with its STATUS aim_level. Skipped without the cryptography package or the mbedTLS tree."""
from __future__ import annotations

import collections
import json
import unittest

from tests import xiao_sim_harness as H

DRIVES = (1, 3, 41)   # LBW tune drives with a critical (1), a quiet drive (3), the most events (41); all 47: tools/xiao_sim_replay.py


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if H.dp is None:
            raise unittest.SkipTest("the cryptography package is not installed")
        H.build()

    def run_drive(self, drive, binary="xiao_sim"):
        sim = H.XSim(binary)
        try:
            sim.run(drive)
        finally:
            sim.close()
        calls = H.parse_trace(sim.lines)
        outs = H.run_dms(calls, drive.frames)
        return sim, calls, outs

    def check(self, drive, binary="xiao_sim"):
        sim, calls, outs = self.run_drive(drive, binary)
        exact = binary == "xiao_sim"
        self.assertEqual(sum(c.kind == "f" for c in calls), len(drive.frames))           # every FRAME reached the engine
        self.assertEqual(H.input_mismatches(calls, drive)[:5], [])                       # times, speed, phone_live, hello: from the stream and the phone
        self.assertEqual(H.compare_calls(calls, outs, exact=exact), [])                  # the engine and its wrapper = dms
        exp, got = H.expected_events(calls, outs), H.got_events(sim)
        if exact:
            self.assertEqual(got, exp)                                                   # EVENT records, byte for byte
        else:
            self.assertEqual([e[:3] for e in got], [e[:3] for e in exp])
        seqs = [f["seq"] for n, f in sim.rx_frames if n == "EVENT"]
        self.assertEqual(sorted(set(seqs)), list(range(len(set(seqs)))))                # no event lost on the link (seq from 0)
        self.assertEqual(H.got_buzzer(sim), H.expected_buzzer(calls, outs))              # every alert and chime on the buzzer
        names = collections.Counter(n for n, f in sim.rx_frames)
        self.assertEqual((names["ALERT"], names["ALERT_STOP"], names["ALERT_FALLBACK"]), (0, 0, 0))   # nothing to the phone
        self.assertEqual(H.status_mismatches(sim, calls, outs, drive), [])               # STATUS state, calibrated, LIVE
        jl = [ln for ln in sim.trip if ln.startswith("JL ")]
        self.assertEqual(len(jl), len(exp))                                              # events.jsonl: every event
        return sim, calls, outs


class RecordedDrives(Base):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        from dms import streams as S
        cls.d = S.load(S.STREAMS / "lbw_tune.npz")
        cls.sl = S.stream_slices(cls.d)

    def test_parity_build_matches_dms(self):
        total = collections.Counter()
        for sid in DRIVES:
            with self.subTest(drive=sid):
                sim, calls, outs = self.check(H.lbw_drive(self.d, self.sl, sid))
                total.update(e[0] for e in H.got_events(sim))
        self.assertTrue({3, 12, 20} <= set(total), total)                                # LONG_GLANCE, GLANCE, CALIBRATED seen

    def test_device_arithmetic_build(self):
        for sid in DRIVES:
            with self.subTest(drive=sid):
                self.check(H.lbw_drive(self.d, self.sl, sid), binary="xiao_sim_fast")


class SyntheticDrive(Base):
    def test_every_alert_path(self):
        sim, calls, outs = self.check(H.synth_drive())
        ids = [e[0] for e in H.got_events(sim)]
        for ev in (20, 3, 12, 0, 1, 28, 22):   # CALIBRATED, LONG_GLANCE, GLANCE, MICROSLEEP, SLEEP, NUISANCE_TAG, CALIBRATION_RESET
            self.assertIn(ev, ids)
        self.assertNotIn(5, ids)                  # 9 s out of view at speed: no FACE_LOST (id 5 reserved)
        played = H.got_buzzer(sim)
        self.assertIn(("cont", 1), played)        # glance warning on the buzzer, the phone connected and able to play
        self.assertIn(("cont", 3), played)        # critical
        self.assertNotIn(("cont", 6), played)     # no no-face sound (code 6 reserved)
        self.assertEqual([c.kind for c in calls if c.kind in "rg"], ["g", "r"])   # button: tag, then recalibrate
        self.assertTrue(any(f["flags"] & H.SF_LIVE for n, f in sim.rx_frames if n == "STATUS"))   # blinks give LIVE
        js = "\n".join(ln[3:] for ln in sim.trip if ln.startswith("JS "))
        self.assertIn('"nuisance_tags": {"SLEEP": 1}', js)

    def test_device_arithmetic_build(self):
        self.check(H.synth_drive(), binary="xiao_sim_fast")


class ReaimLevel(Base):
    def test_status_aim_level_reaches_the_phone(self):
        """The aim watch's severity end to end: the engine's aim_level (the ENG trace equal to dms's, call by call), kept
        with the re-aim flag and sent in STATUS: 0 while the flag is clear, 1 (slight) from the raise on a gray clip, 3 (off)
        once the face has been mostly out of the frame long enough; never a STATUS with the flag set and level 0."""
        sim, calls, outs = self.check(H.reaim_drive())
        self.assertEqual([e[0] for e in H.got_events(sim) if e[0] == 32], [32])            # one CAMERA_AIM
        st = [f for n, f in sim.rx_frames if n == "STATUS"]
        self.assertTrue(st)
        for f in st:
            self.assertEqual(f["aim_level"] != 0, bool(f["flags"] & H.SF_REAIM), f)
        levels = [f["aim_level"] for f in st if f["flags"] & H.SF_REAIM]
        self.assertEqual(levels[0], 1)
        self.assertEqual(levels[-1], 3)
        self.assertEqual(sorted(set(levels)), [1, 3])
        self.assertEqual(levels, sorted(levels))
        # the engine's level as dms gives it, on the frame the phone's level changed
        t_red = next(c.t for c in calls if c.aim_level == 3)
        self.assertEqual(next(o.t for o in outs if o is not None and o.aim_level == 3), t_red)
        js = [json.loads(ln)["status"] for ln in sim.lines if ln.startswith('{"status"')]
        self.assertEqual([(s["reaim"], s["aim_level"]) for s in js], [(1, 3)])          # the console's status line


if __name__ == "__main__":
    unittest.main()
