"""End to end on the host: the XIAO app (main.cpp with the dms_engine wrapper, the vision-board link, the Bluetooth link
cores; firmware/host/xiao_sim) fed by a dp_link FRAME stream, with the Python phone of tests/dp_phone.py on the other end.
The phone must receive exactly the EVENT, ALERT and STATUS sequence that dms (the Python reference) gives for the same
engine calls (tests/xiao_sim_harness.py). Recorded drives: the T4 replay streams (LBW tune drives); a synthetic drive
reaches the critical, no-face and button paths. Skipped without the cryptography package or the mbedTLS tree."""
from __future__ import annotations

import collections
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
        self.assertEqual(H.got_alerts(sim), H.expected_alerts(calls, outs))              # ALERTs: sound, tier, level, mode
        names = collections.Counter(n for n, f in sim.rx_frames)
        self.assertEqual(names["ALERT_FALLBACK"], 0)                                     # every ALERT acknowledged in time
        stops = []
        H.expected_alerts(calls, outs, stops)
        self.assertEqual(H.got_stops(sim), stops)                                       # ALERT_STOPs and their reasons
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
        for ev in (20, 3, 12, 0, 1, 28, 5, 22):   # CALIBRATED, LONG_GLANCE, GLANCE, MICROSLEEP, SLEEP, NUISANCE_TAG, FACE_LOST, CALIBRATION_RESET
            self.assertIn(ev, ids)
        alerts = H.got_alerts(sim)
        self.assertIn((1, 2, 0, 1), alerts)       # glance warning on the phone
        self.assertIn((3, 3, 1, 1), alerts)       # critical, second step
        self.assertIn((6, 2, 0, 1), alerts)       # no-face sound, phone only, the car moving
        self.assertEqual([c.kind for c in calls if c.kind in "rg"], ["g", "r"])   # button: tag, then recalibrate
        self.assertTrue(any(f["flags"] & H.SF_LIVE for n, f in sim.rx_frames if n == "STATUS"))   # blinks give LIVE
        # the buzzer never plays an alert the phone acknowledged (ble_sim's PLAY cont lines = what the buzzer plays)
        self.assertFalse([ln for ln in sim.lines if ln.startswith("PLAY cont")])
        js = "\n".join(ln[3:] for ln in sim.trip if ln.startswith("JS "))
        self.assertIn('"nuisance_tags": {"SLEEP": 1}', js)

    def test_device_arithmetic_build(self):
        self.check(H.synth_drive(), binary="xiao_sim_fast")


if __name__ == "__main__":
    unittest.main()
