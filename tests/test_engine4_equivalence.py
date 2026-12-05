"""dms equivalence with the reference runtime: with every DashPal adaptation switched to the reference's values
(dms.config.reference_mode), the engine reproduces the reference DriverMonitor frame by frame on recorded tune streams
(alert state, urgency, calibrated, off-road, validity level, degraded, eye-closure state, gaze and head deviations within
1e-4 deg, glance_s, vats_s and PERCLOS over 60 s and 180 s within 1e-9, and every runtime / decision / drowsiness / alert
event with its time and onset within 1e-6 s).

The streams are made by tools/engine_streams.py (it runs the reference's own inputs() and DriverMonitor read-only in a
separate process) into build_engine/streams/. Without them the test is skipped. By default a subset runs (every 4th LBW
drive, the first 6 units of each 100-Driver stem); DMS4_EQUIV_FULL=1 runs every stream (tools/engine_replay.py --equivalence
does the same and prints the totals).
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dms import config as C  # noqa: E402
from dms import streams as S  # noqa: E402

FULL = os.environ.get("DMS4_EQUIV_FULL") == "1"


def files():
    return sorted(S.STREAMS.glob("lbw_tune.npz")) + sorted(S.STREAMS.glob("d100_tune_*.npz"))


@unittest.skipUnless(files(), "no recorded streams: run tools/engine_streams.py --set lbw / --set d100 first")
class Equivalence(unittest.TestCase):
    def test_reference_mode_reproduces_reference(self):
        cfg = C.reference_mode()
        tot = dict(frames=0, streams=0)
        for p in files():
            d = S.load(p)
            sls = S.stream_slices(d)
            ref = S.ref_events_by_frame(d)
            ids = sorted(sls)
            if not FULL:
                ids = ids[::4] if p.name.startswith("lbw") else ids[:6]
            units = {u[0]: u[2] for u in d["meta"].get("units", [])}
            for sid in ids:
                su = units[sid]["startup_s"] if sid in units else None
                outs = S.run_stream(d, sls[sid], cfg, startup_s=su)
                r = S.compare(d, sls[sid], outs, ref)
                with self.subTest(file=p.name, stream=sid):
                    bad = {k: v for k, v in r.items() if k not in ("frames", "first", "max_dev_diff_deg", "max_timer_diff") and v}
                    self.assertEqual(bad, {}, f"first mismatch: {r['first']}")
                tot["frames"] += r["frames"]
                tot["streams"] += 1
        self.assertGreater(tot["frames"], 10000)

    def test_streams_record_image_size_and_timers(self):
        for p in files():
            d = S.load(p)
            for k in ("w", "h", "ref_glance_s", "ref_vats_s", "ref_perclos60", "ref_perclos180"):
                self.assertIn(k, d, f"{p.name}: {k} missing (rebuild with tools/engine_streams.py)")
            face = d["kind"] == 1
            self.assertTrue(np.isfinite(d["w"][face]).all())

    def test_inputs_check_recorded(self):
        for p in files():
            m = S.load(p)["meta"]
            self.assertEqual(m["roles"], ["tune"])
            self.assertLessEqual(m["inputs_check"]["max_abs_diff_unit_vector"], 1e-6)


if __name__ == "__main__":
    unittest.main()
