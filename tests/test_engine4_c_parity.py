"""Parity of the C engine (firmware/components/dms_engine/) with the Python reference dms, through a host build driven from
Python with ctypes (tests/dms_engine_c.py).

- The configuration: the generated C struct is up to date with dms/config_default.json and its default instance is byte for
  byte what the Python encoder builds from the JSON; the engine refuses configurations it cannot hold.
- Building blocks: the blurred-histogram peak and CPython's hypot against the Python originals.
- Timer edges through the whole engine (glance tiers, speed gate, microsleep / sleep / unresponsive, VATS) with both engines
  side by side.
- Recorded tune streams (tools/engine_replay.py's product streams in build_engine/streams/): every output field on every
  frame, product configuration with speed unknown and with a synthetic phone context, and the reference configuration.
  By default a subset (every 4th LBW drive, the first 6 units per 100-Driver file); DMS4_C_PARITY_FULL=1 runs every stream
  (tools/engine_c_parity.py does the same with totals in build_engine/replay/c_parity_<variant>.json).

Tolerances (tests/dms_engine_c.py): integers, states, flags and events exact (event times within 1e-9 s, values within 1e-6),
timers and PERCLOS within 1e-9, deviations within 1e-6 deg. The strict build is DMS_ENGINE_NP_ROUNDING=1, which uses
numpy's OpenBLAS product order on this host; see README.md for the device arithmetic.
"""
from __future__ import annotations

import ctypes
import math
import os
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "tools"))

import dms_engine_c as DC  # noqa: E402
from engine4_synth import Driver, Seg, calibrated_driver  # noqa: E402

from dms import config as C  # noqa: E402
from dms import streams as S  # noqa: E402
from dms.calibration import _Hist  # noqa: E402
from dms.frame import Context  # noqa: E402
from dms.geometry import FWD  # noqa: E402

FULL = os.environ.get("DMS4_C_PARITY_FULL") == "1"
PY = str(ROOT / ".venv" / "bin" / "python")


class Config(unittest.TestCase):
    def test_generated_files_up_to_date(self):
        r = subprocess.run([PY, str(ROOT / "tools" / "gen_dms_engine_config.py"), "--check"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_default_struct_is_the_json(self):
        L = DC.lib()
        cls = DC.GEN.ctypes_config()
        c_default = cls.in_dll(L, "dms_config_default")
        py = DC.GEN.encode(C.load())
        self.assertEqual(bytes(c_default), bytes(py))

    def test_every_key_reaches_the_struct(self):
        cfg = C.load()
        n = sum(len(f) for _, f in DC.GEN.layout())
        self.assertEqual(n, sum(len(cfg[s]) for s in C.SECTIONS))

    def test_refuses_what_it_cannot_hold(self):
        cfg = C.load()
        cfg["runtime"]["window_s"] = 900.0          # the runtime buffers hold 300 s of samples
        with self.assertRaises(ValueError):
            DC.CEngine(cfg)
        cfg = C.load()
        cfg["calibration"]["refine"] = "mean"
        with self.assertRaises(ValueError):
            DC.GEN.encode(cfg)

    def test_reference_mode_is_accepted(self):
        DC.CEngine(C.reference_mode())


class BuildingBlocks(unittest.TestCase):
    def test_histogram_peak(self):
        L = DC.lib()
        L.dms_test_hist_peak.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
        eng = DC.CEngine()
        cfg = C.load()["calibration"]
        rng = np.random.default_rng(7)
        for trial in range(200):
            h = _Hist(cfg, 120.0, FWD)
            for _ in range(int(rng.integers(1, 40))):
                i, j = rng.integers(0, 120, 2) if trial % 5 == 0 else rng.integers(45, 75, 2)
                h.c[i, j] += rng.uniform(0.05, 1.0)
            if trial % 7 == 0:          # two equal humps: a near tie
                h.c[:] = 0
                h.c[50, 50] = h.c[50, 70] = 1.0
            arr = np.ascontiguousarray(h.c)
            pi, pj = ctypes.c_int(), ctypes.c_int()
            L.dms_test_hist_peak(eng.buf, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), ctypes.byref(pi), ctypes.byref(pj))
            self.assertEqual((pi.value, pj.value), h.peak(), f"trial {trial}")

    def test_cpython_hypot(self):
        L = DC.lib()
        L.dms_test_py_hypot.restype = ctypes.c_double
        L.dms_test_py_hypot.argtypes = [ctypes.c_double, ctypes.c_double]
        rng = np.random.default_rng(3)
        xs = rng.normal(size=20000) * 10 ** rng.uniform(-6, 3, 20000)
        ys = rng.normal(size=20000) * 10 ** rng.uniform(-6, 3, 20000)
        self.assertTrue(all(L.dms_test_py_hypot(a, b) == math.hypot(a, b) for a, b in zip(xs, ys)))


def dual_run(stream, cfg=None, calls=None):
    eng = DC.DualEngine(cfg)
    outs = []
    for k, (fr, ctx) in enumerate(stream):
        outs.append(eng.step(fr, ctx))
        if calls and k in calls:
            calls[k](eng, fr)
    return eng, outs


class TimerEdges(unittest.TestCase):
    """Edges the component tests check, here through the whole pipeline in both engines (10 fps so the edges fall on frames)."""

    def _check(self, eng):
        self.assertEqual(eng.mismatches[:3], [])
        self.assertEqual(eng.c.overflows, 0)

    def test_glance_tiers(self):
        for speed, dur in ((60.0, 3.0), (60.0, 2.9), (30.0, 4.0), (30.0, 3.9), (math.nan, 3.5), (math.nan, 3.4), (50.0, 3.0), (19.0, 6.0)):
            with self.subTest(speed=speed, dur=dur):
                d = calibrated_driver(segs=[Seg(3, speed_kmh=speed), Seg(dur, yaw=40, blinks=False, speed_kmh=speed), Seg(3, speed_kmh=speed)],
                                      speed_kmh=speed, fps=10.0, noise_deg=0.0)
                eng, outs = dual_run(d.frames())
                self._check(eng)

    def test_speed_gate_hysteresis(self):
        segs = [Seg(2, speed_kmh=25.0), Seg(1.9, speed_kmh=14.0), Seg(2.0, speed_kmh=14.0, yaw=40), Seg(2, speed_kmh=12.0),
                Seg(5.0, yaw=40, speed_kmh=16.0), Seg(2, speed_kmh=22.0), Seg(5.0, yaw=40, speed_kmh=22.0), Seg(3, speed_kmh=22.0)]
        d = calibrated_driver(segs=segs, speed_kmh=25.0, fps=10.0, phone_live=1.0)
        eng, _ = dual_run(d.frames())
        self._check(eng)

    def test_face_out_of_view_and_the_aim_watch(self):
        # no FACE_LOST or no-face sound in either engine; the aim watch's 'no_face' part (face lost while a live phone reports
        # the car moving, the speed gate open, the engine ready) with its edges: a stop, a closed speed gate, the phone gone,
        # speed unknown, a warning when the face leaves, and the face back
        mv = dict(speed_kmh=40.0, phone_live=1.0)
        cases = {
            "moving": [Seg(3, **mv), Seg(6.0, yaw=40, **mv), Seg(125, face=False, **mv), Seg(5, **mv)],
            "edges": [Seg(3, **mv), Seg(30, face=False, **mv), Seg(4, face=False, speed_kmh=5.0, phone_live=1.0),
                      Seg(10, face=False, **mv), Seg(5, face=False, speed_kmh=12.0, phone_live=1.0), Seg(20, face=False, **mv),
                      Seg(5, face=False, speed_kmh=40.0, phone_live=0.0), Seg(8, face=False), Seg(80, face=False, **mv), Seg(3, **mv)],
        }
        for name, segs in cases.items():
            with self.subTest(name):
                d = calibrated_driver(segs=segs, fps=10.0, **mv)
                eng, outs = dual_run(d.frames())
                self._check(eng)
                self.assertFalse(any(e.type == "FACE_LOST" for o in outs for e in o.events))
                self.assertFalse(any(o.sound == 4 for o in outs))
                self.assertEqual(sum(e.type == "CAMERA_AIM" and e.detail == "no_face" for o in outs for e in o.events), 1)
        d = Driver(fps=10.0, segs=[Seg(5, **mv), Seg(130, face=False, **mv)])      # never calibrated: not bad placement
        eng, outs = dual_run(d.frames())
        self._check(eng)
        self.assertFalse(any(e.type == "CAMERA_AIM" for o in outs for e in o.events))

    def test_closure_timers(self):
        for closed in (1.4, 1.5, 2.9, 3.0, 5.9, 6.0, 8.0):
            with self.subTest(closed=closed):
                d = calibrated_driver(segs=[Seg(3), Seg(closed, closed=True), Seg(3)], fps=10.0)
                eng, _ = dual_run(d.frames())
                self._check(eng)

    def test_vats_and_blips(self):
        segs = []
        for _ in range(5):
            segs += [Seg(2.5, yaw=40, blinks=False), Seg(0.2), Seg(0.6, yaw=40), Seg(1.5)]
        segs += [Seg(3)]
        d = calibrated_driver(segs=segs, fps=10.0)
        eng, _ = dual_run(d.frames())
        self._check(eng)

    def test_calls_between_frames(self):
        # recalibration, nuisance tag, ticks before and after a stall, a pause, dropped frames, no-data slots
        d = calibrated_driver(segs=[Seg(5), Seg(4.0, yaw=40), Seg(2), Seg(2.0, closed=True), Seg(40), Seg(3, face=False), Seg(10)])
        st = d.frames()
        calls = {
            650: lambda e, fr: e.tag_last_alert(fr.t + 0.01),
            700: lambda e, fr: [e.tick(fr.t + 0.03), e.tick(fr.t + 0.05, Context(paused=True))],
            760: lambda e, fr: e.step(fr),                                    # same time again: dropped
            800: lambda e, fr: [e.tick(fr.t + 0.5), e.tick(fr.t + 1.2), e.tick(fr.t + 1.25, Context(link_up=False))],
            900: lambda e, fr: e.force_recalibration(fr.t + 0.01),
            1000: lambda e, fr: e.no_data(fr.t + 0.02),
        }
        eng, outs = dual_run(st, calls=calls)
        self._check(eng)
        self.assertGreater(eng.frames, len(st))

    def test_many_calls_between_frames(self):
        # 12 recalibrations and 10 tags between two frames: dms keeps every queued event; the C queue holds 16 per step
        d = calibrated_driver(segs=[Seg(5), Seg(4.0, yaw=40), Seg(10)])
        calls = {
            300: lambda e, fr: [e.force_recalibration(fr.t + 1e-3 * (j + 1)) for j in range(12)],
            500: lambda e, fr: [e.tag_last_alert(fr.t + 1e-3 * (j + 1)) for j in range(10)],
        }
        eng, _ = dual_run(d.frames(), calls=calls)
        self._check(eng)

    def test_events_beyond_the_queue_are_counted(self):
        ce = DC.CEngine()
        st = calibrated_driver(segs=[Seg(5)]).frames()
        for fr, ctx in st[:30]:
            ce.step(DC.f32_frame(fr), ctx)
        for j in range(20):
            ce.force_recalibration(st[29][0].t + 1e-3 * (j + 1))
        o = ce.step(DC.f32_frame(st[30][0]), st[30][1])
        self.assertEqual(sum(e.type == "CALIBRATION_RESET" for e in o.events), 16)
        self.assertEqual(o.events_lost, 4)
        self.assertEqual(ce.events_lost, 4)
        o = ce.step(DC.f32_frame(st[31][0]), st[31][1])
        self.assertEqual(o.events_lost, 0)
        self.assertEqual(ce.events_lost, 4)

    def test_frames_above_the_rate_bound_are_counted(self):
        # the rings are sized for DMS_MAX_FPS = 30; faster input drops the oldest ring entries (the 180 s PERCLOS window then
        # spans less) and dms_engine_overflows() counts it, so the glue can report it
        slow, fast = DC.CEngine(), DC.CEngine()
        for eng, fps in ((slow, 30.0), (fast, 60.0)):
            for fr, ctx in calibrated_driver(segs=[Seg(200)], fps=fps).frames():
                eng.step(DC.f32_frame(fr), ctx)
        self.assertEqual(slow.overflows, 0)
        self.assertGreater(fast.overflows, 0)

    def test_snapshot_copy_continues_identically(self):
        d = calibrated_driver(segs=[Seg(10), Seg(5.0, yaw=40), Seg(10)])
        st = d.frames()
        a = DC.CEngine()
        for fr, ctx in st[:700]:
            a.step(fr, ctx)
        b = a.copy()
        oa = [a.step(fr, ctx) for fr, ctx in st[700:]]
        ob = [b.step(fr, ctx) for fr, ctx in st[700:]]
        self.assertEqual([(e.type, e.t) for o in oa for e in o.events], [(e.type, e.t) for o in ob for e in o.events])

    def test_head_only_fallback(self):
        from test_engine4_headfallback import DARK, sunglasses
        st = sunglasses([Seg(45, eyes_ok=DARK), Seg(8, yaw=60, head_yaw=60.0, eyes_ok=DARK), Seg(40), Seg(5.0, yaw=40, blinks=False), Seg(5)])
        eng, outs = dual_run(st)
        self._check(eng)
        self.assertIn("head_only", [e.detail for o in outs for e in o.events if e.type == "CALIBRATED"])


def stream_files():
    return sorted(S.STREAMS.glob("lbw_tune.npz")) + sorted(S.STREAMS.glob("d100_tune_*.npz"))


@unittest.skipUnless(stream_files(), "no recorded streams: run tools/engine_streams.py --set lbw / --set d100 first")
class RecordedStreams(unittest.TestCase):
    def _run(self, run):
        import engine_c_parity as P
        DC.lib()
        cfg = P.run_cfg(run)
        tot = 0
        for p in stream_files():
            d = S.load(p)
            sls = S.stream_slices(d)
            units = {u[0]: u[2] for u in d["meta"].get("units", [])}
            ids = sorted(sls)
            if not FULL:
                ids = ids[::4] if p.name.startswith("lbw") else ids[:6]
            for sid in ids:
                res = P.compare_stream(d, sls[sid], cfg, units[sid]["startup_s"] if sid in units else None, run, DC.DEFAULT_VARIANT)
                with self.subTest(file=p.name, stream=sid):
                    self.assertEqual(res["mismatched_frames"], 0, f"first: {res['first'][:1]}")
                    self.assertEqual(res["overflows"], 0)
                tot += res["frames"]
        self.assertGreater(tot, 10000)

    def test_product_speed_unknown(self):
        self._run("product")

    def test_product_with_phone_context(self):
        self._run("speed")

    def test_reference_mode(self):
        self._run("reference")


STATE_FIELDS = ("offroad", "zone", "category", "level", "quality", "alert", "urgency", "degraded", "sound", "chime", "critical_level",
                "status", "calibrated", "eyes_closed", "closed", "head_only_mode", "aim_state")
EVENT_IDENTITY = ("events", "event", "events_lost")


@unittest.skipUnless(stream_files(), "no recorded streams: run tools/engine_streams.py --set lbw / --set d100 first")
class RecordedStreamsDeviceArithmetic(unittest.TestCase):
    """The arithmetic that ships: the ESP-IDF build (fast: float32 centre loops) and the device arithmetic in double (plain),
    against dms on the recorded product streams. They cannot match bit for bit (rounding differs from numpy's), so the
    bounds are written out:
    - events: on every stream the same events in the same order, with the same type, detail, tier and audible flag, none
      lost; each on the same frame as in dms or (an event shift, below) one frame away: a centre that differs by
      rounding moves a deviation, and with it a channel's limit, a little, so a glance integrator that reaches 1 within a
      frame of dms may cross on the neighbouring frame (measured: one LONG_GLANCE of 100-Driver Day_Cam3 unit 8 one 0.133 s
      frame early in the float32 build, through the head centre's float32 median and the 20 deg head up boundary);
    - event shifts: at most 2 in 1000 events one frame away from dms (each shows as two frame-level 'events' mismatches);
    - event times and values: at most 1 in 1000 of the events on the same frame may differ in t, t_start or value beyond 1e-9 s;
    - states (off-road, zone, alert, sound, STATUS, ...): at most 1 in 10,000 frames may differ;
    - timers: glance_s and vats_s within 2.0 s (the measured worst is 1.67 s, in the young-centre frames of 3 s-prefix
      100-Driver units, where the first calibration sample sits on a histogram bin corner: docs/rewrite/tracks/T7.md);
    - no ring overflow.
    Deviations and the centre are not bounded here: in the young-centre frames they differ by up to 45 deg (T7.md)."""

    def _run(self, variant):
        import engine_c_parity as P
        DC.lib(variant)
        cfg = P.run_cfg("product")
        frames = events = shifted = 0
        counts, stats, overflows = {}, {}, 0
        for p in stream_files():
            d = S.load(p)
            sls = S.stream_slices(d)
            units = {u[0]: u[2] for u in d["meta"].get("units", [])}
            ids = sorted(sls)
            if not FULL:
                ids = ids[::4] if p.name.startswith("lbw") else ids[:6]
            for sid in ids:
                res = P.compare_stream(d, sls[sid], cfg, units[sid]["startup_s"] if sid in units else None, "product", variant)
                frames += res["frames"]
                events += res["events"]
                with self.subTest(file=p.name, stream=sid):
                    self.assertEqual([e[:4] for e in res["ev_py"]], [e[:4] for e in res["ev_c"]], f"{variant}: event sequence")
                    gaps = [abs(a[4] - b[4]) for a, b in zip(res["ev_py"], res["ev_c"])]
                    self.assertLessEqual(max(gaps, default=0.0), 0.2 + 1e-6, f"{variant}: event shifted more than one frame")
                    shifted += sum(1 for g in gaps if g > 1e-9)
                overflows = max(overflows, res["overflows"])
                for k, v in res["field_counts"].items():
                    counts[k] = counts.get(k, 0) + v
                for k, v in res["stats"].items():
                    stats[k] = max(stats.get(k, 0.0), v)
        self.assertGreater(frames, 10000)
        for k in EVENT_IDENTITY:
            self.assertLessEqual(counts.get(k, 0), 2 * shifted, f"{variant}: {k} mismatches {counts}")
        self.assertLessEqual(shifted, 2 * events / 1000, f"{variant}: {shifted} events shifted by a frame of {events}")
        self.assertLessEqual(counts.get("event times", 0) + counts.get("event record", 0), events / 1000, f"{variant}: {counts}")
        state = max((counts.get(k, 0) for k in STATE_FIELDS), default=0)
        self.assertLessEqual(state, frames / 10000, f"{variant}: {counts}")
        self.assertLessEqual(stats.get("max_glance_s", 0.0), 2.0, f"{variant}: {stats}")
        self.assertLessEqual(stats.get("max_vats_s", 0.0), 2.0, f"{variant}: {stats}")
        self.assertEqual(overflows, 0)
        return counts, stats

    def test_esp_idf_build(self):
        self._run("fast")

    def test_device_arithmetic_in_double(self):
        self._run("plain")


if __name__ == "__main__":
    unittest.main()
