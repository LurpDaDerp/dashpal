"""The board's trip-log records, from the firmware's own writer (firmware/xiao_esp32s3_sense/main/trip_log.c) built on
the host over an in-memory storage stand-in (firmware/host/trip_log_host.c): the C engine (dms_core) runs a parity
stream and every event goes to trip_log_event exactly as main.cpp's finish_frame passes it; the engine's trip summary
goes to trip_log_summary.

Checks the fatigue records: a FATIGUE_DROWSY line in events.jsonl has its type, tier 2, audible true, clip true, the
times and the wall time (or -1 before a phone sent the time); FATIGUE_EARLY (40-59) is tier 1, audible false, no clip;
summary.json counts them under "events" and the Drowsy one under "audible"; a covered yawn is logged with detail
"covered" and value 0.5.  The clip file itself (clips.c, the camera's JPEGs) needs the board:
docs/FATIGUE_VERIFICATION.md."""

from __future__ import annotations

import ctypes
import json
import shutil
import subprocess
import unittest
from collections import Counter
from pathlib import Path

from dms.config import DmsConfig
from tests.test_c_core_parity import CEngine, Event, Summary   # (also puts tests/ on sys.path for parity_streams)

ROOT = Path(__file__).resolve().parents[1]
HOST = ROOT / "firmware/host"
BUILD = HOST / "build"
FW_MAIN = ROOT / "firmware/xiao_esp32s3_sense/main"
CORE = ROOT / "firmware/components/dms_core"
SOURCES = [FW_MAIN / "trip_log.c", HOST / "trip_log_host.c", CORE / "src/dms_config_gen.c"]
TRIP = "/data/dms/trip_0001"
UNIX0 = 1_760_000_000.0   # the wall time at engine t = 0 once a phone has sent the time


def build_library() -> Path:
    lib = BUILD / "libtrip_log_host.so"
    deps = SOURCES + [FW_MAIN / "trip_log.h", FW_MAIN / "storage.h", HOST / "shim/esp_heap_caps.h", CORE / "include/dms_core.h",
                      CORE / "include/dms_config_gen.h"]
    if lib.is_file() and lib.stat().st_mtime >= max(d.stat().st_mtime for d in deps):
        return lib
    cc = shutil.which("cc") or shutil.which("gcc")
    if not cc:
        raise unittest.SkipTest("no C compiler")
    BUILD.mkdir(parents=True, exist_ok=True)
    subprocess.run([cc, "-O2", "-std=c99", "-D_DEFAULT_SOURCE", "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared",
                    f"-I{HOST / 'shim'}", f"-I{FW_MAIN}", f"-I{CORE / 'include'}", *map(str, SOURCES), "-lm", "-o", str(lib)],
                   check=True)
    return lib


_STREAMS: dict | None = None


def stream(name: str):
    global _STREAMS
    if _STREAMS is None:
        from parity_streams import engine_streams
        _STREAMS = dict(engine_streams())
    return _STREAMS[name]


class TripLog(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        L = ctypes.CDLL(str(build_library()))
        L.trip_log_host_reset.argtypes = [ctypes.c_int]
        L.trip_log_host_log.argtypes = [ctypes.c_char_p]
        L.trip_log_host_log.restype = ctypes.c_char_p
        L.trip_log_host_file.argtypes = [ctypes.c_char_p]
        L.trip_log_host_file.restype = ctypes.c_char_p
        L.trip_log_open.argtypes = [ctypes.c_int, ctypes.c_double, ctypes.c_char_p]
        L.trip_log_event.argtypes = [ctypes.POINTER(Event), ctypes.c_double]
        L.trip_log_summary.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        cls.L = L
        cls.runs: dict[tuple[str, bool], tuple] = {}

    def run_stream(self, name: str, phone_time: bool = True) -> tuple[list[dict], dict, list[tuple]]:
        """(events.jsonl records, summary.json, the engine's events as (type, t, tier, audible, clip)) of one stream."""
        key = (name, phone_time)
        if key not in self.runs:
            s = stream(name)
            eng = CEngine(s.cfg or DmsConfig())
            L = self.L
            L.trip_log_host_reset(1)
            L.trip_log_open(0, 5.0, b'{"boot_id":"0x9e3779b9"}')
            engine = []
            for x in s.frames:
                out = eng.step(x)
                for i in range(out.n_events):   # main.cpp: trip_log_event(e, event_unix(e)) for every non-HIL event
                    e = out.events[i]
                    engine.append((e.type, e.t, e.tier, e.audible, e.clip))
                    L.trip_log_event(ctypes.byref(e), UNIX0 + e.t if phone_time else -1.0)
            L.trip_log_summary(ctypes.byref(eng.summary()), ctypes.byref(eng.cfg))
            lines = L.trip_log_host_log(b"events.jsonl").decode().splitlines()
            summary = json.loads(L.trip_log_host_file(f"{TRIP}/summary.json".encode()).decode())
            self.runs[key] = ([json.loads(x) for x in lines], summary, engine)
        return self.runs[key]

    def test_features_csv_has_every_input_column(self):
        """features.csv: the header is dms/features.py FIELDS and a row carries every one of them (replay_csv.py reads the
        columns by name), the pupils' place and the camera's placement included."""
        from dms.features import FIELDS, FrameInput
        from tests.test_c_core_parity import INPUT_SCALARS, INPUT_TAIL, Input
        L = self.L
        L.trip_log_frame.argtypes = [ctypes.POINTER(Input)]
        L.trip_log_host_reset(1)
        L.trip_log_open(1, 5.0, None)
        x = FrameInput(t=12.5, face=True, iris_x=0.031, iris_y=-0.0125, aim_place=0.4375, aim_limit=2.0, speed_kmh=48.0)
        inp = Input()
        inp.t, inp.face = x.t, 1
        for n in INPUT_SCALARS + INPUT_TAIL + ["speed_kmh", "yaw_rate_dps", "local_min"]:
            setattr(inp, n, getattr(x, n))
        inp.sig[:] = [float(v) for v in x.sig]
        L.trip_log_frame(ctypes.byref(inp))
        header, row = L.trip_log_host_log(b"features.csv").decode().splitlines()[:2]
        self.assertEqual(header.split(","), FIELDS)
        values = dict(zip(FIELDS, row.split(",")))
        self.assertEqual(len(row.split(",")), len(FIELDS))
        for name in ("iris_x", "iris_y", "aim_place", "aim_limit", "speed_kmh"):
            self.assertAlmostEqual(float(values[name]), getattr(x, name), places=4, msg=name)

    def test_drowsy_record(self):
        recs, _, engine = self.run_stream("drowsy_blinking_15fps")
        self.assertEqual(len(recs), len(engine))                                 # every engine event, one line each
        drowsy = [r for r in recs if r["type"] == "FATIGUE_DROWSY"]
        self.assertEqual(len(drowsy), 1)
        r = drowsy[0]
        self.assertEqual(sorted(r), ["audible", "clip", "detail", "t", "t_start", "tier", "type", "unix", "value"])
        self.assertEqual((r["tier"], r["audible"], r["clip"], r["detail"]), (2, True, True, ""))
        self.assertGreaterEqual(r["value"], 60.0)                                # the score
        t = next(e[1] for e in engine if e[0] == 6)
        self.assertAlmostEqual(r["t"], t, places=3)
        self.assertEqual(r["unix"], round(UNIX0 + t))

    def test_early_record_is_silent_and_has_no_clip(self):
        recs, _, _ = self.run_stream("drowsy_blinking_15fps")
        early = [r for r in recs if r["type"] == "FATIGUE_EARLY"]
        self.assertEqual(len(early), 1)
        self.assertEqual((early[0]["tier"], early[0]["audible"]), (1, False))
        self.assertNotIn("clip", early[0])
        self.assertTrue(40.0 <= early[0]["value"] < 60.0)
        self.assertLess(early[0]["t"], next(r["t"] for r in recs if r["type"] == "FATIGUE_DROWSY"))

    def test_summary_counts(self):
        recs, summary, _ = self.run_stream("drowsy_blinking_15fps")
        self.assertEqual(summary["events"]["FATIGUE_DROWSY"], 1)
        self.assertEqual(summary["audible"]["FATIGUE_DROWSY"], 1)
        self.assertEqual(summary["events"]["FATIGUE_EARLY"], 1)
        self.assertNotIn("FATIGUE_EARLY", summary["audible"])
        self.assertEqual(summary["events"], dict(Counter(r["type"] for r in recs)))           # = events.jsonl
        self.assertEqual(summary["audible"], dict(Counter(r["type"] for r in recs if r["audible"])))

    def test_unix_before_the_phone_time(self):
        recs, _, _ = self.run_stream("drowsy_blinking_15fps", phone_time=False)
        self.assertEqual({r["unix"] for r in recs}, {-1})

    def test_severe_record(self):
        recs, summary, _ = self.run_stream("repeat_microsleep")
        sev = [r for r in recs if r["type"] == "FATIGUE_SEVERE"]
        self.assertEqual([(r["tier"], r["audible"], r["clip"]) for r in sev], [(2, True, True)])
        self.assertEqual((summary["events"]["FATIGUE_SEVERE"], summary["audible"]["FATIGUE_SEVERE"]), (1, 1))

    def test_covered_yawn_record(self):
        recs, summary, _ = self.run_stream("covered_yawn")
        y = [r for r in recs if r["type"] == "YAWN"]
        self.assertEqual([(r["value"], r["detail"], r["tier"], r["audible"]) for r in y], [(0.5, "covered", 0, False)])
        self.assertNotIn("clip", y[0])
        self.assertEqual(summary["events"]["YAWN"], 1)

    def test_trip_json_and_unmounted(self):
        self.run_stream("covered_yawn")
        self.assertEqual(self.L.trip_log_host_file(f"{TRIP}/trip.json".encode()), b'{"boot_id":"0x9e3779b9"}')
        L = self.L
        L.trip_log_host_reset(0)                                                 # no flash file system: nothing, no crash
        L.trip_log_open(0, 5.0, b"{}")
        e = Event(type=6, t=1.0, t_start=1.0, value=65.0, detail=b"", tier=2, audible=1, clip=1)
        L.trip_log_event(ctypes.byref(e), -1.0)
        L.trip_log_summary(ctypes.byref(Summary()), ctypes.byref(CEngine(DmsConfig()).cfg))
        self.assertEqual(L.trip_log_host_log(b"events.jsonl"), b"")
        self.assertIsNone(L.trip_log_host_file(f"{TRIP}/summary.json".encode()))


if __name__ == "__main__":
    unittest.main()
