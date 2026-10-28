"""Parity of the C decision engine (firmware/components/dms_core/src/dms_core_*.c) with the Python
reference dms/engine.py: identical FrameInput streams through both, compared frame by frame.

Streams (tests/parity_streams.py): every scenario of tests/test_engine.py with its config
(sensitivity low, RHD, shadow mode, the shoulder-check override), posture changes and
re-anchoring, within-trip zone learning (end_trip), force_recalibration / tag_last_alert calls, low-frame-rate resamplings (5, 2, 0.2 fps), seeded
fuzz streams, and Look Both Ways sessions (12 by default, all 75 with DMS_PARITY_FULL=1).

Exact: every int / enum / flag of the output, the events (count, order, type, detail, tier,
audible, clip, t, t_start), the trip-summary counts; doubles within 1e-9 relative (NaN == NaN).
"""

from __future__ import annotations

import ctypes
import glob
import math
import os
import shutil
import subprocess
import sys
import time
import unittest
from dataclasses import fields
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from dms.alerts import EventType  # noqa: E402
from dms.calibration import SOURCES, STATUSES  # noqa: E402
from dms.config import CATEGORIES, DRAIN_GROUPS, SECTIONS, SHAPES, DmsConfig  # noqa: E402
from dms.engine import DmsCore  # noqa: E402
from dms.face_geometry import SIGNATURE_LEN  # noqa: E402
from dms.fatigue import LEVELS  # noqa: E402

CORE = ROOT / "firmware/components/dms_core"
HOST = ROOT / "firmware/host"
BUILD = HOST / "build"
LBW_FOCAL = 1.1614
REL_TOL = 1e-9

EVENT_TYPES = list(EventType)
N_EV = len(EVENT_TYPES)
MAX_EVENTS, MAX_ZONES = 16, 15
QUALITIES = ("TRACKING", "HEAD_ONLY", "LOST")
MODES = ("VALID", "HEAD", "LOOK_BACK", "NONE")
ENUMS = {"vehicle.driver_side", "vehicle.sensitivity", "vehicle.units", "front_end.extraction"}


# ------------------------------------------------------------------ build
def _find_cmake() -> str | None:
    found = shutil.which("cmake")
    if found:
        return found
    candidates = sorted(glob.glob(str(Path.home() / ".espressif/tools/cmake/*/bin/cmake")))
    return candidates[-1] if candidates else None


def build_library() -> Path:
    lib = BUILD / "libdms_core.so"
    sources = [*(CORE / "src").glob("*.[ch]"), *(CORE / "include").glob("*.h")]
    if lib.is_file() and lib.stat().st_mtime >= max(s.stat().st_mtime for s in sources):
        return lib
    BUILD.mkdir(parents=True, exist_ok=True)
    cmake = _find_cmake()
    if cmake:
        subprocess.run([cmake, "-S", str(HOST), "-B", str(BUILD), "-DCMAKE_BUILD_TYPE=Release"], check=True, stdout=subprocess.DEVNULL)
        subprocess.run([cmake, "--build", str(BUILD), "--target", "dms_core"], check=True, stdout=subprocess.DEVNULL)
    else:
        cc = shutil.which("cc") or shutil.which("gcc")
        if not cc:
            raise unittest.SkipTest("no cmake and no C compiler: cannot build libdms_core")
        subprocess.run([cc, "-O2", "-std=c99", "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared", f"-I{CORE / 'include'}",
                        *[str(s) for s in (CORE / "src").glob("*.c")], "-lm", "-o", str(lib)], check=True)
    return lib


# ------------------------------------------------------------------ ctypes mirrors of dms_core.h
D, I, UC = ctypes.c_double, ctypes.c_int, ctypes.c_ubyte

INPUT_SCALARS = ["det_score", "in_frame", "gaze_yaw", "gaze_pitch", "gaze_age", "head_yaw", "head_pitch", "head_roll",
                 "ear_r", "ear_l", "eye_w_r", "eye_w_l", "vis_r", "vis_l", "mar", "mouth_w", "iod", "box_x", "box_y",
                 "brightness", "sharpness"]
INPUT_TAIL = ["lower_lid_r", "lower_lid_l", "closed_p_r", "closed_p_l", "phone_handheld", "phone_live", "scene_luma",
              "iris_x", "iris_y", "aim_place", "aim_limit"]


class Input(ctypes.Structure):
    _fields_ = ([("t", D), ("face", I)] + [(n, D) for n in INPUT_SCALARS] + [("sig", D * SIGNATURE_LEN)]
                + [("speed_kmh", D), ("yaw_rate_dps", D), ("local_min", D)] + [(n, D) for n in INPUT_TAIL])


class Event(ctypes.Structure):
    _fields_ = [("type", I), ("t", D), ("t_start", D), ("value", D), ("detail", ctypes.c_char * 24),
                ("tier", UC), ("audible", UC), ("clip", UC)]


OUT_DOUBLES = ["fps", "gaze_yaw", "gaze_pitch", "head_yaw", "head_pitch", "head_roll", "head_rel_yaw", "head_rel_pitch",
               "rel_yaw", "rel_pitch", "centre_yaw", "centre_pitch", "radius", "calib_progress", "speed_kmh", "buffer_s",
               "buffer_max_s", "glance_s", "vats_s", "prc", "openness", "closure_s", "perclos", "blink_rate_pm",
               "yawns_15min", "fatigue_score"]


class Output(ctypes.Structure):
    _fields_ = [
        ("t", D), ("quality", I), ("gaze_mode", I), ("fps", D), ("gaze_yaw", D), ("gaze_pitch", D),
        ("head_yaw", D), ("head_pitch", D), ("head_roll", D), ("head_rel_yaw", D), ("head_rel_pitch", D),
        ("rel_yaw", D), ("rel_pitch", D), ("zone", I), ("zone_category", I), ("calib_status", I), ("calib_source", I),
        ("calibrated", I), ("ready", I), ("look_down", I), ("eyes_lowered", I), ("other_face", I), ("centre_yaw", D), ("centre_pitch", D), ("radius", D), ("calib_progress", D),
        ("warmup", I), ("speed_kmh", D), ("speed_known", I), ("buffer_s", D), ("buffer_max_s", D), ("glance_s", D),
        ("vats_s", D), ("prc", D), ("openness", D), ("eyes_closed", I), ("closure_s", D), ("perclos", D),
        ("blink_rate_pm", D), ("yawns_15min", D), ("fatigue_score", D), ("fatigue_level", I), ("fatigue_active", I),
        ("sound", I), ("chime", I), ("critical_level", I), ("aim_state", I), ("n_events", I), ("events", Event * MAX_EVENTS),
    ]


class Summary(ctypes.Structure):
    _fields_ = [("trip_s", D), ("drive_s", D), ("calibrated_after_s", D), ("counts", I * N_EV), ("audible", I * N_EV),
                ("tags", I * N_EV), ("longest_glance_s", D), ("longest_glance_zone", I), ("glances_over_2s", I),
                ("eyes_off_road_share", D), ("non_driving_share", D), ("mirror_checks_per_min", D),
                ("zone_s", D * (MAX_ZONES + 1)), ("attention_score", D)]


class ZoneDef(ctypes.Structure):
    _fields_ = [("name", ctypes.c_char * 24), ("category", I), ("drain", I), ("shape", I), ("yaw_lo", D), ("yaw_hi", D),
                ("pitch_lo", D), ("pitch_hi", D), ("yaw_c", D), ("pitch_c", D), ("yaw_r", D), ("pitch_r", D),
                ("widen", I), ("learnable", I)]


def _config_struct() -> type:
    cfg = DmsConfig()
    leaves = [(f"{s}__{f.name}", D) for s in SECTIONS for f in fields(getattr(cfg, s))]
    return type("Config", (ctypes.Structure,), {"_fields_": leaves + [("n_zones", I), ("zones", ZoneDef * MAX_ZONES)]})


Config = _config_struct()


class CEngine:
    """ctypes wrapper of one dms_core_t."""

    lib = None

    @classmethod
    def load(cls):
        if cls.lib is None:
            lib = ctypes.CDLL(str(build_library()))
            for name in ("dms_core_sizeof", "dms_input_sizeof", "dms_output_sizeof", "dms_summary_sizeof", "dms_config_sizeof"):
                getattr(lib, name).restype = ctypes.c_size_t
            lib.dms_config_set.argtypes = [ctypes.c_void_p, ctypes.c_char_p, D]
            lib.dms_config_set_str.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
            lib.dms_core_init.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            lib.dms_core_reset.argtypes = [ctypes.c_void_p]
            lib.dms_core_step.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
            lib.dms_core_force_recalibration.argtypes = [ctypes.c_void_p, D]
            lib.dms_core_tag_last_alert.argtypes = [ctypes.c_void_p, D]
            lib.dms_core_end_trip.argtypes = [ctypes.c_void_p, D, ctypes.c_void_p]
            lib.dms_core_summary.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            lib.dms_core_aim_watch.argtypes = [ctypes.c_void_p, ctypes.POINTER(D), ctypes.POINTER(D), ctypes.POINTER(I)]
            cls.lib = lib
        return cls.lib

    @staticmethod
    def config(cfg: DmsConfig) -> Config:
        lib = CEngine.load()
        c = Config()
        lib.dms_config_defaults(ctypes.byref(c))
        for key, value in cfg.numeric_items():
            if lib.dms_config_set(ctypes.byref(c), key.encode(), value) != 0:
                raise KeyError(key)
        for key in ENUMS:
            sec, name = key.split(".")
            if lib.dms_config_set_str(ctypes.byref(c), key.encode(), getattr(getattr(cfg, sec), name).encode()) != 0:
                raise KeyError(key)
        c.n_zones = len(cfg.zones)
        for i, z in enumerate(cfg.zones):
            zd = c.zones[i]
            zd.name = z.name.encode()
            zd.category, zd.drain, zd.shape = CATEGORIES.index(z.category), DRAIN_GROUPS.index(z.drain), SHAPES.index(z.shape)
            for k in ("yaw_lo", "yaw_hi", "pitch_lo", "pitch_hi", "yaw_c", "pitch_c", "yaw_r", "pitch_r"):
                setattr(zd, k, getattr(z, k))
            zd.widen, zd.learnable = int(z.widen), int(z.learnable)
        return c

    def __init__(self, cfg: DmsConfig) -> None:
        lib = self.load()
        self.lib = lib
        self.cfg = self.config(cfg)
        self.buf = ctypes.create_string_buffer(lib.dms_core_sizeof())
        if lib.dms_core_init(self.buf, ctypes.byref(self.cfg)) != 0:
            raise ValueError("dms_core_init rejected the config")
        self.inp, self.out = Input(), Output()
        self.step_s = 0.0

    def step(self, x) -> Output:
        inp = self.inp
        inp.t, inp.face = x.t, int(bool(x.face))
        for n in INPUT_SCALARS:
            setattr(inp, n, getattr(x, n))
        inp.sig[:] = [float(v) for v in x.sig]
        inp.speed_kmh, inp.yaw_rate_dps, inp.local_min = x.speed_kmh, x.yaw_rate_dps, x.local_min
        for n in INPUT_TAIL:
            setattr(inp, n, getattr(x, n))
        t0 = time.perf_counter()
        self.lib.dms_core_step(self.buf, ctypes.byref(inp), ctypes.byref(self.out))
        self.step_s += time.perf_counter() - t0
        return self.out

    def end_trip(self, t: float) -> Output:
        out = Output()
        self.lib.dms_core_end_trip(self.buf, t, ctypes.byref(out))
        return out

    def summary(self) -> Summary:
        s = Summary()
        self.lib.dms_core_summary(self.buf, ctypes.byref(s))
        return s


# ------------------------------------------------------------------ comparison
def close(a: float, b: float, tol: float = REL_TOL) -> bool:
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    if math.isinf(a) or math.isinf(b):
        return a == b
    return abs(a - b) <= tol * max(1.0, abs(a))


class Report:
    def __init__(self) -> None:
        self.streams = self.frames = self.events = 0
        self.max_diff: dict[str, float] = {}
        self.errors: list[str] = []
        self.c_step_s = 0.0

    def diff(self, key: str, a: float, b: float) -> None:
        if not (math.isnan(a) or math.isnan(b) or math.isinf(a) or math.isinf(b)):
            d = abs(a - b)
            if d > self.max_diff.get(key, 0.0):
                self.max_diff[key] = d

    def fail(self, where: str, msg: str) -> None:
        if len(self.errors) < 40:
            self.errors.append(f"{where}: {msg}")


def zone_index(name: str, cfg: DmsConfig) -> int:
    if not name:
        return -1
    names = [z.name for z in cfg.zones]
    return names.index(name) if name in names else len(names)


def compare_events(r: Report, where: str, py_events, c_out: Output) -> None:
    if len(py_events) != c_out.n_events:
        r.fail(where, f"events {[e.type.value for e in py_events]} vs "
                      f"{[EVENT_TYPES[c_out.events[k].type].value for k in range(c_out.n_events)]}")
        return
    for k, e in enumerate(py_events):
        ce = c_out.events[k]
        want = (EVENT_TYPES.index(e.type), e.detail[:23], int(e.tier), int(bool(e.audible)), int(bool(e.clip)), e.t, e.t_start)
        got = (ce.type, ce.detail.decode(), ce.tier, ce.audible, ce.clip, ce.t, ce.t_start)
        if want != got or not close(float(e.value), ce.value):
            r.fail(where, f"event {k}: {want} value {e.value!r} vs {got} value {ce.value!r}")
        r.diff("event.value", float(e.value), ce.value)
    r.events += len(py_events)


def compare_frame(r: Report, where: str, o, c: Output, cfg: DmsConfig) -> None:
    exact = {
        "quality": (QUALITIES.index(o.quality), c.quality), "gaze_mode": (MODES.index(o.gaze_mode), c.gaze_mode),
        "zone": (zone_index(o.zone, cfg), c.zone),
        "zone_category": (CATEGORIES.index(o.zone_category) if o.zone_category else -1, c.zone_category),
        "calib_status": (STATUSES.index(o.calib_status), c.calib_status),
        "calib_source": (SOURCES.index(o.calib_source), c.calib_source), "calibrated": (int(o.calibrated), c.calibrated),
        "warmup": (int(o.warmup), c.warmup), "ready": (int(o.ready), c.ready), "look_down": (int(o.look_down), c.look_down),
        "eyes_lowered": (int(o.eyes_lowered), c.eyes_lowered), "other_face": (int(o.other_face), c.other_face), "speed_known": (int(o.speed_known), c.speed_known),
        "eyes_closed": (int(o.eyes_closed), c.eyes_closed), "fatigue_level": (LEVELS.index(o.fatigue_level), c.fatigue_level),
        "fatigue_active": (int(o.fatigue_active), c.fatigue_active), "sound": (o.sound, c.sound),
        "chime": (int(o.chime), c.chime), "critical_level": (o.critical_level, c.critical_level), "t": (o.t, c.t),
        "aim_state": (o.aim_state, c.aim_state),
    }
    for k, (a, b) in exact.items():
        if a != b:
            r.fail(where, f"{k} {a!r} vs {b!r}")
    for k in OUT_DOUBLES:
        a, b = float(getattr(o, k)), getattr(c, k)
        if not close(a, b):
            r.fail(where, f"{k} {a!r} vs {b!r}")
        r.diff(k, a, b)
    compare_events(r, where, o.events, c)


def compare_summary(r: Report, where: str, py: DmsCore, s: Summary, cfg: DmsConfig) -> None:
    st, ds, ctx = py.stats, py.distraction.stats, py.context.state
    counts = [st.counts.get(e.value, 0) for e in EVENT_TYPES]
    audible = [st.audible.get(e.value, 0) for e in EVENT_TYPES]
    tags = [st.tags.get(e.value, 0) for e in EVENT_TYPES]
    if counts != list(s.counts) or audible != list(s.audible) or tags != list(s.tags):
        r.fail(where, f"summary counts {counts} / {audible} / {tags} vs {list(s.counts)} / {list(s.audible)} / {list(s.tags)}")
    hours, minutes = max(ctx.drive_s, 1.0) / 3600.0, max(ctx.drive_s, 1.0) / 60.0
    warnings = st.audible.get("LONG_GLANCE", 0) + st.audible.get("VATS", 0)
    score = 100.0 - (5.0 * warnings + 15.0 * st.critical + 2.0 * ds.glances_over_2s) / hours
    zone_s = [0.0] * (MAX_ZONES + 1)
    for name, v in ds.zone_s.items():
        zone_s[zone_index(name, cfg)] = v
    want = {
        "trip_s": ctx.trip_s, "drive_s": ctx.drive_s, "calibrated_after_s": st.first_calibrated_t,
        "longest_glance_s": ds.longest_glance_s,
        "eyes_off_road_share": ds.offroad_s / ds.valid_s if ds.valid_s > 0 else math.nan,
        "non_driving_share": ds.nondriving_s / ds.valid_s if ds.valid_s > 0 else math.nan,
        "mirror_checks_per_min": ds.mirror_checks / minutes, "attention_score": min(100.0, max(0.0, score)),
    }
    for k, a in want.items():
        if not close(a, getattr(s, k)):
            r.fail(where, f"summary {k} {a!r} vs {getattr(s, k)!r}")
        r.diff(f"summary.{k}", a, getattr(s, k))
    if not all(close(a, b) for a, b in zip(zone_s, s.zone_s)):
        r.fail(where, f"summary zone_s {zone_s} vs {list(s.zone_s)}")
    if zone_index(ds.longest_glance_zone, cfg) != s.longest_glance_zone or ds.glances_over_2s != s.glances_over_2s:
        r.fail(where, f"summary glance zone / count {ds.longest_glance_zone!r} {ds.glances_over_2s} vs "
                      f"{s.longest_glance_zone} {s.glances_over_2s}")


def run_stream(r: Report, name: str, stream) -> None:
    """Replays one stream through both engines, then end_trip (the final zone learning)."""

    cfg = stream.cfg or DmsConfig()
    py = DmsCore(cfg)
    c = CEngine(cfg)
    actions: dict[int, list[tuple[str, float]]] = {}
    for i, kind, t in stream.actions:
        actions.setdefault(i, []).append((kind, t))
    for i, x in enumerate(stream.frames):
        for kind, t in actions.get(i, []):
            if kind == "tag":
                got = c.lib.dms_core_tag_last_alert(c.buf, t)
                if (py.tag_last_alert(t) is not None) != bool(got):
                    r.fail(f"{name}#{i}", "tag_last_alert result differs")
            else:
                py.force_recalibration(t)
                c.lib.dms_core_force_recalibration(c.buf, t)
        compare_frame(r, f"{name}#{i} t={x.t:.3f}", py.step(x), c.step(x), cfg)
    r.frames += len(stream.frames)
    r.streams += 1
    r.c_step_s += c.step_s
    compare_summary(r, f"{name}/summary", py, c.summary(), cfg)
    t_end = stream.end_t if math.isfinite(stream.end_t) else stream.frames[-1].t
    compare_events(r, f"{name}/end_trip", py.end_trip(t_end), c.end_trip(t_end))
    compare_summary(r, f"{name}/summary_after_end_trip", py, c.summary(), cfg)


def lbw_sessions(n: int | None):
    from dms.replay import lbw_input_cache

    try:
        cache = lbw_input_cache()
    except (FileNotFoundError, OSError) as exc:
        raise unittest.SkipTest(f"LBW inputs unavailable: {exc}")
    names = sorted(cache)
    if n is not None and n < len(names):
        names = [names[round(k * (len(names) - 1) / (n - 1))] for k in range(n)]
    return [(s, cache[s][1]) for s in names]


def print_report(title: str, r: Report) -> None:
    print(f"\n[{title}] {r.streams} streams, {r.frames} frames, {r.events} events, "
          f"C step {1e6 * r.c_step_s / max(1, r.frames):.1f} us/frame incl. ctypes; "
          f"{'ALL EQUAL' if not r.errors else f'{len(r.errors)}+ MISMATCHES'}")
    worst = sorted(r.max_diff.items(), key=lambda kv: -kv[1])
    print("  max |py - c|: " + ", ".join(f"{k} {v:.2e}" for k, v in worst if v > 0.0) if worst and worst[0][1] > 0 else
          "  max |py - c|: 0 on every field")
    for e in r.errors[:15]:
        print("  " + e)


class TestCCoreParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        lib = CEngine.load()
        for name, st in (("input", Input), ("output", Output), ("summary", Summary), ("config", Config)):
            size = getattr(lib, f"dms_{name}_sizeof")()
            if size != ctypes.sizeof(st):
                raise AssertionError(f"ctypes mirror of dms_{name}_t is {ctypes.sizeof(st)} bytes, C says {size}")

    def test_sound_names(self):
        """The engine's continuous sounds (dms_output_t.sound): DMS_SOUND_NAMES is generated from dms/alerts.py."""
        from dms.alerts import SOUND_NAMES

        lib = CEngine.load()
        names = (ctypes.c_char_p * len(SOUND_NAMES)).in_dll(lib, "DMS_SOUND_NAMES")
        self.assertEqual([n.decode() for n in names], list(SOUND_NAMES))
        self.assertEqual(SOUND_NAMES[4], "no_face")

    def test_the_aim_watch_buckets_for_the_status_line(self):
        """dms_core_aim_watch (the board's status line) gives the Python twin's buckets and state on every frame."""
        import parity_streams as ps

        bad, good, state = D(), D(), I()
        for s, states in ((ps.build_aim_watch_old(), {0}), (ps.build_aim_away_from_start(), {0, 2}), (ps.build_aim_watch(), {0, 1, 2})):
            cfg = s.cfg or DmsConfig()
            py, c = DmsCore(cfg), CEngine(cfg)
            recal = {k: t for k, kind, t in s.actions if kind == "recal"}
            seen = set()
            for k, x in enumerate(s.frames):
                if k in recal:
                    py.force_recalibration(recal[k])
                    c.lib.dms_core_force_recalibration(c.buf, recal[k])
                py.step(x)
                c.step(x)
                c.lib.dms_core_aim_watch(c.buf, ctypes.byref(bad), ctypes.byref(good), ctypes.byref(state))
                w = py.aim_watch
                self.assertTrue(close(bad.value, w.bad_s) and close(good.value, w.good_s), (k, bad.value, w.bad_s))
                self.assertEqual(state.value, w.state, k)
                seen.add(w.state)
            self.assertEqual(seen, states)

    def test_engine_scenarios_fuzz_and_low_rates(self):
        from parity_streams import engine_streams

        r = Report()
        for name, s in engine_streams():
            run_stream(r, name, s)
        print_report("scenarios + low rates + fuzz", r)
        self.assertEqual(r.errors, [])

    def test_lbw_sessions(self):
        full = os.environ.get("DMS_PARITY_FULL") == "1"
        from parity_streams import Stream

        cfg = DmsConfig()
        cfg.front_end.focal_scale = LBW_FOCAL
        r = Report()
        for s, inputs in lbw_sessions(None if full else 12):
            run_stream(r, f"lbw:{s}", Stream(inputs, cfg))
        print_report(f"LBW {'all' if full else '12'} sessions", r)
        self.assertEqual(r.errors, [])


if __name__ == "__main__":
    unittest.main()
