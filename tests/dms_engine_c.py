"""ctypes binding of the C engine (firmware/components/dms_engine/) for the host tests, with the dms Engine's interface.

  from dms_engine_c import CEngine, f32_frame
  eng = CEngine()                      # dms/config_default.json through the generated C struct
  out = eng.step(f32_frame(frame), ctx)

The C FRAME struct carries the link's float32 fields, so parity runs feed both engines the same float32-rounded frame
(f32_frame). Outputs come back as COut objects with EngineOut's field names and dms Event objects.
"""
from __future__ import annotations

import ctypes
import dataclasses
import importlib.util
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dms import config as C  # noqa: E402
from dms.events import Event  # noqa: E402
from dms.frame import Context, Frame  # noqa: E402

COMP = ROOT / "firmware" / "components" / "dms_engine"
BUILD = COMP / "build"
_spec = importlib.util.spec_from_file_location("gen_dms_engine_config", ROOT / "tools" / "gen_dms_engine_config.py")
GEN = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(GEN)
CAPS = GEN.capacities()
N_EV = CAPS["EVENTS"]

LEVELS = ("both", "one", "head", "lost", "none")
QUALITIES = ("tracking", "head_only", "lost")
ZONES = ("", "left", "right", "up", "down")
CATS = ("", "mirror", "cabin")
ALERTS = ("ok", "startup", "face_lost", "drowsy", "distracted", "microsleep", "sleep", "unresponsive")


class CFrame(ctypes.Structure):
    _fields_ = [("t", ctypes.c_double), ("flags", ctypes.c_uint16), ("gaze", ctypes.c_float * 3), ("ray", ctypes.c_float * 3),
                ("head_R", ctypes.c_float * 9), ("lid", ctypes.c_float * 2), ("resid", ctypes.c_float), ("r_drowsy", ctypes.c_float),
                ("head_pitch_deg", ctypes.c_float), ("face_box", ctypes.c_float * 4), ("eye_px", ctypes.c_float * 2), ("iod_px", ctypes.c_float),
                ("head_ypr_deg", ctypes.c_float * 3), ("lm_box", ctypes.c_float * 4), ("mar", ctypes.c_float), ("presence", ctypes.c_float),
                ("det_score", ctypes.c_float), ("img_w", ctypes.c_uint16), ("img_h", ctypes.c_uint16),
                ("orient_k", ctypes.c_uint8)]


class CCtx(ctypes.Structure):
    _fields_ = [("speed_kmh", ctypes.c_double), ("phone_live", ctypes.c_double), ("muted", ctypes.c_uint8), ("paused", ctypes.c_uint8),
                ("link_up", ctypes.c_uint8)]


class CEvent(ctypes.Structure):
    _fields_ = [("t", ctypes.c_double), ("t_start", ctypes.c_double), ("value", ctypes.c_double), ("id", ctypes.c_uint8), ("tier", ctypes.c_uint8),
                ("audible", ctypes.c_uint8), ("detail_code", ctypes.c_uint8), ("detail", ctypes.c_uint16)]


_D = ctypes.c_double
_U8 = ctypes.c_uint8


class COutS(ctypes.Structure):
    _fields_ = ([("t", _D), ("dev_yaw", _D), ("dev_pitch", _D), ("head_yaw", _D), ("head_pitch", _D), ("glance_s", _D), ("single_limit_s", _D),
                 ("vats_s", _D), ("eye_openness", _D), ("closure_s", _D), ("perclos", _D), ("perclos_long", _D), ("blink_rate_per_min", _D),
                 ("centre", _D * 3), ("offroad", ctypes.c_int8), ("eyes_closed", ctypes.c_int8)]
                + [(k, _U8) for k in ("status", "camera_ok", "calibrated", "quality", "level", "zone", "category", "alert", "urgency", "degraded",
                                      "closed", "sound", "chime", "critical_level", "aim_state", "dropped", "head_only_mode", "drowsy_armed",
                                      "aim_level")]
                + [("clip_band", ctypes.c_int8), ("n_events", _U8), ("events_lost", _U8)]
                + [("events", CEvent * N_EV)])


class CProbe(ctypes.Structure):
    _fields_ = [("calibrated", ctypes.c_uint8), ("head_only_mode", ctypes.c_uint8), ("aim_state", ctypes.c_uint8), ("limited", ctypes.c_uint8),
                ("cal_face_s", ctypes.c_double), ("head_cal_face_s", ctypes.c_double), ("data_time", ctypes.c_double), ("t_last_in", ctypes.c_double)]


def build(quiet=True):
    """make the host libraries (no-op when up to date)."""
    r = subprocess.run(["make", "-C", str(COMP), "-s"], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("C engine build failed:\n" + r.stdout + r.stderr)
    return BUILD / "libdms_engine.so"


_LIBS = {}


VARIANTS = {"np": "libdms_engine_np.so", "plain": "libdms_engine.so", "fast": "libdms_engine_fast.so"}
DEFAULT_VARIANT = "np"      # the parity host's numpy product order (DMS_ENGINE_NP_ROUNDING=1)


def lib(variant=DEFAULT_VARIANT):
    name = VARIANTS[variant]
    if name not in _LIBS:
        build()
        L = ctypes.CDLL(str(BUILD / name))
        for f in ("dms_engine_size", "dms_config_size", "dms_out_size", "dms_frame_size"):
            getattr(L, f).restype = ctypes.c_size_t
        L.dms_engine_init.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        L.dms_engine_step.argtypes = [ctypes.c_void_p, ctypes.POINTER(CFrame), ctypes.POINTER(CCtx), ctypes.POINTER(COutS)]
        L.dms_engine_no_data.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.POINTER(CCtx), ctypes.POINTER(COutS)]
        L.dms_engine_tick.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.POINTER(CCtx), ctypes.POINTER(COutS)]
        L.dms_engine_recalibrate.argtypes = [ctypes.c_void_p, ctypes.c_double]
        L.dms_engine_tag_last_alert.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.POINTER(CEvent)]
        L.dms_engine_probe.argtypes = [ctypes.c_void_p, ctypes.POINTER(CProbe)]
        L.dms_engine_overflows.argtypes = [ctypes.c_void_p]
        L.dms_engine_overflows.restype = ctypes.c_uint32
        L.dms_engine_dropped.argtypes = [ctypes.c_void_p]
        L.dms_engine_dropped.restype = ctypes.c_uint32
        L.dms_engine_events_lost.argtypes = [ctypes.c_void_p]
        L.dms_engine_events_lost.restype = ctypes.c_uint32
        L.dms_event_name.restype = ctypes.c_char_p
        L.dms_detail_name.restype = ctypes.c_char_p
        assert L.dms_frame_size() == ctypes.sizeof(CFrame), "dms_frame_t layout"
        assert L.dms_out_size() == ctypes.sizeof(COutS), "dms_out_t layout"
        assert L.dms_config_size() == ctypes.sizeof(GEN.ctypes_config()), "dms_config_t layout"
        L._names = [L.dms_event_name(i).decode() for i in range(33)]
        L._details = {}
        _LIBS[name] = L
    return _LIBS[name]


def _f32(v):
    return float(np.float32(v))


def f32_frame(fr: Frame) -> Frame:
    """The frame with every measurement rounded to float32, as the link carries it (the time stays double)."""
    t3 = lambda xs: tuple(_f32(x) for x in xs)  # noqa: E731
    return dataclasses.replace(fr, gaze=t3(fr.gaze), ray=t3(fr.ray), head_R=t3(fr.head_R), lid=t3(fr.lid), resid=_f32(fr.resid),
                               r_drowsy=_f32(fr.r_drowsy), head_pitch_deg=_f32(fr.head_pitch_deg), face_box=t3(fr.face_box), eye_px=t3(fr.eye_px),
                               iod_px=_f32(fr.iod_px), head_ypr_deg=t3(fr.head_ypr_deg), lm_box=t3(fr.lm_box), mar=_f32(fr.mar),
                               presence=_f32(fr.presence), det_score=_f32(fr.det_score))


def to_cframe(fr: Frame, cf: CFrame | None = None) -> CFrame:
    cf = cf or CFrame()
    cf.t = float(fr.t)
    cf.flags = int(fr.flags) & 0xFFFF
    for name, n in (("gaze", 3), ("ray", 3), ("head_R", 9), ("lid", 2), ("face_box", 4), ("eye_px", 2), ("head_ypr_deg", 3), ("lm_box", 4)):
        arr = getattr(cf, name)
        src = getattr(fr, name)
        for i in range(n):
            arr[i] = float(src[i])
    for name in ("resid", "r_drowsy", "head_pitch_deg", "iod_px", "mar", "presence", "det_score"):
        setattr(cf, name, float(getattr(fr, name)))
    cf.img_w = int(fr.img_w) & 0xFFFF
    cf.img_h = int(fr.img_h) & 0xFFFF
    cf.orient_k = int(fr.orient_k) & 0xFF
    return cf


def to_cctx(ctx: Context | None, cc: CCtx | None = None) -> CCtx:
    ctx = ctx or Context()
    cc = cc or CCtx()
    cc.speed_kmh = float(ctx.speed_kmh)
    cc.phone_live = float(ctx.phone_live)
    cc.muted = 1 if ctx.muted else 0
    cc.paused = 1 if ctx.paused else 0
    cc.link_up = 1 if ctx.link_up else 0
    return cc


@dataclasses.dataclass
class COut:
    t: float
    status: int
    camera_ok: bool
    calibrated: bool
    quality: str
    level: str
    offroad: bool | None
    zone: str
    category: str
    dev_yaw: float
    dev_pitch: float
    head_yaw: float
    head_pitch: float
    glance_s: float
    single_limit_s: float
    vats_s: float
    eye_openness: float
    eyes_closed: int
    closure_s: float
    perclos: float
    alert: str
    urgency: int
    degraded: bool
    sound: int
    chime: bool
    critical_level: int
    aim_state: int
    dropped: bool
    events: list
    perclos_long: float = math.nan
    blink_rate_per_min: float = math.nan
    closed: bool = False
    head_only_mode: bool = False
    drowsy_armed: bool = False
    centre: tuple = (math.nan,) * 3
    events_lost: int = 0
    aim_level: int = 0
    clip_band: int = -1


def _event(L, ce: CEvent) -> Event:
    det = L.dms_detail_name(ce.detail).decode()
    return Event(L._names[ce.id], ce.t, ce.t_start, value=ce.value, detail=det, audible=bool(ce.audible))


def from_cout(L, o: COutS) -> COut:
    return COut(t=o.t, status=o.status, camera_ok=bool(o.camera_ok), calibrated=bool(o.calibrated), quality=QUALITIES[o.quality],
                level=LEVELS[o.level], offroad=None if o.offroad < 0 else bool(o.offroad), zone=ZONES[o.zone], category=CATS[o.category],
                dev_yaw=o.dev_yaw, dev_pitch=o.dev_pitch, head_yaw=o.head_yaw, head_pitch=o.head_pitch, glance_s=o.glance_s,
                single_limit_s=o.single_limit_s, vats_s=o.vats_s, eye_openness=o.eye_openness, eyes_closed=o.eyes_closed, closure_s=o.closure_s,
                perclos=o.perclos, alert=ALERTS[o.alert], urgency=o.urgency, degraded=bool(o.degraded), sound=o.sound, chime=bool(o.chime),
                critical_level=o.critical_level, aim_state=o.aim_state, dropped=bool(o.dropped),
                events=[_event(L, o.events[k]) for k in range(o.n_events)], perclos_long=o.perclos_long,
                blink_rate_per_min=o.blink_rate_per_min, closed=bool(o.closed), head_only_mode=bool(o.head_only_mode), centre=tuple(o.centre),
                events_lost=o.events_lost, drowsy_armed=bool(o.drowsy_armed), aim_level=o.aim_level, clip_band=o.clip_band)


class CEngine:
    """The C engine behind the dms Engine interface (step / no_data / tick / force_recalibration / tag_last_alert)."""

    def __init__(self, cfg: dict | None = None, variant: str = DEFAULT_VARIANT, round_inputs: bool = False):
        self.L = lib(variant)
        self.cfg = cfg if cfg is not None else C.load()
        self.round_inputs = round_inputs
        self._cfg_c = GEN.encode(self.cfg)
        self.buf = ctypes.create_string_buffer(self.L.dms_engine_size())
        rc = self.L.dms_engine_init(self.buf, ctypes.byref(self._cfg_c))
        if rc != 0:
            raise ValueError(f"dms_engine_init refused the configuration ({rc})")
        self._out = COutS()
        self._cf = CFrame()
        self._cc = CCtx()
        self.t_last_in = None

    def copy(self) -> "CEngine":
        new = CEngine.__new__(CEngine)
        new.L, new.cfg, new.round_inputs, new._cfg_c = self.L, self.cfg, self.round_inputs, self._cfg_c
        new.buf = ctypes.create_string_buffer(len(self.buf))
        ctypes.memmove(new.buf, self.buf, len(self.buf))
        new._out, new._cf, new._cc = COutS(), CFrame(), CCtx()
        new.t_last_in = self.t_last_in
        return new

    def __deepcopy__(self, memo):
        return self.copy()

    def probe(self) -> CProbe:
        p = CProbe()
        self.L.dms_engine_probe(self.buf, ctypes.byref(p))
        return p

    @property
    def rt(self):
        """The few runtime attributes the tests read (dms Engine.rt)."""
        p = self.probe()

        class _Hcal:
            face_s = p.head_cal_face_s

        class _Rt:
            calibrated = bool(p.calibrated)
            head_fb = bool(p.head_only_mode)
            data_time = p.data_time
            hcal = _Hcal
        return _Rt

    @property
    def n_dropped(self):
        return int(self.L.dms_engine_dropped(self.buf))

    @property
    def overflows(self):
        return int(self.L.dms_engine_overflows(self.buf))

    @property
    def events_lost(self):
        """Events lost since init (dms_engine_events_lost)."""
        return int(self.L.dms_engine_events_lost(self.buf))

    def _ok_time(self, t):
        if math.isfinite(t) and (self.t_last_in is None or t > self.t_last_in):
            self.t_last_in = t

    def step(self, frame: Frame, ctx: Context | None = None) -> COut:
        if self.round_inputs:
            frame = f32_frame(frame)
        self.L.dms_engine_step(self.buf, ctypes.byref(to_cframe(frame, self._cf)), ctypes.byref(to_cctx(ctx, self._cc)), ctypes.byref(self._out))
        self._ok_time(float(frame.t))
        return from_cout(self.L, self._out)

    def no_data(self, t, ctx: Context | None = None) -> COut:
        self.L.dms_engine_no_data(self.buf, float(t), ctypes.byref(to_cctx(ctx, self._cc)), ctypes.byref(self._out))
        self._ok_time(float(t))
        return from_cout(self.L, self._out)

    def tick(self, t, ctx: Context | None = None) -> COut:
        self.L.dms_engine_tick(self.buf, float(t), ctypes.byref(to_cctx(ctx, self._cc)), ctypes.byref(self._out))
        return from_cout(self.L, self._out)

    def force_recalibration(self, t):
        self.L.dms_engine_recalibrate(self.buf, float(t))

    def tag_last_alert(self, t):
        ev = CEvent()
        if self.L.dms_engine_tag_last_alert(self.buf, float(t), ctypes.byref(ev)):
            return _event(self.L, ev)
        return None


# ------------------------------------------------------------------------------------------------ comparison
INT_FIELDS = ("status", "camera_ok", "calibrated", "quality", "level", "offroad", "zone", "category", "eyes_closed", "alert", "urgency", "degraded",
              "sound", "chime", "critical_level", "aim_state", "aim_level", "clip_band", "dropped", "drowsy_armed")
# float fields and their absolute tolerances: timers and PERCLOS are sums of double time differences done in the same order
# (identical up to the last bit); deviations depend on the centre, which numpy computes with vectorised kernels whose
# results differ from libm in the last bits (about 1e-15 relative), and on the spherical median's 1e-7 stopping rule;
# single_limit_s follows the deviation on the curve's slope (1.5 s per 40 true deg: a 1e-6 deg difference moves it under 4e-8 s)
FLOAT_TOL = dict(t=0.0, glance_s=1e-9, single_limit_s=1e-7, vats_s=1e-9, closure_s=1e-9, perclos=1e-9, eye_openness=1e-9, dev_yaw=1e-6,
                 dev_pitch=1e-6, head_yaw=1e-6, head_pitch=1e-6)
EVENT_T_TOL = 1e-9
EVENT_V_TOL = 1e-6


def _feq(a, b, tol):
    a, b = float(a), float(b)
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    if math.isinf(a) or math.isinf(b):
        return a == b
    return abs(a - b) <= tol


CORE_TOL = dict(blink_rate_per_min=1e-9)       # a count over a fixed window, same order in both engines
CENTRE_TOL = 1e-9                               # unit-vector components (deviations agree to 1e-6 deg, FLOAT_TOL)


def compare_out(py, co, stats=None, py_engine=None):
    """List of mismatch descriptions between a dms EngineOut and a COut (empty = identical within tolerance).

    Every field of the C output is checked: the EngineOut fields here, the core values (centre, blink rate, closed) when
    dms computed them this call (py.core not empty), head_only_mode against dms's runtime when the dms engine is given,
    and events_lost (must be 0)."""
    bad = []
    if co.events_lost:
        bad.append(f"events_lost: c {co.events_lost}")
    core = py.core or {}
    if core:
        for k, tol in CORE_TOL.items():
            if not _feq(core[k], getattr(co, k), tol):
                bad.append(f"{k}: py {core[k]!r} c {getattr(co, k)!r}")
        if bool(core["closed"]) != co.closed:
            bad.append(f"closed: py {core['closed']!r} c {co.closed!r}")
        cp = core["centre"]
        cp = (math.nan,) * 3 if cp is None else tuple(float(x) for x in cp)
        if not all(_feq(a, b, CENTRE_TOL) for a, b in zip(cp, co.centre)):
            bad.append(f"centre: py {cp!r} c {co.centre!r}")
        elif stats is not None and math.isfinite(cp[0]):
            stats["max_centre"] = max(stats.get("max_centre", 0.0), max(abs(a - b) for a, b in zip(cp, co.centre)))
        if py_engine is not None and bool(py_engine.rt.head_fb) != co.head_only_mode:
            bad.append(f"head_only_mode: py {py_engine.rt.head_fb!r} c {co.head_only_mode!r}")
    for k in INT_FIELDS:
        a, b = getattr(py, k), getattr(co, k)
        if k == "offroad":
            a = None if a is None else bool(a)
        elif k in ("camera_ok", "calibrated", "degraded", "chime", "dropped", "drowsy_armed"):
            a = bool(a)
        if a != b:
            bad.append(f"{k}: py {a!r} c {b!r}")
    for k, tol in FLOAT_TOL.items():
        a, b = getattr(py, k), getattr(co, k)
        if stats is not None and math.isfinite(float(a)) and math.isfinite(float(b)):
            stats["max_" + k] = max(stats.get("max_" + k, 0.0), abs(float(a) - float(b)))
        if not _feq(a, b, tol):
            bad.append(f"{k}: py {a!r} c {b!r}")
        elif stats is not None and math.isfinite(float(a)):
            stats[k] = max(stats.get(k, 0.0), abs(float(a) - float(b)))
    pc = py.core.get("perclos") if py.core else None
    if pc:
        for w, key in ((180.0, "perclos_long"), ):
            if w in pc and not _feq(pc[w], getattr(co, key), 1e-9):
                bad.append(f"{key}: py {pc[w]!r} c {getattr(co, key)!r}")
    if len(py.events) != len(co.events):
        bad.append(f"events: py {[e.type for e in py.events]} c {[e.type for e in co.events]}")
    else:
        for e1, e2 in zip(py.events, co.events):
            if (e1.type, e1.detail, bool(e1.audible), e1.tier, e1.detail_code) != (e2.type, e2.detail, bool(e2.audible), e2.tier, e2.detail_code):
                bad.append(f"event: py {e1.to_dict()} c {e2.to_dict()}")
            elif not (_feq(e1.t, e2.t, EVENT_T_TOL) and _feq(e1.t_start, e2.t_start, EVENT_T_TOL) and _feq(e1.value, e2.value, EVENT_V_TOL)):
                bad.append(f"event times: py {e1.to_dict()} c {e2.to_dict()}")
            elif e1.ble_record() != e2.ble_record():
                bad.append(f"event record: py {e1.ble_record()} c {e2.ble_record()}")
            elif stats is not None:
                stats["event_t"] = max(stats.get("event_t", 0.0), abs(e1.t - e2.t), abs(e1.t_start - e2.t_start))
                stats["event_value"] = max(stats.get("event_value", 0.0), abs(float(e1.value) - float(e2.value)))
    return bad


class DualEngine:
    """Python and C engines side by side: every call goes to both with the same float32-rounded frame, the outputs are
    compared field by field (compare_out), and the Python output is returned. Mismatches collect in .mismatches."""

    def __init__(self, cfg: dict | None = None, variant: str = DEFAULT_VARIANT):
        from dms.engine import Engine as PyEngine
        self.py = PyEngine(cfg)
        self.c = CEngine(cfg, variant=variant)
        self.mismatches = []
        self.frames = 0

    def __getattr__(self, name):
        return getattr(self.py, name)

    def _cmp(self, what, o1, o2):
        self.frames += 1
        bad = compare_out(o1, o2, py_engine=self.py)
        if bad:
            self.mismatches.append((what, float(o1.t), bad[:4]))
        return o1

    def step(self, frame, ctx=None):
        fr = f32_frame(frame)
        return self._cmp("step", self.py.step(fr, ctx), self.c.step(fr, ctx))

    def no_data(self, t, ctx=None):
        return self._cmp("no_data", self.py.no_data(t, ctx), self.c.no_data(t, ctx))

    def tick(self, t, ctx=None):
        return self._cmp("tick", self.py.tick(t, ctx), self.c.tick(t, ctx))

    def force_recalibration(self, t):
        self.py.force_recalibration(t)
        self.c.force_recalibration(t)

    def tag_last_alert(self, t):
        e1, e2 = self.py.tag_last_alert(t), self.c.tag_last_alert(t)
        if (e1 is None) != (e2 is None) or (e1 is not None and e1.to_dict() != e2.to_dict()):
            self.mismatches.append(("tag", float(t), [str(e1), str(e2)]))
        return e1
