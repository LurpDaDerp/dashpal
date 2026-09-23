"""Parity of the C rule engine (firmware/components/dms_core: dms_monitor.c and friends) with
the Python reference (dms/monitor.py) on recorded driver streams and synthetic scenarios.

Both implementations receive the same landmarks (or the same features), the same gaze
prediction and the same head rotation per frame; every per-frame quantity and the event
sequence must agree within the tolerances of docs/DESIGN.md.  The last test runs the FULL C
pipeline (landmarks -> inputs -> gazenet f16 -> rules) on one session and compares it with the
prediction path."""

from __future__ import annotations

import ctypes
import json
import math
import sys
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "tools"))

from test_c_parity import build_library  # noqa: E402
from dms.alerts import EventType  # noqa: E402
from dms.config import DmsConfig  # noqa: E402
from dms.gaze_model import load_metadata  # noqa: E402
from dms.monitor import DriverMonitor, FrameFeatures  # noqa: E402
from dms.replay import LBW_DENSE, LBW_FIXTURE, load_lbw, session_features  # noqa: E402

N = 478
MAX_EVENTS = 8
EVENT_NAMES = [e.value for e in EventType]
SESSIONS = ["Subject17_3_data", "Subject01_1_data", "Subject08_1_data", "Subject15_2_data", "Subject21_2_data", "Subject28_3_data",
            # real multi-second stream gaps (the attention gap hold, the drowsiness gap drop): 9 gaps > 2 s up to
            # 24.5 s, and 34 gaps > 2 s up to 36.4 s
            "Subject08_2_data", "Subject26_1_data"]
WEIGHTS_F16 = ROOT / "firmware/xiao_esp32s3_sense/models/gazenet_weights_f16.bin"


class CFrame(ctypes.Structure):
    _fields_ = [("t", ctypes.c_float), ("face_present", ctypes.c_int), ("landmarks", ctypes.POINTER(ctypes.c_float)),
                ("width", ctypes.c_int), ("height", ctypes.c_int), ("focal_scale", ctypes.c_float), ("vehicle_speed_kmh", ctypes.c_float),
                ("skip_gaze", ctypes.c_int)]


class CEvent(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("t", ctypes.c_float), ("t_start", ctypes.c_float), ("value", ctypes.c_float),
                ("audible", ctypes.c_int), ("detail", ctypes.c_char * 16)]


class COutput(ctypes.Structure):
    _fields_ = [
        ("t", ctypes.c_float), ("face_present", ctypes.c_int), ("gaze_usable", ctypes.c_int), ("gaze_age_s", ctypes.c_float),
        ("gaze", ctypes.c_float * 3), ("gaze_yaw", ctypes.c_float), ("gaze_pitch", ctypes.c_float),
        ("head_yaw", ctypes.c_float), ("head_pitch", ctypes.c_float), ("head_roll", ctypes.c_float),
        ("confidence", ctypes.c_int), ("ref_yaw", ctypes.c_float), ("ref_pitch", ctypes.c_float), ("ref_seconds", ctypes.c_float),
        ("ref_concentration", ctypes.c_float), ("rel_left", ctypes.c_float), ("rel_up", ctypes.c_float), ("zone", ctypes.c_int),
        ("attention_buffer_s", ctypes.c_float), ("offroad_30s", ctypes.c_float), ("glance_s", ctypes.c_float), ("openness", ctypes.c_float),
        ("perclos", ctypes.c_float), ("blink_rate_per_min", ctypes.c_float), ("yawns_10min", ctypes.c_int), ("drowsiness_score", ctypes.c_float),
        ("drowsy_level", ctypes.c_int), ("n_events", ctypes.c_int), ("events", CEvent * MAX_EVENTS), ("voiced", ctypes.c_int),
        ("zone_kind", ctypes.c_int), ("zone_name", ctypes.c_char_p), ("active_mask", ctypes.c_uint32), ("head_dev_deg", ctypes.c_float),
        ("calib_weight", ctypes.c_float), ("prc", ctypes.c_float), ("gaze_sd_deg", ctypes.c_float), ("blink_mean_duration_s", ctypes.c_float),
        ("yawn_active", ctypes.c_int), ("closure_s", ctypes.c_float), ("head_mode_s", ctypes.c_float), ("gaze_stale", ctypes.c_int),
        # behaviour rework (append-only)
        ("glance_class", ctypes.c_int), ("exposure_60s", ctypes.c_float), ("offroad_glances_60s", ctypes.c_int), ("road_share_60s", ctypes.c_float),
        ("head_pitch_dev", ctypes.c_float), ("perclos_long", ctypes.c_float), ("eyes_readable", ctypes.c_int),
    ]


class CFeatures(ctypes.Structure):
    _fields_ = [("t", ctypes.c_double), ("face_present", ctypes.c_int), ("ear_right", ctypes.c_float), ("ear_left", ctypes.c_float),
                ("ear", ctypes.c_float), ("ear_near", ctypes.c_float), ("mar", ctypes.c_float), ("iris_x_in_eye", ctypes.c_float),
                ("iris_y_in_aperture", ctypes.c_float), ("aperture", ctypes.c_float), ("stats", ctypes.c_float * 4),
                ("vis_right", ctypes.c_float), ("vis_left", ctypes.c_float), ("in_frame_fraction", ctypes.c_float),
                ("eye_center", ctypes.c_float * 2), ("iod", ctypes.c_float), ("has_head", ctypes.c_int), ("head_dir", ctypes.c_float * 3),
                ("head_yaw", ctypes.c_float), ("head_pitch", ctypes.c_float), ("head_roll", ctypes.c_float)]


CONFIDENCE = ["NONE", "PROVISIONAL", "CONFIRMED", "STALE"]
LEVELS = ["ALERT", "DROWSY", "SEVERE"]
GLANCE_CLASSES = ["none", "forward", "driving_task", "lateral", "cabin"]   # C glance_class + 1


def load_lib():
    lib = ctypes.CDLL(str(build_library()))
    for name in ("dms_monitor_sizeof", "dms_output_sizeof", "dms_frame_sizeof", "dms_features_sizeof", "gazenet_sizeof"):
        getattr(lib, name).restype = ctypes.c_size_t
    lib.gazenet_workspace_bytes.restype = ctypes.c_size_t
    lib.gazenet_workspace_bytes.argtypes = [ctypes.c_int]
    lib.gazenet_init.restype = ctypes.c_int
    lib.gazenet_init.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    lib.dms_monitor_init.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.dms_monitor_reset.argtypes = [ctypes.c_void_p]
    lib.dms_monitor_set_training_mean.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
    lib.dms_monitor_process.argtypes = [ctypes.c_void_p, ctypes.POINTER(CFrame), ctypes.POINTER(COutput)]
    lib.dms_monitor_process_prediction.argtypes = [ctypes.c_void_p, ctypes.POINTER(CFrame), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(COutput)]
    lib.dms_monitor_process_features.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_float, ctypes.POINTER(COutput)]
    lib.dms_monitor_acknowledge.argtypes = [ctypes.c_void_p, ctypes.c_float]
    lib.dms_monitor_set_vehicle_speed.argtypes = [ctypes.c_void_p, ctypes.c_float]
    assert ctypes.sizeof(COutput) == lib.dms_output_sizeof(), (ctypes.sizeof(COutput), lib.dms_output_sizeof())
    assert ctypes.sizeof(CFrame) == lib.dms_frame_sizeof()
    assert ctypes.sizeof(CFeatures) == lib.dms_features_sizeof(), (ctypes.sizeof(CFeatures), lib.dms_features_sizeof())
    return lib


class CMonitor:
    def __init__(self, lib, training_mean, net=None):
        self.lib = lib
        self.buf = ctypes.create_string_buffer(int(lib.dms_monitor_sizeof()))
        self.net = net
        lib.dms_monitor_init(self.buf, net.ctx if net is not None else None)
        mean = (ctypes.c_float * 4)(*[float(v) for v in training_mean])
        lib.dms_monitor_set_training_mean(self.buf, mean)
        self.out = COutput()

    def process_prediction(self, t, landmarks, width, height, focal, gaze, rotation):
        lm = None if landmarks is None else np.ascontiguousarray(landmarks, dtype=np.float32).reshape(-1)
        fr = CFrame(t=float(t), face_present=int(lm is not None), landmarks=lm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if lm is not None else None,
                    width=int(width), height=int(height), focal_scale=float(focal), vehicle_speed_kmh=-1.0, skip_gaze=0)
        g = None if gaze is None else (ctypes.c_float * 3)(*[float(v) for v in gaze])
        r = None if rotation is None else (ctypes.c_float * 9)(*[float(v) for v in np.asarray(rotation).reshape(-1)])
        self.lib.dms_monitor_process_prediction(self.buf, ctypes.byref(fr), g, r, ctypes.byref(self.out))
        return self.snapshot()

    def process(self, t, landmarks, width, height, focal):
        lm = None if landmarks is None else np.ascontiguousarray(landmarks, dtype=np.float32).reshape(-1)
        fr = CFrame(t=float(t), face_present=int(lm is not None), landmarks=lm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if lm is not None else None,
                    width=int(width), height=int(height), focal_scale=float(focal), vehicle_speed_kmh=-1.0, skip_gaze=0)
        self.lib.dms_monitor_process(self.buf, ctypes.byref(fr), ctypes.byref(self.out))
        return self.snapshot()

    def process_features(self, t, feat: FrameFeatures, gaze, rotation):
        cf = CFeatures()
        cf.t = float(t)
        cf.face_present = int(bool(feat.face_present))
        for name in ("ear_right", "ear_left", "ear", "ear_near", "mar", "iris_x_in_eye", "iris_y_in_aperture", "aperture", "in_frame_fraction", "iod", "head_yaw", "head_pitch", "head_roll"):
            setattr(cf, name, float(getattr(feat, name)))
        cf.stats = (ctypes.c_float * 4)(*[float(v) for v in np.asarray(feat.stats).reshape(4)])
        cf.vis_right, cf.vis_left = float(feat.eye_visibility[0]), float(feat.eye_visibility[1])
        cf.eye_center = (ctypes.c_float * 2)(*[float(v) for v in np.asarray(feat.eye_center).reshape(2)])
        if feat.head_dir is not None:
            cf.has_head = 1
            cf.head_dir = (ctypes.c_float * 3)(*[float(v) for v in np.asarray(feat.head_dir).reshape(3)])
        g = None if gaze is None else (ctypes.c_float * 3)(*[float(v) for v in gaze])
        r = None if rotation is None else (ctypes.c_float * 9)(*[float(v) for v in np.asarray(rotation).reshape(-1)])
        self.lib.dms_monitor_process_features(self.buf, float(t), ctypes.byref(cf), g, r, -1.0, ctypes.byref(self.out))
        return self.snapshot()

    def snapshot(self) -> dict:
        o = self.out
        events = []
        voiced = None
        for i in range(o.n_events):
            e = o.events[i]
            d = {"type": EVENT_NAMES[e.type], "t": float(e.t), "t_start": float(e.t_start), "value": float(e.value), "detail": e.detail.decode(errors="replace"), "audible": bool(e.audible)}
            events.append(d)
            if e.audible:
                voiced = d
        return {"t": float(o.t), "face_present": bool(o.face_present), "usable": bool(o.gaze_usable), "confidence": CONFIDENCE[o.confidence],
                "ref_yaw": float(o.ref_yaw), "ref_pitch": float(o.ref_pitch), "rel_left": float(o.rel_left), "rel_up": float(o.rel_up),
                "zone": o.zone_name.decode(), "buffer": float(o.attention_buffer_s), "offroad": float(o.offroad_30s), "perclos": None if o.perclos < 0 else float(o.perclos),
                "openness": float(o.openness), "score": float(o.drowsiness_score), "level": LEVELS[o.drowsy_level], "events": events, "voiced": voiced,
                "glance_s": float(o.glance_s), "head_dev": float(o.head_dev_deg),
                "glance_class": GLANCE_CLASSES[o.glance_class + 1], "exposure": float(o.exposure_60s), "glances60": int(o.offroad_glances_60s),
                "road60": None if o.road_share_60s < 0 else float(o.road_share_60s), "hpd": float(o.head_pitch_dev),
                "perclos_long": None if o.perclos_long < 0 else float(o.perclos_long), "eyes_readable": bool(o.eyes_readable)}

    def set_vehicle_speed(self, kmh: float | None):
        self.lib.dms_monitor_set_vehicle_speed(self.buf, -1.0 if kmh is None else float(kmh))


def py_snapshot(out) -> dict:
    events = [{"type": e.type.value, "t": float(e.t), "t_start": float(e.t_start), "value": float(e.value), "detail": e.detail,
               "audible": bool(out.voiced is e)} for e in out.events]
    return {"t": float(out.t), "face_present": bool(out.face_present), "usable": bool(out.quality.get("usable", False)), "confidence": out.confidence,
            "ref_yaw": float(out.reference_yaw), "ref_pitch": float(out.reference_pitch), "rel_left": float(out.rel_left), "rel_up": float(out.rel_up),
            "zone": out.zone, "buffer": float(out.buffer_s), "offroad": float(out.offroad_30s), "perclos": out.perclos, "openness": float(out.openness),
            "score": float(out.drowsiness_score), "level": out.drowsiness_level, "events": events,
            "voiced": None if out.voiced is None else {"type": out.voiced.type.value, "t": float(out.voiced.t)}, "glance_s": float(out.glance_s),
            "head_dev": float(out.head_dev_deg),
            "glance_class": out.glance_class, "exposure": float(out.exposure_60s), "glances60": int(out.offroad_glances_60s),
            "road60": None if out.road_share_60s is None else float(out.road_share_60s), "hpd": float(out.head_pitch_dev),
            "perclos_long": out.perclos_long, "eyes_readable": bool(out.eyes_readable)}


def f32(t: float) -> float:
    """The C API carries a float32 timestamp: feed both sides the same representable value."""

    return float(np.float32(t))


def _close(a, b, tol):
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    if math.isnan(a) and math.isnan(b):
        return True
    if math.isnan(a) or math.isnan(b):
        return False
    return abs(a - b) <= tol


def match_events(py_events, c_events, tol_t=0.25):
    """Greedy matching by (type, detail[:15], |dt| <= tol); returns (unmatched_py, unmatched_c)."""

    c_pool = list(c_events)
    unmatched_py = []
    for e in py_events:
        best = None
        for k, c in enumerate(c_pool):
            if c["type"] == e["type"] and c["detail"] == e["detail"][:15] and abs(c["t"] - e["t"]) <= tol_t:
                if best is None or abs(c["t"] - e["t"]) < abs(c_pool[best]["t"] - e["t"]):
                    best = k
        if best is None:
            unmatched_py.append(e)
        else:
            c_pool.pop(best)
    return unmatched_py, c_pool


class ParityAsserter:
    """Frame-by-frame comparison with the DESIGN tolerances; accumulates the worst deviations."""

    def __init__(self, test: unittest.TestCase, label: str, slack: int | None = None):
        self.test, self.label = test, label
        if slack is not None:
            self.TRANSITION_SLACK = slack
        self.frames = 0
        self.zone_mismatch = 0
        self.zone_mismatch_far = 0
        self.conf_mismatch_frames = 0
        self.worst = {}
        self.over = {}
        self.py_events, self.c_events = [], []
        self.py_voiced, self.c_voiced = [], []
        self.prev_conf = []
        self.py_zones, self.c_zones = set(), set()
        self.min_hpd = math.inf   # the most negative head pitch deviation both sides saw (look-down coverage)

    def compare(self, py: dict, c: dict):
        self.frames += 1
        t = py["t"]
        self.test.assertEqual(py["face_present"], c["face_present"], f"{self.label} t={t:.2f} face")
        self.test.assertEqual(py["usable"], c["usable"], f"{self.label} t={t:.2f} usable")
        calibrated = py["confidence"] != "NONE" and c["confidence"] != "NONE"
        if py["confidence"] != c["confidence"]:
            self.conf_mismatch_frames += 1
        if calibrated:
            self._track("ref_yaw", abs(py["ref_yaw"] - c["ref_yaw"]), t)
            self._track("ref_pitch", abs(py["ref_pitch"] - c["ref_pitch"]), t)
        if py["zone"] != c["zone"]:
            self.zone_mismatch += 1
            if not (math.isnan(py["rel_left"]) or math.isnan(c["rel_left"])):
                # the mismatch must come from the angles sitting on a zone boundary, not from logic
                from dms.attention import classify
                cfg = DmsConfig()
                zc = classify(c["rel_left"], c["rel_up"], cfg.zones, 0.0 if c["confidence"] == "CONFIRMED" else cfg.attention.provisional_margin_deg).name
                if zc != c["zone"] and c["zone"] not in ("UNKNOWN",):
                    self.zone_mismatch_far += 1
        self.py_zones.add(py["zone"])
        self.c_zones.add(c["zone"])
        if not (math.isnan(py["rel_left"]) or math.isnan(c["rel_left"])):
            self._track("rel_left", abs(py["rel_left"] - c["rel_left"]), t)
            self._track("rel_up", abs(py["rel_up"] - c["rel_up"]), t)
        # behaviour-rework attention outputs (strict: a glance-class difference is excused only on a
        # frame whose zone already differs at a boundary, which the zone check above bounds)
        if py["glance_class"] != c["glance_class"] and py["zone"] == c["zone"]:
            self._track("glance_class", 1.0, t)
        self._track("exposure", abs(py["exposure"] - c["exposure"]), t)
        self._track("glances60", abs(py["glances60"] - c["glances60"]), t)
        if py["road60"] is not None and c["road60"] is not None:
            self._track("road60", abs(py["road60"] - c["road60"]), t)
        elif (py["road60"] is None) != (c["road60"] is None):
            self._track("road60_validity", 1.0, t)
        if math.isfinite(py["hpd"]) and math.isfinite(c["hpd"]):
            self._track("hpd", abs(py["hpd"] - c["hpd"]), t)
            self.min_hpd = min(self.min_hpd, py["hpd"], c["hpd"])
        elif math.isfinite(py["hpd"]) != math.isfinite(c["hpd"]):
            self._track("hpd_validity", 1.0, t)
        self.test.assertEqual(py["eyes_readable"], c["eyes_readable"], f"{self.label} t={t:.2f} eyes_readable")
        if py["perclos_long"] is not None and c["perclos_long"] is not None:
            self._track("perclos_long", abs(py["perclos_long"] - c["perclos_long"]), t)
        elif (py["perclos_long"] is None) != (c["perclos_long"] is None):
            self._track("perclos_long_validity", 1.0, t)
        if py["level"] != c["level"]:
            self._track("level", 1.0, t)
        self._track("buffer", abs(py["buffer"] - c["buffer"]), t)
        self._track("offroad", abs(py["offroad"] - c["offroad"]), t)
        if py["perclos"] is not None and c["perclos"] is not None:
            self._track("perclos", abs(py["perclos"] - c["perclos"]), t)
        elif (py["perclos"] is None) != (c["perclos"] is None):
            self._track("perclos_validity", 1.0, t)
        self._track("openness", abs(py["openness"] - c["openness"]), t)
        self._track("score", abs(py["score"] - c["score"]), t)
        self.py_events += py["events"]
        self.c_events += c["events"]
        if py["voiced"] is not None:
            self.py_voiced.append(py["voiced"])
        if c["voiced"] is not None:
            self.c_voiced.append(c["voiced"])

    TOL = {"ref_yaw": 0.3, "ref_pitch": 0.3, "rel_left": 0.2, "rel_up": 0.2, "buffer": 0.1, "offroad": 0.3, "perclos": 0.01,
           "perclos_validity": 0.5, "openness": 0.02, "score": 2.0,
           # behaviour rework: class equal; exposure like the eyes-off-road window; the glance count within
           # one (a glance start sitting on the 60-s window edge); road share like PERCLOS; head pitch dev
           # like the reference
           "glance_class": 0.5, "exposure": 0.3, "glances60": 1.0, "road60": 0.01, "road60_validity": 0.5,
           "hpd": 0.3, "hpd_validity": 0.5, "perclos_long": 0.01, "perclos_long_validity": 0.5,
           "level": 0.5}   # the drowsiness level equal (a transition may land one frame apart)
    TRANSITION_SLACK = 3   # frames per metric allowed beyond the tolerance (threshold / bin-edge crossings under float32)

    def _track(self, key, value, t):
        if key not in self.worst or value > self.worst[key][0]:
            self.worst[key] = (value, t)
        if value > self.TOL[key]:
            self.over[key] = self.over.get(key, 0) + 1

    def finish(self, duration_s: float):
        w = {k: v[0] for k, v in self.worst.items()}
        msg = f"{self.label}: worst {json.dumps({k: round(v, 4) for k, v in w.items()})} frames over tolerance {self.over}"
        for key in self.TOL:
            self.test.assertLessEqual(self.over.get(key, 0), self.TRANSITION_SLACK, f"{key}: {msg}")
        self.test.assertLessEqual(self.conf_mismatch_frames, 4, f"{self.label}: confidence transitions differ on {self.conf_mismatch_frames} frames")
        self.test.assertLessEqual(self.zone_mismatch, max(1, int(0.01 * self.frames)), f"{self.label}: zone mismatches {self.zone_mismatch} / {self.frames}")
        self.test.assertEqual(self.zone_mismatch_far, 0, f"{self.label}: zone mismatches not explained by a boundary")
        unmatched_py, unmatched_c = match_events(self.py_events, self.c_events)
        allowed = max(1, int(math.ceil(duration_s / 600.0)))
        self.test.assertLessEqual(len(unmatched_py), allowed, f"{self.label}: Python events without a C twin: {unmatched_py[:5]}")
        self.test.assertLessEqual(len(unmatched_c), allowed, f"{self.label}: C events without a Python twin: {unmatched_c[:5]}")
        up, uc = match_events([{"type": v["type"], "t": v["t"], "detail": ""} for v in self.py_voiced],
                              [{"type": v["type"], "t": v["t"], "detail": ""} for v in self.c_voiced])
        self.test.assertEqual((len(up), len(uc)), (0, 0), f"{self.label}: voiced alerts differ: py {up[:3]} c {uc[:3]}")
        return {"frames": self.frames, "events_py": len(self.py_events), "events_c": len(self.c_events), "voiced": len(self.py_voiced),
                "zone_mismatch": self.zone_mismatch, "worst": {k: round(v, 4) for k, v in w.items()}, "frames_over_tol": self.over,
                "unmatched": [len(unmatched_py), len(unmatched_c)]}


@unittest.skipUnless(LBW_DENSE.is_file() and LBW_FIXTURE.is_file(), "LBW dense archive / prediction fixture not available")
class LbwRulesParityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = load_lib()
        cls.mean = np.asarray(load_metadata()["subject_stats"]["training_mean"], dtype=np.float64)
        cls.sessions = {s.session_id: s for s in load_lbw(sessions=SESSIONS)}

    def _run_session(self, session):
        py = DriverMonitor(gaze_model=False)
        feats = session_features(session, py.eye_gate)
        cm = CMonitor(self.lib, self.mean)
        asserter = ParityAsserter(self, session.session_id)
        c_time = 0.0
        for k in range(len(session)):
            f = feats[k]
            g = session.gaze_pred[k] if f.face_present else None
            r = session.rotation[k] if f.face_present else None
            tk = f32(session.t[k])
            f.t = tk
            out_py = py.process_prediction(tk, g, r, f)
            t0 = time.perf_counter()
            out_c = cm.process_prediction(tk, session.landmarks[k] if f.face_present else None, session.width, session.height, session.focal_scale, g, r)
            c_time += time.perf_counter() - t0
            asserter.compare(py_snapshot(out_py), out_c)
        summary = asserter.finish(float(session.t[-1] - session.t[0]))
        summary["c_us_per_frame"] = round(1e6 * c_time / max(1, len(session)), 1)
        return summary

    def test_sessions(self):
        report = {}
        for sid in SESSIONS:
            self.assertIn(sid, self.sessions)
            report[sid] = self._run_session(self.sessions[sid])
        print("\nC rules parity:", json.dumps(report, indent=1))

    def test_full_c_pipeline_matches_python_pipeline(self):
        """The FULL C pipeline (landmarks -> inputs -> gazenet f16 / bf16 K-V -> rules) against the
        full Python pipeline (the same landmarks -> ONNX float32 -> rules, both with the deployment
        eyes-open-gated bounded-window statistic).  The cached fixture predictions cannot serve here:
        they carry the research protocol's all-frames expanding statistic."""

        if not WEIGHTS_F16.is_file():
            self.skipTest("f16 weight blob missing")
        from dms.landmarks import LandmarkFrame

        session = self.sessions[SESSIONS[1]]
        lib = self.lib
        blob = np.fromfile(WEIGHTS_F16, dtype=np.uint8)
        ctx = ctypes.create_string_buffer(int(lib.gazenet_sizeof()))
        ws = np.zeros(int(lib.gazenet_workspace_bytes(2)) + 64, dtype=np.uint8)
        self.assertEqual(lib.gazenet_init(ctx, blob.ctypes.data, blob.nbytes, ws.ctypes.data, ws.nbytes, 2), 0)

        class Net:
            pass

        net = Net()
        net.ctx = ctx
        full = CMonitor(lib, self.mean, net)
        py = DriverMonitor()   # the ONNX bundle, tta off (the deployment default)
        py.cfg.front_end.focal_scale = session.focal_scale
        # the network paths differ (ONNX float32 vs f16 weights with bfloat16 keys / values, float32
        # histogram medians in the subject statistic): a few more knife-edge frames are expected
        asserter = ParityAsserter(self, "full-C-vs-full-Python", slack=8)
        c_time = 0.0
        for k in range(len(session)):
            lm = session.landmarks[k].astype(np.float32)
            tk = f32(session.t[k])
            out_py = py.process(LandmarkFrame(t=tk, landmarks=lm, width=session.width, height=session.height, face_present=True, score=1.0))
            t0 = time.perf_counter()
            out_c = full.process(tk, lm, session.width, session.height, session.focal_scale)
            c_time += time.perf_counter() - t0
            asserter.compare(py_snapshot(out_py), out_c)
        summary = asserter.finish(float(session.t[-1] - session.t[0]))
        summary["c_us_per_frame_full"] = round(1e6 * c_time / max(1, len(session)), 1)
        print("\nfull C pipeline vs full Python pipeline:", json.dumps(summary))


class SyntheticRulesParityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = load_lib()
        cls.mean = np.asarray(load_metadata()["subject_stats"]["training_mean"], dtype=np.float64)

    def _run(self, label, frames, duration_s, speed_kmh: float | None = None):
        py = DriverMonitor(gaze_model=False)
        cm = CMonitor(self.lib, self.mean)
        py.set_vehicle_speed(speed_kmh)
        cm.set_vehicle_speed(speed_kmh)
        asserter = ParityAsserter(self, label)
        for (t, g, r, f) in frames:
            t = f32(t)
            f.t = t
            out_py = py.process_prediction(t, g, r, f)
            out_c = cm.process_features(t, f, g, r)
            asserter.compare(py_snapshot(out_py), out_c)
        self.last = asserter
        return asserter.finish(duration_s)

    def test_behaviour_scenarios(self):
        """The behaviour-flagging rework (docs/DESIGN.md §5): the head-pitch LOOK_DOWN / LOOK_UP
        override (with a usable gaze, with lowered lids, hysteresis), the glance classes and their
        limits (lateral with and without the vehicle speed, a passenger stare beyond 60 deg) and
        the phone pattern on LAP / LOOK_DOWN dwells.  Each scenario starts with 130 s of normal
        driving (CONFIRMED reference, resting head pose) and ends with 15 s back on the road."""

        from synthetic import SyntheticDriver

        fps = 30.0

        def secs(d, s, **kw):
            return [d.frame(**kw) for _ in range(int(round(s * fps)))]

        def texting(d):
            frames = []
            for _ in range(4):   # head dropped toward the phone, eyes in the lap
                frames += secs(d, 1.2, up=-40.0, head_up=-18.0)
                frames += secs(d, 3.0)
            return frames

        cases = [
            # label, seed, body, speed, zone both sides must report, event types both sides must emit, types neither may emit
            ("lap-look-road-gaze", 11, lambda d: secs(d, 3.5, head_up=-18.0), None, "LOOK_DOWN", {"LONG_GLANCE"}, set()),
            ("lowered-lid-look-down", 12, lambda d: secs(d, 4.0, up=-30.0, head_up=-20.0, ear=0.17), None, "LOOK_DOWN", {"LONG_GLANCE"}, set()),
            ("look-down-hysteresis", 13, lambda d: secs(d, 1.5, head_up=-15.0) + secs(d, 2.5, head_up=-10.5) + secs(d, 2.0, head_up=-5.0)
             + secs(d, 2.0, head_up=-10.0), None, "LOOK_DOWN", {"LONG_GLANCE"}, set()),
            ("look-up", 14, lambda d: secs(d, 4.0, up=5.0, head_up=24.0), None, "LOOK_UP", {"LONG_GLANCE"}, set()),
            ("lateral-13s", 15, lambda d: secs(d, 13.0, left=45.0, up=12.0), None, "OTHER", {"LONG_GLANCE"}, {"PROLONGED_STARE"}),
            ("lateral-13s-50kmh", 15, lambda d: secs(d, 13.0, left=45.0, up=12.0), 50.0, "OTHER", {"LONG_GLANCE", "PROLONGED_STARE"}, set()),
            ("passenger-stare", 16, lambda d: secs(d, 8.0, left=-70.0, up=10.0), None, "PASSENGER", {"LONG_GLANCE", "PROLONGED_STARE"}, set()),
            ("texting", 17, texting, None, "LAP", {"PHONE_PATTERN"}, set()),
        ]
        report = {}
        for label, seed, body, speed, zone, expect, forbid in cases:
            with self.subTest(label):
                d = SyntheticDriver(fps=fps, seed=seed)
                frames = secs(d, 130.0) + body(d) + secs(d, 15.0)
                summary = self._run(label, frames, frames[-1][0] - frames[0][0], speed_kmh=speed)
                a = self.last
                py_types = {e["type"] for e in a.py_events}
                c_types = {e["type"] for e in a.c_events}
                self.assertIn(zone, a.py_zones, f"{label}: Python never reported {zone}")
                self.assertIn(zone, a.c_zones, f"{label}: C never reported {zone}")
                self.assertLessEqual(expect, py_types, f"{label}: Python events {sorted(py_types)}")
                self.assertLessEqual(expect, c_types, f"{label}: C events {sorted(c_types)}")
                self.assertFalse(forbid & (py_types | c_types), f"{label}: forbidden events present")
                summary["voiced_types"] = sorted({v["type"] for v in a.py_voiced})
                report[label] = summary
        print("\nsynthetic behaviour-rework parity:", json.dumps(report, indent=1))

    def test_calibration_scenarios(self):
        from synthetic import SyntheticDriver

        # normal driving, a 90-s lap stare (eyes down), an 8-degree camera bump, a driver change after a 90-s gap
        d = SyntheticDriver(fps=30.0, seed=3)
        frames = []
        frames += [d.frame() for _ in range(int(150 * 30))]
        frames += [d.frame(left=0.0, up=-35.0, head_follow=0.3) for _ in range(int(90 * 30))]
        frames += [d.frame() for _ in range(int(60 * 30))]
        d.yaw0 += 8.0
        frames += [d.frame() for _ in range(int(150 * 30))]
        frames += [d.frame(face=False) for _ in range(int(90 * 30))]
        d.iris_x0, d.iris_y0, d.ear_open, d.yaw0, d.pitch0 = 0.03, 0.04, 0.27, -6.0, 2.0
        frames += [d.frame() for _ in range(int(120 * 30))]
        summary = self._run("calibration-scenarios", frames, frames[-1][0] - frames[0][0])
        print("\nsynthetic calibration parity:", json.dumps(summary))

    def test_glance_and_drowsiness_scenarios(self):
        from synthetic import SyntheticDriver
        import synth_streams as S

        d = SyntheticDriver(fps=30.0, seed=5)
        frames = [d.frame() for _ in range(int(130 * 30))]
        for _ in range(3):   # quick lap glances -> phone pattern
            frames += [d.frame(left=0.0, up=-40.0) for _ in range(int(0.6 * 30))]
            frames += [d.frame() for _ in range(int(3.0 * 30))]
        frames += [d.frame(left=-25.0, up=-20.0, head_follow=0.3) for _ in range(int(7 * 30))]   # long glance -> stare
        frames += [d.frame() for _ in range(int(20 * 30))]
        frames += [d.frame(left=-30.0, up=15.0) for _ in range(int(4.5 * 30))]                    # rear-view mirror
        frames += [d.frame() for _ in range(int(10 * 30))]
        frames += [d.frame(eyes_open=False) for _ in range(int(4 * 30))]                          # microsleep / sleep
        frames += [d.frame() for _ in range(int(20 * 30))]
        frames += [d.frame(mar=0.75) for _ in range(int(3 * 30))]                                  # yawn
        frames += [d.frame() for _ in range(int(20 * 30))]
        summary = self._run("glances-drowsiness", frames, frames[-1][0] - frames[0][0])
        print("\nsynthetic glance / drowsiness parity:", json.dumps(summary))
        # drowsiness-only streams (no gaze): the synthetic feature generators of tools/synth_streams.py
        for name, stream in (("drowsy", S.drowsy(30.0, 240.0)), ("microsleep", S.microsleep(30.0, closure_s=8.0)), ("normal-5hz", S.normal_driving(5.0, 180.0))):
            frames = [(f.t, None, None, f) for f in stream]
            summary = self._run(name, frames, frames[-1][0] - frames[0][0])
            print(f"synthetic {name} parity:", json.dumps(summary))

    def test_drowsiness_rework_streams(self):
        """The drowsiness rework (docs/DESIGN.md §6) on the drowsiness-only generators of
        tools/synth_streams.py (head_pitch 0 = the resting pose; the features carry the head
        direction), at 30 and 5 Hz: the look-down guard (lowered lids while looking down), nodding
        off (a closure at the baseline pose, then the head drops), open-eye head dips (no nods),
        drowsiness with recovery (level hysteresis, DROWSINESS_RECOVERED; a severe variant) and one
        bad minute (the 180-s PERCLOS keeps the level at ALERT).  A steady forward gaze (5 / -3 deg
        with 2-deg noise) goes with every frame: the calibration learns the resting head pose only
        from usable-gaze frames, and without it the monitor would never pass a head pitch
        deviation to the drowsiness rules.  Strict: the ordinary tolerances, no relaxation."""

        import synth_streams as S
        from dms.util import angles_to_vector

        generators = [
            ("look-down-lowered-lids", S.look_down_lowered_lids, {}),
            # 150 s at the baseline pose first: the generator's per-frame head noise reads as ~67 deg/s of
            # head speed at 30 Hz, so the calibration needs longer to learn the resting head pose
            ("nodding-off", S.nodding_off, {"pre_s": 150.0}),
            ("open-eye-head-dips", S.open_eye_head_dips, {}),
            ("drowsy-then-recover", S.drowsy_then_recover, {}),
            ("drowsy-then-recover-severe", S.drowsy_then_recover, {"severe": True}),
            ("single-bad-minute", S.single_bad_minute, {}),
        ]
        # the streams whose head pitch must actually reach the look-down guard (<= -look_down_deg)
        head_down_streams = {"look-down-lowered-lids", "nodding-off", "open-eye-head-dips"}
        look_down = DmsConfig().attention.look_down_deg
        report = {}
        for fps in (30.0, 5.0, 1.0):   # 1 Hz: the ESP32's mesh-only regime (the pitch median's < 3-sample raw path)
            for name, gen, kw in generators:
                label = f"{name}-{int(fps)}hz"
                with self.subTest(label):
                    stream = gen(fps, **kw)
                    rng = np.random.default_rng(99)
                    frames = [(f.t, angles_to_vector(5.0 + rng.normal(0.0, 2.0), -3.0 + rng.normal(0.0, 2.0)), None, f) for f in stream]
                    summary = self._run(label, frames, frames[-1][0] - frames[0][0])
                    a = self.last
                    if name in head_down_streams:
                        self.assertLessEqual(a.min_hpd, -look_down, f"{label}: the head pitch deviation never reached the look-down guard")
                    summary["event_types"] = sorted({e["type"] for e in a.py_events if e["type"] != "BLINK"})
                    report[label] = summary
        print("\nsynthetic drowsiness-rework parity:", json.dumps(report, indent=1))


if __name__ == "__main__":
    unittest.main()
