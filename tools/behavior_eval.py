#!/usr/bin/env python3
"""Verification of the behaviour rules (docs/DESIGN.md §9): false positives and detections.

1. Look Both Ways replay (75 sessions, 28 attentive drivers, 5 Hz).  Every labelled LBW frame is
   gaze ON THE ROAD SCENE (the Tobii point registered into the forward camera; off-scene frames are
   dropped), so every voiced alert is a false positive.  Reported per hour by type and by where the
   driver truly looked (windshield / side / down / far).
2. Synthetic negatives (normal driving: scanning, mirror / cluster / shoulder checks, passenger
   talk, singing, head bobbing, brief looks down, intersection side looks, blinking) at 30 / 5 / 1 Hz:
   the gate is ZERO voiced alerts and no closure-family event.
3. Synthetic positives (lap look, texting pattern, lowered-lid phone look, side / passenger stare,
   microsleep, sleep, eyes closed, nodding off, drowsiness, visual time-sharing, driver absent):
   the expected alert must be voiced within its latency and the forbidden ones must not appear
   (gating at 30 / 5 Hz; 1 Hz is reported).

    python tools/behavior_eval.py                    # everything -> artifacts/behavior_eval.json
    python tools/behavior_eval.py --skip-lbw         # synthetic battery only (seconds)
    python tools/behavior_eval.py --fps 30 5 1
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "tools"))

from dms.alerts import EventType, Severity  # noqa: E402
from dms.config import DmsConfig  # noqa: E402
from dms.monitor import DriverMonitor  # noqa: E402
from synthetic import SyntheticDriver  # noqa: E402

WARMUP_S = 150.0
EAR_OPEN = 0.32
CLOSURE_FAMILY = {EventType.PROLONGED_CLOSURE, EventType.MICROSLEEP, EventType.SLEEP, EventType.EYES_CLOSED}


# ------------------------------------------------------------------------------ synthetic runner
class Run:
    """One synthetic driver through a fresh monitor: WARMUP_S of normal driving (calibration), then
    the scenario.  Keyword values may be callables of the frame time (oscillations)."""

    def __init__(self, fps: float, seed: int = 0, speed: float | None = None, blink_period_s: float = 4.0):
        self.cfg = make_config()
        self.mon = DriverMonitor(self.cfg, gaze_model=False)
        if speed is not None:
            self.mon.set_vehicle_speed(speed)
        self.d = SyntheticDriver(fps=fps, seed=seed)
        self.fps = fps
        self.blink_period_s = blink_period_s
        self.outs = []
        self.seg(WARMUP_S)
        self.t_test = self.d.t
        self.confidence_at_test = self.outs[-1].confidence
        self.t_mark: float | None = None

    def seg(self, seconds: float, **kw) -> None:
        for _ in range(int(round(seconds * self.fps))):
            t = self.d.t
            k = {key: (v(t) if callable(v) else v) for key, v in kw.items()}
            if self.blink_period_s and "ear" not in k and k.get("eyes_open", True) and k.get("face", True) and self._in_blink(t):
                k["ear"] = 0.06    # a 150-ms blink about every blink_period_s
            tt, g, r, f = self.d.frame(**k)
            self.outs.append(self.mon.process_prediction(tt, g, r, f))

    def _in_blink(self, t: float) -> bool:
        """Blink k starts at k * period + a golden-ratio jitter, so a slow frame clock samples blinks
        at their real duty cycle (~4 %) instead of hitting every one (a phase-locked 1-Hz stream
        would read a PERCLOS of 0.25 from normal blinking)."""

        p = self.blink_period_s
        k = math.floor(t / p)
        for kk in (k - 1, k):
            start = kk * p + 0.8 * p * ((kk * 0.6180339887) % 1.0)
            if start <= t <= start + 0.15:
                return True
        return False

    def mark(self) -> None:
        self.t_mark = self.d.t

    def after(self, t0: float):
        return [o for o in self.outs if o.t >= t0]

    def voiced(self, t0: float):
        return [o.voiced for o in self.after(t0) if o.voiced is not None]

    def events(self, t0: float):
        return [e for o in self.after(t0) for e in o.events]


def _sin(amp: float, hz: float, offset: float = 0.0):
    return lambda t: offset + amp * math.sin(2.0 * math.pi * hz * t)


# negatives: (name, builder) - builder(run) plays the scenario after the warm-up
def n_scanning(r):
    for i in range(12):
        r.seg(8.5)
        r.seg(1.5, left=18.0 if i % 2 else -18.0, head_follow=0.3)   # lane / road-scene scan inside the windshield


def n_mirrors(r):
    for _ in range(6):
        r.seg(6.0); r.seg(1.0, left=-30.0, up=15.0)       # rear-view mirror
        r.seg(5.0); r.seg(0.8, left=50.0, up=-5.0)        # left mirror
        r.seg(5.0); r.seg(1.0, left=-60.0, up=-5.0)       # right mirror


def n_cluster(r):
    for _ in range(8):
        r.seg(8.8); r.seg(1.2, up=-20.0, head_follow=0.1)  # eye-only speedometer check


def n_shoulder(r):
    for _ in range(6):
        r.seg(10.0); r.seg(1.0, left=70.0, head_follow=0.8)


def n_passenger_talk(r):
    for _ in range(4):
        r.seg(10.0); r.seg(2.0, left=-45.0, head_follow=0.6)
        r.seg(8.0); r.seg(1.2, left=-70.0, up=10.0, head_follow=0.7)


def n_talking_singing(r):
    r.seg(60.0, mar=_sin(0.175, 4.0, 0.375))                   # talking: MAR 0.2-0.55 at 4 Hz
    for _ in range(10):
        r.seg(4.0); r.seg(1.0, mar=0.8)                        # sung vowels held 1 s


def n_head_bob(r):
    r.seg(90.0, up=_sin(6.0, 1.5), head_follow=1.0)          # rough road: head pitch +-6 deg


def n_brief_phone_check(r):
    for _ in range(4):
        r.seg(28.0); r.seg(1.5, up=-36.0, head_follow=0.5, ear=0.6 * EAR_OPEN)   # 1.5-s glance down, lids lowered


def n_lowered_lid_look(r):
    for _ in range(3):
        r.seg(35.0); r.seg(2.5, up=-36.0, head_follow=0.5, ear=0.35 * EAR_OPEN)  # looks "closed" to the EAR


def n_intersection(r):
    r.seg(10.0); r.seg(8.0, left=30.0, head_follow=0.6)       # look left along the crossing road
    r.seg(12.0); r.seg(8.0, left=-35.0, head_follow=0.6)      # then right
    r.seg(30.0)


def n_blinking(r):
    r.seg(180.0)


NEGATIVES = [("scanning", n_scanning), ("mirror_checks", n_mirrors), ("cluster_checks", n_cluster),
             ("shoulder_checks", n_shoulder), ("passenger_talk", n_passenger_talk), ("talking_singing", n_talking_singing),
             ("head_bobbing", n_head_bob), ("brief_phone_checks", n_brief_phone_check), ("lowered_lid_looks", n_lowered_lid_look),
             ("intersection_side_looks", n_intersection), ("blinking", n_blinking)]


# positives: (name, builder, expected type, max latency s from the mark, forbidden types, speed)
def p_lap(r):
    r.seg(10.0); r.mark(); r.seg(3.8, up=-40.0, head_follow=0.5)


def p_texting(r):
    r.seg(10.0); r.mark()
    for _ in range(5):
        r.seg(1.2, up=-40.0, head_follow=0.5, ear=0.6 * EAR_OPEN); r.seg(2.0)


def p_lowered_lid_phone(r):
    r.seg(10.0); r.mark(); r.seg(4.5, up=-40.0, head_follow=0.5, ear=0.35 * EAR_OPEN)


def p_side_stare(r):
    r.seg(10.0); r.mark(); r.seg(13.5, left=35.0, head_follow=0.6)


def p_side_stare_moving(r):
    r.seg(10.0); r.mark(); r.seg(5.0, left=35.0, head_follow=0.6)


def p_passenger_stare(r):
    r.seg(10.0); r.mark(); r.seg(4.0, left=-70.0, up=10.0, head_follow=0.7)


def p_microsleep(r):
    r.seg(10.0); r.mark(); r.seg(2.2, eyes_open=False)


def p_sleep(r):
    r.seg(10.0); r.mark(); r.seg(4.0, eyes_open=False)


def p_eyes_closed(r):
    r.seg(10.0); r.mark(); r.seg(7.0, eyes_open=False)


def p_nodding_off(r):
    r.seg(10.0); r.mark(); r.seg(0.7, eyes_open=False); r.seg(4.0, eyes_open=False, up=-40.0, head_follow=0.5)


def p_drowsy(r):
    r.mark()
    for _ in range(48):
        r.seg(3.8); r.seg(1.2, eyes_open=False)               # 1.2-s droops every 5 s: PERCLOS ~0.24, no microsleep


def p_time_sharing(r):
    r.seg(10.0); r.mark()
    for _ in range(7):
        r.seg(2.5, left=-70.0, up=10.0, head_follow=0.7); r.seg(1.0)   # 2.5-s cabin glances, 1-s road returns


def p_absent(r):
    r.seg(10.0); r.mark(); r.seg(12.0, face=False)


POSITIVES = [
    ("lap_look_3.8s", p_lap, EventType.LONG_GLANCE, 3.5, CLOSURE_FAMILY, None),
    ("texting_pattern", p_texting, EventType.PHONE_PATTERN, 10.0, CLOSURE_FAMILY, None),
    ("lowered_lid_phone_look", p_lowered_lid_phone, EventType.LONG_GLANCE, 3.5, {EventType.MICROSLEEP, EventType.SLEEP, EventType.EYES_CLOSED}, None),
    ("side_stare_13.5s", p_side_stare, EventType.LONG_GLANCE, 12.5, CLOSURE_FAMILY, None),
    ("side_stare_at_50kmh", p_side_stare_moving, EventType.LONG_GLANCE, 4.5, CLOSURE_FAMILY, 50.0),
    ("passenger_stare", p_passenger_stare, EventType.LONG_GLANCE, 3.5, CLOSURE_FAMILY, None),
    ("microsleep", p_microsleep, EventType.MICROSLEEP, 2.0, set(), None),
    ("sleep", p_sleep, EventType.SLEEP, 3.5, set(), None),
    ("eyes_closed", p_eyes_closed, EventType.EYES_CLOSED, 6.5, set(), None),
    ("nodding_off", p_nodding_off, EventType.SLEEP, 3.5, set(), None),
    ("drowsy_perclos", p_drowsy, (EventType.DROWSY, EventType.SEVERE_DROWSY), 100.0, {EventType.MICROSLEEP}, None),
    ("visual_time_sharing", p_time_sharing, EventType.VATS_DISTRACTION, 16.0, CLOSURE_FAMILY, None),
    ("driver_absent", p_absent, EventType.DRIVER_NOT_VISIBLE, 10.5, set(), None),
]


def run_negative(name, builder, fps):
    r = Run(fps)
    builder(r)
    voiced = r.voiced(r.t_test)
    closure = [e for e in r.events(r.t_test) if e.type in CLOSURE_FAMILY]
    warm = [o.voiced for o in r.outs if o.voiced is not None and o.t < r.t_test]
    return {"scenario": name, "fps": fps, "confidence": r.confidence_at_test,
            "voiced": [f"{v.type.value}@{v.t - r.t_test:.1f}({v.detail})" for v in voiced],
            "closure_events": [f"{e.type.value}@{e.t - r.t_test:.1f}" for e in closure],
            "warmup_voiced": [v.type.value for v in warm],
            "pass": not voiced and not closure}


def run_positive(name, builder, expected, latency, forbidden, speed, fps):
    r = Run(fps, speed=speed)
    builder(r)
    want = expected if isinstance(expected, tuple) else (expected,)
    t0 = r.t_mark if r.t_mark is not None else r.t_test
    voiced = r.voiced(t0)
    hits = [v for v in voiced if v.type in want]
    first = (hits[0].t - t0) if hits else math.nan
    bad = sorted({e.type.value for e in r.events(t0) if e.type in forbidden})
    tol = latency + 2.0 / fps
    return {"scenario": name, "fps": fps, "confidence": r.confidence_at_test, "expected": [w.value for w in want],
            "latency_s": None if math.isnan(first) else round(first, 2), "max_latency_s": round(tol, 2),
            "voiced": [f"{v.type.value}@{v.t - t0:.1f}({v.detail})" for v in voiced][:8], "forbidden_seen": bad,
            "pass": bool(hits) and first <= tol and not bad}


# ------------------------------------------------------------------------------ LBW replay
def lbw_replay(max_sessions: int | None, cache: Path | None) -> dict:
    from dms.replay import load_lbw, replay_session, session_features
    from dms.util import relative_angles
    from lbw_replay_eval import label_mode

    sessions = load_lbw(max_sessions=max_sessions)
    feats = None
    if cache is not None and cache.is_file():
        import pickle  # a cache this tool wrote itself (trusted, local)

        feats = pickle.load(cache.open("rb"))
    if feats is None or any(s.session_id not in feats for s in sessions):
        feats = {s.session_id: session_features(s) for s in sessions}
        if cache is not None:
            import pickle

            pickle.dump(feats, cache.open("wb"))
    hours = sum(float(np.sum(np.clip(np.diff(s.t, prepend=s.t[0]), 0, 0.5))) for s in sessions) / 3600.0
    voiced = collections.Counter()
    by_cat = collections.Counter()
    eligible = collections.Counter()
    listing = []
    for s in sessions:
        ref = label_mode(s)[0]
        rel = np.asarray([relative_angles(g, ref) for g in s.gaze_true])
        mon = DriverMonitor(make_config(), gaze_model=False)
        for o in replay_session(mon, s, feats[s.session_id]):
            for e in o.events:
                if e.severity != Severity.INFO and e.extra.get("audible", True):
                    eligible[e.type.value] += 1
            v = o.voiced
            if v is None:
                continue
            sel = (s.t >= v.t_start) & (s.t <= v.t)
            left, up = (float(np.median(rel[sel, 0])), float(np.median(rel[sel, 1]))) if sel.any() else (math.nan, math.nan)
            cat = ("down" if up < -15 else "windshield" if (left / 25.0) ** 2 + (up / 15.0) ** 2 <= 1.0
                   else "side25-60" if abs(left) <= 60 else "far>60") if math.isfinite(left) else "nolabel"
            voiced[v.type.value] += 1
            by_cat[f"{v.type.value}/{cat}"] += 1
            listing.append({"session": s.session_id, "type": v.type.value, "detail": v.detail, "t": round(v.t, 1),
                            "dur": round(v.t - v.t_start, 1), "true_left": round(left, 1), "true_up": round(up, 1), "category": cat})
    return {"sessions": len(sessions), "hours": round(hours, 3), "voiced_per_hour_total": round(sum(voiced.values()) / hours, 3),
            "voiced_per_hour": {k: round(v / hours, 3) for k, v in voiced.most_common()},
            "eligible_per_hour": {k: round(v / hours, 3) for k, v in eligible.most_common()},
            "voiced_by_true_gaze": dict(by_cat.most_common()), "voiced_list": listing}


OVERRIDES: list[tuple[str, str]] = []   # --set section.field=value, applied to every monitor


def _override(text: str) -> str:
    key, sep, value = text.partition("=")
    if not sep or "." not in key:
        raise argparse.ArgumentTypeError("--set expects section.field=value, e.g. attention.lateral_glance_s=10")
    OVERRIDES.append((key.strip(), value.strip()))
    return text


def make_config() -> DmsConfig:
    cfg = DmsConfig()
    for key, value in OVERRIDES:
        section, name = key.split(".", 1)
        sub = getattr(cfg, section)
        current = getattr(sub, name)   # AttributeError on a typo: better than a silent no-op
        setattr(sub, name, type(current)(json.loads(value)) if not isinstance(current, bool) else value.lower() in ("1", "true"))
    cfg.validate()
    return cfg


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", type=_override, action="append", default=[], metavar="SECTION.FIELD=VALUE",
                        help="config override for every monitor (repeatable), e.g. attention.lateral_glance_s=10")
    parser.add_argument("--fps", type=float, nargs="+", default=[30.0, 5.0, 1.0])
    parser.add_argument("--skip-lbw", action="store_true")
    parser.add_argument("--max-sessions", type=int, default=None)
    parser.add_argument("--feats-cache", type=Path, default=None, help="pickle cache of the LBW features (written if missing)")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/behavior_eval.json")
    args = parser.parse_args()
    t0 = time.time()
    result: dict = {"negatives": [], "positives": []}
    for fps in args.fps:
        for name, b in NEGATIVES:
            result["negatives"].append(run_negative(name, b, fps))
        for name, b, exp, lat, forb, speed in POSITIVES:
            result["positives"].append(run_positive(name, b, exp, lat, forb, speed, fps))
    gating_pos = [p for p in result["positives"] if p["fps"] >= 5.0]
    result["summary"] = {
        "negatives_pass": sum(n["pass"] for n in result["negatives"]), "negatives_total": len(result["negatives"]),
        "positives_pass_gating": sum(p["pass"] for p in gating_pos), "positives_total_gating": len(gating_pos),
        "positives_pass_1hz": sum(p["pass"] for p in result["positives"] if p["fps"] < 5.0),
        "positives_total_1hz": sum(1 for p in result["positives"] if p["fps"] < 5.0),
    }
    print("NEGATIVES (gate: no voiced alert, no closure event)")
    for n in result["negatives"]:
        print(f"  {'ok  ' if n['pass'] else 'FAIL'} {n['fps']:4.0f} Hz {n['scenario']:24s} conf {n['confidence']:11s} voiced {n['voiced']} closure {n['closure_events']}")
    print("POSITIVES (gate at >= 5 Hz: expected alert voiced within the latency, no forbidden event)")
    for p in result["positives"]:
        print(f"  {'ok  ' if p['pass'] else 'FAIL'} {p['fps']:4.0f} Hz {p['scenario']:24s} latency {p['latency_s']} (max {p['max_latency_s']}) forbidden {p['forbidden_seen']} voiced {p['voiced'][:4]}")
    if not args.skip_lbw:
        result["lbw"] = lbw_replay(args.max_sessions, args.feats_cache)
        lb = result["lbw"]
        print(f"LBW ({lb['sessions']} sessions, {lb['hours']} h, attentive road-scene gaze): voiced {lb['voiced_per_hour_total']} / h {lb['voiced_per_hour']}")
        print(f"  by true gaze: {lb['voiced_by_true_gaze']}")
    print("summary", json.dumps(result["summary"]), f"({time.time() - t0:.0f} s)")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1, default=float) + "\n")
    print(f"wrote {args.output}")
    ok = result["summary"]["negatives_pass"] == result["summary"]["negatives_total"] and \
        result["summary"]["positives_pass_gating"] == result["summary"]["positives_total_gating"]
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
