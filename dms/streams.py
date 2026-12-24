"""Recorded per-frame input streams (build_engine/streams/*.npz, made by tools/engine_streams.py) -> engine runs.

A stream file holds, per frame: stream id, segment (0 = the drive or the calibration prefix; k >= 1 = a clip replayed from a
copy of the state after the prefix), time, kind (-1 no observation, 0 no face, 1 face), the FRAME fields, the record's image
size (w, h), and the reference runtime's own per-frame outputs (ref_*: state, urgency, calibrated, off-road, level, degraded,
closed, deviations, glance_s, vats_s, PERCLOS 60 s and 180 s) plus its events (JSON). Each file is loaded once and each key read once.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np

from .engine import Engine
from .frame import (F_EYE_OK_L, F_EYE_OK_R, F_FACE, F_GAZE, F_GAZE_RAN, F_HEAD_PITCH, F_HEAD_R, F_LID, F_R_DROWSY, Context, Frame)

ROOT = Path(__file__).resolve().parents[1]
STREAMS = ROOT / "build_engine" / "streams"
STATES = ("ok", "startup", "face_lost", "drowsy", "distracted", "microsleep", "sleep", "unresponsive")
LEVELS = ("both", "one", "head", "lost", "none")


def load(path) -> dict:
    z = np.load(path, allow_pickle=False)
    try:
        d = {k: z[k] for k in z.files}
    finally:
        z.close()
    d["meta"] = json.loads(str(d["meta"]))
    d["events"] = json.loads(str(d["events"]))
    return d


def stream_slices(d):
    """{stream id: {seg: (start, stop)}} (frames of one stream and segment are contiguous)."""
    s, g = d["stream"], d["seg"]
    out = {}
    if len(s) == 0:
        return out
    cut = np.flatnonzero((np.diff(s) != 0) | (np.diff(g) != 0)) + 1
    starts = np.concatenate([[0], cut])
    stops = np.concatenate([cut, [len(s)]])
    for a, b in zip(starts, stops):
        out.setdefault(int(s[a]), {})[int(g[a])] = (int(a), int(b))
    return out


def head_ypr(R, ray=None):
    """The FRAME's head_ypr_deg as the WE2 computes it (firmware/we2/mpgraph mpg_measure.c, mpg_euler): yaw / pitch / roll (deg)
    of Rl = Rn(ray) R, the head rotation against the camera-to-face line of sight (Rn: the roll-free rotation taking the ray
    to the optical axis). Forward f = -Rl[:, 2]; yaw = atan2(f_x, -f_z) (+ = face toward image right), pitch = asin(-f_y)
    (+ = up), roll from the first column. NaN without a finite R or ray (the WE2 sends NaN then)."""
    if R is None or not np.isfinite(R).all() or ray is None or not np.isfinite(ray).all():
        return (math.nan, math.nan, math.nan)
    from .geometry import ray_rotation
    Rl = ray_rotation(np.asarray(ray, float)) @ np.asarray(R, float).reshape(3, 3)
    f = -Rl[:, 2] / np.linalg.norm(Rl[:, 2])
    yaw = math.atan2(f[0], -f[2])
    pitch = math.asin(max(-1.0, min(1.0, -f[1])))
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    a0 = cy * Rl[0, 0] + sy * Rl[2, 0]
    a2 = -sy * Rl[0, 0] + cy * Rl[2, 0]
    z10 = cp * Rl[1, 0] - sp * a2
    return (math.degrees(yaw), math.degrees(pitch), math.degrees(math.atan2(z10, a0)))


def frame_at(d, i):
    """(kind, Frame or None) of frame i."""
    k = int(d["kind"][i])
    t = float(d["t"][i])
    if k < 0:
        return k, t
    if k == 0:
        return k, Frame.no_face(t)
    fl = F_FACE | F_LID | F_GAZE_RAN       # the gaze model ran on every recorded face frame
    g = d["gaze"][i]
    if np.isfinite(g).all():
        fl |= F_GAZE
    R = d["head_R"][i]
    if np.isfinite(R).all():
        fl |= F_HEAD_R
    eok = d["eye_ok"][i]
    fl |= (F_EYE_OK_R if eok[0] else 0) | (F_EYE_OK_L if eok[1] else 0)
    if math.isfinite(d["r_drowsy"][i]):
        fl |= F_R_DROWSY
    if math.isfinite(d["head_pitch"][i]):
        fl |= F_HEAD_PITCH
    fr = Frame(t=t, flags=fl, gaze=tuple(g), ray=tuple(d["ray"][i]), head_R=tuple(R), lid=tuple(d["lid"][i]), resid=float(d["resid"][i]),
               r_drowsy=float(d["r_drowsy"][i]), head_pitch_deg=float(d["head_pitch"][i]), face_box=tuple(d["face_box"][i]),
               eye_px=tuple(d["eye_px"][i]), iod_px=float(d["iod_px"][i]), head_ypr_deg=head_ypr(R, d["ray"][i]), lm_box=tuple(d["lm_box"][i]),
               mar=float(d["mar"][i]), img_w=_size(d, "w", i, 640), img_h=_size(d, "h", i, 480))
    return k, fr


def _size(d, key, i, default):
    """The record's image size of frame i (streams before 2026-11-29 did not store it: default)."""
    if key not in d:
        return default
    v = float(d[key][i])
    return int(round(v)) if math.isfinite(v) and v > 0 else default


def run_range(eng, d, a, b, ctx_fn=None, keep=True):
    outs = []
    for i in range(a, b):
        k, fr = frame_at(d, i)
        ctx = ctx_fn(i) if ctx_fn is not None else Context()
        o = eng.no_data(fr, ctx) if k < 0 else eng.step(fr, ctx)
        if keep:
            outs.append(o)
        else:
            outs.append(_slim(o))
    return outs


def _slim(o):
    o.core = dict(calibrated=o.core.get("calibrated"), events=o.core.get("events"), alert=o.core.get("alert"), perclos=o.core.get("perclos"))
    return o


def engine_for(cfg, startup_s=None):
    c = copy.deepcopy(cfg)
    if startup_s is not None:
        c["runtime"]["startup_s"] = min(c["runtime"]["startup_s"], startup_s)
        c["calibration"]["startup_s"] = min(c["calibration"]["startup_s"], startup_s)
    return Engine(c)


def run_stream(d, sl, cfg, startup_s=None, ctx_fn=None, keep=True):
    """Run one stream: segment 0, then every clip segment from a copy of the engine after segment 0.
    Returns {seg: [EngineOut per frame]}."""
    eng = engine_for(cfg, startup_s)
    a, b = sl[0]
    res = {0: run_range(eng, d, a, b, ctx_fn, keep)}
    for seg in sorted(k for k in sl if k != 0):
        e2 = copy.deepcopy(eng)
        a, b = sl[seg]
        res[seg] = run_range(e2, d, a, b, ctx_fn, keep)
    return res


# ------------------------------------------------------------------------------------------------ equivalence
def ref_events_by_frame(d):
    """{frame index: [(source, kind, cause_or_state, t, onset)]} from the reference run (alert 'enter' kept, 'leave' dropped)."""
    out = {}
    for e in d["events"]:
        out.setdefault(int(e[0]), []).append(tuple(e[1:]))
    return out


def eng_events(o):
    ev = []
    for e in o.core["events"]:
        if e["source"] == "alert" and e["kind"] != "enter":
            continue
        ev.append((e["source"], e["kind"], str(e.get("cause", e.get("state", ""))), float(e["t"]), float(e.get("onset", e["t"]))))
    return ev


def compare(d, sl, outs, ref_ev, tol=1e-6):
    """Frame-by-frame comparison of one stream's engine outputs with the reference outputs. Returns a dict of mismatch
    counts and the first mismatch (or None)."""
    res = dict(frames=0, state=0, urgency=0, calibrated=0, offroad=0, level=0, degraded=0, closed=0, dev=0, timers=0, events=0, first=None,
               max_dev_diff_deg=0.0, max_timer_diff=0.0)
    timer_keys = [k for k in (("glance_s", "ref_glance_s"), ("vats_s", "ref_vats_s"), ("perclos60", "ref_perclos60"), ("perclos180", "ref_perclos180"))
                  if k[1] in d]
    for seg, (a, b) in sl.items():
        for j, i in enumerate(range(a, b)):
            o = outs[seg][j]
            c = o.core
            res["frames"] += 1
            checks = (("state", STATES.index(c["alert"]) == d["ref_alert"][i]), ("urgency", c["urgency"] == d["ref_urgency"][i]),
                      ("calibrated", bool(c["calibrated"]) == bool(d["ref_calibrated"][i])),
                      ("offroad", (-1 if c["offroad"] is None else int(bool(c["offroad"]))) == d["ref_offroad"][i]),
                      ("level", LEVELS.index(c["level"]) == d["ref_level"][i]), ("degraded", bool(c["degraded"]) == bool(d["ref_degraded"][i])),
                      ("closed", bool(c["closed"]) == bool(d["ref_closed"][i])))
            for name, ok in checks:
                if not ok:
                    res[name] += 1
                    if res["first"] is None:
                        res["first"] = dict(frame=i, seg=seg, what=name, t=float(d["t"][i]))
            for key, rk in (("dev_yaw", "ref_dev_yaw"), ("dev_pitch", "ref_dev_pitch"), ("head_yaw", "ref_head_yaw"), ("head_pitch", "ref_head_pitch")):
                v, r = c[key], d[rk][i]
                if math.isfinite(v) != math.isfinite(r) or (math.isfinite(v) and abs(v - r) > 1e-4):
                    res["dev"] += 1
                    if res["first"] is None:
                        res["first"] = dict(frame=i, seg=seg, what=key, t=float(d["t"][i]), engine=v, ref=float(r))
                elif math.isfinite(v):
                    res["max_dev_diff_deg"] = max(res["max_dev_diff_deg"], abs(v - r))
            for key, rk in timer_keys:
                v = c["perclos"].get(60.0 if key == "perclos60" else 180.0, math.nan) if key.startswith("perclos") else c[key]
                r = float(d[rk][i])
                if math.isfinite(v) != math.isfinite(r) or (math.isfinite(v) and abs(v - r) > 1e-9):
                    res["timers"] += 1
                    if res["first"] is None:
                        res["first"] = dict(frame=i, seg=seg, what=key, t=float(d["t"][i]), engine=v, ref=r)
                elif math.isfinite(v):
                    res["max_timer_diff"] = max(res["max_timer_diff"], abs(v - r))
            ee = eng_events(o)
            rr = ref_events_by_frame_cached(ref_ev, i)
            if not _same_events(ee, rr, tol):
                res["events"] += 1
                if res["first"] is None:
                    res["first"] = dict(frame=i, seg=seg, what="events", t=float(d["t"][i]), engine=ee, ref=rr)
    return res


def ref_events_by_frame_cached(ref_ev, i):
    return ref_ev.get(i, [])


def _same_events(a, b, tol):
    if len(a) != len(b):
        return False
    key = lambda e: (e[0], e[1], e[2])  # noqa: E731
    for x, y in zip(sorted(a, key=key), sorted(b, key=key)):
        if key(x) != key(y) or abs(x[3] - y[3]) > tol or abs(x[4] - y[4]) > tol:
            return False
    return True
