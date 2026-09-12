#!/usr/bin/env python3
"""Synthetic drift / re-calibration scenarios built from real Look Both Ways sessions
(docs/DESIGN.md §9): a camera bump, a driver change, a slow drift and a long lap stare.
Each scenario prints what happened and asserts the calibrator's required response.

    python tools/drift_scenarios.py            # all scenarios (exit code 1 if an assertion fails)
"""

from __future__ import annotations

import argparse
import copy
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from dms.alerts import EventType  # noqa: E402
from dms.config import DmsConfig  # noqa: E402
from dms.monitor import DriverMonitor, FrameFeatures  # noqa: E402
from dms.replay import Session, load_lbw, replay_session, session_features  # noqa: E402
from dms.util import angles_to_vector, angular_distance_deg, unit, vector_to_angles  # noqa: E402
from lbw_replay_eval import label_mode  # noqa: E402


def yaw_rotation(deg: float) -> np.ndarray:
    a = math.radians(deg)
    return np.asarray([[math.cos(a), 0.0, math.sin(a)], [0.0, 1.0, 0.0], [-math.sin(a), 0.0, math.cos(a)]])


def rotate_feature(f: FrameFeatures, R: np.ndarray) -> FrameFeatures:
    if f.head_dir is None:
        return f
    d = unit(R @ np.asarray(f.head_dir, dtype=np.float64))
    y, p = vector_to_angles(d)
    return replace(f, head_dir=d, head_yaw=y, head_pitch=p)


def oracle_forward(session: Session, gaze: np.ndarray | None = None) -> np.ndarray:
    ref_true, _, _ = label_mode(session)
    g = session.gaze_pred if gaze is None else gaze
    near = np.asarray([angular_distance_deg(session.gaze_true[k], ref_true) <= 5.0 for k in range(len(session))])
    return unit(g[near].mean(axis=0))


def dense_sessions(sessions: list[Session], min_span: float = 200.0) -> list[Session]:
    out = []
    for s in sessions:
        span = float(s.t[-1] - s.t[0])
        covered = float(np.clip(np.diff(s.t), 0, 0.5).sum())
        if span >= min_span and covered >= 0.9 * span:
            out.append(s)
    return out


def reference_track(outs) -> list[tuple[float, np.ndarray | None, str]]:
    return [(o.t, None if math.isnan(o.reference_yaw) else angles_to_vector(o.reference_yaw, o.reference_pitch), o.confidence) for o in outs]


def ref_at(track, t):
    best = None
    for tt, r, c in track:
        if tt <= t:
            best = r
    return best


def events_of(outs, kind: EventType):
    return [e for o in outs for e in o.events if e.type == kind]


# ------------------------------------------------------------------------------------ scenarios
def scenario_bump(session: Session, cfg: DmsConfig, feats, bump_deg: float = 8.0, t_bump: float = 120.0) -> bool:
    R = yaw_rotation(bump_deg)
    gaze = session.gaze_pred.copy()
    f2 = list(feats)
    for k in range(len(session)):
        if session.t[k] >= t_bump:
            gaze[k] = R @ gaze[k]
            f2[k] = rotate_feature(feats[k], R)
    m = DriverMonitor(cfg, gaze_model=False)
    outs = replay_session(m, session, f2, gaze_override=gaze)
    track = reference_track(outs)
    oracle = oracle_forward(session)
    before = ref_at(track, t_bump - 1.0)
    target = unit(R @ oracle)
    recal = events_of(outs, EventType.RECALIBRATED)
    cc = cfg.calibration
    deadline = t_bump + cc.recal_persist_s + cc.tau_short_s + 30.0
    final = track[-1][1]
    err_before = angular_distance_deg(before, oracle) if before is not None else math.nan
    err_final = angular_distance_deg(final, target) if final is not None else math.nan
    t_recal = recal[0].t if recal else math.nan
    # the reference must have moved to the new mode either by replacement or by drift
    moved_t = next((tt for tt, r, c in track if tt >= t_bump and r is not None and angular_distance_deg(r, target) <= 2.0), math.nan)
    ok = (err_before <= 2.0) and (err_final <= 2.0) and (moved_t <= deadline)
    print(f"[bump {bump_deg:.0f} deg at {t_bump:.0f} s] ref err before {err_before:.2f}, final vs bumped oracle {err_final:.2f}, "
          f"RECALIBRATED at {t_recal:.1f} s, within 2 deg at {moved_t:.1f} s (deadline {deadline:.0f}) -> {'OK' if ok else 'FAIL'}")
    return ok


def scenario_driver_change(a: Session, b: Session, cfg: DmsConfig, fa, fb, gap_s: float = 90.0) -> bool:
    m = DriverMonitor(cfg, gaze_model=False)
    outs = replay_session(m, a, fa)
    t_end = float(a.t[-1])
    # the face-absent gap: no-face frames at 5 Hz
    k = 0
    while k * 0.2 < gap_s:
        t = t_end + 0.2 * (k + 1)
        outs.append(m.process_prediction(t, None, None, FrameFeatures(t=t, face_present=False)))
        k += 1
    t_b0 = t_end + gap_s + 0.2
    for i in range(len(b)):
        f = replace(fb[i], t=t_b0 + float(b.t[i]))
        outs.append(m.process_prediction(f.t, b.gaze_pred[i] if f.face_present else None, b.rotation[i] if f.face_present else None, f))
    track = reference_track(outs)
    oracle_b = oracle_forward(b)
    oracle_a = oracle_forward(a)
    stale = events_of(outs, EventType.REFERENCE_STALE)
    recal = events_of(outs, EventType.RECALIBRATED)
    change = events_of(outs, EventType.DRIVER_CHANGE)
    reval = [e for o in outs for e in o.events if e.type == EventType.CALIBRATION_PROVISIONAL and e.detail == "revalidated"]
    final = track[-1][1]
    err_b = angular_distance_deg(final, oracle_b) if final is not None else math.nan
    settle = next((tt for tt, r, c in track if tt >= t_b0 and r is not None and c != "STALE" and angular_distance_deg(r, oracle_b) <= 2.5), math.nan)
    # the settle time is admitted-mass bound (15 s + 20 s of neutral, concentrated frames); a driver
    # who looks around while pulling out takes longer in wall time
    ok = bool(stale) and err_b <= 2.5 and settle - t_b0 <= 100.0
    print(f"[driver change {a.subject_id} -> {b.subject_id}, gap {gap_s:.0f} s] A-B forward differ {angular_distance_deg(oracle_a, oracle_b):.2f} deg; "
          f"STALE {len(stale)}, RECALIBRATED {len(recal)}, DRIVER_CHANGE {len(change)}, revalidated {len(reval)}; final err vs B {err_b:.2f}; "
          f"settled {settle - t_b0:.1f} s after B started -> {'OK' if ok else 'FAIL'}")
    return ok


def scenario_slow_drift(session: Session, cfg: DmsConfig, feats, rate_deg_s: float = 0.05, limit_deg: float | None = 3.0) -> bool:
    """Measured law (Subject19_2, tau_long 300 s): the reference lags a linear drift by ~v x 130 s
    (2.6 deg at 0.02 deg/s, 4-7 deg at 0.05 deg/s); posture drift in a car is far slower than
    0.02 deg/s, and a faster persistent change is handled by the shift replacement.  ``limit_deg``
    None = informational only."""
    gaze = session.gaze_pred.copy()
    f2 = list(feats)
    for k in range(len(session)):
        R = yaw_rotation(rate_deg_s * float(session.t[k]))
        gaze[k] = R @ gaze[k]
        f2[k] = rotate_feature(feats[k], R)
    m = DriverMonitor(cfg, gaze_model=False)
    outs = replay_session(m, session, f2, gaze_override=gaze)
    track = reference_track(outs)
    oracle = oracle_forward(session)
    errs = []
    for tt, r, c in track:
        if r is not None and c in ("CONFIRMED", "PROVISIONAL") and tt >= 60.0:
            errs.append((tt, angular_distance_deg(r, unit(yaw_rotation(rate_deg_s * tt) @ oracle))))
    worst = max(e for _, e in errs) if errs else math.nan
    ok = bool(errs) and (limit_deg is None or worst <= limit_deg)
    print(f"[slow drift {rate_deg_s} deg/s over {session.t[-1]:.0f} s] worst tracking error after 60 s {worst:.2f} deg "
          f"(final {errs[-1][1] if errs else math.nan:.2f}), RECALIBRATED {len(events_of(outs, EventType.RECALIBRATED))} -> "
          f"{'OK' if ok else 'FAIL'}{' (informational)' if limit_deg is None else ''}")
    return ok


def confirmed_time(session: Session, cfg: DmsConfig, feats) -> float:
    outs = replay_session(DriverMonitor(cfg, gaze_model=False), session, feats)
    ev = events_of(outs, EventType.CALIBRATION_CONFIRMED)
    return ev[0].t if ev else math.nan


def scenario_lap_stare(session: Session, cfg: DmsConfig, feats, t0: float | None = None, dur: float = 90.0, iris_shift: float = -0.06,
                       head_pitch_shift: float = 0.0) -> bool:
    if t0 is None:
        t0 = confirmed_time(session, cfg, feats) + 20.0   # the stare starts once the reference is confirmed
    oracle = oracle_forward(session)
    oy, op = vector_to_angles(oracle)
    down = angles_to_vector(oy, op - 35.0)
    gaze = session.gaze_pred.copy()
    f2 = list(feats)
    for k in range(len(session)):
        if t0 <= session.t[k] < t0 + dur:
            gaze[k] = down
            f = feats[k]
            hd = f.head_dir
            if hd is not None and head_pitch_shift:
                hy, hp = vector_to_angles(hd)
                hd = angles_to_vector(hy, hp - head_pitch_shift)
                f = replace(f, head_dir=hd, head_yaw=hy, head_pitch=hp - head_pitch_shift)
            f2[k] = replace(f, iris_y_in_aperture=f.iris_y_in_aperture + iris_shift)
    m = DriverMonitor(cfg, gaze_model=False)
    outs = replay_session(m, session, f2, gaze_override=gaze)
    track = reference_track(outs)
    before = ref_at(track, t0 - 0.5)
    during_max = 0.0
    for tt, r, c in track:
        if t0 <= tt <= t0 + dur + 10.0 and r is not None and before is not None:
            during_max = max(during_max, angular_distance_deg(r, before))
    after = ref_at(track, min(t0 + dur + 30.0, track[-1][0]))
    moved = angular_distance_deg(after, before) if (after is not None and before is not None) else math.nan
    stares = events_of(outs, EventType.PROLONGED_STARE) + events_of(outs, EventType.LONG_GLANCE)
    stare_hits = [e for e in stares if t0 <= e.t <= t0 + dur]
    ok = before is not None and during_max <= 1.0 and moved <= 1.0 and not events_of(outs, EventType.RECALIBRATED) and bool(stare_hits)
    print(f"[lap stare {dur:.0f} s at {t0:.0f} s, iris_y {iris_shift:+.2f}, head pitch {-head_pitch_shift:+.0f}] reference moved at most "
          f"{during_max:.2f} deg during, {moved:.2f} deg after; RECALIBRATED {len(events_of(outs, EventType.RECALIBRATED))}; "
          f"long-glance / stare events during {len(stare_hits)} -> {'OK' if ok else 'FAIL'}")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max-sessions", type=int, default=None)
    args = parser.parse_args()
    cfg = DmsConfig()
    sessions = dense_sessions(load_lbw(max_sessions=args.max_sessions))
    if len(sessions) < 2:
        print("need at least two dense sessions")
        return 1
    # the two longest dense sessions of different drivers
    sessions.sort(key=lambda s: -float(s.t[-1]))
    a = sessions[0]
    b = next(s for s in sessions[1:] if s.subject_id != a.subject_id)
    fa, fb = session_features(a), session_features(b)
    print(f"sessions: A={a.session_id} ({a.t[-1]:.0f} s), B={b.session_id} ({b.t[-1]:.0f} s)")
    results = [
        scenario_bump(a, cfg, fa),
        scenario_driver_change(a, b, cfg, fa, fb),
        scenario_slow_drift(a, cfg, fa, rate_deg_s=0.02, limit_deg=3.0),
        scenario_slow_drift(a, cfg, fa, rate_deg_s=0.05, limit_deg=None),
        scenario_lap_stare(a, cfg, fa, iris_shift=-0.06),                          # eyes rolled down, head still
        scenario_lap_stare(a, cfg, fa, iris_shift=-0.10, head_pitch_shift=20.0),   # eyes and head down (a phone in the lap)
        scenario_lap_stare(a, cfg, fa, iris_shift=-0.02, head_pitch_shift=25.0),   # head down, eyes neutral in the head
        scenario_bump(a, cfg, fa, bump_deg=15.0),
    ]
    print("ALL OK" if all(results) else "FAILURES")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
