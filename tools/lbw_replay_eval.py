#!/usr/bin/env python3
"""Look Both Ways replay of dms-core (spec "Validation plan", stages 1-2).

The 75 LBW sessions (28 drivers, 5 Hz, single-pass landmarks, the network's single-pass gaze -
what the ESP32 computes) are replayed through the engine.  LBW records no vehicle speed or yaw
rate, so the run is repeated at two assumed speeds: 50 km/h (the highway budget, 3 s: the
strictest case) and 30 km/h (the city budget, 6 s).  Every labelled LBW frame is gaze on the
road scene, i.e. the drivers are attentive, so every audible alert is a nuisance alert from the
driver's point of view; each distraction alert is classified by the LABEL of the glance it
fired on:

* ``true_offroad``: the labelled gaze during the glance lies outside the spec's on-road zones
  (a real sideways look through a window, typically at a junction) - the spec asks for this alert
  at that speed; a real vehicle-speed / yaw-rate feed silences most of them (below 20 km/h,
  turns extend the forward road 30 deg);
* ``label_uncertain``: the head was turned > 20 deg toward the driver's side - LBW labels are
  censored there (docs: survivorship on driver-left turns);
* ``engine``: the labelled gaze was on the forward road - a genuine engine / model error.

Calibration: time to CALIBRATED and the centre's error against the predicted-space oracle (the
mean prediction over the frames whose label lies within 5 deg of the label mode) at the session
end; and the TRACKING error - every 30 s after calibration, the centre against the local oracle of
the surrounding +-90 s (the prediction's bias drifts with posture and head pose, which is what the
ongoing calibration must follow).  ``--no-recentre`` turns re-anchoring off (the EMA alone).

    python tools/lbw_replay_eval.py            # -> artifacts/lbw_replay_eval.json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dms.alerts import EventType, Tier  # noqa: E402
from dms.calibration import histogram_mode  # noqa: E402
from dms.config import DmsConfig  # noqa: E402
from dms.replay import LBW_FOCAL, lbw_input_cache, load_lbw, replay  # noqa: E402
from dms.util import angles_to_vector, angular_distance_deg, reference_rotation, unit, vector_to_angles  # noqa: E402
from dms.zones import ZoneMap, driver_frame_sign  # noqa: E402

DISTRACTION = {EventType.LONG_GLANCE, EventType.VATS, EventType.PHONE_PATTERN}


def evaluate(assumed_speed: float, sessions, inputs, recentre: bool = True, tweak=None) -> dict:
    """``tweak``: a callable that changes the DmsConfig before the run (other tools' comparisons, e.g.
    tools/eyes_centred_eval.py)."""
    cfg = DmsConfig()
    if tweak is not None:
        tweak(cfg)
    if not recentre:
        cfg.calibration.recentre_drift_deg = cfg.calibration.recentre_posture_deg = 1e9
    cfg.front_end.focal_scale = LBW_FOCAL
    cfg.vehicle.assumed_speed_kmh = assumed_speed
    zm = ZoneMap(cfg)
    sign = driver_frame_sign(cfg)
    hours = 0.0
    audible = Counter()
    classes = Counter()
    per_alert = []
    other_alerts = []
    ready_after_face = []
    err60, track_grid = [], []
    no_centre60 = 0
    calib_t, centre_err, radii, track_err = [], [], [], []
    anchor_events = Counter()
    quality = Counter()
    t0 = time.time()
    n_frames = 0
    for s in sessions:
        sub, xs = inputs[s.session_id]
        n_frames += len(xs)
        dts = np.clip(np.diff([x.t for x in xs]), 0.0, 0.5)
        hours += float(dts.sum()) / 3600.0
        ty, tp = zip(*[vector_to_angles(g) for g in s.gaze_true])
        mode = histogram_mode(list(ty), list(tp), cfg)
        rot = reference_rotation(angles_to_vector(mode.yaw, mode.pitch)).T
        near = [k for k in range(len(xs)) if math.hypot(ty[k] - mode.yaw, tp[k] - mode.pitch) <= 5.0 and xs[k].face]
        oracle = unit(np.mean([s.gaze_pred[k] for k in near], axis=0)) if near else None
        core, outs = replay(xs, cfg)
        first_cal = None
        face_t = next((x.t for x in xs if x.face), None)
        near_t = np.array([xs[k].t for k in near])
        near_v = np.array([s.gaze_pred[k] for k in near]) if near else np.zeros((0, 3))
        for k, o in enumerate(outs):
            quality[o.quality] += 1
            for e in o.events:
                if e.type == EventType.CALIBRATED and first_cal is None:
                    first_cal = o.t
                if e.type in (EventType.RECENTRED, EventType.POSTURE_CHANGE):
                    anchor_events[e.type.value] += 1
                if not e.audible:
                    continue
                audible[e.type.value] += 1
                if e.type not in DISTRACTION:
                    other_alerts.append({"session": s.session_id, "t": round(e.t, 1), "type": e.type.value, "detail": e.detail})
                if e.type in DISTRACTION:
                    ks = [j for j in range(len(xs)) if e.t_start - 1e-6 <= xs[j].t <= e.t and xs[j].face]
                    if not ks:
                        ks = [k]
                    tr = [vector_to_angles(rot @ s.gaze_true[j]) for j in ks]
                    ry = float(np.median([sign * a for a, _ in tr]))
                    rp = float(np.median([b for _, b in tr]))
                    head = [outs[j].head_rel_yaw for j in ks if math.isfinite(outs[j].head_rel_yaw)]
                    hy = float(np.median(head)) if head else math.nan
                    zi = zm.classify(ry, rp, core.calibration.state.radius, 0.0, 0.0, 0.0, -1)
                    info = zm.info(zi)
                    if math.isfinite(hy) and hy < -20.0:
                        cls = "label_uncertain"
                    elif info.category == "on_road":
                        cls = "engine"
                    else:
                        cls = "true_offroad"
                    classes[cls] += 1
                    per_alert.append({"session": s.session_id, "t": round(e.t, 1), "type": e.type.value, "zone": e.detail,
                                      "true_rel": [round(ry, 1), round(rp, 1)], "true_zone": info.name, "class": cls})
        if first_cal is not None and len(near_t):
            next_t = first_cal
            for o in outs:
                if o.t < next_t or not o.calibrated or not math.isfinite(o.centre_yaw):
                    continue
                next_t = o.t + 30.0
                w = np.abs(near_t - o.t) <= 90.0
                if w.sum() >= 50:
                    local = unit(near_v[w].mean(axis=0))
                    track_err.append(angular_distance_deg(angles_to_vector(o.centre_yaw, o.centre_pitch), local))
        # engine-independent sampling: the centre at fixed times after the face appeared (60 s: whatever centre
        # the engine has then; from 120 s on every 30 s: the tracking error on the same grid for every engine)
        if face_t is not None and len(near_t):
            grid = [face_t + 60.0] + [face_t + 120.0 + 30.0 * k for k in range(1000)]
            gi = 0
            for o in outs:
                if gi >= len(grid):
                    break
                if o.t < grid[gi]:
                    continue
                w = np.abs(near_t - o.t) <= 90.0
                ok = w.sum() >= 50
                if ok:
                    local = unit(near_v[w].mean(axis=0))
                if gi == 0:
                    if math.isfinite(o.centre_yaw) and ok:
                        err60.append(angular_distance_deg(angles_to_vector(o.centre_yaw, o.centre_pitch), local))
                    elif not math.isfinite(o.centre_yaw):
                        no_centre60 += 1
                elif ok and o.calibrated and math.isfinite(o.centre_yaw):
                    track_grid.append(angular_distance_deg(angles_to_vector(o.centre_yaw, o.centre_pitch), local))
                gi += 1
        cs = core.calibration.state
        if first_cal is not None:
            calib_t.append(first_cal)
            if face_t is not None:
                ready_after_face.append(first_cal - face_t)
        if oracle is not None and cs.has_centre:
            centre_err.append(angular_distance_deg(angles_to_vector(cs.yaw, cs.pitch), oracle))
            radii.append(cs.radius)
    fps = n_frames / (time.time() - t0)
    per_hour = {k: round(v / hours, 3) for k, v in sorted(audible.items())}
    total = sum(audible.values())
    return {
        "assumed_speed_kmh": assumed_speed,
        "sessions": len(sessions),
        "covered_hours": round(hours, 3),
        "engine_frames_per_s": round(fps),
        "quality_share": {k: round(v / n_frames, 4) for k, v in quality.items()},
        "calibrated_sessions": len(calib_t),
        "time_to_calibrated_s": {"median": round(statistics.median(calib_t), 1), "p90": round(float(np.percentile(calib_t, 90)), 1)} if calib_t else None,
        "ready_after_face_s": {"median": round(statistics.median(ready_after_face), 1),
                               "p90": round(float(np.percentile(ready_after_face, 90)), 1), "max": round(max(ready_after_face), 1),
                               "share_le_60s": round(sum(1 for v in ready_after_face if v <= 60.0) / len(sessions), 3)}
        if ready_after_face else None,
        "centre_error_deg": {"mean": round(float(np.mean(centre_err)), 2), "median": round(float(np.median(centre_err)), 2),
                             "p90": round(float(np.percentile(centre_err, 90)), 2)} if centre_err else None,
        "tracking_error_deg": {"mean": round(float(np.mean(track_err)), 3), "median": round(float(np.median(track_err)), 3),
                               "p90": round(float(np.percentile(track_err, 90)), 3), "n": len(track_err)} if track_err else None,
        "tracking_error_grid_deg": {"mean": round(float(np.mean(track_grid)), 3), "median": round(float(np.median(track_grid)), 3),
                                    "p90": round(float(np.percentile(track_grid, 90)), 3), "n": len(track_grid)} if track_grid else None,
        "centre_error_at_60s_deg": {"median": round(float(np.median(err60)), 2), "p90": round(float(np.percentile(err60, 90)), 2),
                                    "max": round(max(err60), 2), "n": len(err60), "no_centre": no_centre60} if err60 else None,
        "anchor_events_per_hour": {k: round(v / hours, 2) for k, v in sorted(anchor_events.items())},
        "radius_deg": {"median": round(float(np.median(radii)), 2), "min": round(min(radii), 2), "max": round(max(radii), 2)} if radii else None,
        "audible_per_hour_total": round(total / hours, 3),
        "audible_per_hour": per_hour,
        "distraction_alert_classes": dict(classes),
        "engine_error_alerts_per_hour": round(classes.get("engine", 0) / hours, 3),
        "alerts": per_alert,
        "other_audible_alerts": other_alerts,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speeds", type=float, nargs="+", default=[50.0, 30.0])
    ap.add_argument("--no-recentre", action="store_true", help="re-anchoring off (the EMA alone), for comparison")
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts" / "lbw_replay_eval.json")
    args = ap.parse_args()
    sessions = load_lbw()
    inputs = lbw_input_cache()
    result = {"runs": [evaluate(v, sessions, inputs, not args.no_recentre) for v in args.speeds]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    for r in result["runs"]:
        brief = {k: v for k, v in r.items() if k != "alerts"}
        print(json.dumps(brief, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
