#!/usr/bin/env python3
"""Replay the 75 Look Both Ways sessions (28 drivers, 5 Hz, single-pass landmarks) through the
full monitor and score the calibration and the attention rules (docs/DESIGN.md §9).

Per session: time (covered seconds) to PROVISIONAL / CONFIRMED, the reference's error against
the predicted-space oracle forward (the mean prediction over the frames whose LABEL lies
within 5 deg of the label mode — the direction a perfect calibrator would find; the model's
own DC bias against the label mode is reported separately as ``dc_bias``), the reference's
stability after confirmation, the single-pass gaze MAE, glance-event precision / recall / F1
against the same rules applied to the labels, audible false alarms per covered hour, and the
number of RECALIBRATED events (expected 0 inside a session).

    python tools/lbw_replay_eval.py                # the standing table -> artifacts/lbw_replay_eval.json
    python tools/lbw_replay_eval.py --sweep        # calibration / zone knob sweep -> artifacts/lbw_sweep.json
    python tools/lbw_replay_eval.py --max-sessions 10
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dms.alerts import EventType  # noqa: E402
from dms.attention import AttentionRules, classify, driver_relative  # noqa: E402
from dms.config import DmsConfig, Zone  # noqa: E402
from dms.monitor import DriverMonitor  # noqa: E402
from dms.replay import Session, load_lbw, replay_session, session_features  # noqa: E402
from dms.util import DecayingHistogram2D, angles_to_vector, angular_distance_deg, relative_angles, unit, vector_to_angles  # noqa: E402

GLANCE_FAMILY = {EventType.LONG_GLANCE, EventType.PROLONGED_STARE}
FAR_FAMILY = {EventType.OFF_ROAD_GLANCE}
AUDIBLE_ATTENTION = {EventType.LONG_GLANCE, EventType.PROLONGED_STARE, EventType.OFF_ROAD_GLANCE, EventType.VATS_DISTRACTION,
                     EventType.PHONE_PATTERN, EventType.ATTENTION_BUFFER_EMPTY}
MATCH_TOLERANCE_S = 1.0


def label_mode(session: Session) -> tuple[np.ndarray, float, float]:
    h = DecayingHistogram2D((-70, 70), (-50, 50), 1.0, 0.0)
    for k in range(len(session)):
        y, p = vector_to_angles(session.gaze_true[k])
        h.add(y, p, float(session.t[k]), 1.0)
    m = h.mode(1.5)
    return angles_to_vector(m[0], m[1]), m[0], m[1]


def coverage(t: np.ndarray, max_dt: float = 0.5) -> np.ndarray:
    """Cumulative covered seconds (release gaps clipped) at every frame."""

    d = np.diff(t, prepend=t[0])
    return np.cumsum(np.clip(d, 0.0, max_dt))


def episodes_from_events(events, family) -> list[tuple[float, float]]:
    """Group a family's events by glance start -> [(t_start, t_end)]."""

    by_start: dict[float, float] = {}
    for e in events:
        if e.type in family:
            key = round(e.t_start, 2)
            by_start[key] = max(by_start.get(key, e.t), e.t)
    return sorted(by_start.items())


def match(pred: list[tuple[float, float]], true: list[tuple[float, float]], tol: float = MATCH_TOLERANCE_S) -> tuple[int, int]:
    """(#pred matched, #true matched) by interval overlap with tolerance."""

    pm = sum(1 for a, b in pred if any(a - tol <= d and b + tol >= c for c, d in true))
    tm = sum(1 for c, d in true if any(a - tol <= d and b + tol >= c for a, b in pred))
    return pm, tm


def true_offroad_mask(rel_true: np.ndarray, cfg: DmsConfig) -> np.ndarray:
    road = next(z for z in cfg.zones if z.kind == "road")
    a, b = float(road.left[0]), float(road.up[0])
    left, up = rel_true[:, 0], rel_true[:, 1]
    return ((left / a) ** 2 + ((up - road.center_up) / b) ** 2) > 1.0


def evaluate_session(session: Session, feats, cfg: DmsConfig, ref_true=None) -> dict:
    monitor = DriverMonitor(cfg, gaze_model=False)
    outs = replay_session(monitor, session, feats)
    t = session.t
    cov = coverage(t)
    covered_s = float(cov[-1])
    ref_true, ly, lp = label_mode(session) if ref_true is None else ref_true
    usable = np.asarray([o.quality.get("usable", False) for o in outs], dtype=bool)
    face = np.asarray([o.face_present for o in outs], dtype=bool)
    # oracle forward in predicted space: mean prediction over the label's road-centre frames
    near = np.asarray([angular_distance_deg(session.gaze_true[k], ref_true) <= 5.0 for k in range(len(session))]) & face
    if near.sum() >= 10:
        oracle = unit(session.gaze_pred[near].mean(axis=0))
    else:
        oracle = None
    dc_bias = angular_distance_deg(oracle, ref_true) if oracle is not None else math.nan
    # calibration timeline
    t_prov = t_conf = math.nan
    ref_err_at: dict[str, float] = {}
    stability = []
    recal = 0
    last_window = -1
    final_ref = None
    for k, o in enumerate(outs):
        for e in o.events:
            if e.type == EventType.CALIBRATION_PROVISIONAL and math.isnan(t_prov):
                t_prov = float(cov[k])
            if e.type == EventType.CALIBRATION_CONFIRMED and math.isnan(t_conf):
                t_conf = float(cov[k])
            if e.type == EventType.RECALIBRATED:
                recal += 1
        if not math.isnan(o.reference_yaw):
            final_ref = angles_to_vector(o.reference_yaw, o.reference_pitch)
            for mark in (30, 60, 120, 180, 240):
                key = f"err_at_{mark}s"
                if key not in ref_err_at and cov[k] >= mark and oracle is not None:
                    ref_err_at[key] = angular_distance_deg(final_ref, oracle)
            w = int(cov[k] // 60)
            if w != last_window and o.confidence == "CONFIRMED":
                last_window = w
                stability.append(final_ref)
    ref_err = angular_distance_deg(final_ref, oracle) if (final_ref is not None and oracle is not None) else math.nan
    stab = [angular_distance_deg(r, final_ref) for r in stability[:-1]] if final_ref is not None and len(stability) > 1 else []
    # gaze error
    err = np.asarray([angular_distance_deg(session.gaze_pred[k], session.gaze_true[k]) for k in range(len(session)) if face[k]])
    # true events: the same rules on the label-relative gaze with the label mode as reference
    rel_true = np.asarray([relative_angles(session.gaze_true[k], ref_true) for k in range(len(session))])
    rules = AttentionRules(cfg)
    true_events = []
    for k in range(len(session)):
        st = rules.update(float(t[k]), tuple(rel_true[k]) if usable[k] else None, bool(usable[k]), None, None, "CONFIRMED")
        true_events.extend(st.events)
    pred_events = [e for o in outs for e in o.events]
    pg, tg = episodes_from_events(pred_events, GLANCE_FAMILY), episodes_from_events(true_events, GLANCE_FAMILY)
    pf, tf = episodes_from_events(pred_events, FAR_FAMILY), episodes_from_events(true_events, FAR_FAMILY)
    pgm, tgm = match(pg, tg)
    pfm, tfm = match(pf, tf)
    # the model reads relative pitch at ~0.1 gain on these drivers (DESIGN §5): report the recall on the
    # true episodes that are visible in yaw (mean |left| >= the road semi-axis) separately
    road_a = float(next(z for z in cfg.zones if z.kind == "road").left[0])
    def yaw_visible(ep):
        sel = (t >= ep[0]) & (t <= ep[1])
        return sel.any() and float(np.abs(rel_true[sel, 0]).mean()) >= road_a
    tg_yaw = [ep for ep in tg if yaw_visible(ep)]
    _, tgm_yaw = match(pg, tg_yaw)
    # false alarms: audible attention events with < 0.6 s of true off-ROAD gaze around them
    offroad = true_offroad_mask(rel_true, cfg) & face
    fa = 0
    audible = 0
    for e in pred_events:
        if e.type in AUDIBLE_ATTENTION and e.extra.get("audible", True):
            audible += 1
            lo, hi = e.t_start - MATCH_TOLERANCE_S, e.t + MATCH_TOLERANCE_S
            sel = (t >= lo) & (t <= hi)
            if (offroad & sel).sum() * 0.2 < 0.6:
                fa += 1
    return {
        "session": session.session_id, "subject": session.subject_id, "frames": int(len(session)), "covered_s": covered_s,
        "t_provisional_s": t_prov, "t_confirmed_s": t_conf, "final_confidence": outs[-1].confidence,
        "ref_err_deg": ref_err, "dc_bias_deg": dc_bias, **ref_err_at,
        "stability_max_deg": max(stab) if stab else math.nan, "stability_mean_deg": float(np.mean(stab)) if stab else math.nan,
        "recalibrated": recal, "gaze_mae_deg": float(err.mean()) if len(err) else math.nan,
        "glance_pred": len(pg), "glance_true": len(tg), "glance_pred_matched": pgm, "glance_true_matched": tgm,
        "glance_true_yaw": len(tg_yaw), "glance_true_yaw_matched": tgm_yaw,
        "far_pred": len(pf), "far_true": len(tf), "far_pred_matched": pfm, "far_true_matched": tfm,
        "audible_attention": audible, "false_alarms": fa, "concentration": outs[-1].concentration,
        "label_mode_yaw": ly, "label_mode_pitch": lp, "ref_yaw": outs[-1].reference_yaw, "ref_pitch": outs[-1].reference_pitch,
        "usable_fraction": float(usable.mean()),
    }


def prf(pred, true, pm, tm):
    p = pm / pred if pred else math.nan
    r = tm / true if true else math.nan
    f = 2 * p * r / (p + r) if (pred and true and (p + r) > 0) else math.nan
    return p, r, f


def aggregate(rows: list[dict]) -> dict:
    def nanmean(key):
        v = np.asarray([r[key] for r in rows], dtype=np.float64)
        return float(np.nanmean(v)) if np.isfinite(v).any() else math.nan

    def nanmedian(key):
        v = np.asarray([r[key] for r in rows], dtype=np.float64)
        return float(np.nanmedian(v)) if np.isfinite(v).any() else math.nan

    hours = sum(r["covered_s"] for r in rows) / 3600.0
    gp, gt = sum(r["glance_pred"] for r in rows), sum(r["glance_true"] for r in rows)
    gpm, gtm = sum(r["glance_pred_matched"] for r in rows), sum(r["glance_true_matched"] for r in rows)
    fp, ft = sum(r["far_pred"] for r in rows), sum(r["far_true"] for r in rows)
    fpm, ftm = sum(r["far_pred_matched"] for r in rows), sum(r["far_true_matched"] for r in rows)
    gP, gR, gF = prf(gp, gt, gpm, gtm)
    gty, gtym = sum(r["glance_true_yaw"] for r in rows), sum(r["glance_true_yaw_matched"] for r in rows)
    fP, fR, fF = prf(fp, ft, fpm, ftm)
    return {
        "sessions": len(rows), "hours": hours,
        "confirmed_share": float(np.mean([r["final_confidence"] == "CONFIRMED" for r in rows])),
        "t_provisional_median_s": nanmedian("t_provisional_s"), "t_confirmed_median_s": nanmedian("t_confirmed_s"),
        "ref_err_mean_deg": nanmean("ref_err_deg"), "ref_err_median_deg": nanmedian("ref_err_deg"),
        "ref_err_p90_deg": float(np.nanpercentile([r["ref_err_deg"] for r in rows], 90)),
        "err_at_60s_mean": nanmean("err_at_60s") if any("err_at_60s" in r for r in rows) else math.nan,
        "dc_bias_mean_deg": nanmean("dc_bias_deg"), "stability_max_mean_deg": nanmean("stability_max_deg"),
        "recalibrated_total": int(sum(r["recalibrated"] for r in rows)), "gaze_mae_deg": nanmean("gaze_mae_deg"),
        "glance_P": gP, "glance_R": gR, "glance_F1": gF, "glance_pred": gp, "glance_true": gt,
        "glance_R_yaw_visible": gtym / gty if gty else math.nan, "glance_true_yaw": gty,
        "far_P": fP, "far_R": fR, "far_F1": fF, "far_pred": fp, "far_true": ft,
        "audible_per_hour": sum(r["audible_attention"] for r in rows) / hours if hours else math.nan,
        "false_alarms_per_hour": sum(r["false_alarms"] for r in rows) / hours if hours else math.nan,
        "false_alarm_share": sum(r["false_alarms"] for r in rows) / max(1, sum(r["audible_attention"] for r in rows)),
    }


def run(cfg: DmsConfig, sessions: list[Session], feats: dict, refs: dict) -> tuple[list[dict], dict]:
    rows = [evaluate_session(s, feats[s.session_id], cfg, refs[s.session_id]) for s in sessions]
    return rows, aggregate(rows)


def with_zone_size(cfg: DmsConfig, road: tuple[float, float], wide: tuple[float, float]) -> DmsConfig:
    c = copy.deepcopy(cfg)
    zones = []
    for z in c.zones:
        if z.kind == "road":
            zones.append(Zone(z.name, z.kind, (road[0], road[0]), (road[1], road[1]), True, z.center_up))
        elif z.kind == "road_wide":
            zones.append(Zone(z.name, z.kind, (wide[0], wide[0]), (wide[1], wide[1]), True, z.center_up))
        else:
            zones.append(z)
    c.zones = zones
    return c


def fmt(a: dict) -> str:
    return (f"| {a['sessions']} | {a['hours']:.2f} | {a['confirmed_share']:.2f} | {a['t_provisional_median_s']:.0f} | {a['t_confirmed_median_s']:.0f} | "
            f"{a['ref_err_mean_deg']:.2f} / {a['ref_err_median_deg']:.2f} / {a['ref_err_p90_deg']:.2f} | {a['stability_max_mean_deg']:.2f} | "
            f"{a['recalibrated_total']} | {a['gaze_mae_deg']:.2f} | {a['glance_P']:.2f} / {a['glance_R']:.2f} / {a['glance_F1']:.2f} ({a['glance_pred']}/{a['glance_true']}; yaw-visible R {a['glance_R_yaw_visible']:.2f} of {a['glance_true_yaw']}) | "
            f"{a['far_P']:.2f} / {a['far_R']:.2f} / {a['far_F1']:.2f} ({a['far_pred']}/{a['far_true']}) | {a['audible_per_hour']:.1f} | {a['false_alarms_per_hour']:.1f} |")


HEADER = ("| sessions | hours | confirmed | t_prov med s | t_conf med s | ref err mean/med/p90 deg | stability deg | recal | gaze MAE | "
          "long-glance P/R/F1 (pred/true) | far-glance P/R/F1 (pred/true) | audible/h | false alarms/h |\n"
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max-sessions", type=int, default=None)
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/lbw_replay_eval.json")
    args = parser.parse_args()
    cfg = DmsConfig()
    t0 = time.time()
    sessions = load_lbw(config=cfg, max_sessions=args.max_sessions)
    feats = {s.session_id: session_features(s) for s in sessions}
    refs = {s.session_id: label_mode(s) for s in sessions}
    print(f"loaded {len(sessions)} sessions, features in {time.time() - t0:.1f} s")
    if not args.sweep:
        rows, agg = run(cfg, sessions, feats, refs)
        print(HEADER)
        print(fmt(agg))
        print("\nper session:")
        print("| session | covered s | t_prov | t_conf | conf | ref err | dc bias | stab max | recal | MAE | glance P/T | far P/T | FA |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in rows:
            print(f"| {r['session']} | {r['covered_s']:.0f} | {r['t_provisional_s']:.0f} | {r['t_confirmed_s']:.0f} | {r['final_confidence'][:4]} | {r['ref_err_deg']:.2f} | "
                  f"{r['dc_bias_deg']:.2f} | {r['stability_max_deg']:.2f} | {r['recalibrated']} | {r['gaze_mae_deg']:.2f} | "
                  f"{r['glance_pred_matched']}/{r['glance_pred']} : {r['glance_true_matched']}/{r['glance_true']} | "
                  f"{r['far_pred_matched']}/{r['far_pred']} : {r['far_true_matched']}/{r['far_true']} | {r['false_alarms']} |")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"aggregate": agg, "sessions": rows, "config": cfg.to_dict()}, indent=1, default=float) + "\n")
        print(f"wrote {args.output}")
        return 0
    # ---- sweep ------------------------------------------------------------------------------
    arms: list[tuple[str, DmsConfig]] = [("default", cfg)]
    for tl in (120.0, 600.0):
        c = copy.deepcopy(cfg); c.calibration.tau_long_s = tl; arms.append((f"tau_long={tl:.0f}", c))
    for ts in (30.0, 90.0):
        c = copy.deepcopy(cfg); c.calibration.tau_short_s = ts; arms.append((f"tau_short={ts:.0f}", c))
    for sx, sy in ((0.04, 0.03), (0.09, 0.06), (1e3, 1e3)):
        c = copy.deepcopy(cfg); c.calibration.iris_sigma_x = sx; c.calibration.iris_sigma_y = sy; arms.append((f"iris_sigma={sx},{sy}", c))
    for hs in (20.0, 80.0, 1e9):
        c = copy.deepcopy(cfg); c.calibration.max_head_speed_deg_s = hs; arms.append((f"head_speed={hs:g}", c))
    for hsg in (6.0, 1e6):
        c = copy.deepcopy(cfg); c.calibration.head_sigma_deg = hsg; arms.append((f"head_sigma={hsg:g}", c))
    for mc in (0.25, 0.5):
        c = copy.deepcopy(cfg); c.calibration.provisional_min_concentration = mc; c.calibration.confirmed_min_concentration = mc + 0.05; arms.append((f"min_conc={mc}", c))
    for road, wide in (((12.0, 8.0), (18.0, 12.0)), ((18.0, 12.0), (25.0, 16.0))):
        arms.append((f"road={road[0]:.0f}x{road[1]:.0f}", with_zone_size(cfg, road, wide)))
    for gap in (0.0, 0.6):
        c = copy.deepcopy(cfg); c.attention.glance_gap_tolerance_s = gap; arms.append((f"gap_tol={gap}", c))
    for yg in (1.35,):
        c = copy.deepcopy(cfg); c.attention.rel_yaw_gain = yg; arms.append((f"yaw_gain={yg}", c))
    for lg in (1.5, 3.0):
        c = copy.deepcopy(cfg); c.attention.long_glance_s = lg; c.attention.long_glance_mirror_s = lg + 1.0; arms.append((f"long_glance={lg}", c))
    results = {}
    print(HEADER.replace("| sessions", "| arm | sessions").replace("|---|", "|---|---|", 1))
    for name, c in arms:
        t1 = time.time()
        rows, agg = run(c, sessions, feats, refs)
        results[name] = agg
        print(f"| {name} " + fmt(agg) + f" {time.time() - t1:.0f}s")
    out = ROOT / "artifacts/lbw_sweep.json"
    out.write_text(json.dumps(results, indent=1, default=float) + "\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
