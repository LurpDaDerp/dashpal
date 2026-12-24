"""False-alarm replay of the dms engine on the reference runtime's TUNE streams (never sealed), and the full equivalence check.

Streams: build_engine/streams/lbw_tune.npz (LBW real drives, labelled at 5 Hz on a 15 Hz index, label = the drive's gaze
label) and d100_tune_<Day|Night>_<Cam1-3>.npz (100-Driver units: Drive_Safe prefix, then each acted clip from a copy of the
state after the prefix; 7.5 Hz assumed). Make them with tools/engine_streams.py.

Counting (the reference bench's rules, gaze-deploy bench/sealed_runtime.py, applied to this engine's events):
- LBW hours: calibrated covered time (steps of at most 1 s between labelled slots, the engine calibrated at the earlier one);
  drowsiness rates use all covered time (closure alerts do not need the centre).
- A distraction warning = a LONG_GLANCE or VATS event (audible or not). It has no real glance behind it when no labelled
  slot within [t - 2 s, t + 1 s] has a label deviation of 20 deg or more from the drive's label centre (window rule).
- Long glance: a run of labelled slots >= 20 deg (slots at most 1 s apart) that starts after calibration; recall at D s =
  share of label glances of at least D s that a warning interval (decision distraction_start .. end) overlaps.
- LBW and 100-Driver Drive_Safe drivers are presumed awake: every FATIGUE_DROWSY, MICROSLEEP and SLEEP there is counted as a
  false alarm (UNRESPONSIVE eyes_closed is counted separately). 100-Driver Sleep clips: closure recall = share of clips with a
  closure alert (MICROSLEEP, SLEEP or UNRESPONSIVE eyes_closed). 'No alert' = a clip with neither a distraction warning nor a
  closure alert. Each clip row also carries its unit's prefix face time (startup_s: the open-eye level and the centre are
  learned from it), whether PERCLOS 60 s was ever defined in the clip (it needs 30 s of usable data), and whether the
  closure alerts were armed at the clip's start / at any frame (drowsy.arm_level_s: 30 s of open-level samples).

  .venv/bin/python tools/engine_replay.py                          # product config, speed unknown
  .venv/bin/python tools/engine_replay.py --speed-kmh 60           # what-if: every frame at 60 km/h (3.0 s tier)
  .venv/bin/python tools/engine_replay.py --override drowsy.close_on=0.5 --name candidate
  .venv/bin/python tools/engine_replay.py --reference              # the reference runtime's values (reference_mode)
  .venv/bin/python tools/engine_replay.py --equivalence            # full frame-by-frame equivalence, reference mode
Results: build_engine/replay/<name>.json and a printed table.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dms import config as C  # noqa: E402
from dms import streams as S  # noqa: E402
from dms.frame import Context  # noqa: E402

LABEL_TH, FALSE_WIN, GLANCE_GAP_S, LBW_PERIOD = 20.0, (2.0, 1.0), 1.0, 0.2
DURS = (2.0, 3.0, 3.5, 4.0, 5.0)
BUDGET = dict(distraction_false_per_h=1.0, drowsy_advisory_per_h=1.0, microsleep_sleep_per_h=0.1)
TARGET = ["Look_Left", "Look_Right", "Look_Up", "Look_Down", "Text_Left", "Text_Right", "Operate_Radio", "Operate_GPS"]
_G = {}


def label_glances(t, dev):
    off = dev >= LABEL_TH
    out, start, prev = [], None, None
    for ti, f in zip(t, off):
        if start is not None and (not f or ti - prev > GLANCE_GAP_S):
            out.append((start, prev + LBW_PERIOD))
            start = None
        if f and start is None:
            start = ti
        prev = ti
    if start is not None:
        out.append((start, prev + LBW_PERIOD))
    return out


def intervals(outs, t_last):
    """Warning intervals (start, end, cause) from the core's decision events."""
    res, open_ = [], {}
    for o in outs:
        for e in o.core["events"]:
            if e["source"] != "decision":
                continue
            if e["kind"] == "distraction_start":
                open_.setdefault(e["cause"], e["t"])
            elif e["kind"] == "distraction_end" and e["cause"] in open_:
                res.append((open_.pop(e["cause"]), e["t"], e["cause"]))
    res += [(ts, t_last, c) for c, ts in open_.items()]
    return sorted(res)


def count_types(outs):
    c, aud = {}, {}
    for o in outs:
        for e in o.events:
            k = e.type + (f":{e.detail}" if e.type == "UNRESPONSIVE" else "")
            c[k] = c.get(k, 0) + 1
            if e.audible:
                aud[k] = aud.get(k, 0) + 1
    return c, aud


def ctx_fn_for(speed):
    ctx = Context(speed_kmh=speed)
    return lambda i: ctx


# ------------------------------------------------------------------------------------------------ LBW
def lbw_job(sid):
    d, sls, cfg, speed = _G["d"], _G["sls"], _G["cfg"], _G["speed"]
    sl = sls[sid]
    outs = S.run_stream(d, sl, cfg, ctx_fn=ctx_fn_for(speed), keep=False)[0]
    a, b = sl[0]
    t = d["t"][a:b]
    lab = d["kind"][a:b] >= 0
    dev = d["lab_dev"][a:b]
    cal = np.array([bool(o.calibrated) for o in outs])
    tl, dl, cl = t[lab], dev[lab], cal[lab]
    dt = np.diff(tl)
    hours_cal = float(dt[(dt <= GLANCE_GAP_S) & cl[:-1]].sum() / 3600) if len(tl) > 1 else 0.0
    hours_cov = float(dt[dt <= GLANCE_GAP_S].sum() / 3600) if len(tl) > 1 else 0.0
    warn = [e for o in outs for e in o.events if e.type in ("LONG_GLANCE", "VATS")]
    n_false = 0
    false_ev = []
    for e in warn:
        w = (tl >= e.t - FALSE_WIN[0] - 1e-9) & (tl <= e.t + FALSE_WIN[1] + 1e-9)
        if not (dl[w] >= LABEL_TH).any():
            n_false += 1
            false_ev.append([e.type, round(e.t, 2), round(e.value, 2), e.detail])
    iv = intervals(outs, float(t[-1]))
    gl = [g for g in label_glances(tl, dl) if cl[min(np.searchsorted(tl, g[0]), len(tl) - 1)]]
    glances = [(g1 - g0, bool(any(ta <= g1 and te >= g0 for ta, te, _ in iv))) for g0, g1 in gl]
    c, aud = count_types(outs)
    return sid, dict(hours_cal=hours_cal, hours_cov=hours_cov, warnings=len(warn), warnings_audible=sum(e.audible for e in warn),
                     false=n_false, false_events=false_ev, glances=glances, counts=c, audible=aud, calibrated=bool(cal.any()))


def pool_lbw(per):
    v = list(per.values())
    hc = sum(x["hours_cal"] for x in v)
    hv = sum(x["hours_cov"] for x in v)
    tot = lambda key: sum(x["counts"].get(key, 0) for x in v)  # noqa: E731
    out = dict(drives=len(v), hours_calibrated=hc, hours_covered=hv, warnings=sum(x["warnings"] for x in v),
               warnings_per_h=sum(x["warnings"] for x in v) / hc if hc else None,
               false_warnings=sum(x["false"] for x in v), false_warnings_per_h=sum(x["false"] for x in v) / hc if hc else None,
               long_glance=tot("LONG_GLANCE"), vats=tot("VATS"),
               drowsy_advisories=tot("FATIGUE_DROWSY"), drowsy_advisories_per_h=tot("FATIGUE_DROWSY") / hv if hv else None,
               microsleep=tot("MICROSLEEP"), sleep=tot("SLEEP"),
               microsleep_sleep_per_h=(tot("MICROSLEEP") + tot("SLEEP")) / hv if hv else None,
               microsleep_episodes_per_h=tot("MICROSLEEP") / hv if hv else None,
               unresponsive=dict((k, tot(k)) for k in ("UNRESPONSIVE:no_return", "UNRESPONSIVE:eyes_closed", "UNRESPONSIVE:no_return_critical")),
               face_lost_per_h=tot("FACE_LOST") / hv if hv else None, camera_aim=tot("CAMERA_AIM"), glance_logs=tot("GLANCE"),
               uncalibrated_drives=sum(1 for x in v if not x["calibrated"]))
    g = [gg for x in v for gg in x["glances"]]
    for d in DURS:
        sel = [x for x in g if x[0] >= d - 1e-9]
        out[f"long_glance_recall_ge{d:g}s"] = (sum(x[1] for x in sel) / len(sel)) if sel else None
        out[f"n_label_glances_ge{d:g}s"] = len(sel)
    return out


# ------------------------------------------------------------------------------------------------ 100-Driver
def d100_job(sid):
    d, sls, cfg, speed, units = _G["d"], _G["sls"], _G["cfg"], _G["speed"], _G["units"]
    meta = units[sid]
    res = S.run_stream(d, sls[sid], cfg, startup_s=meta["startup_s"], ctx_fn=ctx_fn_for(speed), keep=False)
    rows = []
    for sg in meta["segs"]:
        if sg["seg"] == 0:
            continue
        outs = res[sg["seg"]]
        c, aud = count_types(outs)
        a, b = sls[sid][sg["seg"]]
        unresp_closed = c.get("UNRESPONSIVE:eyes_closed", 0)
        closure = bool(c.get("MICROSLEEP", 0) + c.get("SLEEP", 0) + unresp_closed)
        warnings = c.get("LONG_GLANCE", 0) + c.get("VATS", 0)
        pdef = any(math.isfinite((o.core.get("perclos") or {}).get(60.0, math.nan)) for o in outs)
        rows.append(dict(unit="|".join(meta["unit"]), cls=sg["cls"], seconds=sg["n"] / 7.5, warnings=warnings,
                         closure=closure, microsleep=c.get("MICROSLEEP", 0), sleep=c.get("SLEEP", 0), unresp_closed=unresp_closed,
                         advisories=c.get("FATIGUE_DROWSY", 0), calibrated=bool(outs[0].calibrated) if outs else False,
                         face=float((d["kind"][a:b] == 1).mean()) if b > a else 0.0, no_alert=not closure and warnings == 0,
                         startup_s=float(meta["startup_s"]), perclos_defined=bool(pdef),
                         armed_start=bool(outs[0].drowsy_armed) if outs else False, armed_any=any(o.drowsy_armed for o in outs),
                         armed_s=sum(1 for o in outs if o.drowsy_armed) / 7.5))
    return sid, rows


def pool_d100(clips):
    out = {}
    for cls in sorted({c["cls"] for c in clips}):
        cs = [c for c in clips if c["cls"] == cls]
        sec = sum(c["seconds"] for c in cs)
        out[cls] = dict(clips=len(cs), seconds=sec, detected=float(np.mean([c["warnings"] > 0 for c in cs])),
                        closure_rate=float(np.mean([c["closure"] for c in cs])), warnings_per_h=sum(c["warnings"] for c in cs) / (sec / 3600),
                        microsleep_sleep_per_h=sum(c["microsleep"] + c["sleep"] for c in cs) / (sec / 3600),
                        advisories_per_h=sum(c["advisories"] for c in cs) / (sec / 3600), median_clip_s=float(np.median([c["seconds"] for c in cs])),
                        face_share=float(np.mean([c["face"] for c in cs])), uncalibrated=sum(1 for c in cs if not c["calibrated"]),
                        no_alert=float(np.mean([c["no_alert"] for c in cs])),
                        unresp_closed_per_h=sum(c["unresp_closed"] for c in cs) / (sec / 3600),
                        perclos_defined=float(np.mean([c["perclos_defined"] for c in cs])))
        arm = [c for c in cs if c.get("armed_start")]
        out[cls]["armed"] = dict(clips_armed_at_start=len(arm), clips_armed_any=sum(1 for c in cs if c.get("armed_any")),
                                 armed_seconds=sum(c.get("armed_s", 0.0) for c in cs), seconds_in_armed_clips=sum(c["seconds"] for c in arm),
                                 microsleep_sleep_in_armed_clips=sum(c["microsleep"] + c["sleep"] for c in arm),
                                 closure_rate_armed_clips=float(np.mean([c["closure"] for c in arm])) if arm else None)
        long_ = [c for c in cs if c["startup_s"] >= 30.0 - 1e-9]
        out[cls]["prefix_ge30s"] = dict(clips=len(long_), seconds=sum(c["seconds"] for c in long_),
                                        microsleep_sleep=sum(c["microsleep"] + c["sleep"] for c in long_),
                                        closure_rate=float(np.mean([c["closure"] for c in long_])) if long_ else None)
    tr = [out[k]["detected"] for k in TARGET if k in out]
    out["_mean_detect_8_target_classes"] = float(np.mean(tr)) if tr else None
    return out


# ------------------------------------------------------------------------------------------------ drivers
def run_pool(fn, ids, workers):
    if workers > 1:
        with mp.get_context("fork").Pool(workers) as pool:
            return dict(pool.map(fn, ids, chunksize=1))
    return dict(fn(i) for i in ids)


def replay(cfg, speed, workers, sets=("lbw", "d100")):
    res = {}
    p = S.STREAMS / "lbw_tune.npz"
    if p.exists() and "lbw" in sets:
        d = S.load(p)
        _G.update(d=d, sls=S.stream_slices(d), cfg=cfg, speed=speed)
        per = run_pool(lbw_job, sorted(_G["sls"]), workers)
        res["lbw"] = dict(pooled=pool_lbw(per), per_drive={str(k): {kk: vv for kk, vv in v.items() if kk != "glances"} for k, v in per.items()})
    clips = []
    for p in sorted(S.STREAMS.glob("d100_tune_*.npz")) if "d100" in sets else []:
        d = S.load(p)
        units = {u[0]: u[2] for u in d["meta"]["units"]}
        _G.update(d=d, sls=S.stream_slices(d), cfg=cfg, speed=speed, units=units)
        rr = run_pool(d100_job, sorted(_G["sls"]), workers)
        stem = p.stem.replace("d100_tune_", "")
        for sid, rows in rr.items():
            for r in rows:
                r["stem"] = stem
                clips.append(r)
    if clips:
        res["d100"] = dict(by_class=pool_d100(clips), clips=len(clips))
        ds = [c for c in clips if c["cls"] == "Drive_Safe_heldout"]
        res["d100"]["clip_table_columns"] = list(clips[0].keys())
        res["d100"]["clip_table"] = [list(c.values()) for c in clips]
        res["d100"]["awake_heldout_hours"] = sum(c["seconds"] for c in ds) / 3600
    _G.clear()
    return res


def equiv_job(sid):
    d, sls, ref, units = _G["d"], _G["sls"], _G["ref"], _G["units"]
    outs = S.run_stream(d, sls[sid], C.reference_mode(), startup_s=units[sid]["startup_s"] if sid in units else None)
    return sid, S.compare(d, sls[sid], outs, ref)


def equivalence(workers):
    tot = dict(frames=0, streams=0, mismatched_streams=0, max_dev_diff_deg=0.0, max_timer_diff=0.0, firsts=[])
    for p in sorted(S.STREAMS.glob("*.npz")):
        d = S.load(p)
        _G.update(d=d, sls=S.stream_slices(d), ref=S.ref_events_by_frame(d), units={u[0]: u[2] for u in d["meta"].get("units", [])})
        rr = run_pool(equiv_job, sorted(_G["sls"]), workers)
        for sid, r in sorted(rr.items()):
            tot["frames"] += r["frames"]
            tot["streams"] += 1
            tot["max_dev_diff_deg"] = max(tot["max_dev_diff_deg"], r["max_dev_diff_deg"])
            tot["max_timer_diff"] = max(tot["max_timer_diff"], r["max_timer_diff"])
            bad = {k: v for k, v in r.items() if k not in ("frames", "first", "max_dev_diff_deg", "max_timer_diff") and v}
            if bad:
                tot["mismatched_streams"] += 1
                tot["firsts"].append(dict(file=p.name, stream=sid, mismatches=bad, first=r["first"]))
        print(f"{p.name}: cumulative frames {tot['frames']}, mismatched streams {tot['mismatched_streams']}", flush=True)
        _G.clear()
    return tot


def set_override(cfg, item):
    k, v = item.split("=", 1)
    sec, key = k.split(".", 1)
    if key not in cfg[sec]:
        raise SystemExit(f"unknown key {k}")
    old = cfg[sec][key]
    if isinstance(old, bool):
        cfg[sec][key] = v.lower() in ("1", "true", "yes")
    elif isinstance(old, (int, float)) or old is None:
        cfg[sec][key] = None if v == "null" else float(v)
    else:
        cfg[sec][key] = v


def fmt(x, n=3):
    return "n/a" if x is None else (f"{x:.{n}f}" if isinstance(x, float) else str(x))


def report(res, name, speed):
    print(f"\n== {name} (speed {'unknown' if not math.isfinite(speed) else f'{speed:g} km/h'}) ==")
    lb = res.get("lbw", {}).get("pooled")
    if lb:
        print(f"LBW tune: {lb['drives']} drives, {lb['hours_calibrated']:.2f} calibrated h, {lb['hours_covered']:.2f} covered h")
        print(f"  distraction warnings {lb['warnings']} ({fmt(lb['warnings_per_h'], 2)}/h); without a real glance {lb['false_warnings']} "
              f"= {fmt(lb['false_warnings_per_h'], 2)}/h (budget < {BUDGET['distraction_false_per_h']}/h)")
        print("  long-glance recall: " + ", ".join(f">= {d:g} s {fmt(lb[f'long_glance_recall_ge{d:g}s'], 2)} (n={lb[f'n_label_glances_ge{d:g}s']})" for d in DURS))
        print(f"  drowsiness advisories {lb['drowsy_advisories']} = {fmt(lb['drowsy_advisories_per_h'], 2)}/h (budget < {BUDGET['drowsy_advisory_per_h']}/h)")
        print(f"  microsleep {lb['microsleep']}, sleep {lb['sleep']}: {fmt(lb['microsleep_sleep_per_h'], 2)}/h (budget < {BUDGET['microsleep_sleep_per_h']}/h)")
        print(f"  unresponsive {lb['unresponsive']}, face lost {fmt(lb['face_lost_per_h'], 2)}/h, camera aim {lb['camera_aim']}, glance logs {lb['glance_logs']}")
    dd = res.get("d100")
    if dd:
        bc = dd["by_class"]
        h = bc.get("Drive_Safe_heldout")
        if h:
            print(f"100-Driver tune, held-out Drive_Safe: {h['clips']} clips, {h['seconds'] / 3600:.3f} h: warnings {fmt(h['warnings_per_h'], 1)}/h, "
                  f"advisories {fmt(h['advisories_per_h'], 1)}/h, microsleep+sleep {fmt(h['microsleep_sleep_per_h'], 1)}/h, closure share {fmt(h['closure_rate'], 3)}")
        sl = bc.get("Sleep")
        if h:
            print(f"  held-out Drive_Safe: UNRESPONSIVE eyes_closed {fmt(h['unresp_closed_per_h'], 1)}/h; PERCLOS defined in {fmt(h['perclos_defined'], 3)} "
                  f"of the clips (median clip {h['median_clip_s']:.1f} s); units with >= 30 s prefix face: {h['prefix_ge30s']}")
        if h:
            print(f"  held-out Drive_Safe closure-alert arming: {h['armed']}")
        if sl:
            print(f"  Sleep clips: {sl['clips']}, closure recall {fmt(sl['closure_rate'], 3)}, no alert {fmt(sl['no_alert'], 3)} "
                  f"(median clip {sl['median_clip_s']:.1f} s)")
            print(f"  Sleep closure-alert arming: {sl['armed']}")
        ld = bc.get("Look_Down")
        if ld:
            print(f"  Look_Down clips: closure share {fmt(ld['closure_rate'], 3)}, warning share {fmt(ld['detected'], 3)}, no alert {fmt(ld['no_alert'], 3)}")
        print(f"  mean warning share over the 8 target classes {fmt(bc.get('_mean_detect_8_target_classes'), 3)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed-kmh", type=float, default=math.nan)
    ap.add_argument("--override", action="append", default=[])
    ap.add_argument("--reference", action="store_true")
    ap.add_argument("--equivalence", action="store_true")
    ap.add_argument("--name", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--sets", default="lbw,d100")
    a = ap.parse_args()
    out_dir = ROOT / "build_engine" / "replay"
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.equivalence:
        t0 = time.time()
        r = equivalence(a.workers)
        r["seconds"] = time.time() - t0
        (out_dir / "equivalence.json").write_text(json.dumps(r, indent=1, default=str))
        print(json.dumps({k: v for k, v in r.items() if k != "firsts"}, indent=1), "\nfirst mismatches:", r["firsts"][:3])
        return 0 if r["mismatched_streams"] == 0 else 1
    cfg = C.reference_mode() if a.reference else C.load()
    for o in a.override:
        set_override(cfg, o)
    name = a.name or ("reference" if a.reference else "product") + ("" if not math.isfinite(a.speed_kmh) else f"_{a.speed_kmh:g}kmh")
    t0 = time.time()
    res = replay(cfg, a.speed_kmh, a.workers, tuple(a.sets.split(",")))
    res["meta"] = dict(name=name, speed_kmh=a.speed_kmh, overrides=a.override, reference_mode=a.reference, seconds=time.time() - t0,
                       budget=BUDGET, streams=[str(p.name) for p in sorted(S.STREAMS.glob("*.npz"))])
    (out_dir / f"{name}.json").write_text(json.dumps(res, indent=1, default=str))
    report(res, name, a.speed_kmh)
    return 0


if __name__ == "__main__":
    sys.exit(main())
