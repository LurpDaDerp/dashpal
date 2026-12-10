"""Look-down versus eye closure: the evaluation behind the drowsiness look-down cues (docs/THRESHOLDS.md, "Look-down or
closure"). Host device-path (F4 FRAME fields, FMEAN eye openness, E1 gaze; tools/gaze_eval/g5_fullchan.py streams), Python
engine, tune data only. Every run takes --override section.key=value (as tools/engine_replay.py) and writes
build_engine/replay/lookdown/<name>_<part>.json.

Parts:
  classes   100-Driver, every class: per unit the engine is calibrated and armed on the unit's own Drive_Safe held-out frames
            looped to 110 s (as g5_sleeparm), then each clip runs from a copy of that state, starting one 7.5 Hz period after
            the loop (contiguous, so the head and gaze history before a clip's first frame is the driver's own normal driving;
            the joint is a splice, not a recorded movement). Per class: clips, clips with a closure alert (MICROSLEEP, SLEEP or
            eyes-closed UNRESPONSIVE), MICROSLEEP / SLEEP / UNRESPONSIVE counts and per clip-hour, PERCLOS advisories
            (FATIGUE_DROWSY), distraction warnings. Sleep recall by day / night.
  official  g5_sleeparm's FMEAN line as documented (2 s gap between the loop and each clip, so no history before a clip):
            Sleep clips with a closure alert (all, day, night) and closure alerts per clip-hour on the awake clips.
  normal    g5_closure's FMEAN line at the board's feed (73.5 ms tick, hold short, E1, right 16): closure alerts on LBW
            (4.39 h) and 100-Driver Drive_Safe (held-out clips and prefixes).
  stress    SYNTHETIC geometry (the camera above eye level): the 'classes' set-up on the look-down classes (Look_Down,
            Text_Left, Text_Right, Operate_Radio, Operate_GPS) with the clip's EAR (r_drowsy and both lids) lowered so the
            relative closure is at least 0.55 against the unit's open level (0.7 quantile of its held-out EAR) on every
            face frame; the recorded head and gaze untouched. Profiles: step (lowered from the clip's first frame, with
            the head's splice jump), ramp (lowered gradually over the first 0.5 s), late (lowered from 1.0 s into the clip:
            the head is already down), dark (step, and the gaze unreadable on the lowered frames). Real closures: the Sleep
            clips unchanged. Ticks 73.5 ms (13.6 fps) and 125 ms (8 fps); speed unknown, and speed 0 (the centre is never
            learned), and --uncal (calibration startup 1e6 s: never calibrated, speed unknown).

    .venv/bin/python -B -m tools.engine_lookdown_eval classes|official|normal|stress [--override drowsy.head_drop_deg=12]
                         [--name x] [--workers 4] [--tick 0.0735] [--speed 0] [--uncal]
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dms import config as Cf  # noqa: E402
from dms import streams as S  # noqa: E402
from dms.frame import Context  # noqa: E402

OUT_DIR = ROOT / "build_engine" / "replay" / "lookdown"
CALIB_S = 110.0
CLOSURE = ("MICROSLEEP", "SLEEP", "UNRESPONSIVE:eyes_closed")
LD_CLASSES = ("Look_Down", "Text_Left", "Text_Right", "Operate_Radio", "Operate_GPS")
AWAKE = ("Talk_Left", "Talk_Right", "Yawning", "Drive_Safe_heldout", "prefix")
PROFILES = ("step", "ramp", "late", "dark")
_G = {}
_LOAD = Cf.load


def install_overrides(items, uncal=False):
    """dms.config.load() returns the product configuration with these overrides (the g5 scorers call it themselves)."""
    from tools import engine_replay as ER

    def load(path=Cf.DEFAULT_FILE):
        cfg = _LOAD(path)
        for it in items:
            ER.set_override(cfg, it)
        if uncal:
            cfg["runtime"]["startup_s"] = cfg["calibration"]["startup_s"] = 1e6
        return cfg
    Cf.load = load


def device_stream(name):
    from tools.gaze_eval import g5_fullchan as FC
    FC.E1GAZE[0] = True
    FC.HOLD_MAX[0] = "short"
    d, _ = FC.variant_stream(name, "FMEAN")
    return d


def armed_units(d, classes=None, gap_s=None):
    """Per unit: seg 0 = the held-out Drive_Safe frames looped to CALIB_S at 7.5 Hz; seg k = clip k at its own times from
    gap_s after the loop's last frame (None: one 7.5 Hz period). Returns the stream and {sid: {seg: (cls, unit, src rows)}}."""
    sls = S.stream_slices(d)
    keys = [k for k, v in d.items() if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(d["t"])]
    parts, info, units = [], {}, []
    gap = 1 / 7.5 if gap_s is None else gap_s
    for u in d["meta"]["units"]:
        sid = u[0]
        sl = sls.get(sid, {})
        held = [sg for sg in u[2]["segs"] if sg["cls"] == "Drive_Safe_heldout" and sg["seg"] in sl]
        sc = [sg for sg in u[2]["segs"] if sg["seg"] in sl and sg["seg"] != 0 and (classes is None or sg["cls"] in classes)]
        if not held or not sc:
            continue
        a0, b0 = sl[held[0]["seg"]]
        if (d["kind"][a0:b0] == 1).sum() < 5:
            continue
        n_cal = int(math.ceil(CALIB_S * 7.5))
        idx, t, seg = [np.resize(np.arange(a0, b0), n_cal)], [np.arange(n_cal) / 7.5], [np.zeros(n_cal, np.int64)]
        t_end = (n_cal - 1) / 7.5 + gap
        info[sid] = {}
        for k, sg in enumerate(sc, 1):
            a, b = sl[sg["seg"]]
            idx.append(np.arange(a, b))
            t.append(t_end + d["t"][a:b] - d["t"][a])
            seg.append(np.full(b - a, k, np.int64))
            info[sid][k] = (sg["cls"], u[1])
        ii = np.concatenate(idx)
        part = {k_: d[k_][ii].copy() for k_ in keys}
        part["t"], part["seg"] = np.concatenate(t), np.concatenate(seg)
        part["stream"][:] = sid
        parts.append(part)
        units.append([sid, u[1], dict(unit=u[2]["unit"], startup_s=None, segs=[])])
    nd = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    nd["meta"] = dict(d["meta"], units=units)
    nd["events"] = []
    return nd, info


def hold(d, tick):
    from tools.gaze_eval import g5_fullchan as FC
    return FC.hold(d, None, tick)[0] if tick else d


def lower_ear(d, info, profile, z_target=0.55):
    """The synthetic geometry: lower the EAR of every look-down-class clip (see the module text). In place."""
    sls = S.stream_slices(d)
    for sid, segs in info.items():
        a0, b0 = sls[sid][0]
        f0 = (d["kind"][a0:b0] == 1) & np.isfinite(d["r_drowsy"][a0:b0])
        if f0.sum() < 5:
            continue
        lev = float(np.quantile(d["r_drowsy"][a0:b0][f0], 0.7))
        cap = (1.0 - z_target) * lev
        for k, (cls, _) in segs.items():
            if cls not in LD_CLASSES:
                continue
            a, b = sls[sid][k]
            tt = d["t"][a:b] - d["t"][a]
            r = d["r_drowsy"][a:b]
            low = np.minimum(r, cap)
            if profile == "ramp":
                w = np.clip(tt / 0.5, 0.0, 1.0)
                new = r * (1 - w) + low * w
            elif profile == "late":
                new = np.where(tt >= 1.0 - 1e-9, low, r)
            else:
                new = low
            new = np.where(np.isfinite(r), new, r)
            ratio = np.where(np.isfinite(r) & (r > 0), new / np.where(r > 0, r, 1.0), 1.0)
            d["r_drowsy"][a:b] = new
            d["lid"][a:b] = d["lid"][a:b] * ratio[:, None]
            if profile == "dark":
                m = np.isfinite(r) & (new < r - 1e-12)
                d["eye_ok"][a:b][m] = False
                g = d["gaze"][a:b]
                g[m] = np.nan
                d["gaze"][a:b] = g


def _job(sid):
    d, sls, cfg, speed = _G["d"], _G["sls"], _G["cfg"], _G["speed"]
    res = S.run_stream(d, sls[sid], cfg, startup_s=None, ctx_fn=lambda i: Context(speed_kmh=speed), keep=False)
    out = {}
    for seg, outs in res.items():
        if seg == 0:
            continue
        a, b = sls[sid][seg]
        ev = []
        for o in outs:
            for e in o.events:
                typ = e.type if e.type != "UNRESPONSIVE" else "UNRESPONSIVE:" + str(e.detail)
                if typ in CLOSURE or typ in ("FATIGUE_DROWSY", "LONG_GLANCE", "VATS"):
                    ev.append((typ, round(float(e.t) - float(d["t"][a]), 3), str(e.detail)))
        out[int(seg)] = dict(ev=ev, armed=bool(outs[0].drowsy_armed) if outs else False, cal=bool(outs[0].calibrated) if outs else False,
                             dur_s=float(d["t"][b - 1] - d["t"][a]) + 1 / 7.5)
    return sid, out


def run_pool(fn, ids, workers):
    if workers > 1:
        with mp.get_context("fork").Pool(workers) as pool:
            return dict(pool.map(fn, ids, chunksize=1))
    return dict(fn(i) for i in ids)


def run_clips(classes, tick, speed, workers, gap_s=None, profile=None):
    from tools.gaze_eval import g5_engine as GE
    cfg = Cf.load()
    clips = []
    for stem in GE.STEMS:
        d = device_stream(f"d100_tune_{stem}")
        nd, info = armed_units(d, classes, gap_s)
        if profile:
            lower_ear(nd, info, profile)
        nd = hold(nd, tick)
        sls = S.stream_slices(nd)
        _G.update(d=nd, sls=sls, cfg=cfg, speed=speed)
        rr = run_pool(_job, sorted(sls), workers)
        _G.clear()
        for sid, segs in rr.items():
            for seg, r in segs.items():
                cls, unit = info[sid][seg]
                clips.append(dict(stem=stem, sid=int(sid), unit=unit, cls=cls, **r))
    return clips


def summarise(clips):
    by = {}
    for c in clips:
        by.setdefault(c["cls"], []).append(c)
    out = {}
    for cls, cs in sorted(by.items()):
        h = sum(c["dur_s"] for c in cs) / 3600
        n = lambda typ: sum(1 for c in cs for e in c["ev"] if e[0] == typ)  # noqa: E731
        out[cls] = dict(clips=len(cs), hours=h, armed=sum(c["armed"] for c in cs), calibrated=sum(c["cal"] for c in cs),
                        closure_clips=sum(1 for c in cs if any(e[0] in CLOSURE for e in c["ev"])),
                        ms_sl_clips=sum(1 for c in cs if any(e[0] in ("MICROSLEEP", "SLEEP") for e in c["ev"])),
                        microsleep=n("MICROSLEEP"), sleep=n("SLEEP"), unresp=n("UNRESPONSIVE:eyes_closed"),
                        closure_per_clip_h=sum(1 for c in cs for e in c["ev"] if e[0] in CLOSURE) / h if h else None,
                        perclos=n("FATIGUE_DROWSY"), perclos_clips=sum(1 for c in cs if any(e[0] == "FATIGUE_DROWSY" for e in c["ev"])),
                        warnings=n("LONG_GLANCE") + n("VATS"), warned_clips=sum(1 for c in cs if any(e[0] in ("LONG_GLANCE", "VATS") for e in c["ev"])))
        if cls == "Sleep":
            for dn in ("Day", "Night"):
                s = [c for c in cs if c["stem"].startswith(dn)]
                out[cls][f"recall_{dn.lower()}"] = sum(1 for c in s if any(e[0] in CLOSURE for e in c["ev"])) / len(s) if s else None
            out[cls]["recall"] = out[cls]["closure_clips"] / len(cs)
    aw = [c for c in clips if c["cls"] in AWAKE]
    if aw:
        h = sum(c["dur_s"] for c in aw) / 3600
        out["_awake"] = dict(clips=len(aw), hours=h, closure=sum(1 for c in aw for e in c["ev"] if e[0] in CLOSURE),
                             closure_clips=sum(1 for c in aw if any(e[0] in CLOSURE for e in c["ev"])),
                             closure_per_clip_h=sum(1 for c in aw for e in c["ev"] if e[0] in CLOSURE) / h)
    return out


# ------------------------------------------------------------------------------------------------ parts
def part_classes(a):
    clips = run_clips(None, a.tick, a.speed, a.workers)
    return dict(summary=summarise(clips), clips=clips)


def part_official(a):
    from tools.gaze_eval import g5_sleeparm as SA
    SA.cfg_of = lambda line: Cf.load()       # the FMEAN line's boundaries (right 16, down 8) are the product's
    clips, excl = SA.run_line("FMEAN", a.workers)
    sl = [c for c in clips if c["cls"] == "Sleep"]
    aw = [c for c in clips if c["cls"] != "Sleep"]
    h = sum(c["dur_s"] for c in aw) / 3600
    rec = lambda cs: sum(1 for c in cs if c["closure"] > 0) / len(cs) if cs else None  # noqa: E731
    s = dict(sleep_clips=len(sl), recall=rec(sl), recall_day=rec([c for c in sl if c["stem"].startswith("Day")]),
             recall_night=rec([c for c in sl if c["stem"].startswith("Night")]), sleep_caught=sum(1 for c in sl if c["closure"] > 0),
             awake_clips=len(aw), awake_hours=h, awake_closure=sum(c["closure"] for c in aw), awake_per_clip_h=sum(c["closure"] for c in aw) / h,
             awake_clips_alerted=sum(1 for c in aw if c["closure"] > 0), sleep_perclos=sum(c["perclos"] for c in sl),
             awake_perclos=sum(c["perclos"] for c in aw), excluded=excl)
    return dict(summary=s, clips=clips)


def part_normal(a):
    from tools.gaze_eval import g5_closure as GC
    from tools.gaze_eval import g5_engine as GE
    from tools.gaze_eval import g5_fullchan as FC
    GC.HOLD[0] = 0.0735
    FC.HOLD[0], FC.HOLD_MAX[0] = GC.HOLD[0], "short"
    FC.E1GAZE[0], GC.RIGHT[0] = True, 16.0
    rows, hrs = [], {}
    r, _ = GC.stream_events("lbw_tune", "FMEAN", a.workers, "lbw")
    rows += [dict(x, set="LBW") for x in r]
    hrs["LBW"] = 4.3855
    for mode, setname in (("held", "DS_heldout"), ("prefix", "DS_prefix")):
        h = 0.0
        for stem in GE.STEMS:
            r, hh = GC.stream_events(f"d100_tune_{stem}", "FMEAN", a.workers, mode)
            rows += [dict(x, set=setname) for x in r]
            h += hh
        hrs[setname] = h
    return dict(summary=dict(alerts=len(rows), hours=hrs, by_set={k: sum(1 for x in rows if x["set"] == k) for k in hrs}), alerts=rows)


def part_stress(a):
    res = {}
    for prof in PROFILES:
        clips = run_clips(LD_CLASSES + ("Sleep",), a.tick, a.speed, a.workers, profile=prof)
        sm = summarise(clips)
        ld = [c for c in clips if c["cls"] in LD_CLASSES]
        res[prof] = dict(summary=sm, look_down=dict(
            clips=len(ld), armed=sum(c["armed"] for c in ld),
            ms_sl_clips=sum(1 for c in ld if any(e[0] in ("MICROSLEEP", "SLEEP") for e in c["ev"])),
            microsleep=sum(1 for c in ld for e in c["ev"] if e[0] == "MICROSLEEP"), sleep=sum(1 for c in ld for e in c["ev"] if e[0] == "SLEEP"),
            unresp=sum(1 for c in ld for e in c["ev"] if e[0] == "UNRESPONSIVE:eyes_closed"),
            perclos=sum(1 for c in ld for e in c["ev"] if e[0] == "FATIGUE_DROWSY"),
            warned_clips=sum(1 for c in ld if any(e[0] in ("LONG_GLANCE", "VATS") for e in c["ev"]))), clips=clips)
        s = sm.get("Sleep", {})
        print(f"  {prof}: look-down clips {len(ld)}, with MICROSLEEP/SLEEP {res[prof]['look_down']['ms_sl_clips']} "
              f"(MS {res[prof]['look_down']['microsleep']}, SL {res[prof]['look_down']['sleep']}, UNRESP {res[prof]['look_down']['unresp']}); "
              f"Sleep clips {s.get('clips')}, with MICROSLEEP/SLEEP {s.get('ms_sl_clips')}, closure {s.get('closure_clips')}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=("classes", "official", "normal", "stress"))
    ap.add_argument("--override", action="append", default=[])
    ap.add_argument("--name", default="product")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tick", type=float, default=0.0735)
    ap.add_argument("--speed", type=float, default=math.nan)
    ap.add_argument("--uncal", action="store_true")
    a = ap.parse_args()
    a.workers = min(a.workers, 4)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    install_overrides(a.override, a.uncal)
    t0 = time.time()
    res = dict(classes=part_classes, official=part_official, normal=part_normal, stress=part_stress)[a.part](a)
    tag = a.name + ("" if a.part in ("official", "normal") else f"@{a.tick * 1000:g}ms") + \
        ("" if not math.isfinite(a.speed) else f"@{a.speed:g}kmh") + ("@uncal" if a.uncal else "")
    res = dict(res, meta=dict(part=a.part, name=a.name, overrides=a.override, tick=a.tick, speed=a.speed, uncal=a.uncal, seconds=time.time() - t0,
                             label="host device-path (F4 FMEAN + E1), Python engine, tune data only"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = OUT_DIR / f"{tag}_{a.part}.json"
    p.write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
    summ = res.get("summary")
    if a.part == "classes":
        for k, v in summ.items():
            print(k, json.dumps({kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()}))
    elif summ is not None:
        print(json.dumps({k: v for k, v in summ.items() if k != "excluded"}, default=str))
    print("wrote", p.relative_to(ROOT), f"({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
