"""G5 closure alerts on 100-Driver Sleep clips with the engine armed (tune data only; engine-only on stored device fields).
Label: host device-path, Python engine.

Per unit (driver / camera / day-night) the engine is calibrated and armed on that unit's own Drive_Safe held-out frames
(the roles-swapped method of g5_ds_extra.swapped), then every scored clip runs from a COPY of that state. The held-out
material is 1.5-4 s per unit, far less than drowsy.arm_level_s (30 s), so it is looped (frame order kept, 7.5 Hz times)
to CALIB_S seconds (inside the level's 120 s window; 45 s left a third of the units unarmed on today's 196 ms feed). Scored clips, each at its own frame times starting 2 s after the calibration: Sleep (truth = the class label), and the awake
set Talk_Left, Talk_Right, Yawning and the stream prefix (Drive_Safe material not used for calibration). Each line runs at its
real feed: g5_fullchan.hold (newest real frame at or before each tick, held at most 1.25 source periods).

Per clip: closure alerts (MICROSLEEP, SLEEP, UNRESPONSIVE eyes_closed), PERCLOS advisory (FATIGUE_DROWSY), the first alert
time, the first recorded-closed frame (ref_closed of the float reference run), and the share of face frames with no readable
eye in the recording (eyes hidden).

    .venv/bin/python -B -m tools.gaze_eval.g5_sleeparm [--lines C,FMEAN,...] [--workers 4]
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np

from tools.gaze_eval import g5_devpath as P
from tools.gaze_eval import g5_engine as GE
from tools.gaze_eval import g5_fullchan as FC

OUT = P.WT / "tools/models/gaze/results/rt3/g5_sleeparm.json"
CALIB_S = 110.0
GAP_S = 2.0
SCORED = ("Sleep", "Talk_Left", "Talk_Right", "Yawning", "prefix")
CLOSURE = ("MICROSLEEP", "SLEEP", "UNRESPONSIVE:eyes_closed")
# name: (variant, tick s, (close_on, close_off) or None, E1 gaze, right boundary, down boundary, earmap). Shipping configuration:
# the look-down cue at the gaze down boundary (drowsy.look_down_deg as configured, null).
LINES = {"C": ("C", 0.196, None, False, None, 13.62, None),
         "FMEAN": ("FMEAN", 0.0735, None, True, 16.0, 8.0, None),
         "BIL": ("FMAP", 0.0735, None, True, 16.0, 8.0, "BIL:all"),
         "FM": ("FM", 0.0735, None, True, 16.0, 8.0, None),
         "merged36": ("F", 0.0735, (0.36, 0.29), True, 16.0, 8.0, None),
         "FL": ("FL", 0.0735, None, True, 16.0, 8.0, None)}
_G = {}


def cfg_of(line):
    from dms import config as Cf
    v, _, co, _, right, down, _ = LINES[line]
    cfg = Cf.load()
    g = list(cfg["decision"]["gain"])
    td = cfg["decision"]["true_deg"]
    g[3] = down / td[3]
    if right:
        g[1] = right / td[1]
    cfg["decision"]["gain"] = type(cfg["decision"]["gain"])(g)
    if co:
        cfg["drowsy"]["close_on"], cfg["drowsy"]["close_off"] = co
    return cfg


def armed_stream(d):
    """Per unit: seg 0 = held-out Drive_Safe frames looped to CALIB_S; seg k = each scored clip at its own relative times.
    Returns the stream, {sid: {seg: (cls, source row index array)}} and the excluded units."""
    from dms import streams as S
    sls = S.stream_slices(d)
    keys = [k for k, v in d.items() if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(d["t"])]
    parts, info, units, excl = [], {}, [], []
    for u in d["meta"]["units"]:
        sid = u[0]
        sl = sls.get(sid, {})
        held = [sg for sg in u[2]["segs"] if sg["cls"] == "Drive_Safe_heldout" and sg["seg"] in sl]
        sc = [sg for sg in u[2]["segs"] if sg["cls"] in SCORED and sg["seg"] in sl]
        if not any(sg["cls"] == "Sleep" for sg in sc) and not sc:
            continue
        if not held:
            excl.append(u[1])
            continue
        a0, b0 = sl[held[0]["seg"]]
        if (d["kind"][a0:b0] == 1).sum() < 5:
            excl.append(u[1])
            continue
        n_cal = int(math.ceil(CALIB_S * 7.5))
        idx = [np.resize(np.arange(a0, b0), n_cal)]
        t = [np.arange(n_cal) / 7.5]
        seg = [np.zeros(n_cal, np.int64)]
        t_end = n_cal / 7.5 + GAP_S
        info[sid] = {}
        segs = [dict(seg=0, cls="calib_heldout_looped", n=n_cal, t0=0.0)]
        for k, sg in enumerate(sc, 1):
            a, b = sl[sg["seg"]]
            tt = d["t"][a:b] - d["t"][a]
            idx.append(np.arange(a, b))
            t.append(t_end + tt)
            seg.append(np.full(b - a, k, np.int64))
            info[sid][k] = (sg["cls"], np.arange(a, b))
            segs.append(dict(seg=k, cls=sg["cls"], n=b - a, t0=float(t_end)))
            # every clip starts GAP_S after the calibration (its own engine copy; a later start would pass relearn_gap_s)
        ii = np.concatenate(idx)
        part = {k_: d[k_][ii].copy() for k_ in keys}
        part["t"] = np.concatenate(t)
        part["seg"] = np.concatenate(seg)
        part["stream"][:] = sid
        parts.append(part)
        units.append([sid, u[1], dict(unit=u[2]["unit"], startup_s=None, segs=segs)])
    nd = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    nd["meta"] = dict(d["meta"], units=units)
    nd["events"] = []
    return nd, info, excl


def _job(sid):
    from dms import streams as S
    from dms.frame import Context
    d, sls, cfg = _G["d"], _G["sls"], _G["cfg"]
    res = S.run_stream(d, sls[sid], cfg, startup_s=None, ctx_fn=lambda i: Context(speed_kmh=math.nan), keep=False)
    out = {}
    for seg, outs in res.items():
        if seg == 0:
            continue
        a, b = sls[sid][seg]
        ev, armed = [], bool(outs[0].drowsy_armed) if outs else False
        for o in outs:
            for e in o.events:
                typ = e.type if e.type != "UNRESPONSIVE" else "UNRESPONSIVE:" + str(e.detail)
                if typ in CLOSURE or typ == "FATIGUE_DROWSY":
                    ev.append((typ, float(e.t) - float(d["t"][a])))
        out[int(seg)] = dict(ev=ev, armed_at_start=armed)
    return sid, out


def run_line(line, workers):
    from dms import streams as S
    from tools import engine_replay as ER
    v, tick, _, e1, _, _, emap = LINES[line]
    if emap:
        os.environ["G5_EARMAP"] = emap
    FC.E1GAZE[0] = e1
    FC.HOLD_MAX[0] = "short"
    cfg = cfg_of(line)
    clips, excl = [], []
    for stem in GE.STEMS:
        name = f"d100_tune_{stem}"
        rec = S.load(S.STREAMS / f"{name}.npz")
        d, _ = FC.variant_stream(name, v)
        nd, info, ex = armed_stream(d)
        excl += [f"{stem}:{x}" for x in ex]
        nd = FC.hold(nd, None, tick)[0]
        sls = S.stream_slices(nd)
        _G.update(d=nd, sls=sls, cfg=cfg)
        rr = ER.run_pool(_job, sorted(sls), workers)
        _G.clear()
        for sid, segs in rr.items():
            for seg, r in segs.items():
                cls, src = info[sid][seg]
                face = rec["kind"][src] == 1
                closed = rec["ref_closed"][src].astype(bool) & face
                tt = rec["t"][src] - rec["t"][src[0]]
                hidden = face & ~rec["eye_ok"][src].any(1)
                cl = [t for typ, t in r["ev"] if typ in CLOSURE]
                clips.append(dict(stem=stem, sid=int(sid), cls=cls, dur_s=float(tt[-1] + 1 / 7.5), armed=r["armed_at_start"],
                                  closure=len(cl), types=sorted({typ for typ, _ in r["ev"] if typ in CLOSURE}),
                                  first_alert_s=min(cl) if cl else None, perclos=any(typ == "FATIGUE_DROWSY" for typ, _ in r["ev"]),
                                  first_closed_s=float(tt[closed][0]) if closed.any() else None,
                                  closed_share=float(closed.sum() / max(face.sum(), 1)), face_share=float(face.mean()),
                                  hidden_share=float(hidden.sum() / max(face.sum(), 1))))
    FC.E1GAZE[0] = False
    os.environ.pop("G5_EARMAP", None)
    return clips, sorted(set(excl))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lines", default=",".join(LINES))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    res.setdefault("lines", {})
    for line in a.lines.split(","):
        clips, excl = run_line(line, a.workers)
        res["lines"][line] = dict(spec=dict(zip(("variant", "tick_s", "close_on_off", "e1", "right", "down", "earmap"), LINES[line])),
                                  clips=clips, excluded_units=excl)
        sl = [c for c in clips if c["cls"] == "Sleep"]
        print(line, "Sleep clips", len(sl), "armed", sum(c["armed"] for c in sl), "with closure alert", sum(c["closure"] > 0 for c in sl),
              "perclos", sum(c["perclos"] for c in sl), "| awake clips", len(clips) - len(sl), "closure alerts", sum(c["closure"] for c in clips if c["cls"] != "Sleep"),
              "| excluded", len(excl), flush=True)
        res.update(doc=__doc__.split("\n")[0], label="host device-path; Python engine; tune data only", calib_s=CALIB_S)
        tmp = OUT.with_name(OUT.name + ".tmp")
        tmp.write_text(json.dumps(res, indent=1) + "\n")
        os.replace(tmp, OUT)


if __name__ == "__main__":
    main()
