"""G5 closure events against today's C path, event by event (100-Driver, the C line's class subset). Label: host device-path,
Python engine, product configuration, speed unknown; engine-only on stored device fields (tune data only).

Reference: the C path (today's production, e960939 twin of output_c.img 59abdc9e) at its 196 ms tick. Lines: closure routes on
the F4 fields with E1 gaze at L / R / D 20.76 / 16 / 8, at 73.5 ms (and FMEAN at 196 ms: the feed-timing test). Feeds: hold-short
(newest observed frame held at most 1.25 source periods) and hold-1s (g5_fullchan.hold).

Per line: c1 counts (MICROSLEEP / SLEEP / eyes-closed UNRESPONSIVE / FATIGUE_DROWSY) and every closure event; for each of the
reference's MICROSLEEP and SLEEP events: caught (same type within +-3 s on the same clip) or missed, and for a miss the line's
trace in [t - 6 s, t + 1 s]: minimum z (= 1 - eye_openness) and EAR (r_drowsy input), the longest run with z >= close_on (s),
the engine's longest counted closure (closure_s), eye_ok (both / any) and face shares, armed at the event time.

    .venv/bin/python -B -m tools.gaze_eval.g5_closev --hold-max short [--workers 4]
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

OUT = P.WT / "tools/models/gaze/results/rt3/g5_closev.json"
CLASSES = ("Sleep", "Text_Left", "Text_Right", "Talk_Left", "Talk_Right", "Make_Up", "Operate_GPS", "Drive_Safe_heldout", "Look_Down",
           "Yawning", "Look_Left", "Look_Right")
# name: (variant, hold s, (close_on, close_off) or None, E1 gaze, right boundary, down boundary)
LINES = {"C": ("C", 0.196, None, False, None, 13.62),
         "FMEAN45": ("FMEAN", 0.0735, None, True, 16.0, 8.0),
         "FMEAN40": ("FMEAN", 0.0735, (0.40, 0.32), True, 16.0, 8.0),
         "FMEAN36": ("FMEAN", 0.0735, (0.36, 0.29), True, 16.0, 8.0),
         "FM45": ("FM", 0.0735, None, True, 16.0, 8.0),
         "FM50": ("FM", 0.0735, (0.50, 0.40), True, 16.0, 8.0),
         "merged36": ("F", 0.0735, (0.36, 0.29), True, 16.0, 8.0),
         "FMEAN45@196": ("FMEAN", 0.196, None, True, 16.0, 8.0),
         # hold 0: the source rows at their own times (7.5 Hz, no board tick): every real frame once, no held copies, none skipped
         "FMEAN45@real": ("FMEAN", 0.0, None, True, 16.0, 8.0),
         "FM50@real": ("FM", 0.0, (0.50, 0.40), True, 16.0, 8.0)}
TYPES = ("MICROSLEEP", "SLEEP", "UNRESPONSIVE:eyes_closed", "FATIGUE_DROWSY")
_G = {}


def cfg_of(line):
    from dms import config as Cf
    v, _, co, _, right, down = LINES[line]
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


def _job(sid):
    from dms import streams as S
    from dms.frame import Context
    d, sls, cfg, units, want = _G["d"], _G["sls"], _G["cfg"], _G["units"], _G["want"]
    res = S.run_stream(d, sls[sid], cfg, startup_s=units[sid]["startup_s"], ctx_fn=lambda i: Context(speed_kmh=math.nan), keep=False)
    ev, tr = [], {}
    cls = {sg["seg"]: sg["cls"] for sg in units[sid]["segs"]}
    for seg, outs in res.items():
        if seg == 0:
            continue
        for o in outs:
            for e in o.events:
                typ = e.type if e.type != "UNRESPONSIVE" else ("UNRESPONSIVE:" + str(e.detail))
                if typ in TYPES:
                    ev.append(dict(sid=int(sid), seg=int(seg), cls=cls.get(seg), type=typ, t=round(float(e.t), 2), value=round(float(e.value), 2)))
        if (int(sid), int(seg)) in want:
            a, b = sls[sid][seg]
            tr[(int(sid), int(seg))] = dict(t=d["t"][a:b].copy(), z=np.array([1.0 - o.eye_openness for o in outs]), cs=np.array([o.closure_s for o in outs]),
                                            armed=np.array([o.drowsy_armed for o in outs]), ear=d["r_drowsy"][a:b].copy(),
                                            eok=d["eye_ok"][a:b].copy(), face=(d["kind"][a:b] == 1))
    return sid, (ev, tr)


def run_line(line, workers, want):
    from dms import streams as S
    from tools import engine_replay as ER
    v, hold_s, co, e1, right, down = LINES[line]
    cfg = cfg_of(line)
    FC.E1GAZE[0] = e1
    evs, trs = [], {}
    for stem in GE.STEMS:
        name = f"d100_tune_{stem}"
        d, _ = FC.variant_stream(name, v)
        if hold_s:
            d = FC.hold(d, None, hold_s)[0]
        sls0 = S.stream_slices(d)
        units, sls = {}, {}
        for u in d["meta"]["units"]:
            sid = u[0]
            keep = [sg for sg in u[2]["segs"] if (sg["seg"] == 0 or sg["cls"] in CLASSES) and sg["seg"] in sls0.get(sid, {})]
            if len(keep) < 2:
                continue
            units[sid] = dict(u[2], segs=keep)
            sls[sid] = {sg["seg"]: sls0[sid][sg["seg"]] for sg in keep}
        _G.update(d=d, sls=sls, cfg=cfg, units=units, want={(s, g) for (st, s, g) in want if st == stem})
        rr = ER.run_pool(_job, sorted(sls), workers)
        for sid, (ev, tr) in rr.items():
            for e in ev:
                e["stem"] = stem
            evs += ev
            for (s, g), x in tr.items():
                trs[(stem, s, g)] = x
        _G.clear()
    FC.E1GAZE[0] = False
    return evs, trs, cfg["drowsy"]["close_on"]


def diag(x, t0, close_on):
    if x is None:
        return None
    m = (x["t"] >= t0 - 6.0) & (x["t"] <= t0 + 1.0)
    if not m.any():
        return None
    t, z = x["t"][m], x["z"][m]
    above = np.nan_to_num(z, nan=-1.0) >= close_on
    run = best = 0.0
    for i in range(len(t)):
        if above[i]:
            run += (t[i] - t[i - 1]) if i and above[i - 1] else 0.0
            best = max(best, run)
        else:
            run = 0.0
    f = x["face"][m]
    eok = x["eok"][m]
    k = np.searchsorted(t, t0, "right") - 1
    armed = x["armed"][m]             # index the window (t, k are window-relative)
    return dict(z_min=None if not np.isfinite(z).any() else round(float(np.nanmax(z)), 3),
                z_note="z_min is the deepest closure: the maximum z (= 1 - eye_openness)",
                ear_min=None if not np.isfinite(x["ear"][m]).any() else round(float(np.nanmin(x["ear"][m])), 3),
                longest_above_close_on_s=round(best, 2), closure_s_max=round(float(np.nanmax(x["cs"][m])), 2) if len(t) else None,
                eye_ok_both=round(float(eok.all(1)[f].mean()), 2) if f.any() else None, eye_ok_any=round(float(eok.any(1)[f].mean()), 2) if f.any() else None,
                face=round(float(f.mean()), 2), armed_at_t=bool(armed[max(k, 0)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hold-max", choices=("short", "1s"), default="short")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lines", default=",".join(LINES))
    a = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    FC.HOLD_MAX[0] = a.hold_max
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    feed = res.setdefault(a.hold_max, {})
    ref_ev, _, _ = run_line("C", a.workers, set())
    ref = [e for e in ref_ev if e["type"] in ("MICROSLEEP", "SLEEP")]
    want = {(e["stem"], e["sid"], e["seg"]) for e in ref}
    out = {}
    for line in a.lines.split(","):
        evs, trs, co = run_line(line, a.workers, want)
        c1 = {tp: sum(1 for e in evs if e["type"] == tp) for tp in TYPES}
        rows = []
        for r in ref:
            hit = [e for e in evs if e["stem"] == r["stem"] and e["sid"] == r["sid"] and e["seg"] == r["seg"] and abs(e["t"] - r["t"]) <= 3.0]
            same = [e for e in hit if e["type"] == r["type"]]
            row = dict(ref=r, caught=bool(same), other_type=[e["type"] for e in hit if e["type"] != r["type"]])
            if not same:
                row["miss"] = diag(trs.get((r["stem"], r["sid"], r["seg"])), r["t"], co)
            rows.append(row)
        out[line] = dict(spec=dict(zip(("variant", "hold_s", "close_on_off", "e1", "right", "down"), LINES[line])), c1=c1, events=evs, ref_events=rows,
                         ref_caught=dict(MICROSLEEP=sum(1 for x in rows if x["caught"] and x["ref"]["type"] == "MICROSLEEP"),
                                         SLEEP=sum(1 for x in rows if x["caught"] and x["ref"]["type"] == "SLEEP")))
        print(line, json.dumps(c1), "ref caught", json.dumps(out[line]["ref_caught"]), flush=True)
        for x in rows:
            print("   ", x["ref"]["type"], x["ref"]["stem"], x["ref"]["sid"], x["ref"]["seg"], x["ref"]["cls"], x["ref"]["t"], "caught" if x["caught"] else "MISSED",
                  x["other_type"] or "", json.dumps(x.get("miss")) if not x["caught"] else "", flush=True)
    feed.update(out)
    res.update(doc=__doc__.split("\n")[0], label="host device-path; Python engine, product configuration, speed unknown; tune data only")
    tmp = OUT.with_name(OUT.name + ".tmp")
    tmp.write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
    os.replace(tmp, OUT)


if __name__ == "__main__":
    main()
