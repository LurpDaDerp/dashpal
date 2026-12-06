"""G5 LBW warning loss (54 -> 33): which channel loses each of R's warnings, recall against the labels, and the boundaries that
would restore R's recall. Python engine, product configuration, speed unknown; variants as tools/gaze_eval/g5_fullchan.py
(R recorded today @13.62; G gaze-only V9_R192 @8; F full channel @8; FM full channel with the eye block on lm_mesh @8;
FMVE1 = FM with E1 gaze @8).

  loss     every LONG_GLANCE / VATS of R matched to G, F and FM (same type within +-3 s). For a warning F lacks: the chain step that
           loses it (R -> G: the gaze channel; G -> F: presence, head, eye_ok or timing), with the engine's deviation over the
           warning's window (LONG_GLANCE: [t - glance length, t]; VATS: [t - 4 s, t]) in each variant against its boundaries.
  recall   label off-road episodes: frames with lab_dev (angle of the label gaze from the drive's spherical median of label gaze,
           true degrees) >= theta, gaps <= 1 s merged; episodes of >= 2 / 3 / 3.5 / 5 s from the first calibrated frame; warned =
           a distraction interval (decision start..end) overlaps the episode. theta = 20 (engine_replay's LABEL_TH) and 30
           (the engine's true-degree zone, as a circle).
  sweep    FM with V9 (or E1) at yaw boundaries x down boundaries: LBW recall (theta 20 / 30) and false warnings (engine_replay's
           rule) plus all Drive_Safe warnings (held-out and the never-scored prefixes, g5_ds_extra's swap) = the pooled normal driving.

    .venv/bin/python -B -m tools.gaze_eval.g5_lbwloss loss|recall|sweep [--workers 4]
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os

import numpy as np

from tools.gaze_eval import g5_devpath as P
from tools.gaze_eval import g5_engine as GE
from tools.gaze_eval import g5_fullchan as FC

G5 = GE.G5
OUT = P.WT / "tools/models/gaze/results/rt3/g5_lbwloss.json"
_G = {}


def cfg_for(down, yaw=None, base=None):
    from dms import config as Cf
    cfg = copy.deepcopy(base) if base is not None else Cf.load()
    g = list(cfg["decision"]["gain"])
    td = cfg["decision"]["true_deg"]
    g[3] = down / td[3]
    if yaw is not None:
        g[0], g[1] = yaw / td[0], yaw / td[1]
    cfg["decision"]["gain"] = type(cfg["decision"]["gain"])(g)
    return cfg


def bounds(cfg):
    g, td = cfg["decision"]["gain"], cfg["decision"]["true_deg"]
    return [round(g[i] * td[i], 2) for i in range(4)]


def _run(job):
    """One drive of one variant: events and per-frame engine state."""
    from dms import streams as S
    from dms.frame import Context
    sid, v = job
    d, cfg = _G["d"][v], _G["cfg"][v]
    sl = _G["sls"][sid]
    outs = S.run_stream(d, sl, cfg, ctx_fn=lambda i: Context(speed_kmh=math.nan))[0]
    a, b = sl[0]
    ev = [(e.type, float(e.t), float(e.value)) for o in outs for e in o.events if e.type in ("LONG_GLANCE", "VATS")]
    st = dict(dev_yaw=np.array([o.dev_yaw for o in outs]), dev_pitch=np.array([o.dev_pitch for o in outs]),
              offroad=np.array([bool(o.offroad) for o in outs]), quality=np.array([o.quality for o in outs]), cal=np.array([bool(o.calibrated) for o in outs]))
    from tools import engine_replay as ER
    iv = ER.intervals(outs, float(d["t"][b - 1]))
    return (sid, v), (ev, st, iv)


def load_variants(vs, down=None):
    from dms import streams as S
    _G["d"], _G["cfg"] = {}, {}
    for v in vs:
        d, _ = FC.variant_stream("lbw_tune", v)
        _G["d"][v] = d
        _G["cfg"][v] = cfg_for(FC.BOUND[v] if down is None else down)
    _G["sls"] = S.stream_slices(next(iter(_G["d"].values())))


def pool(jobs, workers):
    from tools import engine_replay as ER
    return ER.run_pool(_run, jobs, workers)


def loss(workers):
    vs = ("R", "G", "F", "FM")
    load_variants(vs)
    sids = sorted(_G["sls"])
    res = pool([(s, v) for s in sids for v in vs], workers)
    rec = _G["d"]["R"]
    rows = []
    for s in sids:
        a, b = _G["sls"][s][0]
        t = rec["t"][a:b]
        for typ, te, val in res[(s, "R")][0]:
            w0 = te - (val if typ == "LONG_GLANCE" and val > 0 else 4.0)
            win = (t >= w0 - 1e-6) & (t <= te + 1e-6)
            row = dict(drive=int(s), type=typ, t=round(te, 2), value=round(val, 2),
                       label_dev_median=float(np.nanmedian(rec["lab_dev"][a:b][win])) if np.isfinite(rec["lab_dev"][a:b][win]).any() else None)
            for v in vs:
                ev, st, _ = res[(s, v)]
                same = [e for e in ev if e[0] == typ and abs(e[1] - te) <= 3.0]
                other = [e for e in ev if abs(e[1] - te) <= 6.0]
                d = _G["d"][v]
                obs = win & (d["kind"][a:b] >= 0)
                row[v] = dict(kept=bool(same), near=[(e[0], round(e[1], 2)) for e in other if not same],
                              dev_yaw=float(np.nanmedian(st["dev_yaw"][win])) if np.isfinite(st["dev_yaw"][win]).any() else None,
                              dev_pitch=float(np.nanmedian(st["dev_pitch"][win])) if np.isfinite(st["dev_pitch"][win]).any() else None,
                              offroad_share=float(st["offroad"][win].mean()) if win.any() else None,
                              noface_share=float((d["kind"][a:b][obs] == 0).mean()) if obs.any() else None,
                              gaze_nan_share=float((~np.isfinite(d["gaze"][a:b][obs & (d["kind"][a:b] == 1)]).any(1)).mean()) if (obs & (d["kind"][a:b] == 1)).any() else None,
                              eye_ok_none_share=float((~d["eye_ok"][a:b][obs & (d["kind"][a:b] == 1)].any(1)).mean()) if (obs & (d["kind"][a:b] == 1)).any() else None,
                              head_only_share=float((st["quality"][win] == "head_only").mean()) if win.any() else None)
            # cause for a warning F (or FM) lacks
            for tgt in ("F", "FM"):
                if row[tgt]["kept"]:
                    row[f"cause_{tgt}"] = "kept"
                    continue
                if not row["G"]["kept"]:
                    g = row["G"]
                    if (g["gaze_nan_share"] or 0) > 0.5:
                        cause = "presence (device found no face: gaze missing)"
                    elif g["near"]:
                        cause = "timing / type (G warns nearby: " + ",".join(f"{x[0]}@{x[1]}" for x in g["near"]) + ")"
                    else:
                        cause = "gaze head (deviation inside the boundary)"
                    row[f"cause_{tgt}"] = "R->G " + cause
                else:
                    f = row[tgt]
                    if (f["noface_share"] or 0) > 0.2:
                        cause = "presence / FACE_LOST"
                    elif (f["head_only_share"] or 0) > 0.3 and (row["G"]["head_only_share"] or 0) <= 0.3:
                        cause = "head (head-only level)"
                    elif (f["eye_ok_none_share"] or 0) > 0.3:
                        cause = "eye_ok"
                    elif f["near"]:
                        cause = "timing / type (warns nearby: " + ",".join(f"{x[0]}@{x[1]}" for x in f["near"]) + ")"
                    else:
                        cause = "head / gaze on device frames (deviation inside the boundary)"
                    row[f"cause_{tgt}"] = "G->" + tgt + " " + cause
            rows.append(row)
    summ = {}
    for tgt in ("F", "FM"):
        c = {}
        for r in rows:
            k = (r["type"], r[f"cause_{tgt}"].split(" (")[0])
            c[" | ".join(k)] = c.get(" | ".join(k), 0) + 1
        summ[tgt] = dict(sorted(c.items()))
    lost_g = [r for r in rows if not r["G"]["kept"]]
    gaze_in = [r for r in lost_g if r["cause_F"].startswith("R->G gaze head")]
    summ["R_to_G_gaze_head_lost"] = dict(n=len(gaze_in), R_dev_yaw_abs_median=float(np.median([abs(r["R"]["dev_yaw"]) for r in gaze_in if r["R"]["dev_yaw"] is not None])) if gaze_in else None,
                                         G_dev_yaw_abs_median=float(np.median([abs(r["G"]["dev_yaw"]) for r in gaze_in if r["G"]["dev_yaw"] is not None])) if gaze_in else None,
                                         R_dev_pitch_median=float(np.median([r["R"]["dev_pitch"] for r in gaze_in if r["R"]["dev_pitch"] is not None])) if gaze_in else None,
                                         G_dev_pitch_median=float(np.median([r["G"]["dev_pitch"] for r in gaze_in if r["G"]["dev_pitch"] is not None])) if gaze_in else None)
    summ["bounds"] = {v: bounds(_G["cfg"][v]) for v in vs}
    save("loss", dict(rows=rows, summary=summ))
    print(json.dumps(summ, indent=1))
    for r in rows:
        if r["cause_F"] != "kept":
            print(r["drive"], r["type"], r["t"], "lab", None if r["label_dev_median"] is None else round(r["label_dev_median"], 1),
                  "| R yaw/pitch", rnd(r["R"]["dev_yaw"]), rnd(r["R"]["dev_pitch"]), "| G", rnd(r["G"]["dev_yaw"]), rnd(r["G"]["dev_pitch"]),
                  "| F", rnd(r["F"]["dev_yaw"]), rnd(r["F"]["dev_pitch"]), "noface", rnd(r["F"]["noface_share"], 2), "|", r["cause_F"], "| FM:", r["cause_FM"])


def rnd(x, n=1):
    return None if x is None else round(x, n)


def save(key, val):
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    res[key] = val
    res.update(doc=__doc__.split("\n")[0], label="host device-path (F4 FRAME fields) / recorded; Python engine, product configuration, speed unknown")
    tmp = OUT.with_name(OUT.name + ".tmp")
    tmp.write_text(json.dumps(res, indent=1) + "\n")
    os.replace(tmp, OUT)


def episodes(t, dev, theta, gap=1.0, period=0.2):
    off = dev >= theta
    out, start, prev = [], None, None
    for ti, f in zip(t, off):
        if start is not None and (not f or ti - prev > gap):
            out.append((start, prev + period))
            start = None
        if f and start is None:
            start = ti
        prev = ti
    if start is not None:
        out.append((start, prev + period))
    return out


def recall_of(res, vs, thetas=(20.0, 30.0), durs=(2.0, 3.0, 3.5, 5.0)):
    rec = _G["d"]["R"]
    out = {}
    for v in vs:
        o = {}
        for th in thetas:
            ep = []
            for s in sorted(_G["sls"]):
                a, b = _G["sls"][s][0]
                t, dv = rec["t"][a:b], rec["lab_dev"][a:b]
                lab = rec["kind"][a:b] >= 0
                _, st, iv = res[(s, v)]
                cal = st["cal"][lab]
                for e0, e1 in episodes(t[lab], dv[lab], th):
                    i = min(np.searchsorted(t[lab], e0), len(cal) - 1)
                    if not cal[i]:
                        continue
                    ep.append((e1 - e0, any(ta <= e1 and tb >= e0 for ta, tb, _ in iv)))
            o[f"theta{th:g}"] = {f">={d:g}s": dict(n=sum(1 for x in ep if x[0] >= d - 1e-9), warned=sum(1 for x in ep if x[0] >= d - 1e-9 and x[1]))
                                 for d in durs}
        out[v] = o
    return out


def recall(workers):
    vs = ("R", "F", "FM", "FMVE1")
    load_variants(vs)
    res = pool([(s, v) for s in sorted(_G["sls"]) for v in vs], workers)
    out = recall_of(res, vs)
    save("recall", out)
    for v, o in out.items():
        print(v, json.dumps({th: {d: f"{x['warned']}/{x['n']}" for d, x in oo.items()} for th, oo in o.items()}))


def ds_warnings(v, cfg, workers):
    """All Drive_Safe warnings of one variant / config: held-out clips (engine_replay d100 jobs) and the swapped prefixes."""
    from dms import streams as S
    from tools import engine_replay as ER
    from tools.gaze_eval import g5_ds_extra as DX
    k_h = k_x = 0
    h_h = h_x = 0.0
    for stem in GE.STEMS:
        name = f"d100_tune_{stem}"
        d, _ = FC.variant_stream(name, v)
        sls0 = S.stream_slices(d)
        units, sls = {}, {}
        for u in d["meta"]["units"]:
            segs = [sg for sg in u[2]["segs"] if sg["seg"] == 0 or sg["cls"] == "Drive_Safe_heldout"]
            if len(segs) < 2 or any(sg["seg"] not in sls0[u[0]] for sg in segs):
                continue
            units[u[0]] = dict(u[2], segs=segs)
            sls[u[0]] = {sg["seg"]: sls0[u[0]][sg["seg"]] for sg in segs}
        ER._G.update(d=d, sls=sls, cfg=cfg, speed=math.nan, units=units)
        rr = ER.run_pool(ER.d100_job, sorted(sls), workers)
        for rows in rr.values():
            for r in rows:
                if r["cls"] == "Drive_Safe_heldout":
                    k_h += r["warnings"]
                    h_h += r["seconds"] / 3600
        nd = DX.swapped(d, d["gaze"])
        gap = max(cfg["runtime"]["gap_reset_s"], cfg["decision"]["gap_reset_s"])
        for sid in np.unique(nd["stream"]):
            msk = (nd["stream"] == sid) & (nd["seg"] == 1)
            n0 = int(((nd["stream"] == sid) & (nd["seg"] == 0)).sum())
            nd["t"][msk] = n0 / 7.5 + max(gap, 2.0) + 1 / 7.5 + np.arange(msk.sum()) / 7.5
        ER._G.update(d=nd, sls=S.stream_slices(nd), cfg=cfg, speed=math.nan, units={u[0]: u[2] for u in nd["meta"]["units"]})
        rr = ER.run_pool(ER.d100_job, sorted(ER._G["sls"]), workers)
        for rows in rr.values():
            for r in rows:
                if r["cls"] == "Drive_Safe_prefix":
                    k_x += r["warnings"]
                    h_x += r["seconds"] / 3600
        ER._G.clear()
    return k_h, h_h, k_x, h_x


def sweep(workers, yaws=(20.76, 18.0, 16.0, 14.0), downs=(8.0,), heads=("FM",)):
    from tools import engine_replay as ER
    from tools.gaze_eval.g5_ds_extra import rate
    out = json.loads(OUT.read_text()).get("sweep", {}) if OUT.exists() else {}
    base_rec = None
    for head in heads:
        for yaw in yaws:
            for down in downs:
                key = f"{head}|yaw{yaw:g}|down{down:g}"
                if key in out:
                    continue
                cfg = cfg_for(down, yaw)
                load_variants(("R", head))
                _G["cfg"][head] = cfg
                vs = (head,) if base_rec is not None else ("R", head)
                res = pool([(s, v) for s in sorted(_G["sls"]) for v in vs], workers)
                rc = recall_of(res, vs)
                if base_rec is None:
                    base_rec = rc["R"]
                    out["R_recall"] = base_rec
                # LBW false warnings with engine_replay's rule (no label frame >= LABEL_TH within [t - 2 s, t + 1 s])
                rec = _G["d"]["R"]
                nw = nf = 0
                for s_ in sorted(_G["sls"]):
                    a_, b_ = _G["sls"][s_][0]
                    lab = rec["kind"][a_:b_] >= 0
                    tl, dl = rec["t"][a_:b_][lab], rec["lab_dev"][a_:b_][lab]
                    for typ, te, _ in res[(s_, head)][0]:
                        nw += 1
                        w = (tl >= te - ER.FALSE_WIN[0] - 1e-9) & (tl <= te + ER.FALSE_WIN[1] + 1e-9)
                        nf += not (dl[w] >= ER.LABEL_TH).any()
                lp = dict(warnings=nw, false_warnings=nf, hours_calibrated=4.3855)
                k_h, h_h, k_x, h_x = ds_warnings(head, cfg, workers)
                lk, lh = lp["false_warnings"], lp["hours_calibrated"]
                out[key] = dict(bounds=bounds(cfg), recall=rc[head], lbw_warnings=lp["warnings"], lbw_false=lk, lbw_hours=lh,
                                ds_heldout=[k_h, h_h], ds_prefix=[k_x, h_x], normal_pooled=rate(lk + k_h + k_x, lh + h_h + h_x))
                r = out[key]
                print(key, "recall th20", {dd: f"{x['warned']}/{x['n']}" for dd, x in r["recall"]["theta20"].items()},
                      "th30", {dd: f"{x['warned']}/{x['n']}" for dd, x in r["recall"]["theta30"].items()},
                      "| LBW warn", r["lbw_warnings"], "false", lk, "| DS", k_h + k_x, f"/ {h_h + h_x:.3f} h", "| pooled", json.dumps(r["normal_pooled"]), flush=True)
                save("sweep", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("loss", "recall", "sweep"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--heads", default="FM")
    ap.add_argument("--yaws", default="20.76,18,16,14")
    ap.add_argument("--downs", default="8")
    a = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if a.stage == "loss":
        loss(a.workers)
    elif a.stage == "recall":
        recall(a.workers)
    else:
        sweep(a.workers, yaws=tuple(float(x) for x in a.yaws.split(",")), downs=tuple(float(x) for x in a.downs.split(",")),
              heads=tuple(a.heads.split(",")))


if __name__ == "__main__":
    main()
