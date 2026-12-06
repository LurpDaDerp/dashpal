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
from pathlib import Path

from tools.gaze_eval import g5_devpath as P
from tools.gaze_eval import g5_engine as GE
from tools.gaze_eval import g5_fullchan as FC

G5 = GE.G5
OUT = Path(os.environ["G5_LBWLOSS_OUT"]) if os.environ.get("G5_LBWLOSS_OUT") else P.WT / "tools/models/gaze/results/rt3/g5_lbwloss.json"
_G = {}
HOLD = [0.0]       # --hold-ms: every stream sample-and-held on a board tick (g5_fullchan.hold)


def cfg_for(down, yaw=None, base=None, yaw_r=None):
    from dms import config as Cf
    cfg = copy.deepcopy(base) if base is not None else Cf.load()
    g = list(cfg["decision"]["gain"])
    td = cfg["decision"]["true_deg"]
    g[3] = down / td[3]
    if yaw is not None:                  # gain[0] = left (dev_yaw > 0), gain[1] = right (dev_yaw < 0) (dms/decision.py _norm / _zone)
        g[0], g[1] = yaw / td[0], (yaw if yaw_r is None else yaw_r) / td[1]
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
    closure = [e.type if e.type != "UNRESPONSIVE" else "UNRESPONSIVE:eyes_closed" for o in outs for e in o.events
               if e.type in ("MICROSLEEP", "SLEEP") or (e.type == "UNRESPONSIVE" and e.detail == "eyes_closed")]
    st = dict(closure=closure, face_lost=sum(1 for o in outs for e in o.events if e.type == "FACE_LOST"),
              types={t: sum(1 for o in outs for e in o.events if e.type == t) for t in ("LONG_GLANCE", "VATS", "UNRESPONSIVE", "MONITORING_LIMITED")},
              dev_yaw=np.array([o.dev_yaw for o in outs]), dev_pitch=np.array([o.dev_pitch for o in outs]),
              offroad=np.array([bool(o.offroad) for o in outs]), quality=np.array([o.quality for o in outs]), cal=np.array([bool(o.calibrated) for o in outs]))
    from tools import engine_replay as ER
    iv = ER.intervals(outs, float(d["t"][b - 1]))
    return (sid, v), (ev, st, iv)


def load_variants(vs, down=None):
    from dms import streams as S
    _G["d"], _G["cfg"] = {}, {}
    for v in vs:
        d, _ = FC.variant_stream("lbw_tune", v)
        if HOLD[0]:
            d = FC.hold(d, None, HOLD[0])[0]
        _G["d"][v] = d
        _G["cfg"][v] = cfg_for(FC.BOUND[v] if down is None else down)
    _G["sls"] = S.stream_slices(next(iter(_G["d"].values())))
    lab = S.load(S.STREAMS / "lbw_tune.npz")     # label frames always from the unheld recorded stream
    _G["lab"], _G["lab_sls"] = {k: lab[k] for k in ("t", "lab_dev", "kind")}, S.stream_slices(lab)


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
    rec = _G["lab"]
    out = {}
    for v in vs:
        o = {}
        for th in thetas:
            ep = []
            for s in sorted(_G["sls"]):
                a, b = _G["lab_sls"][s][0]
                t, dv = rec["t"][a:b], rec["lab_dev"][a:b]
                lab = rec["kind"][a:b] >= 0
                _, st, iv = res[(s, v)]
                ha, hb = _G["sls"][s][0]
                th_t = _G["d"][v]["t"][ha:hb]          # the engine's own rows (held or not)
                cal = st["cal"]
                for e0, e1 in episodes(t[lab], dv[lab], th):
                    i = min(max(np.searchsorted(th_t, e0 + 1e-9, "right") - 1, 0), len(cal) - 1)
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


DSX = {}


def ds_warnings(v, cfg, workers):
    """All Drive_Safe warnings of one variant / config: held-out clips (engine_replay d100 jobs) and the swapped prefixes."""
    from dms import streams as S
    from tools import engine_replay as ER
    from tools.gaze_eval import g5_ds_extra as DX
    k_h = k_x = 0
    h_h = h_x = 0.0
    DSX.clear()
    DSX.update(closure_held=0, closure_prefix=0, face_lost_held=0, face_lost_prefix=0)
    for stem in GE.STEMS:
        name = f"d100_tune_{stem}"
        d0, _ = FC.variant_stream(name, v)
        d = FC.hold(d0, None, HOLD[0])[0] if HOLD[0] else d0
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
                    DSX["closure_held"] += r["microsleep"] + r["sleep"] + r["unresp_closed"]
        nd = DX.swapped(d0, d0["gaze"])
        gap = max(cfg["runtime"]["gap_reset_s"], cfg["decision"]["gap_reset_s"])
        for sid in np.unique(nd["stream"]):
            msk = (nd["stream"] == sid) & (nd["seg"] == 1)
            n0 = int(((nd["stream"] == sid) & (nd["seg"] == 0)).sum())
            nd["t"][msk] = n0 / 7.5 + max(gap, 2.0) + 1 / 7.5 + np.arange(msk.sum()) / 7.5
        if HOLD[0]:
            nd = FC.hold(nd, None, HOLD[0])[0]
        ER._G.update(d=nd, sls=S.stream_slices(nd), cfg=cfg, speed=math.nan, units={u[0]: u[2] for u in nd["meta"]["units"]})
        rr = ER.run_pool(ER.d100_job, sorted(ER._G["sls"]), workers)
        for rows in rr.values():
            for r in rows:
                if r["cls"] == "Drive_Safe_prefix":
                    k_x += r["warnings"]
                    h_x += r["seconds"] / 3600
                    DSX["closure_prefix"] += r["microsleep"] + r["sleep"] + r["unresp_closed"]
        ER._G.clear()
    return k_h, h_h, k_x, h_x


LDT = ("Look_Down", "Look_Left", "Look_Right", "Text_Left", "Text_Right")


def ld_text(v, cfg, workers):
    """Look_Down clips warned (of 165) and texting clips warned: each unit's prefix + Look_Down + Text_Left + Text_Right segments."""
    from dms import streams as S
    from tools import engine_replay as ER
    clips = []
    for stem in GE.STEMS:
        name = f"d100_tune_{stem}"
        d, _ = FC.variant_stream(name, v)
        if HOLD[0]:
            d = FC.hold(d, None, HOLD[0])[0]
        sls0 = S.stream_slices(d)
        units, sls = {}, {}
        for u in d["meta"]["units"]:
            segs = [sg for sg in u[2]["segs"] if sg["seg"] == 0 or sg["cls"] in LDT]
            segs = [sg for sg in segs if sg["seg"] in sls0[u[0]]]
            if len(segs) < 2:
                continue
            units[u[0]] = dict(u[2], segs=segs)
            sls[u[0]] = {sg["seg"]: sls0[u[0]][sg["seg"]] for sg in segs}
        ER._G.update(d=d, sls=sls, cfg=cfg, speed=math.nan, units=units)
        rr = ER.run_pool(ER.d100_job, sorted(sls), workers)
        for rows in rr.values():
            clips += [r for r in rows if r["cls"] in LDT]
        ER._G.clear()
    out = {}
    for c in LDT:
        cs = [r for r in clips if r["cls"] == c]
        out[c] = dict(clips=len(cs), warned=sum(r["warnings"] > 0 for r in cs))
    return out


def sweep(workers, settings=((20.76, 20.76, 8.0),), heads=("FMEAN",)):
    """settings: (left yaw, right yaw, down) boundaries in degrees."""
    from tools import engine_replay as ER
    from tools.gaze_eval.g5_ds_extra import rate
    out = json.loads(OUT.read_text()).get("sweep2", {}) if OUT.exists() else {}
    for head in heads:
        for yl, yr, down in settings:
            key = f"{head}|L{yl:g}|R{yr:g}|D{down:g}" + (FC.hold_tag() if HOLD[0] else "")
            if key in out:
                continue
            cfg = cfg_for(down, yl, yaw_r=yr)
            load_variants(("R", head))
            _G["cfg"][head] = cfg
            rk = "R_recall"
            vs = ("R", head) if rk not in out else (head,)
            res = pool([(s, v) for s in sorted(_G["sls"]) for v in vs], workers)
            rc = recall_of(res, vs)
            if rk not in out:
                out[rk] = rc["R"]
            rec = _G["lab"]
            nw = nf = 0
            for s_ in sorted(_G["sls"]):
                a_, b_ = _G["lab_sls"][s_][0]
                lab = rec["kind"][a_:b_] >= 0
                tl, dl = rec["t"][a_:b_][lab], rec["lab_dev"][a_:b_][lab]
                for typ, te, _ in res[(s_, head)][0]:
                    nw += 1
                    w = (tl >= te - ER.FALSE_WIN[0] - 1e-9) & (tl <= te + ER.FALSE_WIN[1] + 1e-9)
                    nf += not (dl[w] >= ER.LABEL_TH).any()
            k_h, h_h, k_x, h_x = ds_warnings(head, cfg, workers)
            lt = ld_text(head, cfg, workers)
            lbw_closure = [c for s_ in sorted(_G["sls"]) for c in res[(s_, head)][1]["closure"]]
            types = {t: sum(res[(s_, head)][1]["types"][t] for s_ in sorted(_G["sls"])) for t in ("LONG_GLANCE", "VATS", "UNRESPONSIVE", "MONITORING_LIMITED")}
            fl = sum(res[(s_, head)][1]["face_lost"] for s_ in sorted(_G["sls"]))
            out[key] = dict(bounds=bounds(cfg), recall=rc[head], lbw_warnings=nw, lbw_false=nf, lbw_hours=4.3855, lbw_types=types, lbw_face_lost=fl,
                            lbw_closure=lbw_closure, ds_closure=dict(DSX), false_split=dict(lbw_unsupported=nf, ds_heldout=k_h, ds_prefix=k_x),
                            ds_heldout=[k_h, h_h], ds_prefix=[k_x, h_x], normal_pooled=rate(nf + k_h + k_x, 4.3855 + h_h + h_x), ld_text=lt)
            r = out[key]
            print(key, "th20", {dd: f"{x['warned']}/{x['n']}" for dd, x in r["recall"]["theta20"].items()},
                  "th30", {dd: f"{x['warned']}/{x['n']}" for dd, x in r["recall"]["theta30"].items()},
                  "| LBW warn", nw, "false", nf, "| DS", k_h + k_x, f"/ {h_h + h_x:.3f} h", "| pooled", r["normal_pooled"]["warnings"],
                  round(r["normal_pooled"]["per_h"], 2), [round(x, 2) for x in r["normal_pooled"]["ci95"]],
                  "| LD", lt["Look_Down"]["warned"], "/", lt["Look_Down"]["clips"], "| text", lt["Text_Left"]["warned"] + lt["Text_Right"]["warned"], "/",
                  lt["Text_Left"]["clips"] + lt["Text_Right"]["clips"], "| LL", lt["Look_Left"]["warned"], "LR", lt["Look_Right"]["warned"],
                  "| closure LBW", len(lbw_closure), "DS", DSX["closure_held"] + DSX["closure_prefix"], "| FL", fl, "| types", types, flush=True)
            save("sweep2", out)


def label_yaw():
    """Signed label yaw (deg) of every LBW stream frame, relative to the drive's label centre (Weiszfeld spherical median of
    the label gaze), from the record's gaze_cam; checked against the stream's lab_dev."""
    from dms import streams as S
    rec = S.load(S.STREAMS / "lbw_tune.npz")
    with np.load(G5 / "rows_lbw_tune.npz", allow_pickle=False) as r:
        row = r["row"]
    import sys
    sys.path.append("/home/lurpd/DevelopmentWSL2/gaze-deploy")
    from bench import records as RC          # 'row' indexes the tune-role record (as tools/engine_streams_ref.py loads it)
    rr, _ = RC.load_record("/home/lurpd/DevelopmentWSL2/gaze-deploy/cache/records/lbw__h_hyb.npz", keys=["gaze_cam", "session", "order"], roles=("tune",))
    gc = np.asarray(rr["gaze_cam"], np.float64)
    del rr
    n = len(rec["t"])
    ly, lp, ld = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    for sid in np.unique(rec["stream"]):
        ii = np.flatnonzero((rec["stream"] == sid) & (row >= 0) & np.isfinite(rec["lab_dev"]))
        g = gc[row[ii]]
        g /= np.linalg.norm(g, axis=1, keepdims=True)
        c = g.mean(0)
        for _ in range(50):
            c /= np.linalg.norm(c)
            ang = np.arccos(np.clip(g @ c, -1, 1)) + 1e-6
            c = (g / ang[:, None]).sum(0)
        c /= np.linalg.norm(c)
        yaw = np.degrees(np.arctan2(g[:, 0], -g[:, 2]) - np.arctan2(c[0], -c[2]))
        pit = np.degrees(np.arcsin(np.clip(-g[:, 1], -1, 1)) - np.arcsin(np.clip(-c[1], -1, 1)))
        ly[ii], lp[ii] = (yaw + 180) % 360 - 180, pit
        ld[ii] = np.degrees(np.arccos(np.clip(g @ c, -1, 1)))
    m = np.isfinite(ld) & np.isfinite(rec["lab_dev"])
    chk = dict(n=int(m.sum()), corr=float(np.corrcoef(ld[m], rec["lab_dev"][m])[0, 1]), med_abs_diff=float(np.median(np.abs(ld[m] - rec["lab_dev"][m]))))
    return ly, lp, chk


def gain(workers, heads=("R", "FMEAN", "FMEANE1")):
    """Each head's engine dev_yaw against the label yaw on LBW off-road frames (lab_dev >= 20, calibrated, face, |label yaw| >= 10)."""
    ly, lp, chk = label_yaw()
    print("label yaw check", chk, flush=True)
    load_variants(heads)
    res = pool([(s, v) for s in sorted(_G["sls"]) for v in heads], workers)
    rec = _G["d"]["R"]
    out = dict(label_check=chk, def_="LBW off-road label frames: lab_dev >= 20 deg, engine calibrated, device / recorded face, |label yaw| >= 10 deg; "
               "label yaw relative to the drive's label centre (spherical median); head = engine dev_yaw (relative to its learned centre)")
    for v in heads:
        X, Y = [], []
        for s in sorted(_G["sls"]):
            a, b = _G["sls"][s][0]
            _, st, _ = res[(s, v)]
            dy = st["dev_yaw"]
            m = (rec["lab_dev"][a:b] >= 20) & st["cal"] & np.isfinite(dy) & np.isfinite(ly[a:b]) & (np.abs(ly[a:b]) >= 10) & (_G["d"][v]["kind"][a:b] == 1)
            X.append(ly[a:b][m]), Y.append(dy[m])
        X, Y = np.concatenate(X), np.concatenate(Y)
        o = dict(n=int(len(X)), slope_all=float(np.polyfit(X, Y, 1)[0]), corr=float(np.corrcoef(X, Y)[0, 1]))
        for side, sm in (("label_yaw_pos", X > 0), ("label_yaw_neg", X < 0)):
            xs, ys = X[sm], Y[sm]
            bins = {}
            for lo, hi in ((10, 20), (20, 30), (30, 40), (40, 60), (60, 120)):
                bm = (np.abs(xs) >= lo) & (np.abs(xs) < hi)
                if bm.sum() >= 20:
                    bins[f"{lo}-{hi}"] = dict(n=int(bm.sum()), median_ratio=float(np.median(ys[bm] / xs[bm])), median_head=float(np.median(ys[bm])))
            o[side] = dict(n=int(sm.sum()), slope_through_0=float((xs * ys).sum() / (xs * xs).sum()) if sm.any() else None,
                           share_head_same_sign=float(np.mean(np.sign(ys) == np.sign(xs))) if sm.any() else None, bins=bins)
        out[v] = o
        print(v, json.dumps(o), flush=True)
    save("yaw_gain", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("loss", "recall", "sweep", "gain"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--heads", default="FMEAN,FMEANE1")
    ap.add_argument("--hold-ms", type=float, default=0.0)
    ap.add_argument("--hold-max", choices=("1s", "short"), default="1s")
    ap.add_argument("--settings", default="20.76/20.76/8", help="left/right/down boundaries (deg), comma separated")
    a = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    HOLD[0] = a.hold_ms / 1000.0
    FC.HOLD[0], FC.HOLD_MAX[0] = HOLD[0], a.hold_max
    if a.stage == "loss":
        loss(a.workers)
    elif a.stage == "recall":
        recall(a.workers)
    elif a.stage == "gain":
        gain(a.workers, heads=tuple(a.heads.split(",")))
    else:
        sweep(a.workers, settings=tuple(tuple(float(x) for x in st.split("/")) for st in a.settings.split(",")), heads=tuple(a.heads.split(",")))


if __name__ == "__main__":
    main()
