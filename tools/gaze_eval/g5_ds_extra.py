"""G5 F2: more normal driving from 100-Driver, the non-held-out Drive_Safe frames of the tune units (Cam1-3, day / night; never sealed).

The engine streams already hold, per tune unit, the unit's Drive_Safe clip split in two (bench sealed_runtime.split_safe): the 'prefix'
(seg 0, used only to calibrate) and 'Drive_Safe_heldout' (scored). Here the roles are swapped: the held-out part calibrates (start-up
shortened to its face time, as the prefix was) and the prefix is scored as a clip from a copy of the state after it, with the same gap
rule as the original streams. Frames, float fields and device-path gaze are the ones already computed (devseq f4 ran every seg 0 and
held-out frame), so nothing new is rendered or fitted. Non-held-out Drive_Safe frames of tune drivers that are in no stream (1,563
frames, 0.058 h, mostly units without enough prefix faces) are not used.

Gaze: V9_R192_dp, E1_dp (host device-path) and 'shipped' (the stream's own gaze: today's pair, host float), down boundary 8 for the
device-path heads, 13.62 for shipped. Python engine, product configuration, speed unknown. Rates with exact Poisson intervals
(Garwood), per camera, pooled over the six cameras, pooled with the held-out replay and pooled with LBW's false warnings
(normal driving).

    .venv/bin/python -B -m tools.gaze_eval.g5_ds_extra [--workers 6]
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os

import numpy as np
from scipy.stats import chi2

from tools.gaze_eval import g5_devpath as P
from tools.gaze_eval import g5_engine as GE

G5 = GE.G5
OUT = P.WT / "tools/models/gaze/results/rt3/g5_ds_extra.json"
PAIRS = (("V9_R192_dp", 8.0), ("E1_dp", 8.0), ("shipped", 13.62))


def poisson_ci(k, conf):
    a = 1 - conf
    lo = 0.0 if k == 0 else chi2.ppf(a / 2, 2 * k) / 2
    hi = chi2.ppf(1 - a / 2, 2 * k + 2) / 2
    return lo, hi


def rate(k, h):
    if not h:
        return None
    l80, h80 = poisson_ci(k, 0.80)
    l95, h95 = poisson_ci(k, 0.95)
    return dict(warnings=int(k), hours=round(h, 4), per_h=k / h, ci80=[l80 / h, h80 / h], ci95=[l95 / h, h95 / h])


def swapped(d, gaze):
    """Rebuild one 100-Driver stream: per unit, seg 0 = its held-out Drive_Safe frames (calibration), seg 1 = its prefix (scored)."""
    from dms import streams as S
    sls = S.stream_slices(d)
    units = {u[0]: u for u in d["meta"]["units"]}
    keys = [k for k, v in d.items() if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(d["t"])]
    parts, new_units, gp = [], [], []
    for sid, sl in sorted(sls.items()):
        u = units[sid]
        held = [sg for sg in u[2]["segs"] if sg["cls"] == "Drive_Safe_heldout"]
        if not held or 0 not in sl:
            continue
        hs = held[0]["seg"]
        if hs not in sl:
            continue
        (a0, b0), (a1, b1) = sl[hs], sl[0]
        n0, n1 = b0 - a0, b1 - a1
        face0 = d["kind"][a0:b0] == 1
        su = float((face0[1:] & face0[:-1]).sum()) / 7.5
        cfg_gap = 2.0                       # >= runtime / decision gap_reset_s is enforced below from the config
        idx = np.concatenate([np.arange(a0, b0), np.arange(a1, b1)])
        part = {k: d[k][idx].copy() for k in keys}
        part["stream"][:] = sid
        part["seg"][:n0] = 0
        part["seg"][n0:] = 1
        t0 = np.arange(n0) / 7.5
        t_end = n0 / 7.5
        part["t"] = np.concatenate([t0, t_end + cfg_gap + 1 / 7.5 + np.arange(n1) / 7.5])
        parts.append(part)
        gp.append(gaze[idx])
        new_units.append([sid, u[1], dict(unit=u[2]["unit"], startup_s=su, segs=[dict(seg=0, cls="calib_heldout", n=n0, t0=0.0),
                                                                              dict(seg=1, cls="Drive_Safe_prefix", n=n1, t0=float(part["t"][n0]))])])
    nd = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    nd["gaze"] = np.concatenate(gp).astype(np.float64)
    nd["meta"] = dict(d["meta"], units=new_units)
    nd["events"] = []
    return nd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    from dms import config as Cf
    from dms import streams as S
    from tools import engine_replay as ER
    cfg0 = Cf.load()
    gap = max(cfg0["runtime"]["gap_reset_s"], cfg0["decision"]["gap_reset_s"])
    res = dict(doc=__doc__.split("\n")[0], label="host device-path gaze (V9_R192, E1) / host float (shipped); Python engine, product "
               "configuration, speed unknown; 100-Driver 7.5 Hz assumed", gap_s=gap, pairs={})
    gz = {}
    for m, _ in PAIRS:
        if m != "shipped":
            gz[m] = np.load(G5 / f"gaze_{m}.npz")
    for m, bound in PAIRS:
        cfg = copy.deepcopy(cfg0)
        g = list(cfg["decision"]["gain"])
        g[3] = bound / cfg["decision"]["true_deg"][3]
        cfg["decision"]["gain"] = type(cfg["decision"]["gain"])(g)
        per_cam = {}
        tot_k, tot_h = 0, 0.0
        for stem in GE.STEMS:
            d = S.load(S.STREAMS / f"d100_tune_{stem}.npz")
            gaze = d["gaze"] if m == "shipped" else gz[m][f"d100_tune_{stem}"].astype(np.float64)
            nd = swapped(d, gaze)
            if gap > 2.0:                                    # re-space seg 1 by the configured gap
                for sid in np.unique(nd["stream"]):
                    msk = (nd["stream"] == sid) & (nd["seg"] == 1)
                    n0 = int(((nd["stream"] == sid) & (nd["seg"] == 0)).sum())
                    nd["t"][msk] = n0 / 7.5 + gap + 1 / 7.5 + np.arange(msk.sum()) / 7.5
            units = {u[0]: u[2] for u in nd["meta"]["units"]}
            ER._G.update(d=nd, sls=S.stream_slices(nd), cfg=cfg, speed=math.nan, units=units)
            rr = ER.run_pool(ER.d100_job, sorted(ER._G["sls"]), a.workers)
            clips = [r for rows in rr.values() for r in rows if r["cls"] == "Drive_Safe_prefix"]
            k = sum(c["warnings"] for c in clips)
            h = sum(c["seconds"] for c in clips) / 3600
            per_cam[stem] = dict(rate(k, h), clips=len(clips), uncalibrated_clips=sum(1 for c in clips if not c["calibrated"]))
            tot_k += k
            tot_h += h
        held = json.loads((G5 / ("replay_repro_m720.json" if m == "shipped" else "replay_m720dp.json" if m.startswith("V9") else
                                 "replay_m720dpE.json")).read_text())[f"{m}|{bound:g}"]
        hk, hh = held["drive_safe_warnings"]["all"], held["d100"]["all"]["drive_safe_h"]
        lk, lh = held["lbw"]["false"], held["lbw"]["hours"]
        res["pairs"][f"{m}|{bound:g}"] = dict(per_camera=per_cam, extra_pooled=rate(tot_k, tot_h), heldout=rate(hk, hh),
                                              drive_safe_all=rate(tot_k + hk, tot_h + hh), lbw_false=rate(lk, lh),
                                              normal_driving_pooled=rate(tot_k + hk + lk, tot_h + hh + lh),
                                              look_down=dict(warned=int(round(held["d100"]["all"]["Look_Down"]["share"] * held["d100"]["all"]["Look_Down"]["clips"])),
                                                             clips=held["d100"]["all"]["Look_Down"]["clips"]))
        r = res["pairs"][f"{m}|{bound:g}"]
        print(m, bound, "extra", json.dumps(r["extra_pooled"]), "| DS all", json.dumps(r["drive_safe_all"]), "| normal", json.dumps(r["normal_driving_pooled"]),
              flush=True)
        for st, c in per_cam.items():
            print("   ", st, c["warnings"], round(c["hours"], 4), round(c["per_h"], 1), "clips", c["clips"], "uncal", c["uncalibrated_clips"], flush=True)
    tmp = OUT.with_name(OUT.name + ".tmp")
    tmp.write_text(json.dumps(res, indent=1) + "\n")
    os.replace(tmp, OUT)


if __name__ == "__main__":
    main()
