"""G5 texting breakdown: why texting clips (100-Driver Text_Left / Text_Right, held-out tune units Cam1-Cam3) are seldom warned.

Per texting clip, for a given gaze model and down boundary (g5_engine's swap; same engine, product configuration, speed unknown):
duration (frames / 7.5, assumed rate), face share, readable-gaze share (engine level 'both' / 'one'), calibrated at the clip start,
warned (LONG_GLANCE or VATS), longest off-road run (engine off-road flag, consecutive frames, seconds), off-road share, longest
glance timer (core glance_s), the zone mix of off-road frames, and the clip's median deviation from the learned centre (yaw,
pitch, model degrees). The shortest warning path with speed unknown is the single glance: 3.5 s off-road
(decision.single_glance_speed_unknown_s) plus about one frame of guard latency; VATS needs 10 s off-road within 30 s.
Labels: host float (record float landmarks; 100-Driver 7.5 Hz assumed), until the device-path replay replaces them.

  .venv/bin/python -B -m tools.gaze_eval.g5_texting [--pairs shipped|13.62,bins_both|12]
Writes tools/models/gaze/results/rt3/g5_texting.json.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
from pathlib import Path

import numpy as np

from dms import config as C
from dms import streams as S
from tools.gaze_eval import g5_engine as GE

OUT = GE.WT / "tools/models/gaze/results/rt3/g5_texting.json"
CLASSES = ("Text_Left", "Text_Right", "Look_Down")
SINGLE_S, VATS_S = 3.5, 10.0
_G = {}


def unit_job(sid):
    d, sls, cfg, units = _G["d"], _G["sls"], _G["cfg"], _G["units"]
    meta = units[sid]
    keep = {0: sls[sid][0]}
    segs = {sg["seg"]: sg["cls"] for sg in meta["segs"] if sg["cls"] in CLASSES}
    keep.update({k: sls[sid][k] for k in segs})
    res = S.run_stream(d, keep, cfg, startup_s=meta["startup_s"], keep=True)
    rows = []
    for seg, cls in segs.items():
        outs = res[seg]
        a, b = sls[sid][seg]
        n = b - a
        off = np.array([bool(o.core.get("offroad")) for o in outs])
        lvl = np.array([o.core.get("level") for o in outs])
        run, best = 0, 0
        for f in off:
            run = run + 1 if f else 0
            best = max(best, run)

        def bridged(gap):
            """Longest off-road span (s) when on-road gaps of at most `gap` frames are bridged."""
            idx = np.flatnonzero(off)
            if not len(idx):
                return 0.0
            spans, s0 = [], idx[0]
            for i0, i1 in zip(idx[:-1], idx[1:]):
                if i1 - i0 - 1 > gap:
                    spans.append(i0 - s0 + 1)
                    s0 = i1
            spans.append(idx[-1] - s0 + 1)
            return max(spans) / 7.5
        dy = np.array([o.core.get("dev_yaw", math.nan) for o in outs], float)
        dp = np.array([o.core.get("dev_pitch", math.nan) for o in outs], float)
        zones = [o.core.get("zone") for o, f in zip(outs, off) if f]
        warned = any(e.type in ("LONG_GLANCE", "VATS") for o in outs for e in o.events)
        rows.append(dict(unit="|".join(meta["unit"]), cls=cls, seconds=n / 7.5, face=float((d["kind"][a:b] == 1).mean()) if n else 0.0,
                         readable=float(np.isin(lvl, ["both", "one"]).mean()) if n else 0.0,
                         calibrated=bool(outs[0].calibrated) if outs else False, warned=bool(warned),
                         longest_off_s=best / 7.5, off_share=float(off.mean()) if n else 0.0,
                         bridged_0p27s=bridged(2), bridged_1s=bridged(7),
                         near_down_boundary_share=float(np.mean(np.abs(dp[np.isfinite(dp)] + _G["bound"]) <= 3.0)) if np.isfinite(dp).any() else None,
                         p20_dev_pitch=float(np.nanpercentile(dp, 20)) if np.isfinite(dp).any() else None,
                         max_glance_s=float(max((o.core.get("glance_s") or 0.0) for o in outs)) if outs else 0.0,
                         zones={z: zones.count(z) for z in set(zones) if z}, med_dev_yaw=float(np.nanmedian(dy)) if np.isfinite(dy).any() else None,
                         med_dev_pitch=float(np.nanmedian(dp)) if np.isfinite(dp).any() else None))
    return sid, rows


def run_pair(pair, workers=8):
    model, bound = pair.split("|")
    gz = None if model == "shipped" else np.load(GE.G5 / f"gaze_{model}.npz")
    cfg = C.load()
    g = list(cfg["decision"]["gain"])
    g[3] = float(bound) / cfg["decision"]["true_deg"][3]
    cfg["decision"]["gain"] = type(cfg["decision"]["gain"])(g)
    clips = []
    for stem in GE.STEMS:
        p = S.STREAMS / f"d100_tune_{stem}.npz"
        d = S.load(p)
        if gz is not None:
            d["gaze"] = gz[p.stem].astype(np.float64)
        _G.update(d=d, sls=S.stream_slices(d), cfg=cfg, units={u[0]: u[2] for u in d["meta"]["units"]}, bound=float(bound))
        with mp.get_context("fork").Pool(workers) as pool:
            rr = dict(pool.map(unit_job, sorted(_G["sls"]), chunksize=1))
        for sid, rows in rr.items():
            for r in rows:
                r["stem"] = stem
                clips.append(r)
        _G.clear()
    return clips


def breakdown(clips):
    def blk(cs):
        if not cs:
            return None
        w = [c for c in cs if c["warned"]]
        miss = [c for c in cs if not c["warned"]]
        short = [c for c in cs if c["seconds"] < SINGLE_S + 0.2]
        mp_ = [c["med_dev_pitch"] for c in cs if c["med_dev_pitch"] is not None]
        return dict(
            clips=len(cs), warned=len(w), share=len(w) / len(cs),
            median_clip_s=float(np.median([c["seconds"] for c in cs])),
            shorter_than_single_glance=len(short), warned_among_short=sum(c["warned"] for c in short),
            long_enough_for_vats=sum(c["seconds"] >= VATS_S for c in cs),
            uncalibrated_at_start=sum(not c["calibrated"] for c in cs),
            missed=dict(n=len(miss),
                        too_short=sum(c["seconds"] < SINGLE_S + 0.2 for c in miss),
                        long_but_no_3p5s_offroad_run=sum(c["seconds"] >= SINGLE_S + 0.2 and c["longest_off_s"] < SINGLE_S for c in miss),
                        long_with_3p5s_offroad_run=sum(c["seconds"] >= SINGLE_S + 0.2 and c["longest_off_s"] >= SINGLE_S for c in miss),
                        never_offroad=sum(c["off_share"] == 0 for c in miss),
                        median_off_share=float(np.median([c["off_share"] for c in miss])) if miss else None,
                        median_longest_off_s=float(np.median([c["longest_off_s"] for c in miss])) if miss else None,
                        median_readable=float(np.median([c["readable"] for c in miss])) if miss else None,
                        median_face=float(np.median([c["face"] for c in miss])) if miss else None,
                        long_bridged_0p27s_ge_3p5s=sum(c["seconds"] >= SINGLE_S + 0.2 and c["bridged_0p27s"] >= SINGLE_S for c in miss),
                        long_bridged_1s_ge_3p5s=sum(c["seconds"] >= SINGLE_S + 0.2 and c["bridged_1s"] >= SINGLE_S for c in miss),
                        median_near_down_boundary_share=float(np.median([c["near_down_boundary_share"] for c in miss
                                                                         if c["near_down_boundary_share"] is not None])) if miss else None,
                        long_p20_pitch_beyond_boundary=sum(c["seconds"] >= SINGLE_S + 0.2 and c["p20_dev_pitch"] is not None
                                                           and c["p20_dev_pitch"] < -_G.get("bound_now", 0) for c in miss),
                        long_median_pitch_inside=sum(c["seconds"] >= SINGLE_S + 0.2 and c["med_dev_pitch"] is not None
                                                     and c["med_dev_pitch"] > -_G.get("bound_now", 0) for c in miss)),
            median_dev_pitch=float(np.median(mp_)) if mp_ else None,
            pitch_proxy=dict(lap_like_below_minus10=sum(x < -10 for x in mp_), mid_minus10_to_minus4=sum(-10 <= x < -4 for x in mp_),
                             raised_above_minus4=sum(x >= -4 for x in mp_)),
            zones_offroad_frames={z: sum(c["zones"].get(z, 0) for c in cs) for z in ("down", "left", "right", "up")})
    out = {}
    for cls in CLASSES + ("texting",):
        cs = [c for c in clips if (c["cls"] in ("Text_Left", "Text_Right") if cls == "texting" else c["cls"] == cls)]
        out[cls] = dict(all=blk(cs), per_camera={s: blk([c for c in cs if c["stem"] == s]) for s in GE.STEMS})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="shipped|13.62,bins_both|12,V9|10")
    a = ap.parse_args()
    res = dict(what=__doc__.split("\n")[0], label="host float (record float landmarks; 100-Driver 7.5 Hz assumed) until the device-path "
               "replay replaces them; engine: Python, product configuration, speed unknown", single_glance_s=SINGLE_S, vats_s=VATS_S, pairs={})
    for pair in a.pairs.split(","):
        clips = run_pair(pair)
        _G["bound_now"] = float(pair.split("|")[1])
        res["pairs"][pair] = dict(breakdown=breakdown(clips), clips=clips)
        t = res["pairs"][pair]["breakdown"]["texting"]["all"]
        print(pair, json.dumps(t, default=float), flush=True)
    OUT.write_text(json.dumps(res, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
