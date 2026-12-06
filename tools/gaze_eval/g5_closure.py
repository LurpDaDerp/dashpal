"""G5 closure alerts on normal driving for the F4 EAR routes: every MICROSLEEP / SLEEP / eyes-closed UNRESPONSIVE on LBW (4.39 h)
and all 100-Driver Drive_Safe (held-out clips and the never-scored prefixes, g5_ds_extra's swap), listed against the recording.
Python engine, product configuration, speed unknown; streams from tools/gaze_eval/g5_fullchan.py.

Lines: R (recording, today), FM 0.45 / 0.36, FM 0.50 / 0.40, route (i) = F at 0.36 / 0.29, FMEAN 0.45 / 0.36. Per alert: the window
from the closure onset (alert time - value - 0.5 s) to the alert; the minimum EAR (mean of both eyes) from the merged points, the
mesh points and the recording; the recording's own closed frames (ref_closed) out of the window's face frames; LBW label
direction (median lab_dev and the label's yaw / pitch sign are not stored: lab_dev only). 'in recording' = R has the same type
within +-3 s on the same stream and segment; 'nearly' = not in R but the recording marks >= 25 % of the window's frames closed.

    .venv/bin/python -B -m tools.gaze_eval.g5_closure [--workers 4]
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
from tools.gaze_eval.g5_ds_extra import rate
from tools.gaze_eval.g5_lbwloss import cfg_for

G5 = GE.G5
OUT = P.WT / "tools/models/gaze/results/rt3/g5_closure.json"
LINES = {"R": ("R", 13.62, None), "FM": ("FM", 8.0, None), "FM50": ("FM", 8.0, (0.50, 0.40)), "route_i": ("F", 8.0, (0.36, 0.29)),
         "FMEAN": ("FMEAN", 8.0, None), "C": ("C", 13.62, None), "FMEAN40": ("FMEAN", 8.0, (0.40, 0.32)),
         "FMEAN36": ("FMEAN", 8.0, (0.36, 0.29))}
RIGHT = [0.0]
CLOSURE = ("MICROSLEEP", "SLEEP", "UNRESPONSIVE")
HOLD = [0.0]
_G = {}


def _job(item):
    from dms import streams as S
    from dms.frame import Context
    sid = item
    d, cfg, sls, startup = _G["d"], _G["cfg"], _G["sls"], _G.get("startup", {})
    keep = _G["score_segs"](sid)
    sl = {k: v for k, v in sls[sid].items() if k == 0 or k in keep}
    res = S.run_stream(d, sl, cfg, startup_s=startup.get(sid), ctx_fn=lambda i: Context(speed_kmh=math.nan), keep=False)
    ev = []
    for seg, outs in res.items():
        if seg not in _G["score_segs"](sid):
            continue
        a, _ = sls[sid][seg]
        for j, o in enumerate(outs):
            for e in o.events:
                if e.type in CLOSURE and (e.type != "UNRESPONSIVE" or e.detail == "eyes_closed"):
                    ev.append((int(seg), e.type, float(e.t), float(e.value), a + j))
    return sid, ev


def stream_events(name, line, workers, mode):
    """Closure events of one line on one stream; mode 'lbw' (whole drives), 'held' (Drive_Safe_heldout segments), 'prefix' (swap)."""
    from dms import streams as S
    from tools import engine_replay as ER
    from tools.gaze_eval import g5_ds_extra as DX
    v, down, co = LINES[line]
    cfg = cfg_for(down)
    if RIGHT[0]:
        g = list(cfg["decision"]["gain"])
        g[1] = RIGHT[0] / cfg["decision"]["true_deg"][1]
        cfg["decision"]["gain"] = type(cfg["decision"]["gain"])(g)
    if co:
        cfg["drowsy"]["close_on"], cfg["drowsy"]["close_off"] = co
    d, _ = FC.variant_stream(name, v)
    rec = S.load(S.STREAMS / f"{name}.npz")
    with np.load(FC.built_path(name, "c" if v == "C" else "f4"), allow_pickle=False) as z:
        b = {k: z[k] for k in ("r_drowsy", "kind")}
        b["r_drowsy_mesh"] = z["r_drowsy_mesh"] if "r_drowsy_mesh" in z.files else np.full(len(b["kind"]), np.nan)
    hours = 0.0
    if mode == "prefix":
        nd = DX.swapped(d, d["gaze"])
        idx_map = None
        # map swapped rows back: rebuild the index list the same way swapped() does
        sls0 = S.stream_slices(d)
        units = {u[0]: u for u in d["meta"]["units"]}
        idx = []
        for sid, sl in sorted(sls0.items()):
            held = [sg for sg in units[sid][2]["segs"] if sg["cls"] == "Drive_Safe_heldout"]
            if not held or 0 not in sl or held[0]["seg"] not in sl:
                continue
            (a0, b0), (a1, b1) = sl[held[0]["seg"]], sl[0]
            idx.append(np.arange(a0, b0))
            idx.append(np.arange(a1, b1))
        idx_map = np.concatenate(idx)
        gap = max(cfg["runtime"]["gap_reset_s"], cfg["decision"]["gap_reset_s"])
        for sid in np.unique(nd["stream"]):
            msk = (nd["stream"] == sid) & (nd["seg"] == 1)
            n0 = int(((nd["stream"] == sid) & (nd["seg"] == 0)).sum())
            nd["t"][msk] = n0 / 7.5 + max(gap, 2.0) + 1 / 7.5 + np.arange(msk.sum()) / 7.5
        d = nd
        units2 = {u[0]: u[2] for u in d["meta"]["units"]}
        _G.update(score_segs=lambda sid: {1}, startup={k: u["startup_s"] for k, u in units2.items()})
        hours = sum(sg["n"] for u in units2.values() for sg in u["segs"] if sg["seg"] == 1) / 7.5 / 3600
    elif mode == "held":
        units2 = {u[0]: u[2] for u in d["meta"]["units"]}
        heldseg = {k: {sg["seg"] for sg in u["segs"] if sg["cls"] == "Drive_Safe_heldout"} for k, u in units2.items()}
        _G.update(score_segs=lambda sid: heldseg[sid], startup={k: u["startup_s"] for k, u in units2.items()})
        hours = sum(sg["n"] for u in units2.values() for sg in u["segs"] if sg["cls"] == "Drive_Safe_heldout") / 7.5 / 3600
        idx_map = None
    else:
        _G.update(score_segs=lambda sid: {0}, startup={})
        idx_map = None
    if HOLD[0]:                       # sample-and-hold onto the board tick (after the prefix swap, which assumes 7.5 Hz rows)
        d, _, src = FC.hold(d, None, HOLD[0])
        idx_map = src if idx_map is None else idx_map[src]
    sls = S.stream_slices(d)
    _G.update(d=d, cfg=cfg, sls=sls)
    rr = ER.run_pool(_job, sorted(sls), workers)
    rows = []
    t = d["t"]
    for sid, ev in sorted(rr.items()):
        for seg, typ, te, val, i in ev:
            a, bb = sls[sid][seg]
            w = np.arange(a, bb)
            w = w[(t[w] >= te - val - 0.5 - 1e-6) & (t[w] <= te + 1e-6)]
            src = idx_map[w] if idx_map is not None else w
            face = src[(rec["kind"][src] == 1)]
            row = dict(stream=name, sid=int(sid), seg=int(seg), type=typ, t=round(te, 2), value=round(val, 2),
                       ear_min_merged=_mn(b["r_drowsy"][src]), ear_min_mesh=_mn(b["r_drowsy_mesh"][src]), ear_min_rec=_mn(rec["r_drowsy"][src]),
                       rec_closed=f"{int(rec['ref_closed'][face].sum())}/{len(face)}",
                       rec_closed_share=float(rec["ref_closed"][face].mean()) if len(face) else None)
            if name == "lbw_tune":
                ld = rec["lab_dev"][src]
                row["label_dev_median"] = float(np.nanmedian(ld)) if np.isfinite(ld).any() else None
            else:
                u = {uu[0]: uu[1] for uu in d["meta"]["units"]}
                row["unit"] = u.get(sid)
            rows.append(row)
    _G.clear()
    return rows, hours


def _mn(x):
    x = x[np.isfinite(x)]
    return round(float(x.min()), 3) if len(x) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lines", default="R,FM,FM50,route_i,FMEAN")
    ap.add_argument("--hold-max", choices=("1s", "short"), default="1s")
    ap.add_argument("--e1", action="store_true")
    ap.add_argument("--right", type=float, default=0.0)
    ap.add_argument("--hold-ms", type=float, default=0.0, help="sample-and-hold onto this board tick (73.5 = F4 at 13.6 fps)")
    a = ap.parse_args()
    HOLD[0] = a.hold_ms / 1000.0
    FC.HOLD[0], FC.HOLD_MAX[0] = HOLD[0], a.hold_max
    FC.E1GAZE[0], RIGHT[0] = a.e1, a.right
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    res.setdefault("lines", {})
    for line in a.lines.split(","):
        allrows, hrs = [], {}
        rows, _ = stream_events("lbw_tune", line, a.workers, "lbw")
        for r in rows:
            r["set"] = "LBW"
        allrows += rows
        hrs["LBW"] = 4.3855
        for mode, setname in (("held", "DS_heldout"), ("prefix", "DS_prefix")):
            h = 0.0
            for stem in GE.STEMS:
                rows, hh = stream_events(f"d100_tune_{stem}", line, a.workers, mode)
                for r in rows:
                    r["set"] = setname
                allrows += rows
                h += hh
            hrs[setname] = h
        res["lines"][(line if not HOLD[0] else line + FC.hold_tag()) + (f"@R{RIGHT[0]:g}" if RIGHT[0] else "") + ("@E1" if a.e1 else "")] = dict(alerts=allrows, hours=hrs, hold_ms=a.hold_ms)
        print(line, len(allrows), "closure alerts", hrs, flush=True)
    # against the recording
    R = res["lines"].get("R", {}).get("alerts", [])
    for line, x in res["lines"].items():
        for r in x["alerts"]:
            r["in_recording"] = any(q["set"] == r["set"] and q["stream"] == r["stream"] and q["sid"] == r["sid"] and q["seg"] == r["seg"] and q["type"] == r["type"]
                                    and abs(q["t"] - r["t"]) <= 3.0 for q in R)
            r["nearly"] = (not r["in_recording"]) and (r["rec_closed_share"] or 0) >= 0.25
        new = [r for r in x["alerts"] if not r["in_recording"]]
        H = sum(x["hours"].values())
        x["summary"] = dict(alerts=len(x["alerts"]), not_in_recording=len(new), nearly=sum(r["nearly"] for r in new), hours=H,
                            false_rate=rate(len(new), H), all_rate=rate(len(x["alerts"]), H))
        print(line, json.dumps(x["summary"]))
        for r in new:
            print("   ", json.dumps(r))
    res.update(doc=__doc__.split("\n")[0], label="host device-path (F4 FRAME fields) / recorded; Python engine, product configuration, speed unknown")
    tmp = OUT.with_name(OUT.name + ".tmp")
    tmp.write_text(json.dumps(res, indent=1) + "\n")
    os.replace(tmp, OUT)


if __name__ == "__main__":
    main()
