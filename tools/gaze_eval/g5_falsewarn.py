"""G5 item B: every LBW false warning of the given device-path pairs, with the label and each head's own engine view of it.
For each warning: drive, time, type, direction, duration; the label on the warning's window ([t - duration, t]; VATS: [t - 30, t]):
lab_dev (the label's angle from the drive's forward, deg) median / max and the share of labelled frames >= 15 deg; and, for the
pair's head and for V9_R192 @8, the engine's own per-frame output on that window (engine rerun on the drive with that gaze channel,
the same config and boundary): median dev_yaw / dev_pitch (deg from the learned centre), off-road share, share with no readable
gaze; plus the raw camera-frame yaw median of both gaze channels. Host device-path gaze; Python engine, product configuration.

    .venv/bin/python -B -m tools.gaze_eval.g5_falsewarn [pairs]   -> merged into results/rt3/g5_devpath.json 'lbw_false_warnings'
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

from dms import config as Cf
from dms import streams as S
from tools.gaze_eval import g5_devpath as P
from tools.gaze_eval import g5_engine as GE

G5 = GE.G5


def engine_window(d, sl, gaze, bound, a, b):
    cfg = Cf.load()
    g = list(cfg["decision"]["gain"])
    g[3] = bound / cfg["decision"]["true_deg"][3]
    cfg["decision"]["gain"] = type(cfg["decision"]["gain"])(g)
    dd = dict(d)
    dd["gaze"] = gaze
    outs = S.run_stream(dd, sl, cfg, keep=True)[0]
    i0 = sl[0][0]
    o = outs[a - i0:b - i0]
    face = [x for x, k in zip(o, d["kind"][a:b]) if k == 1]
    dy = np.array([x.dev_yaw for x in face]); dp = np.array([x.dev_pitch for x in face])
    off = np.array([bool(x.offroad) for x in face])
    return dict(dev_yaw_median=float(np.nanmedian(dy)) if np.isfinite(dy).any() else None,
                dev_pitch_median=float(np.nanmedian(dp)) if np.isfinite(dp).any() else None,
                dev_yaw_p10=float(np.nanpercentile(dy, 10)) if np.isfinite(dy).any() else None,
                offroad_share=float(off.mean()) if len(off) else None,
                no_gaze_share=float(np.mean(~np.isfinite(dy))) if len(dy) else None, face_frames=len(face))


def main(pairs):
    dp = {}
    for f in sorted(G5.glob("replay_m720dp*.json")):
        dp.update(json.loads(f.read_text()))
    d = S.load(S.STREAMS / "lbw_tune.npz")
    sls = S.stream_slices(d)
    t, kind, labdev = d["t"], d["kind"], d["lab_dev"]
    gz = {}
    out = []
    for key in pairs:
        m, b = key.split("|")
        for name in (m, "V9_R192_dp"):
            if name not in gz:
                with np.load(G5 / f"gaze_{name}.npz", allow_pickle=False) as z:
                    gz[name] = z["lbw_tune"].astype(np.float64)
        for drive, evs in dp[key]["lbw"]["false_events"].items():
            sl = sls[int(drive)]
            for typ, te, dur, det in evs:
                win = 30.0 if typ == "VATS" else dur
                lo, hi = sl[0]
                idx = np.flatnonzero((t[lo:hi] >= te - win - 1e-6) & (t[lo:hi] <= te + 1e-6)) + lo
                a, bb = int(idx[0]), int(idx[-1]) + 1
                lab = labdev[a:bb][kind[a:bb] >= 0]
                e = dict(pair=key, drive=int(drive), t=te, type=typ, direction=det or "(VATS: cumulative)", duration_s=dur, window_s=win,
                         label=dict(lab_dev_median=float(np.nanmedian(lab)) if len(lab) else None, lab_dev_max=float(np.nanmax(lab)) if len(lab) else None,
                                    share_ge15=float(np.mean(lab >= 15)) if len(lab) else None, labelled_frames=int(len(lab))))
                e["head_engine"] = engine_window(d, sl, gz[m], float(b), a, bb)
                e["V9_R192_at8_engine"] = engine_window(d, sl, gz["V9_R192_dp"], 8.0, a, bb)
                for name in (m, "V9_R192_dp"):
                    yw = GE._yp(gz[name][a:bb])[0]
                    e[f"{name}_raw_yaw_median"] = float(np.nanmedian(yw)) if np.isfinite(yw).any() else None
                out.append(e)
                print(json.dumps(e), flush=True)
    tab = json.loads(P.TABLE_OUT.read_text())
    tab["lbw_false_warnings"] = dict(doc=__doc__.split("\n")[0], rows=out)
    tmp = P.TABLE_OUT.with_name(P.TABLE_OUT.name + ".tmp")
    tmp.write_text(json.dumps(tab, indent=1) + "\n")
    os.replace(tmp, P.TABLE_OUT)


if __name__ == "__main__":
    main(sys.argv[1].split(",") if len(sys.argv) > 1 else ["bins_gate_ship_dp|8", "bins_gate_ship_dp|10", "bins_both_v2ship_dp|12", "E1_dp|8",
                                                           "E2_dp|8", "E2_dp|10"])
