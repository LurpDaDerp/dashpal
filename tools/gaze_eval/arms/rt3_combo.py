"""Run-through 3: fixed combinations of V9-R192 and the cross-fitted bins_gate, and V9-R192 against today's shipped model.
Cached predictions only (no fits). Host device-path on device rows, host float on float-only rows.

A. Rows: glance.json front r192cf_v9ref (every r192cf line and V9_R192 finite on CV: V9-R192's common rows, no Columbia device rows).
   E1  unit mean of the two camera-frame gaze vectors, equal weights (each prediction is a unit vector: average, normalise)
   E2  yaw from V9_R192, pitch from bins_gate (rt3_glance.hybrid)
   Each: rt3_g1.report table line, and rt3_glance.glance_block (down >15 detection at 1 % false, 90 % driver-bootstrap CI) on SJTUgaze
   LOCO and LODO; the paired driver bootstrap of E minus V9_R192 (rt3_r192sum.paired) on the same blocks; error differences from V9_R192.
B. V9_R192 next to today's shipped model (preds_g2.npz 'shipped': device rows = the shipped two-graph gaze model on the 256-front C
   device cache, host device-path; float rows = control_s0 float ONNX, host float; one fixed model, so every fold key holds the same
   prediction and every row is unseen by its fit on our pool) on the rows where both are finite (A's rows that the shipped model has).
   Columbia has no V9-R192 device rows: nearest same-rows comparison = shipped vs cross-fitted bins_gate on Columbia device rows.
Writes tools/models/gaze/results/rt3/combo_v9_gate.json.

    .venv/bin/python -B -m tools.gaze_eval.arms.rt3_combo
"""
from __future__ import annotations

import json
import os

import numpy as np

from tools.gaze_eval.a1_ceiling import unit
from tools.gaze_eval.arms import data as D
from tools.gaze_eval.arms import rt3_g1 as G1
from tools.gaze_eval.arms import rt3_g2 as G2
from tools.gaze_eval.arms import rt3_glance as GL
from tools.gaze_eval.arms import rt3_r192sum as SUM

OUT = D.WT / "tools/models/gaze/results/rt3/combo_v9_gate.json"
KEYS = GL.KEYS
COLS = ("lbw_cv", "lbw_held_out", "mpii_cv", "sjtu_cv", "columbia_cv", "loco", "loco_pitch_gain", "lodo")


def load(path, lines):
    with np.load(path, allow_pickle=False) as z:
        return {a: {k: z[f"{a}__{k}"].astype(np.float64) for k in KEYS} for a in lines if f"{a}__cv" in z.files}


def down15(b):
    x = b[">15|down"]
    return dict(n_pos=x["positives"], det=round(x["det_at_1pct"], 3), det_ci90=[round(v, 3) for v in x["det_ci90"]], auc=round(x["auc"], 3),
                auc_ci90=[round(v, 3) for v in x["auc_ci90"]], rows=b["rows"], drivers=b["drivers"])


def diff(a, b):
    return {k: (None if a[k] is None or b[k] is None else round(a[k] - b[k], 3)) for k in COLS}


def main():
    p, t, n, nd, _, _ = GL.setup("256")
    lab, sub, sets, cam, kind = t["label"], t["subject"].astype(str), t["set"].astype(str), t["camera"].astype(str), t["kind"]
    grp = np.array([f"{a}|{b}|{c}" for a, b, c in zip(sets, sub, cam)])
    drv = np.array([f"{a}|{b}" for a, b in zip(sets, sub)])
    L = load(GL.preds_path("r192cf"), ("bins", "bins_both", "bins_gate"))
    L.update(load(GL.preds_path("r192cf").with_name("preds_glance_r192cf_V9R192.npz"), ("V9_R192",)))
    cm = np.ones(n, bool)
    for a in L:
        cm &= np.isfinite(L[a]["cv"]).all(1)
    V9, BG = L["V9_R192"], L["bins_gate"]
    E = {"E1_unit_mean": {k: unit(V9[k] + BG[k]) for k in KEYS}, "E2_yawV9_pitchGate": {k: GL.hybrid(V9[k], BG[k]) for k in KEYS}}
    dv = cm & (kind == 1)
    sj = dv & (sets == "sjtugaze")
    lo = cm & np.isin(sets, D.LODO_SETS) & np.where(np.isin(sets, G1.FLOAT_ONLY), kind == 0, kind == 1)
    blocks = dict(loco_sjtugaze=("loco", sj), lodo_all_sets=("lodo", lo))
    res = dict(what=__doc__.split("\n")[0], doc=__doc__, label="host device-path (device rows) / host float (float-only rows); cached predictions",
               A=dict(rows_common=int(cm.sum())), B={})
    lines_A = dict(V9_R192=V9, bins_gate_cf=BG, **E)
    tab = G1.report(lines_A, t, cm)
    errs = {a: SUM.errors(r) for a, r in tab.items()}
    gl = {a: {b: down15(GL.glance_block(P[key][m], lab[m], grp[m], drv[m])) for b, (key, m) in blocks.items()} for a, P in lines_A.items()}
    res["A"]["errors"] = errs
    res["A"]["down15"] = gl
    res["A"]["error_minus_V9_R192"] = {a: diff(errs[a], errs["V9_R192"]) for a in lines_A if a != "V9_R192"}
    res["A"]["paired_minus_V9_R192"] = {a: {b: SUM.paired(P[key][m], V9[key][m], lab[m], grp[m], drv[m]) for b, (key, m) in blocks.items()}
                                        for a, P in E.items()}
    print("A done", flush=True)
    # B: today's shipped model on the same rows
    with np.load(G2.PREDS, allow_pickle=False) as z:
        ship = z["shipped__cv"].astype(np.float64)
    SH = {k: ship for k in KEYS}
    cmB = cm & np.isfinite(ship).all(1)
    dvB = cmB & (kind == 1)
    sjB = dvB & (sets == "sjtugaze")
    loB = cmB & np.isin(sets, D.LODO_SETS) & np.where(np.isin(sets, G1.FLOAT_ONLY), kind == 0, kind == 1)
    blocksB = dict(loco_sjtugaze=("loco", sjB), lodo_all_sets=("lodo", loB))
    lines_B = dict(V9_R192=V9, shipped_today=SH, bins_gate_cf=BG)
    tabB = G1.report(lines_B, t, cmB)
    errB = {a: SUM.errors(r) for a, r in tabB.items()}
    res["B"] = dict(rows_common=int(cmB.sum()), rows_dropped_from_A=int((cm & ~cmB).sum()), errors=errB,
                    V9_R192_minus_shipped=diff(errB["V9_R192"], errB["shipped_today"]),
                    bins_gate_cf_minus_shipped=diff(errB["bins_gate_cf"], errB["shipped_today"]),
                    down15={a: {b: down15(GL.glance_block(P[key][m], lab[m], grp[m], drv[m])) for b, (key, m) in blocksB.items()} for a, P in lines_B.items()},
                    paired_V9_R192_minus_shipped={b: SUM.paired(V9[key][m], ship[m], lab[m], grp[m], drv[m]) for b, (key, m) in blocksB.items()})
    # Columbia: no V9-R192 device rows; shipped vs cross-fitted bins_gate on the r192cf front's Columbia device rows
    cmC = np.isfinite(BG["cv"]).all(1) & np.isfinite(ship).all(1)
    for a in ("bins", "bins_both"):
        cmC &= np.isfinite(L[a]["cv"]).all(1)
    tabC = G1.report(dict(shipped_today=SH, bins_gate_cf=BG), t, cmC)
    res["B"]["columbia_nearest"] = dict(note="V9-R192 has no Columbia device rows (no F4 twin cache for Columbia); shipped vs cross-fitted "
                                             "bins_gate on the r192cf front's rows", columbia_cv={a: tabC[a]["cv"]["columbia"] for a in tabC})
    tmp = OUT.with_name(OUT.name + ".tmp")
    tmp.write_text(json.dumps(res, indent=1, default=float) + "\n")
    os.replace(tmp, OUT)
    print(json.dumps(dict(A_errors=errs, A_down15={a: {b: (v["det"], v["det_ci90"]) for b, v in x.items()} for a, x in gl.items()}), indent=0))
    print(json.dumps(dict(B_errors=errB, B_cols=res["B"]["columbia_nearest"]["columbia_cv"]), indent=0, default=float)[:3000])


if __name__ == "__main__":
    main()
