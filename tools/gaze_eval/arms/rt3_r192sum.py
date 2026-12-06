"""Run-through 3: R192 decision summary (single-stream per-eye binned head vs V9-R192), from glance.json and the stored predictions.

dashpal-2c's rule: a single-stream head ships unless V9-R192 beats the best single-stream line beyond noise on glance detection on
unseen data (SJTUgaze LOCO, eye-net-unseen subjects, LODO). Differences under 0.3 deg of error decide nothing.
Noise: a PAIRED driver bootstrap (500 draws, seed 7, design choice as rt3_glance) of V9_R192 minus each single-stream line on the
same rows (V9-R192's common rows: no Columbia device rows), for detection at a 1 % false rate and AUC, down / up / sideways at
>10 and >15 deg (rt3_glance's classes and scores). "Beyond noise" = the 90 % CI of the difference excludes 0 (design choice).
Both fronts side by side: r192cf (cross-fitted eye-net points: honest) and r192 (single all-subject eye net: rows of the eye net's
training subjects leak); leak = r192 minus r192cf per line and measure (each front on its own common rows).
Far seat: v9r192.json (each subject by its own CV fold) next to f4score_bins.json (bins ship fit without LBW 26 / MPII p13).
Writes tools/models/gaze/results/rt3/r192_summary.json.

    .venv/bin/python -B -m tools.gaze_eval.arms.rt3_r192sum
"""
from __future__ import annotations

import json
import os

import numpy as np

from tools.gaze_eval import geometry as G
from tools.gaze_eval.arms import data as D
from tools.gaze_eval.arms import rt3_g1 as G1
from tools.gaze_eval.arms import rt3_glance as GL

RES = D.WT / "tools/models/gaze/results/rt3"
OUT = RES / "r192_summary.json"
SINGLE = ("bins", "bins_both", "bins_gate", "hybrid_both", "hybrid_gate")
BLOCKS = ("loco_sjtugaze", "eyenet_unseen_cv", "lodo_all_sets")
CELLS = [(th, d) for th in (10, 15) for d in ("down", "up", "sideways")]


def errors(r):
    g = lambda x: None if x is None else round(x["subject_mean"], 2)  # noqa: E731
    return dict(lbw_cv=g(r["cv"]["lbw"]), lbw_held_out=g(r["lbw_held_out"]), mpii_cv=g(r["cv"]["mpiifacegaze"]),
                sjtu_cv=g(r["cv"]["sjtugaze"]), columbia_cv=g(r["cv"].get("columbia")), loco=round(r["loco_aggregate"], 2),
                loco_pitch_gain=round(r["loco_pooled_pitch"]["pitch_gain"], 3), lodo=round(r["lodo_aggregate"], 2))


def glance_cells(gl):
    out = {}
    for b in BLOCKS:
        out[b] = {f">{th}|{d}": dict(n_pos=gl[b][f">{th}|{d}"]["positives"], det=round(gl[b][f">{th}|{d}"]["det_at_1pct"], 3),
                                     det_ci90=[round(x, 3) for x in gl[b][f">{th}|{d}"]["det_ci90"] or []],
                                     auc=round(gl[b][f">{th}|{d}"]["auc"], 3),
                                     auc_ci90=[round(x, 3) for x in gl[b][f">{th}|{d}"]["auc_ci90"] or []]) for th, d in CELLS}
    return out


def offsets(pred, lab, grp):
    yp, pp = G.yaw_pitch_deg(pred)
    yl, pl = G.yaw_pitch_deg(lab)
    for u in np.unique(grp):
        k = grp == u
        yp[k] -= np.median(yp[k]); pp[k] -= np.median(pp[k])
        yl[k] -= np.median(yl[k]); pl[k] -= np.median(pl[k])
    return yp, pp, yl, pl


def paired(pa, pb, lab, grp, drv, seed=7):
    """V9 (pa) minus line (pb): detection at 1 % false and AUC, point and 90 % paired driver-bootstrap CI per cell."""
    m = np.isfinite(pa).all(1) & np.isfinite(pb).all(1) & np.isfinite(lab).all(1)
    pa, pb, lab, grp, drv = pa[m], pb[m], lab[m], grp[m], drv[m]
    ya, pa_, yl, pl = offsets(pa, lab, grp)
    yb, pb_, _, _ = offsets(pb, lab, grp)
    mag = np.hypot(yl, pl)
    neg = mag < 5
    dirs = {"down": pl < -np.abs(yl), "up": pl > np.abs(yl)}
    dirs["sideways"] = ~dirs["down"] & ~dirs["up"]
    sc = lambda y, p, d: {"down": (-p, -p), "up": (p, p), "sideways": (np.sign(yl) * y, np.abs(y))}[d]  # noqa: E731
    drivers = np.unique(drv)
    rng = np.random.default_rng(seed)
    dpos = {u: np.flatnonzero(drv == u) for u in drivers}
    boots = [np.concatenate([dpos[u] for u in rng.choice(drivers, len(drivers), replace=True)]) for _ in range(500)]

    def det(sp, sn, pi, ni):
        return float(np.mean(sp[pi] > np.quantile(sn[ni], 0.99)))

    out = dict(rows=int(len(lab)), drivers=int(len(drivers)))
    for th, d in CELLS:
        pos = (mag > th) & dirs[d]
        spa, sna = sc(ya, pa_, d)
        spb, snb = sc(yb, pb_, d)
        pi, ni = np.flatnonzero(pos), np.flatnonzero(neg)
        if not len(pi):
            out[f">{th}|{d}"] = None
            continue
        dd = det(spa, sna, pi, ni) - det(spb, snb, pi, ni)
        da = GL.auc(spa[pi], sna[ni]) - GL.auc(spb[pi], snb[ni])
        bd, ba = [], []
        for idx in boots:
            pi_, ni_ = idx[pos[idx]], idx[neg[idx]]
            if len(pi_) and len(ni_):
                bd.append(det(spa, sna, pi_, ni_) - det(spb, snb, pi_, ni_))
                ba.append(GL.auc(spa[pi_], sna[ni_]) - GL.auc(spb[pi_], snb[ni_]))
        ci = lambda v: [round(float(np.percentile(v, 5)), 3), round(float(np.percentile(v, 95)), 3)]  # noqa: E731
        out[f">{th}|{d}"] = dict(n_pos=int(len(pi)), det_diff=round(dd, 3), det_diff_ci90=ci(bd), auc_diff=round(da, 4), auc_diff_ci90=ci(ba),
                                 v9_beyond_noise=bool(np.percentile(bd, 5) > 0), line_beyond_noise=bool(np.percentile(bd, 95) < 0))
    return out


def main():
    gj = json.loads((RES / "glance.json").read_text())
    F = gj["fronts"]
    res = dict(what=__doc__.split("\n")[0], doc=__doc__,
               label="host device-path (device rows) / host float (float-only sets); V9-R192 device rows from the F4 firmware twin", fronts={})
    for f in ("r192cf", "r192"):
        if f in F:
            res["fronts"][f] = dict(rows_common=F[f]["rows_common"], errors={a: errors(r) for a, r in F[f]["table"].items()},
                                    glance={a: glance_cells(g) for a, g in F[f]["glance"].items()})
    if "r192cf" in F and "r192" in F:
        leak = {}
        for a in F["r192cf"]["table"]:
            if a in F["r192"]["table"]:
                ec, es = res["fronts"]["r192cf"]["errors"][a], res["fronts"]["r192"]["errors"][a]
                leak[a] = {k: (None if ec[k] is None or es[k] is None else round(es[k] - ec[k], 3)) for k in ec}
                for b in BLOCKS:
                    gc, gs = res["fronts"]["r192cf"]["glance"][a][b], res["fronts"]["r192"]["glance"][a][b]
                    leak[a][f"{b}|>15|down|det"] = round(gs[">15|down"]["det"] - gc[">15|down"]["det"], 3)
        res["leak_r192_minus_r192cf"] = leak
    # V9-R192 against the single-stream lines on its own common rows
    p, t, n, nd, _, _ = GL.setup("256")
    lab, sub, sets, cam, kind = t["label"], t["subject"].astype(str), t["set"].astype(str), t["camera"].astype(str), t["kind"]
    grp = np.array([f"{a}|{b}|{c}" for a, b, c in zip(sets, sub, cam)])
    drv = np.array([f"{a}|{b}" for a, b in zip(sets, sub)])
    res["v9"] = {}
    for f in ("r192cf", "r192"):
        if f"{f}_v9ref" not in F:
            continue
        L = {}
        for path in [GL.preds_path(f), *sorted(GL.preds_path(f).parent.glob(f"preds_glance_{f}_*.npz"))]:
            with np.load(path, allow_pickle=False) as z:
                for a in ("bins", "bins_both", "bins_gate", "V9_R192"):
                    if f"{a}__cv" in z.files:
                        L[a] = {k: z[f"{a}__{k}"].astype(np.float64) for k in GL.KEYS}
        L["hybrid_both"] = {k: GL.hybrid(L["bins_both"][k], L["bins"][k]) for k in GL.KEYS}
        L["hybrid_gate"] = {k: GL.hybrid(L["bins_gate"][k], L["bins"][k]) for k in GL.KEYS}
        cm = np.ones(n, bool)
        for a, Pp in L.items():
            cm &= np.isfinite(Pp["cv"]).all(1)
        dv = cm & (kind == 1)
        sel = dict(loco_sjtugaze=("loco", dv & (sets == "sjtugaze")), eyenet_unseen_cv=("cv", dv & t["eyenet_unseen"]),
                   lodo_all_sets=("lodo", cm & np.isin(sets, D.LODO_SETS) & np.where(np.isin(sets, G1.FLOAT_ONLY), kind == 0, kind == 1)))
        ref = F[f"{f}_v9ref"]
        blk = dict(rows_common=int(cm.sum()), errors={a: errors(r) for a, r in ref["table"].items()},
                   glance={a: glance_cells(g) for a, g in ref["glance"].items()}, paired_v9_minus_line={})
        for a in SINGLE:
            blk["paired_v9_minus_line"][a] = {b: paired(L["V9_R192"][key][m], L[a][key][m], lab[m], grp[m], drv[m]) for b, (key, m) in sel.items()}
            print(f, a, "paired done", flush=True)
        # best single-stream line per block = highest detection at 1 % false on down > 15 deg (point), on these rows
        best = {}
        for b in BLOCKS:
            cand = {a: blk["glance"][a][b][">15|down"]["det"] for a in SINGLE}
            a = max(cand, key=cand.get)
            pr = blk["paired_v9_minus_line"][a][b]
            best[b] = dict(line=a, det_line=cand[a], det_v9=blk["glance"]["V9_R192"][b][">15|down"]["det"],
                           v9_beyond_noise_cells=[c for c, v in pr.items() if isinstance(v, dict) and v["v9_beyond_noise"]],
                           line_beyond_noise_cells=[c for c, v in pr.items() if isinstance(v, dict) and v["line_beyond_noise"]])
        blk["best_single_vs_v9"] = best
        # V9-R192 beats the best line on a block only if it wins beyond noise in some cell and loses beyond noise in none (design choice:
        # a model that trades a lost direction for another is not better at glance detection)
        blk["v9_beats_best_beyond_noise"] = {b: bool(best[b]["v9_beyond_noise_cells"]) and not best[b]["line_beyond_noise_cells"] for b in BLOCKS}
        res["v9"][f] = blk
    if "r192cf" in res["v9"]:
        beats = res["v9"]["r192cf"]["v9_beats_best_beyond_noise"]
        res["decision"] = dict(
            rule="single-stream ships unless V9-R192 beats the best single-stream line beyond noise on glance detection on unseen data "
                 "(dashpal-2c); judged on the cross-fitted front (honest); error differences under 0.3 deg decide nothing; the replay is G5's",
            v9_beats_on=[b for b, v in beats.items() if v],
            ships="V9-R192" if any(beats.values()) else "single-stream per-eye binned head")
    v9j = RES / "v9r192.json"
    fb = RES / "f4score_bins.json"
    res["far_seat"] = dict(v9r192=json.loads(v9j.read_text())["far"] if v9j.exists() else None,
                           bins_x26_p13={k: dict(model=v["model"], shipped_head=v["shipped_head"]) for k, v in json.loads(fb.read_text())["far"].items()}
                           if fb.exists() else None,
                           bins_both_bins_gate="not scored: the F4 twin's far-seat caches keep only the substituted landmarks (R192's own eye "
                                               "points are overwritten by the eye net's), so the mesh-point half of bins_both / bins_gate has no input")
    tmp = OUT.with_name(OUT.name + ".tmp")
    tmp.write_text(json.dumps(res, indent=1) + "\n")
    os.replace(tmp, OUT)
    print(json.dumps({f: b["best_single_vs_v9"] for f, b in res["v9"].items()}, indent=1))


if __name__ == "__main__":
    main()
