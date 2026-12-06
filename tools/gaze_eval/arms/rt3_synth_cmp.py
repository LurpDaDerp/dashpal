"""Run-through 3, Track S: mixing shares against real only on the cross-fitted R192 front, with paired driver-bootstrap intervals
and the run-to-run noise of GPU training.

Inputs: build_models/gaze/rt3/preds_s_cf_r192cf.npz (rt3_synth run --points cf --front r192cf: lines pereye_<line>_s<share>, and
Track G's real-only lines trackG_r192cf_<line> from b1f83eb) and optionally preds_s_cf_r192cf_rep.npz (a second real-only run,
--shares none --tag _rep). Rows: the common rows of both files (every line finite on CV).
Measures (as rt3_g1.report / rt3_glance.glance_block): CV subject-mean error LBW / MPIIFaceGaze / SJTUgaze (device rows), LBW held
out, SJTUgaze LOCO (mean over the 4 cameras of the subject-mean error) and its pooled pitch gain, LODO (mean over the 5 sets,
float rows on the float-only sets), down > 15 deg detection at a 1 % false rate on SJTUgaze LOCO and on LODO (offsets after the
per driver-and-camera median, threshold = 99th percentile of the negatives).
Paired bootstrap: drivers (set:subject) resampled with replacement within each set, 1000 draws (design choice), the same draws for
both lines; 90 % interval of (line - real only). Noise: the same difference between two real-only runs (this run's s0 against
the replicate, and against Track G's run), which differ only by GPU non-determinism. A share counts as an effect only when its
interval excludes 0 and its difference is larger than every real-only-vs-real-only difference on that measure.
Writes tools/models/gaze/results/rt3/s_mix_r192cf.json.

    .venv/bin/python -B -m tools.gaze_eval.arms.rt3_synth_cmp
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from tools.gaze_eval import geometry as G
from tools.gaze_eval.arms import data as D
from tools.gaze_eval.arms import rt3_g1 as G1
from tools.gaze_eval.arms import rt3_synth as S

BLD = D.WT / "build_models/gaze/rt3"
MAIN = BLD / "preds_s_cf_r192cf.npz"
REP = BLD / "preds_s_cf_r192cf_rep.npz"
OUT = D.WT / "tools/models/gaze/results/rt3/s_mix_r192cf.json"
KD = ("cv", "loco", "lodo", "lbw_held_out")
NB, SEED = 1000, 11


def load_lines(path):
    with np.load(path, allow_pickle=False) as z:
        names = sorted({k.split("__")[0] for k in z.files if "__" in k})
        return {a: {k: z[f"{a}__{k}"].astype(np.float64) for k in KD} for a in names}, z["common"].copy()


class Scorer:
    """Row subsets and bootstrap draws on fixed rows; each measure takes a line's predictions and a driver-count table."""

    def __init__(self, t, cm):
        self.lab = t["label"]
        sets, sub, cam, kind = t["set"].astype(str), t["subject"].astype(str), t["camera"].astype(str), t["kind"]
        self.drv = np.char.add(np.char.add(sets, ":"), sub)
        self.grp = np.char.add(np.char.add(self.drv, ":"), cam)
        dev_or_float = np.where(np.isin(sets, G1.FLOAT_ONLY), kind == 0, kind == 1)
        self.M = {f"cv_{s}": cm & (sets == s) & (kind == 1) for s in ("lbw", "mpiifacegaze", "sjtugaze")}
        self.M["lbw_held_out"] = cm & (sets == "lbw") & (kind == 1)
        sj = cm & (sets == "sjtugaze") & (kind == 1)
        self.sj = sj
        self.cams = {c: sj & (cam == c) for c in D.SJTU_CAMS}
        self.lodo = {s: cm & (sets == s) & dev_or_float for s in D.LODO_SETS}
        self.lo_glance = cm & np.isin(sets, D.LODO_SETS) & dev_or_float
        self.udrv, self.dix = np.unique(self.drv, return_inverse=True)
        dset = np.array([d.split(":")[0] for d in self.udrv])
        rng = np.random.default_rng(SEED)
        self.C = np.zeros((NB + 1, len(self.udrv)))       # row 0: the point estimate (every driver once)
        self.C[0] = 1
        for s in np.unique(dset):
            ids = np.flatnonzero(dset == s)
            for b in range(1, NB + 1):
                np.add.at(self.C[b], rng.choice(ids, len(ids)), 1)

    def subject_mean(self, err, m):
        """(NB + 1,) subject-mean error over rows m with each driver weighted by its draw count."""
        m = m & np.isfinite(err)
        d = self.dix[m]
        su = np.bincount(d, err[m], len(self.udrv))
        n = np.bincount(d, None, len(self.udrv))
        has = n > 0
        mean = np.where(has, su / np.maximum(n, 1), 0)
        w = self.C * has
        return (w * mean).sum(1) / w.sum(1)

    def pitch_gain(self, pred, m):
        m = m & np.isfinite(pred).all(1)
        _, pp = G.yaw_pitch_deg(pred[m])
        _, lp = G.yaw_pitch_deg(self.lab[m])
        d, L = self.dix[m], len(self.udrv)
        st = [np.bincount(d, x, L) for x in (None, lp, pp, lp * lp, lp * pp)]
        n, sl, sp, sll, slp = (self.C @ x for x in st)
        return (slp - sl * sp / n) / (sll - sl * sl / n)

    def down_det(self, pred, m):
        """glance_block's down > 15 deg detection at a 1 % false rate; rows resampled by driver counts (repeat)."""
        m = m & np.isfinite(pred).all(1)
        yp, pp = G.yaw_pitch_deg(pred[m])
        yl, pl = G.yaw_pitch_deg(self.lab[m])
        grp = self.grp[m]
        for u in np.unique(grp):
            k = grp == u
            yp[k] -= np.median(yp[k]); pp[k] -= np.median(pp[k])
            yl[k] -= np.median(yl[k]); pl[k] -= np.median(pl[k])
        mag = np.hypot(yl, pl)
        neg, pos = mag < 5, (mag > 15) & (pl < -np.abs(yl))
        sc = -pp
        d = self.dix[m]
        out = np.full(NB + 1, np.nan)
        for b in range(NB + 1):
            idx = np.repeat(np.arange(len(d)), self.C[b, d].astype(int))
            pi, ni = idx[pos[idx]], idx[neg[idx]]
            if len(pi) and len(ni):
                out[b] = np.mean(sc[pi] > np.quantile(sc[ni], 0.99))
        return out

    def measures(self, P):
        r = {}
        err = {k: G.ang_err(P[k], self.lab) for k in ("cv", "lbw_held_out", "loco", "lodo")}
        for s in ("lbw", "mpiifacegaze", "sjtugaze"):
            r[f"cv_{s}"] = self.subject_mean(err["cv"], self.M[f"cv_{s}"])
        r["lbw_held_out"] = self.subject_mean(err["lbw_held_out"], self.M["lbw_held_out"])
        r["loco"] = np.mean([self.subject_mean(err["loco"], m) for m in self.cams.values()], 0)
        r["loco_pitch_gain"] = self.pitch_gain(P["loco"], self.sj)
        r["lodo"] = np.mean([self.subject_mean(err["lodo"], m) for m in self.lodo.values()], 0)
        r["down15_det_loco_sjtu"] = self.down_det(P["loco"], self.sj)
        r["down15_det_lodo"] = self.down_det(P["lodo"], self.lo_glance)
        return r


def diff(a, b):
    d = a - b
    return dict(delta=round(float(d[0]), 4), ci90=[round(float(np.nanpercentile(d[1:], 5)), 4), round(float(np.nanpercentile(d[1:], 95)), 4)])


def main():
    S.set_points("cf")
    _, _, t, _ = S.prepare_table("cf")
    L, cm = load_lines(MAIN)
    rep = {}
    if REP.exists():
        R, cm2 = load_lines(REP)
        cm &= cm2
        rep = {a.replace("pereye_", "rep_"): P for a, P in R.items() if a.startswith("pereye_")}
    L.update(rep)
    for P in L.values():
        cm &= np.isfinite(P["cv"]).all(1)
    sc = Scorer(t, cm)
    M = {a: sc.measures(P) for a, P in L.items()}
    lines = sorted({a.split("_s")[0].replace("pereye_", "") for a in L if a.startswith("pereye_")})
    shares = sorted({a.rsplit("_s", 1)[1] for a in L if a.startswith("pereye_")}, key=int)
    res = dict(what=__doc__.split("\n")[0], doc=__doc__, rows_common=int(cm.sum()), drivers=int(len(sc.udrv)), bootstrap=NB,
               labels="host device-path (device rows), host float (float-only LODO sets); synthetic training rows",
               share_definition="s = synthetic rows' fraction of the total training weight; synthetic : real = s / (1 - s): "
                                "s20 = 25 %, s33 = 50 %, s50 = 100 %", lines={})
    for v in lines:
        base = M[f"pereye_{v}_s0"]
        noise = {}
        for nm in (f"rep_{v}_s0", f"trackG_r192cf_{v}"):
            if nm in M:
                noise[nm] = {k: diff(M[nm][k], base[k]) for k in base}
        block = dict(real_only={k: round(float(x[0]), 4) for k, x in base.items()}, noise_vs_real_only=noise, shares={},
                     real_only_other_runs={nm: {k: round(float(x[0]), 4) for k, x in M[nm].items()}
                                           for nm in (f"rep_{v}_s0", f"trackG_r192cf_{v}") if nm in M})
        for s in shares:
            if s == "0":
                continue
            A = M[f"pereye_{v}_s{s}"]
            dd = {k: diff(A[k], base[k]) for k in base}
            for k in dd:
                nmax = max([abs(noise[n][k]["delta"]) for n in noise] or [0.0])
                lo, hi = dd[k]["ci90"]
                dd[k]["beyond_noise"] = bool((lo > 0 or hi < 0) and abs(dd[k]["delta"]) > nmax)
            block["shares"][f"s{s}"] = dict(value={k: round(float(x[0]), 4) for k, x in A.items()}, minus_real_only=dd)
        res["lines"][v] = block
        print(v, "real only", {k: round(float(x[0]), 3) for k, x in base.items()}, flush=True)
        for n_, v_ in block["real_only_other_runs"].items():
            print("  other run", n_, {k: round(x, 3) for k, x in v_.items()}, flush=True)
        for n_, nd_ in noise.items():
            print("  noise", n_, {k: x["delta"] for k, x in nd_.items()}, flush=True)
        for s_, b_ in block["shares"].items():
            print(" ", s_, {k: (b_["value"][k], x["delta"], x["ci90"], "*" if x["beyond_noise"] else "") for k, x in b_["minus_real_only"].items()},
                  flush=True)
    tmp = OUT.with_name(OUT.name + ".tmp")
    tmp.write_text(json.dumps(res, indent=1) + "\n")
    os.replace(tmp, OUT)


if __name__ == "__main__":
    sys.exit(main())
