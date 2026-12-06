"""G5 F1: the engine's learned attentive centre against each head's drive-median yaw on the LBW tune drives (host device-path gaze;
Python engine, product configuration, V9_R192 @8's boundaries). Measure only.

  drives   every LBW drive x head (V9_R192_dp, bins_gate_ship_dp, E1_dp; LBW frames by each head's CV fold): the engine is stepped
           frame by frame and its runtime centre (rt.centre, camera frame) read; centre yaw / pitch at the first calibrated frame and
           the median over calibrated frames, minus the head's drive-median yaw / pitch over face frames (camera frame,
           yaw = atan2(g_x, -g_z), pitch = asin(-g_y)).
  window   for the named drives: the centre-learning window (the runtime's samples before its first calibration: from the first
           face frame to the first calibrated frame) and the false-warning window: per frame, bins_gate's per-eye outputs (yaw of
           each eye's unit vector in the camera frame), fusion weights vis^2 / sum vis^2, the gate a (eye-net share) per eye,
           eye-net-net and mesh-net yaw per eye, V9_R192's yaw, face size (outer-corner px), and the stream label's lab_dev.

    .venv/bin/python -B -m tools.gaze_eval.g5_centre drives|window [--procs 6]
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from tools.gaze_eval import g5_devpath as P
from tools.gaze_eval import g5_engine as GE

G5 = GE.G5
OUT = P.WT / "tools/models/gaze/results/rt3/g5_centre.json"
HEADS = ("V9_R192_dp", "bins_gate_ship_dp", "E1_dp")
_W = {}


def _init():
    from dms import streams as S
    _W["d"] = S.load(S.STREAMS / "lbw_tune.npz")
    _W["sls"] = S.stream_slices(_W["d"])
    _W["gz"] = {}
    for h in HEADS:
        with np.load(G5 / f"gaze_{h}.npz", allow_pickle=False) as z:
            _W["gz"][h] = z["lbw_tune"].astype(np.float64)


def run_drive(job):
    """Step the engine over one drive with one head's gaze; per frame: calibrated flag and centre."""
    from dms import config as Cf
    from dms import streams as S
    import math
    from dms.frame import Context
    sid, head, bound = job
    d = dict(_W["d"])
    d["gaze"] = _W["gz"][head]
    cfg = Cf.load()
    g = list(cfg["decision"]["gain"])
    g[3] = bound / cfg["decision"]["true_deg"][3]
    cfg["decision"]["gain"] = type(cfg["decision"]["gain"])(g)
    a, b = _W["sls"][sid][0]
    eng = S.engine_for(cfg)
    n = b - a
    cal = np.zeros(n, bool)
    cen = np.full((n, 3), np.nan)
    ctx = Context(speed_kmh=math.nan)      # speed unknown, as engine_replay
    for j, i in enumerate(range(a, b)):
        k, fr = S.frame_at(d, i)
        o = eng.no_data(fr, ctx) if k < 0 else eng.step(fr, ctx)
        cal[j] = bool(o.calibrated)
        c = getattr(eng.rt, "centre", None)
        if c is not None:
            cen[j] = c
    face = (d["kind"][a:b] == 1) & np.isfinite(d["gaze"][a:b]).all(1)
    yw, pt = GE._yp(d["gaze"][a:b][face])
    out = dict(drive=int(sid), head=head, frames=int(n), face_frames=int(face.sum()), drive_yaw_median=float(np.median(yw)) if len(yw) else None,
               drive_pitch_median=float(np.median(pt)) if len(pt) else None)
    if cal.any():
        j0 = int(np.argmax(cal))
        cy, cp = GE._yp(cen[j0:j0 + 1])
        out.update(t_first_calibrated=float(d["t"][a + j0]), centre_yaw_at_cal=float(cy[0]), centre_pitch_at_cal=float(cp[0]))
        ok = cal & np.isfinite(cen).all(1)
        ay, ap = GE._yp(cen[ok])
        out.update(centre_yaw_median=float(np.median(ay)), centre_pitch_median=float(np.median(ap)))
        if out["drive_yaw_median"] is not None:
            out["centre_minus_drive_yaw_at_cal"] = out["centre_yaw_at_cal"] - out["drive_yaw_median"]
            out["centre_minus_drive_yaw"] = out["centre_yaw_median"] - out["drive_yaw_median"]
            out["centre_minus_drive_pitch"] = out["centre_pitch_median"] - out["drive_pitch_median"]
            # excursions: calibrated time (15 Hz index steps) with the centre more than 10 / 20 deg (yaw) off the drive median
            dev = np.abs(ay - out["drive_yaw_median"])
            tt = d["t"][a:b][ok]
            dt = np.diff(np.concatenate([tt, tt[-1:] + 1 / 15]))
            out["centre_off_gt10_s"] = float(dt[dev > 10].sum())
            out["centre_off_gt20_s"] = float(dt[dev > 20].sum())
            out["centre_off_max"] = float(dev.max())
            out["calibrated_s"] = float(dt.sum())
    return out, (cal, cen) if job in _W.get("keep", set()) else None


def drives(procs):
    from dms import streams as S
    d = S.load(S.STREAMS / "lbw_tune.npz")
    sids = sorted(S.stream_slices(d))
    del d
    jobs = [(s, h, 8.0) for s in sids for h in HEADS]
    rows = []
    with ProcessPoolExecutor(procs, mp_context=get_context("spawn"), initializer=_init) as ex:
        for r, _ in ex.map(run_drive, jobs, chunksize=2):
            rows.append(r)
    summ = {}
    for h in HEADS:
        x = np.array([r["centre_minus_drive_yaw"] for r in rows if r["head"] == h and "centre_minus_drive_yaw" in r])
        x0 = np.array([r["centre_minus_drive_yaw_at_cal"] for r in rows if r["head"] == h and "centre_minus_drive_yaw_at_cal" in r])
        summ[h] = dict(drives=int(len(x)), median=float(np.median(x)), p10=float(np.percentile(x, 10)), p90=float(np.percentile(x, 90)),
                       abs_max=float(np.abs(x).max()), over_10=sorted((r["drive"], round(r["centre_minus_drive_yaw"], 2)) for r in rows
                                                                     if r["head"] == h and abs(r.get("centre_minus_drive_yaw", 0)) > 10),
                       excursion_gt10_s_total=float(sum(r.get("centre_off_gt10_s", 0) for r in rows if r["head"] == h)),
                       excursion_gt20_s_total=float(sum(r.get("centre_off_gt20_s", 0) for r in rows if r["head"] == h)),
                       calibrated_h=float(sum(r.get("calibrated_s", 0) for r in rows if r["head"] == h)) / 3600,
                       drives_with_excursion_gt10=sorted((r["drive"], round(r["centre_off_max"], 1), round(r["centre_off_gt10_s"], 1)) for r in rows
                                                         if r["head"] == h and r.get("centre_off_gt10_s", 0) > 0),
                       at_cal_median=float(np.median(x0)), at_cal_abs_max=float(np.abs(x0).max()),
                       at_cal_over_10=sorted((r["drive"], round(r["centre_minus_drive_yaw_at_cal"], 2)) for r in rows
                                             if r["head"] == h and abs(r.get("centre_minus_drive_yaw_at_cal", 0)) > 10))
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    res.update(doc=__doc__.split("\n")[0], label="host device-path gaze; Python engine product configuration; down boundary 8",
               drives=rows, summary=summ)
    tmp = OUT.with_name(OUT.name + ".tmp")
    tmp.write_text(json.dumps(res, indent=1) + "\n")
    os.replace(tmp, OUT)
    print(json.dumps(summ, indent=1))


def _gate_parts(store, fk):
    """bins_gate fold model as numpy layers (rt3_chead export arithmetic): en / me per-eye MLPs and the size gate."""
    from tools.gaze_eval.arms import rt3_chead as CH
    m, mu, sd = P.load_heads()[1][f"bins_gate|{fk}"] if store is None else store[f"bins_gate|{fk}"]
    ne = m.n
    W, b = CH.layers(m.en, mu[:ne], sd[:ne])
    Wm, bm = CH.layers(m.me, mu[ne:2 * ne], sd[ne:2 * ne])
    gw, gb = float(m.gate.weight.item()), float(m.gate.bias.item())
    return dict(W=W, b=b, W_me=Wm, b_me=bm, gk=np.float32(gw / sd[-1]), gb=np.float32(gb - gw * mu[-1] / sd[-1]), n_each=ne,
                centers=__import__("tools.gaze_eval.arms.rt3_g2", fromlist=["CENTERS"]).CENTERS.astype(np.float32))


def window(drive_list, procs):
    from dms import streams as S
    from tools.gaze_eval.a1_ceiling import ray_rotation
    from tools.gaze_eval.arms import rt3_chead as CH
    store, nets, Wz = P.load_heads()
    d = S.load(S.STREAMS / "lbw_tune.npz")
    sls = S.stream_slices(d)
    t, kind, labdev = d["t"], d["kind"], d["lab_dev"]
    with np.load(P.DEVSEQ / "lbw_tune.npz", allow_pickle=False) as z:
        frame, ran, flags = z["frame"], z["ran"], z["flags"]
        pos = {int(f): i for i, f in enumerate(frame)}
        lm_all, lmm_all = z["lm"], z["lm_mesh"]
    dsq = P.load_devseq("lbw_tune")
    lens_all = dsq["lens"]
    subj = P.lbw_subject_of_sid("lbw_tune")
    gz = {}
    for h in HEADS:
        with np.load(G5 / f"gaze_{h}.npz", allow_pickle=False) as zz:
            gz[h] = zz["lbw_tune"].astype(np.float64)
    _init()
    _W["keep"] = {(s, "bins_gate_ship_dp", 8.0) for s in drive_list} | {(s, "V9_R192_dp", 8.0) for s in drive_list}
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    out = {}
    for sid in drive_list:
        a, b = sls[sid][0]
        rb, (calb, cenb) = run_drive((sid, "bins_gate_ship_dp", 8.0))
        rv, (calv, cenv) = run_drive((sid, "V9_R192_dp", 8.0))
        fk = f"cv{store['lbw_fold_of'][subj[sid]]}"
        ex = _gate_parts(nets, fk)
        idx = np.arange(a, b)
        face = (kind[idx] == 1) & np.isfinite(gz["bins_gate_ship_dp"][idx]).all(1)
        fi = idx[face]
        rows = np.array([pos[int(f)] for f in fi])
        X, V, Hr, ray, ok, _ = P.r192_features(lm_all[rows], lmm_all[rows], lens_all[rows], procs)
        Rcam = np.einsum("nji,njk->nik", ray_rotation(ray), Hr)
        per = {}
        for s_ in (0, 1):
            xs = X[:, s_].astype(np.float32)
            oe = CH.mlp(ex["W"], ex["b"], xs[:, :ex["n_each"]])
            om = CH.mlp(ex["W_me"], ex["b_me"], xs[:, ex["n_each"]:2 * ex["n_each"]])
            a_ = 1 / (1 + np.exp(-(ex["gk"] * xs[:, -1] + ex["gb"])))
            o = a_[:, None] * oe + (1 - a_[:, None]) * om
            for nm, oo in (("fused", o), ("en", oe), ("me", om)):
                v = oo[:, :3].copy()
                if s_ == 1:
                    v[:, 0] = -v[:, 0]
                v = v / np.linalg.norm(v, axis=1, keepdims=True)
                gcam = np.einsum("nij,nj->ni", Rcam, v)
                per[f"eye{s_}_{nm}_yaw"] = GE._yp(gcam)[0]
            per[f"eye{s_}_gate_a"] = a_
        w = V ** 2
        wn = w / w.sum(1, keepdims=True)
        per["eye0_weight"], per["eye1_weight"] = wn[:, 0], wn[:, 1]
        per["bins_gate_yaw"] = GE._yp(gz["bins_gate_ship_dp"][fi])[0]
        per["V9_R192_yaw"] = GE._yp(gz["V9_R192_dp"][fi])[0]
        per["E1_yaw"] = GE._yp(gz["E1_dp"][fi])[0]
        px = lmm_all[rows][:, [33, 263], :2].astype(np.float64) * [640.0, 480.0]
        per["face_px"] = np.linalg.norm(px[:, 0] - px[:, 1], axis=1)
        per["lab_dev"] = labdev[fi]
        tt = t[fi]
        # centre-learning window: first face frame .. first calibrated frame (bins_gate run)
        j0 = int(np.argmax(calb)) if calb.any() else len(calb) - 1
        t_cal = float(t[a + j0])
        winsets = {"centre_learning": tt <= t_cal + 1e-6}
        fw = []
        for f in sorted(G5.glob("replay_m720dp*.json")):
            rr = json.loads(f.read_text())
            if "bins_gate_ship_dp|10" in rr:
                fw = rr["bins_gate_ship_dp|10"]["lbw"]["false_events"].get(str(sid), [])
        if not fw:
            for f in sorted(G5.glob("replay_m720dp*.json")):
                rr = json.loads(f.read_text())
                if "bins_both_v2ship_dp|12" in rr:
                    fw = rr["bins_both_v2ship_dp|12"]["lbw"]["false_events"].get(str(sid), [])
        for typ, te, dur, det in fw:
            winsets[f"false_{typ}_{det}_{te}"] = (tt >= te - dur - 1e-6) & (tt <= te + 1e-6)
        winsets["whole_drive"] = np.ones(len(tt), bool)
        summ = {}
        for wn_, m in winsets.items():
            m = m & ok
            summ[wn_] = dict(frames=int(m.sum()), **{k: dict(median=float(np.nanmedian(v[m])), p10=float(np.nanpercentile(v[m], 10)),
                                                              p90=float(np.nanpercentile(v[m], 90))) for k, v in per.items() if m.any()})
        cyb, _ = GE._yp(cenb[j0:j0 + 1])
        jv = int(np.argmax(calv)) if calv.any() else 0
        cyv, _ = GE._yp(cenv[jv:jv + 1])
        out[str(sid)] = dict(subject=subj[sid], fold=fk, t_first_calibrated_bins_gate=t_cal, centre_yaw_bins_gate_at_cal=float(cyb[0]),
                             centre_yaw_V9_at_cal=float(cyv[0]), t_first_calibrated_V9=float(t[a + jv]), windows=summ,
                             drive_rows=dict(bins_gate=rb, V9_R192=rv))
        print(sid, json.dumps({k: v for k, v in out[str(sid)].items() if k != "windows"}), flush=True)
        for wn_, s in summ.items():
            if s["frames"]:
                print("  ", wn_, s["frames"], {k: round(v["median"], 2) for k, v in s.items() if k != "frames"}, flush=True)
    res["windows"] = out
    tmp = OUT.with_name(OUT.name + ".tmp")
    tmp.write_text(json.dumps(res, indent=1) + "\n")
    os.replace(tmp, OUT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("drives", "window"))
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--drives", default="5,29")
    a = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if a.stage == "drives":
        drives(a.procs)
    else:
        window([int(x) for x in a.drives.split(",")], a.procs)


if __name__ == "__main__":
    main()
