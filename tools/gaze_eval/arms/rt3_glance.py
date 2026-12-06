"""Run-through 3: the per-eye binned lines on the 256 and the R192 front ends, the yaw/pitch hybrids, and the glance table
(dashpal-2c's deciding measure). Host device-path on device rows, host float on the float-only sets; G1 rows and folds.

  run --front 256|r192
     Lines (rt3_g2 models): bins (eye-net features only), bins_both (eye-net + mesh features + log corner distance), bins_gate
     (two nets, face-size gate), bins_split (vector head on all 147 inputs, pitch-bin head on the eye-net features + face size only).
     Front 256: bins / bins_both / bins_gate are taken from preds_g2.npz / preds_g2_both.npz (same models), bins_split is trained.
     Front r192: every device row's features come from rt3_r192.py (R192 points, eye net placed by R192's corners, head = mesh fit
     on R192 relief 0.9); rows where R192 found no face drop out of every line on that front. All four lines trained.
     Writes build_models/gaze/rt3/preds_glance_<front>.npz.
  glance [--fronts r192cf,...]   (--fronts: only those fronts, merged into the existing glance.json; the others kept as written)
     Hybrids (post hoc, camera frame): yaw of bins_both (or bins_gate), pitch of bins.
     Glance table: device rows of unseen cameras (SJTUgaze LOCO predictions) and of the eye-net-unseen subjects (CV predictions;
     LBW, MPIIFaceGaze, SJTUgaze, Columbia validation subjects). The device's no-label baseline first: per driver and camera the
     median yaw and pitch removed from prediction and from label. Classes by the TRUE offset t = (yaw, pitch) offset: negatives
     |t| < 5 deg; positives |t| > 15 (and > 25) deg, split by direction: down (pitch offset < -|yaw offset|), up (pitch offset >
     |yaw offset|), sideways (the rest). Score = the predicted offset's component along the direction (down: -pitch, up: +pitch,
     sideways: sign(true yaw offset) x yaw for positives, |yaw| for negatives, i.e. a two-sided side detector). Thresholds 10 / 15 / 25
     deg (10 added: the sets hold few vertical offsets beyond 15 deg). A third block: every set's leave-one-dataset-out predictions
     (MPIIFaceGaze and SJTUgaze device rows, MobilePoG / Gaze4HRI / RGBDGaze float rows; unseen datasets). AUC (Mann-Whitney)
     and the detection rate at a 1 % false rate (threshold = the 99th percentile of the negatives' scores); 90 % bootstrap CI
     over drivers (500 draws, design choice). Error on the positive (> 15 deg) rows alone: angle between the predicted and the
     true offset, mean over drivers.
     V9 and shipped exist on 256 points only (their per-fold fits were made on the 256 mesh); on R192 they are not given.
     Writes tools/models/gaze/results/rt3/glance.json.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

from tools.gaze_eval import geometry as G
from tools.gaze_eval import load_protocol
from tools.gaze_eval.a1_ceiling import ray_rotation
from tools.gaze_eval.arms import data as D
from tools.gaze_eval.arms import rt3_g1 as G1
from tools.gaze_eval.arms import rt3_g1b as B
from tools.gaze_eval.arms import rt3_g2 as G2
from tools.gaze_eval.arms.run import folds

R192F = D.WT / "build_models/gaze/rt3/feats_r192.npz"
R192CF = D.WT / "build_models/gaze/rt3/feats_r192_cf.npz"     # cross-fitted eye-net points on R192 crops (rt3_r192cf)
OUT = D.WT / "tools/models/gaze/results/rt3/glance.json"
TAB = D.WT / "tools/models/gaze/results/rt3/glance_lines.json"
KEYS = ("cv", "loco", "lodo", "lbw_held_out")


def preds_path(front):
    return D.WT / f"build_models/gaze/rt3/preds_glance_{front}.npz"


class Split(torch.nn.Module):
    """Vector head on every input (147); pitch-bin head on the eye-net features (first 73) plus face size (last)."""
    def __init__(self, nb):
        super().__init__()
        self.vec = G2.EyeNet(147, 32, 0)
        self.pit = G2.EyeNet(74, 32, nb)

    def forward(self, x):
        v = self.vec(x)[:, :3]
        q = self.pit(torch.cat([x[:, :73], x[:, -1:]], 1))[:, 3:]
        return torch.cat([v, q], 1)


def train_split(X, Y, w, V, dev):
    torch.manual_seed(G1.SEED)
    nb = len(G2.CENTERS)
    Xt = torch.as_tensor(X, dtype=torch.float32, device=dev)
    Yt = torch.as_tensor(Y, dtype=torch.float32, device=dev)
    Vt = torch.as_tensor(V, dtype=torch.float32, device=dev)
    p = torch.as_tensor(w / w.sum(), dtype=torch.float32, device=dev)
    ctr = torch.as_tensor(G2.CENTERS, dtype=torch.float32, device=dev)
    m = Split(nb).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=2500, pct_start=0.05)
    g = torch.Generator(device=dev).manual_seed(G1.SEED)
    _, pt = G2.yaw_pitch_t(Yt)
    bins = torch.clamp(((pt - G2.BIN_LO) / G2.BIN_W).long(), 0, nb - 1)
    for _ in range(2500):
        j = torch.multinomial(p, 4096, replacement=True, generator=g)
        e, lp = G2.fwd(m, Xt[j], Vt[j], nb)
        loss = (1 - torch.nn.functional.cosine_similarity(e, Yt[j], dim=-1)).mean() + G2.W_CE * torch.nn.functional.nll_loss(lp, bins[j]) \
            + G2.W_MSE * (torch.deg2rad((lp.exp() * ctr).sum(-1) - pt[j]) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sch.step()
    m.eval()
    return m


def setup(front):
    p = load_protocol()
    blk_ = G1.load("eyenet")
    mesh = G1.load("mesh")["device"]
    t = G1.table(blk_)
    n = len(t["label"])
    nd = int((t["kind"] == 1).sum())
    for s in np.unique(t["set"]):
        assert not set(t["subject"][t["set"] == s].tolist()) & set(p["sets"][s]["subjects"]["sealed"])
    t["eyenet_unseen"] = np.zeros(n, bool)
    for s_ in G1.DEVSETS:
        t["eyenet_unseen"] |= (t["set"] == s_) & np.isin(t["subject"].astype(str), p["sets"][s_]["subjects"]["validation"])
    P = np.load(B.PREP, allow_pickle=False)
    Xe = np.concatenate([t["eng_fit"], t["raw_fit"]], 2).astype(np.float64)
    Xme = Xe.copy()
    Xme[:nd] = np.concatenate([mesh["eng_fit"], mesh["raw_fit"]], 2)
    lmd = P["lm_dev"]
    if front in ("r192", "r192cf"):
        r = np.load(R192F if front == "r192" else R192CF, allow_pickle=False)
        assert (r["row_index"] == t["row_index"][:nd]).all() and (r["subject"] == t["subject"][:nd]).all()
        bad = ~(r["ok"] & np.isfinite(r["en__eng_fit"]).all((1, 2)) & np.isfinite(r["mesh__eng_fit"]).all((1, 2)))
        Xe[:nd] = np.concatenate([r["en__eng_fit"], r["en__raw_fit"]], 2)
        Xme[:nd] = np.concatenate([r["mesh__eng_fit"], r["mesh__raw_fit"]], 2)
        Xe[:nd][bad] = np.nan
        t["vis_fit"] = t["vis_fit"].copy()
        t["vis_fit"][:nd] = r["en__vis_fit"]
        t["Hr_fit"] = t["Hr_fit"].copy()
        t["Hr_fit"][:nd] = r["en__Hr_fit"]
        t["ray_used"] = t["ray_used"].copy()
        t["ray_used"][:nd] = r["ray_used"]
        lmd = r["lm_r"]
    pd_ = lmd[:, [33, 263], :2].astype(np.float64) * [640.0, 480.0]
    pf_ = P["lm_fl"][:, [33, 263], :2].astype(np.float64) * np.stack([P["W_fl"], P["H_fl"]], 1)[:, None]
    size = np.log(np.concatenate([np.linalg.norm(pd_[:, 0] - pd_[:, 1], axis=-1), np.linalg.norm(pf_[:, 0] - pf_[:, 1], axis=-1)]))
    Xb = np.concatenate([Xe, Xme, np.repeat(size[:, None, None], 2, 1)], 2)
    return p, t, n, nd, Xe, Xb


def run(front, only=None, threads=12):
    torch.set_num_threads(threads)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    p, t, n, nd, Xe, Xb = setup(front)
    Vv = t["vis_fit"].astype(np.float64)
    ray, Hr = t["ray_used"], t["Hr_fit"]
    Y = np.einsum("nji,nj->ni", Hr, np.einsum("nij,nj->ni", ray_rotation(ray), t["label"]))
    ok = np.isfinite(Xb).all((1, 2)) & np.isfinite(Vv).all(1) & np.isfinite(Y).all(1)
    fl = folds(t)
    fl["lodo_lbw"] = (t["set"] != "lbw", t["set"] == "lbw")
    lines = ("bins_split",) if front == "256" else ("bins", "bins_both", "bins_gate") if front == "r192cf" else ("bins", "bins_both", "bins_gate", "bins_split")
    if only:
        lines = tuple(only)
    preds = {v: {k: np.full((n, 3), np.nan) for k in KEYS} for v in lines}
    for fname, (tr, te) in fl.items():
        kd = "cv" if fname.startswith("cv") else "lbw_held_out" if fname == "lodo_lbw" else fname.split("_")[0]
        trm = tr & ok
        w = G1.weights(t, trm)
        idx = np.flatnonzero(te & ok)
        for v in lines:
            X = Xe if v == "bins" else Xb
            k = X.shape[-1]
            mu, sd = X[trm].reshape(-1, k).mean(0), X[trm].reshape(-1, k).std(0) + 1e-9
            if v == "bins_split":
                m = train_split((X[trm] - mu) / sd, Y[trm], w[trm], Vv[trm], dev)
            else:
                m = G2.train((X[trm] - mu) / sd, Y[trm], w[trm], Vv[trm], True, dev=dev, gate=v == "bins_gate")
            e = G2.predict(m, (X[idx] - mu) / sd, Vv[idx], True, dev=dev)
            preds[v][kd][idx] = G1.to_cam(e, Hr[idx], ray[idx])
        print(front, fname, "done", flush=True)
    path = preds_path(front) if not only else preds_path(front).with_name(f"preds_glance_{front}_{'_'.join(only)}.npz")
    np.savez(path, **{f"{a}__{k}": v.astype(np.float32) for a, Pp in preds.items() for k, v in Pp.items()}, ok=ok)


# ------------------------------------------------------------------------------------------------ glance
def hybrid(g_yaw, g_pitch):
    y, _ = G.yaw_pitch_deg(g_yaw)
    _, pz = G.yaw_pitch_deg(g_pitch)
    out = G.vec_from_yaw_pitch(y, pz)
    out[~(np.isfinite(g_yaw).all(1) & np.isfinite(g_pitch).all(1))] = np.nan
    return out


def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    allv = np.concatenate([pos, neg])
    r = allv.argsort().argsort().astype(float) + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def glance_block(pred, lab, grp, drv, rng_seed=7):
    """Offsets after the per-group median, classes and scores; AUC / detection at 1 % false per direction and threshold."""
    m = np.isfinite(pred).all(1) & np.isfinite(lab).all(1)
    pred, lab, grp, drv = pred[m], lab[m], grp[m], drv[m]
    yp, pp = G.yaw_pitch_deg(pred)
    yl, pl = G.yaw_pitch_deg(lab)
    for u in np.unique(grp):
        k = grp == u
        yp[k] -= np.median(yp[k]); pp[k] -= np.median(pp[k])
        yl[k] -= np.median(yl[k]); pl[k] -= np.median(pl[k])
    mag = np.hypot(yl, pl)
    neg = mag < 5
    dirs = {"down": pl < -np.abs(yl), "up": pl > np.abs(yl)}
    dirs["sideways"] = ~dirs["down"] & ~dirs["up"]
    score = {"down": (-pp, -pp), "up": (pp, pp), "sideways": (np.sign(yl) * yp, np.abs(yp))}
    drivers = np.unique(drv)
    rng = np.random.default_rng(rng_seed)
    boots = [rng.choice(drivers, len(drivers), replace=True) for _ in range(500)]
    out = dict(rows=int(len(pred)), drivers=int(len(drivers)), negatives=int(neg.sum()))

    def metrics(sel_pos, sp, sn, sel_neg):
        a = auc(sp[sel_pos], sn[sel_neg])
        thr = np.quantile(sn[sel_neg], 0.99) if sel_neg.any() else np.nan
        det = float(np.mean(sp[sel_pos] > thr)) if sel_pos.any() else np.nan
        return a, det

    for th in (10, 15, 25):
        for d, dm in dirs.items():
            pos = (mag > th) & dm
            sp, sn = score[d]
            a, det = metrics(pos, sp, sn, neg)
            bs_a, bs_d = [], []
            for b in boots:
                cnt = {u: c for u, c in zip(*np.unique(b, return_counts=True))}
                wts = np.array([cnt.get(u, 0) for u in drv])
                idx = np.repeat(np.arange(len(drv)), wts)
                pi, ni = idx[pos[idx]], idx[neg[idx]]
                if len(pi) and len(ni):
                    bs_a.append(auc(sp[pi], sn[ni]))
                    thr = np.quantile(sn[ni], 0.99)
                    bs_d.append(float(np.mean(sp[pi] > thr)))
            out[f">{th}|{d}"] = dict(positives=int(pos.sum()), auc=a, auc_ci90=[float(np.nanpercentile(bs_a, 5)), float(np.nanpercentile(bs_a, 95))]
                                     if bs_a else None, det_at_1pct=det,
                                     det_ci90=[float(np.nanpercentile(bs_d, 5)), float(np.nanpercentile(bs_d, 95))] if bs_d else None)
    big = mag > 15
    if big.any():
        e = G.ang_err(G.vec_from_yaw_pitch(yp[big], pp[big]), G.vec_from_yaw_pitch(yl[big], pl[big]))
        out["offset_error_beyond15"] = float(np.mean([e[drv[big] == u].mean() for u in np.unique(drv[big])]))
        out["offset_error_beyond15_down"] = float(np.mean(e[dirs["down"][big]])) if dirs["down"][big].any() else None
    return out


def glance(only_fronts=None):
    """only_fronts: compute just these fronts and merge them into the existing glance.json (other fronts kept as written)."""
    p, t, n, nd, _, _ = setup("256")
    lab, sub, sets, cam, kind = t["label"], t["subject"].astype(str), t["set"].astype(str), t["camera"].astype(str), t["kind"]
    grp = np.array([f"{a}|{b}|{c}" for a, b, c in zip(sets, sub, cam)])
    drv = np.array([f"{a}|{b}" for a, b in zip(sets, sub)])
    g2 = np.load(G2.PREDS, allow_pickle=False)
    gb = np.load(G2.BOTH_PREDS, allow_pickle=False)
    lines = {"256": {}, "r192": {}, "r192cf": {}}
    L256 = {"bins": {k: g2[f"pereye_bins__{k}"] for k in KEYS}, "bins_both": {k: gb[f"pereye_bins_both__{k}"] for k in KEYS},
            "bins_gate": {k: gb[f"pereye_bins_gate__{k}"] for k in KEYS}, "V9": {k: g2[f"V9__{k}"] for k in KEYS},
            "shipped": {k: g2[f"shipped__{k}"] for k in KEYS}}
    if preds_path("256").exists():
        z = np.load(preds_path("256"), allow_pickle=False)
        L256["bins_split"] = {k: z[f"bins_split__{k}"] for k in KEYS}
    lines["256"] = L256
    for fr_ in ("r192", "r192cf"):
        d_ = preds_path(fr_).parent
        for fpath in sorted([d_ / f"preds_glance_{fr_}.npz"] + list(d_.glob(f"preds_glance_{fr_}_*.npz"))):
            if not fpath.exists():
                continue
            zr = np.load(fpath, allow_pickle=False)
            for a in ("bins", "bins_both", "bins_gate", "bins_split", "V9_R192"):
                if f"{a}__cv" in zr.files:
                    lines[fr_][a] = {k: zr[f"{a}__{k}"] for k in KEYS}
    for fr_ in ("r192", "r192cf"):      # V9-R192 has no Columbia device rows: its comparison on its own common rows
        if "V9_R192" in lines[fr_]:
            lines[f"{fr_}_v9ref"] = dict(lines[fr_])
            del lines[fr_]["V9_R192"]
    if only_fronts:
        lines = {f: L for f, L in lines.items() if f in only_fronts}
    for f in lines:
        L = lines[f]
        for a in list(L):
            L[a] = {k: v.astype(np.float64) for k, v in L[a].items()}
        if "bins_both" in L:
            L["hybrid_both"] = {k: hybrid(L["bins_both"][k], L["bins"][k]) for k in KEYS}
            L["hybrid_gate"] = {k: hybrid(L["bins_gate"][k], L["bins"][k]) for k in KEYS}
    # common rows per front: every line finite on CV (and r192 rows found)
    res = dict(what=__doc__.split("\n")[0], doc=__doc__, label="host device-path (device rows); host float (float-only sets in the line table)",
               fronts={})
    for f, L in lines.items():
        if not L:
            continue
        cm = np.ones(n, bool)
        for a, Pp in L.items():
            cm &= np.isfinite(Pp["cv"]).all(1)
        if f == "r192":   # same rows as 256 for the 256 references
            pass
        dv = cm & (kind == 1)
        sj = dv & (sets == "sjtugaze")
        un = dv & t["eyenet_unseen"]
        fr = dict(rows_common=int(cm.sum()), table=G1.report(L, t, cm), glance={})
        for a, Pp in L.items():
            lo = cm & np.isin(sets, D.LODO_SETS) & np.where(np.isin(sets, G1.FLOAT_ONLY), kind == 0, kind == 1)
            fr["glance"][a] = dict(loco_sjtugaze=glance_block(Pp["loco"][sj], lab[sj], grp[sj], drv[sj]),
                                   eyenet_unseen_cv=glance_block(Pp["cv"][un], lab[un], grp[un], drv[un]),
                                   lodo_all_sets=glance_block(Pp["lodo"][lo], lab[lo], grp[lo], drv[lo]))
            print(f, a, "glance done", flush=True)
        res["fronts"][f] = fr
    if only_fronts and OUT.exists():
        old = json.loads(OUT.read_text())
        old["fronts"].update(res["fronts"])
        res = old
    tmp = OUT.with_name(OUT.name + ".tmp")
    tmp.write_text(json.dumps(res, indent=1, default=float) + "\n")
    os.replace(tmp, OUT)
    for f, fr in res["fronts"].items():
        if only_fronts and f not in only_fronts:
            continue
        for a, r in fr["table"].items():
            gl = fr["glance"][a]["loco_sjtugaze"]
            print(f, a, {s: round(r["cv"][s]["subject_mean"], 2) for s in ("lbw", "mpiifacegaze", "sjtugaze")}, "loco",
                  round(r["loco_aggregate"], 2), round(r["loco_pooled_pitch"]["pitch_gain"], 2), "lodo", round(r["lodo_aggregate"], 2),
                  "| down>15 auc", round(gl[">15|down"]["auc"], 3), "det", round(gl[">15|down"]["det_at_1pct"], 3), "n", gl[">15|down"]["positives"])


if __name__ == "__main__":
    if sys.argv[1] == "run":
        only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None
        th = int(sys.argv[sys.argv.index("--threads") + 1]) if "--threads" in sys.argv else 12
        run(sys.argv[sys.argv.index("--front") + 1], only, th)
    else:
        glance(sys.argv[sys.argv.index("--fronts") + 1].split(",") if "--fronts" in sys.argv else None)
