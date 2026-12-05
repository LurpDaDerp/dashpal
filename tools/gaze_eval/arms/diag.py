"""Pooling diagnostic (orchestrator request after the first A3 table): why do MPIIFaceGaze (and LBW) lose accuracy when the sets
are pooled? Diagnosis only: nothing here is a shipping candidate and nothing here selects an arm.

1. Yaw / pitch split of the pooled arms' CV error on LBW and MPIIFaceGaze: signed bias (frame mean of prediction - truth) and
   spread (SD), plus the SD across subjects of the per-subject bias.
2. Ridge (arm b inputs, the same augmentation, CPU) under four training regimes, PROTOCOL 12.1 CV folds:
   pooled (the A3 setting), pooled + a per-dataset constant (one-hot of the set; DIAGNOSIS ONLY: the device cannot know the set),
   pooled without augmentation, and single-set (train on the scored set's own fold-k training subjects only), with and without
   augmentation.
3. Label convention check: for each set, a ridge trained on every OTHER set predicts it (leave-one-dataset-out); a set whose label
   origin, axis signs or mirroring differ from the rest shows a negative or near-zero yaw or pitch correlation, or a large bias.
Label: host float. Writes tools/models/gaze/results/a3/pooling_diag.json.
"""
from __future__ import annotations

import json

import numpy as np
import torch

from tools.gaze_eval import geometry as G
from tools.gaze_eval import load_protocol
from tools.gaze_eval import score as S
from tools.gaze_eval.arms import data as D
from tools.gaze_eval.arms import models as M

RES = D.WT / "tools/models/gaze/results/a3/pooling_diag.json"
SETS = D.TRAIN_SETS


def yp_split(pred, label, subject):
    py, pp = G.yaw_pitch_deg(pred)
    ly, lp = G.yaw_pitch_deg(label)
    out = {}
    for ax, e in (("yaw", py - ly), ("pitch", pp - lp)):
        subs = sorted(set(subject.tolist()))
        sb = [float(e[subject == s].mean()) for s in subs]
        out[ax] = dict(bias=float(e.mean()), spread_sd=float(e.std()), between_subject_bias_sd=float(np.std(sb)),
                       within_subject_sd=float(np.mean([e[subject == s].std() for s in subs])))
    out["subject_mean_error"] = S.error_block(G.ang_err(pred, label), subject)["subject_mean"]
    return out


def ridge_fit(pool, smp, n, onehot, augment, lam=1e-2):
    dev = pool.dev
    k = 402 + (len(SETS) if onehot else 0)
    XtX = torch.zeros(k, k, dtype=torch.float64)
    Xty = torch.zeros(k, 3, dtype=torch.float64)
    setid = torch.as_tensor(np.searchsorted(np.array(sorted(SETS)), pool.d["set"]))
    for i in range(0, n, 65536):
        x, H, y = smp.batch(min(65536, n - i), augment=augment)
        X = [x, torch.ones(len(x), 1, device=dev)]
        if onehot:
            X.append(torch.nn.functional.one_hot(setid[smp.last[0].cpu()], len(SETS)).float())
        X = torch.cat(X, 1).double()
        XtX += X.T @ X
        Xty += X.T @ y.double()
    reg = lam * XtX.diagonal().mean() * torch.eye(k, dtype=torch.float64)
    reg[401:, 401:] = 0
    return torch.linalg.solve(XtX + reg, Xty).float()


@torch.no_grad()
def ridge_predict(pool, W, idx, onehot):
    j = torch.as_tensor(idx)
    x = pool.inputs(pool.F[j], pool.H[j])
    X = [x, torch.ones(len(x), 1)]
    if onehot:
        setid = torch.as_tensor(np.searchsorted(np.array(sorted(SETS)), pool.d["set"][idx]))
        X.append(torch.nn.functional.one_hot(setid, len(SETS)).float())
    g = torch.nn.functional.normalize(torch.cat(X, 1) @ W, dim=-1)
    return (M.ray_rot_t(pool.ray[j]).transpose(1, 2) @ g[..., None])[..., 0].numpy().astype(np.float64)


def main():
    torch.set_num_threads(8)
    d, _ = D.load_pool()
    D.check_pool(d, load_protocol())
    pool = M.Pool(d, "cpu")
    lab = d["label"].astype(np.float64)
    out = dict(what=__doc__.split("\n")[0], label="host float", split={}, ridge_regimes={}, label_convention={})
    # 1. yaw / pitch split of the stored pooled CV predictions
    for nm in ("ridge_b", "fc_b128", "fc_c128"):
        pr = np.load(D.WT / f"build_models/gaze/arms/preds_{nm}.npz")["cv"].astype(np.float64)
        out["split"][nm] = {s: yp_split(pr[m], lab[m], d["subject"][m]) for s in ("lbw", "mpiifacegaze")
                            for m in [(d["set"] == s) & np.isfinite(pr).all(1)]}
    # 2. ridge regimes on CV folds
    regimes = {"pooled_aug": (False, True, False), "pooled_aug_set_constant": (True, True, False), "pooled_noaug": (False, False, False),
               "single_set_aug": (False, True, True), "single_set_noaug": (False, False, True)}
    for name, (onehot, aug, single) in regimes.items():
        pred = np.full((len(lab), 3), np.nan)
        for k in range(D.N_FOLDS):
            te = d["fold"] == k
            for s in (("lbw", "mpiifacegaze") if single else (None,)):
                tr = (d["fold"] != k) & ((d["set"] == s) if s else True)
                tst = te & ((d["set"] == s) if s else True)
                if not tst.any():
                    continue
                smp = M.Sampler(pool, tr, D.SEED, "cpu")
                W = ridge_fit(pool, smp, int(tr.sum()), onehot, aug)
                idx = np.flatnonzero(tst & np.isin(d["set"], ["lbw", "mpiifacegaze"]))
                pred[idx] = ridge_predict(pool, W, idx, onehot)
        out["ridge_regimes"][name] = {s: yp_split(pred[m], lab[m], d["subject"][m]) for s in ("lbw", "mpiifacegaze")
                                      for m in [(d["set"] == s) & np.isfinite(pred).all(1)]}
        print(name, {s: round(v["subject_mean_error"], 3) for s, v in out["ridge_regimes"][name].items()}, flush=True)
    # 3. label convention: leave-one-dataset-out ridge for every set
    for s in SETS:
        tr = d["set"] != s
        smp = M.Sampler(pool, tr, D.SEED, "cpu")
        W = ridge_fit(pool, smp, int(tr.sum()), False, True)
        idx = np.flatnonzero(d["set"] == s)
        g = ridge_predict(pool, W, idx, False)
        py, pp = G.yaw_pitch_deg(g)
        ly, lp = G.yaw_pitch_deg(lab[idx])
        out["label_convention"][s] = dict(yaw_r=float(np.corrcoef(py, ly)[0, 1]), pitch_r=float(np.corrcoef(pp, lp)[0, 1]),
                                          yaw_gain=float(np.polyfit(ly, py, 1)[0]), pitch_gain=float(np.polyfit(lp, pp, 1)[0]),
                                          yaw_bias=float(np.mean(py - ly)), pitch_bias=float(np.mean(pp - lp)),
                                          label_yaw_mean=float(ly.mean()), label_pitch_mean=float(lp.mean()),
                                          label_yaw_sd=float(ly.std()), label_pitch_sd=float(lp.std()),
                                          subject_mean_error=S.error_block(G.ang_err(g, lab[idx]), d["subject"][idx])["subject_mean"])
        print("lodo", s, {k: round(v, 2) for k, v in out["label_convention"][s].items()}, flush=True)
    RES.write_text(json.dumps(out, indent=1) + "\n")


def ablate():
    """Which augmentation component costs pooled MPIIFaceGaze accuracy: pooled ridge CV with one component switched off at a time
    (and the sweep head residual dH switched off separately). Appends 'augmentation_ablation' to pooling_diag.json."""
    torch.set_num_threads(8)
    d, _ = D.load_pool()
    pool = M.Pool(d, "cpu")
    lab = d["label"].astype(np.float64)
    res = json.loads(RES.read_text())
    base = (M.ROT_SIGMA_DEG, M.FOCAL_JITTER, M.P_SCALE)
    variants = {"all_on": {}, "no_focal_jitter": dict(FOCAL_JITTER=0.0), "no_head_noise": dict(ROT_SIGMA_DEG=0.0),
                "no_face_size": dict(P_SCALE=0.0), "no_sweep_dH": dict(_no_dH=True)}
    out = {}
    for name, kw in variants.items():
        M.ROT_SIGMA_DEG, M.FOCAL_JITTER, M.P_SCALE = base
        for k, v in kw.items():
            if not k.startswith("_"):
                setattr(M, k, v)
        saved = None
        if kw.get("_no_dH"):
            saved = {L: v["dH"].clone() for L, v in pool.noise.items()}
            for v in pool.noise.values():
                v["dH"][:] = torch.eye(3)
        pred = np.full((len(lab), 3), np.nan)
        for k in range(D.N_FOLDS):
            tr, te = d["fold"] != k, d["fold"] == k
            smp = M.Sampler(pool, tr, D.SEED, "cpu")
            W = ridge_fit(pool, smp, int(tr.sum()), False, True)
            idx = np.flatnonzero(te & np.isin(d["set"], ["lbw", "mpiifacegaze"]))
            pred[idx] = ridge_predict(pool, W, idx, False)
        if saved:
            for L, v in pool.noise.items():
                v["dH"][:] = saved[L]
        out[name] = {s: yp_split(pred[m], lab[m], d["subject"][m]) for s in ("lbw", "mpiifacegaze")
                     for m in [(d["set"] == s) & np.isfinite(pred).all(1)]}
        print(name, {s: round(v["subject_mean_error"], 3) for s, v in out[name].items()}, flush=True)
    M.ROT_SIGMA_DEG, M.FOCAL_JITTER, M.P_SCALE = base
    res["augmentation_ablation"] = out
    RES.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    import sys
    ablate() if "ablate" in sys.argv else main()
