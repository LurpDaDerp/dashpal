"""A1 ceiling check (ADDENDUM_2 A1): how far can landmarks alone go, on FLOAT MediaPipe landmarks, in-domain, subject-disjoint?

Ridge regression and a small MLP (2 x 256) on the 98-token x 4 features the shipped model uses (gdref.landmarks.landmarks_to_features,
already extracted by tools/models/gaze/gz_extract.py score into build_models/gaze/rows/score_<stem>.npz), optionally plus the float
MediaPipe head rotation expressed in the ray frame (9 numbers). Target: the gaze in the ray frame g_ray = Rn(ray) g_cam; prediction
converted to the camera frame with the same landmark ray (cside.ray_to_cam). Absolute error, no offsets.

Cross-validation, training-pool subjects only (protocol.json; no sealed subject is loaded: gdref.records refuses the sealed role):
  LBW: the 18 tune drivers, 6 folds of 3 drivers (sorted ids, default_rng(20261205).permutation, consecutive triples).
  MPIIFaceGaze: the 10 open subjects, leave-one-subject-out.
Hyperparameters: ridge lambda chosen by an inner grouped CV on the training drivers of each outer fold (grid 10^-3..10^4);
MLP fixed in advance (design choice, not tuned): 2 x 256 ReLU, Adam 1e-3, weight decay 1e-4, 40 epochs, batch 512, loss 1 - cos.
The shipped model (control_s0 float ONNX) is scored on the same rows from its stored predictions (results/preds/score_float).

Labels are the cache labels (gaze_cam): MPIIFaceGaze = unit(target3d - eye midpoint), the protocol's main label; LBW = the unit mean
of the per-eye directions (published convention; the protocol's eye-midpoint line of sight needs a raw re-parse, a second-order
difference). The LBW landmark ray uses the cache K fitted on all 28 drivers (the tune-only refit is not done yet).

Label: "host float" (float MediaPipe landmarks on dataset images; not the device path).

Usage: PYTHONPATH=$WT $WT/.venv/bin/python -B tools/gaze_eval/a1_ceiling.py
Writes tools/models/gaze/results/a1_ceiling.json and build_models/gaze/a1/preds_<set>.npz.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

WT = Path(__file__).resolve().parents[2]
GZ = WT / "tools/models/gaze"
sys.path.insert(0, str(GZ))
from gdref import records as R  # noqa: E402

from tools.gaze_eval import load_protocol  # noqa: E402

SEED = 20261205
ROWS = WT / "build_models/gaze/rows"
PREDS = GZ / "results/preds/score_float"
OUT_JSON = GZ / "results/a1_ceiling.json"
OUT_DIR = WT / "build_models/gaze/a1"
REC = Path("/home/lurpd/DevelopmentWSL2/gaze-deploy/cache/records")
SETS = {"lbw": "lbw__g2rec", "mpiifacegaze": "mpiifacegaze__g2rec"}
LAMBDAS = 10.0 ** np.arange(-3, 4.5, 0.5)
F = np.diag([1.0, -1.0, -1.0])


# ---------------------------------------------------------------- geometry
def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def ray_rotation(ray):
    a = unit(np.asarray(ray, np.float64))
    v = np.stack([a[..., 1], -a[..., 0], np.zeros_like(a[..., 0])], axis=-1)
    vx = np.zeros(a.shape[:-1] + (3, 3))
    vx[..., 0, 1], vx[..., 0, 2] = -v[..., 2], v[..., 1]
    vx[..., 1, 0], vx[..., 1, 2] = v[..., 2], -v[..., 0]
    vx[..., 2, 0], vx[..., 2, 1] = -v[..., 1], v[..., 0]
    return np.eye(3) + vx + vx @ vx / (1.0 + a[..., 2])[..., None, None]


def ang(a, b):
    a, b = unit(a), unit(b)
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), np.sum(a * b, -1)))


def yaw_pitch(g):
    g = unit(g)
    return np.degrees(np.arctan2(g[:, 0], -g[:, 2])), np.degrees(np.arcsin(np.clip(-g[:, 1], -1, 1)))


def from_yaw_pitch(yaw, pitch):
    y, p = np.radians(yaw), np.radians(pitch)
    return np.stack([np.cos(p) * np.sin(y), -np.sin(p), -np.cos(p) * np.cos(y)], -1)


def ortho(M):
    u, _, vt = np.linalg.svd(M)
    d = np.sign(np.linalg.det(u @ vt))
    u[..., :, 2] *= d[..., None]
    return u @ vt


# ---------------------------------------------------------------- data
def load(set_name, protocol):
    stem = SETS[set_name]
    r = np.load(ROWS / f"score_{stem}.npz")
    pred_rows = r["pred_rows"]
    subj = r["subject"][pred_rows]
    pool = set(protocol["sets"][set_name]["subjects"]["train_pool"])
    sealed = set(protocol["sets"][set_name]["subjects"]["sealed"])
    assert set(subj.tolist()) <= pool and not set(r["subject"].tolist()) & sealed, "rows outside the training pool"
    label = r["label"][pred_rows]
    ray = r["ray"]
    X = r["features"].reshape(len(pred_rows), -1).astype(np.float64)
    rec, _ = R.load_record(REC / f"{stem}.npz", ("matrix", "subject"))
    assert np.array_equal(rec["row_index"], r["row_index"]), "record and rows file disagree"
    M = rec["matrix"][pred_rows].astype(np.float64)[:, :3, :3]
    Rn = ray_rotation(ray)
    head_ray = Rn @ (F @ ortho(M) @ F)
    p = np.load(PREDS / f"{stem}.npz")
    shipped = p["g_cam"].astype(np.float64)
    ok = np.isfinite(label).all(1) & np.isfinite(X).all(1) & np.isfinite(head_ray).all((1, 2)) & np.isfinite(shipped).all(1)
    d = dict(X=X[ok], H=head_ray[ok].reshape(-1, 9), label=unit(label[ok]), ray=ray[ok], Rn=Rn[ok], subj=subj[ok], shipped=shipped[ok],
             row_index=r["row_index"][pred_rows][ok])
    d["y_ray"] = np.einsum("nij,nj->ni", d["Rn"], d["label"])
    info = dict(rows_file=f"build_models/gaze/rows/score_{stem}.npz", rows_labelled=int(len(r["subject"])), rows_with_landmarks=int(len(pred_rows)),
                rows_scored=int(ok.sum()), dropped_nonfinite=int((~ok).sum()))
    return d, info


def folds_for(set_name, subj):
    ids = sorted(set(subj.tolist()))
    if set_name == "lbw":
        perm = np.random.default_rng(SEED).permutation(ids).tolist()
        return [sorted(perm[i:i + 3]) for i in range(0, len(perm), 3)]
    return [[s] for s in ids]


# ---------------------------------------------------------------- models
def ridge_fit_multi(X, Y, lambdas):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    ym = Y.mean(0)
    A = Z.T @ Z
    b = Z.T @ (Y - ym)
    w, V = np.linalg.eigh(A)
    Vb = V.T @ b
    return [(mu, sd, ym, V @ (Vb / (w + lam * len(Z))[:, None])) for lam in lambdas]


def ridge_predict(model, X):
    mu, sd, ym, W = model
    return ((X - mu) / sd) @ W + ym


def ridge_cv(Xtr, Ytr, gtr, Xte):
    """Inner grouped CV (by subject) on the training subjects picks lambda; refit on all training rows."""
    ids = sorted(set(gtr.tolist()))
    k = min(len(ids), 6)
    inner = [ids[i::k] for i in range(k)]
    err = np.zeros(len(LAMBDAS))
    for grp in inner:
        te = np.isin(gtr, grp)
        for j, m in enumerate(ridge_fit_multi(Xtr[~te], Ytr[~te], LAMBDAS)):
            err[j] += ang(ridge_predict(m, Xtr[te]), Ytr[te]).sum()
    j = int(np.argmin(err))
    m = ridge_fit_multi(Xtr, Ytr, [LAMBDAS[j]])[0]
    return ridge_predict(m, Xte), float(LAMBDAS[j])


def mlp_fit_predict(Xtr, Ytr, Xte, seed):
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(8)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    xt = torch.tensor((Xtr - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(Ytr, dtype=torch.float32)
    net = torch.nn.Sequential(torch.nn.Linear(xt.shape[1], 256), torch.nn.ReLU(), torch.nn.Linear(256, 256), torch.nn.ReLU(),
                              torch.nn.Linear(256, 3))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    epochs, bs = 40, 512
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(len(xt), generator=g)
        for i in range(0, len(xt), bs):
            idx = perm[i:i + bs]
            p = torch.nn.functional.normalize(net(xt[idx]), dim=1)
            loss = (1 - (p * yt[idx]).sum(1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    with torch.no_grad():
        return net(torch.tensor((Xte - mu) / sd, dtype=torch.float32)).numpy().astype(np.float64)


# ---------------------------------------------------------------- metrics
def boot_ci(subj_means, seed=SEED, n=10000):
    rng = np.random.default_rng(seed)
    v = np.asarray(subj_means)
    s = v[rng.integers(0, len(v), size=(n, len(v)))].mean(1)
    return [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]


def summarise(pred_cam, d, train_pitch_mean):
    e = ang(pred_cam, d["label"])
    subs = sorted(set(d["subj"].tolist()))
    sm = {s: float(e[d["subj"] == s].mean()) for s in subs}
    py, pp = yaw_pitch(pred_cam)
    ly, lp = yaw_pitch(d["label"])
    gain = float(np.polyfit(lp, pp, 1)[0])
    r = float(np.corrcoef(lp, pp)[0, 1])
    e_pm = ang(from_yaw_pitch(py, train_pitch_mean), d["label"])
    sm_pm = [float(e_pm[d["subj"] == s].mean()) for s in subs]
    return dict(subject_mean=float(np.mean(list(sm.values()))), frame_mean=float(e.mean()), median=float(np.median(e)),
                p90=float(np.percentile(e, 90)), ci95_subject_bootstrap=boot_ci(list(sm.values())), per_subject=sm,
                yaw_bias=float(np.mean(py - ly)), pitch_bias=float(np.mean(pp - lp)), pitch_gain=gain, pitch_r=r,
                pitch_sd_pred=float(pp.std()), pitch_sd_label=float(lp.std()),
                subject_mean_with_pitch_set_to_training_mean=float(np.mean(sm_pm)), n_frames=int(len(e)), n_subjects=len(subs))


def run_set(set_name, protocol):
    t0 = time.time()
    d, info = load(set_name, protocol)
    folds = folds_for(set_name, d["subj"])
    n = len(d["label"])
    preds = {k: np.full((n, 3), np.nan) for k in ("ridge", "ridge_head", "mlp", "mlp_head", "constant")}
    lam = {"ridge": [], "ridge_head": []}
    tpm = np.full(n, np.nan)   # training-fold mean label pitch per test row (A6 check)
    XH = np.concatenate([d["X"], d["H"]], 1)
    for k, grp in enumerate(folds):
        te = np.isin(d["subj"], grp)
        tr = ~te
        _, lp = yaw_pitch(d["label"][tr])
        tpm[te] = lp.mean()
        for name, X in (("ridge", d["X"]), ("ridge_head", XH)):
            p, l = ridge_cv(X[tr], d["y_ray"][tr], d["subj"][tr], X[te])
            preds[name][te] = p
            lam[name].append(l)
        preds["mlp"][te] = mlp_fit_predict(d["X"][tr], d["y_ray"][tr], d["X"][te], SEED + k)
        preds["mlp_head"][te] = mlp_fit_predict(XH[tr], d["y_ray"][tr], XH[te], SEED + 100 + k)
        preds["constant"][te] = unit(d["y_ray"][tr].mean(0))   # constant gaze in the ray frame (reference)
        print(set_name, "fold", k, grp, f"{time.time() - t0:.0f}s", flush=True)
    out = dict(info, folds=folds, ridge_lambda=lam)
    cams = {}
    for name, p in preds.items():
        cam = np.einsum("nji,nj->ni", d["Rn"], unit(p))   # Rn^T g_ray
        cams[name] = cam
        out[name] = summarise(cam, d, tpm)
    out["shipped_control_s0_float"] = summarise(d["shipped"], d, tpm)
    out["seconds"] = round(time.time() - t0, 1)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_DIR / f"preds_{set_name}.npz", row_index=d["row_index"], subject=d["subj"], label=d["label"],
                        shipped=d["shipped"], **{k: v.astype(np.float32) for k, v in cams.items()})
    return out, sorted(set(d["subj"].tolist()))


def main():
    protocol = load_protocol()
    res = dict(what="A1 ceiling: landmark-only regressors on float MediaPipe landmarks, subject-grouped CV, absolute error (deg), no offsets",
               label="host float", protocol_commit_file="tools/gaze_eval/protocol.json", seed=SEED,
               mlp="2x256 ReLU, Adam 1e-3, wd 1e-4, 40 epochs, batch 512, cosine LR, loss 1-cos (fixed in advance)",
               ridge="standardised features, lambda by inner grouped CV on training subjects, grid 10^-3..10^4",
               inputs={"base": "98 tokens x 4 (gdref.landmarks_to_features), 392 values",
                       "head": "base + float MediaPipe head rotation in the ray frame Rn F ortho(M) F, 9 values"},
               target="g_ray = Rn(ray) g_cam; prediction converted with the landmark ray",
               cv={"lbw": "18 tune drivers, 6 folds of 3", "mpiifacegaze": "10 open subjects, leave-one-subject-out"},
               labels={"lbw": "cache gaze_cam = unit mean of per-eye directions (published convention); K fitted on all 28 drivers",
                       "mpiifacegaze": "unit(target3d - eye midpoint) (protocol main label)"},
               sets={}, subjects_used={})
    for s in SETS:
        res["sets"][s], res["subjects_used"][s] = run_set(s, protocol)
    OUT_JSON.write_text(json.dumps(res, indent=1) + "\n")
    for s, r in res["sets"].items():
        print(s, {k: round(r[k]["subject_mean"], 3) for k in ("ridge", "ridge_head", "mlp", "mlp_head", "constant", "shipped_control_s0_float")})


if __name__ == "__main__":
    main()
