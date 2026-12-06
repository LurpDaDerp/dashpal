"""Run-through 3, G1b: the G1 per-eye and MLP models on the eye net's points (rt3_eyenet.py) with V9's two measured noise sources on
the device training rows, and with the learned head correction (G1.0 fix (d)), each alone and together. Same rows, folds and scoring
as rt3_g1.py (host device-path on device rows, host float on the float-only sets).

Noise (V9, PROTOCOL amendment 7 section 16, carried into this feature space; design choices marked):
  each device TRAINING row gets N_COPY = 2 extra copies (design choice; the original keeps its place, the device weight of the row is
  split evenly over the original and its copies, so set weights do not change). A copy, independently,
  (i)  with probability 0.5: one board-minus-twin residual (v9.board_residuals: face(board) - face(twin) of a random still of the
       200-still board run, face-normalised 98 tokens) added to the row's MESH landmarks in pixels (residual x the row's outer-corner
       distance), the rigid mesh fit (relief 0.9) redone, features recomputed with that head R and the training target re-expressed
       in that head frame. The eye net's points are not perturbed: the residual was measured on the mesh, and no eye-net board run
       exists, so for the eye-net line board noise reaches the model through the head pose only;
  (ii) with probability 0.5: one transplanted device-minus-float feature difference X(device row) - X(float landmarks of the same
       frame, rt3_feats 'pair' block) of a random row of ANOTHER subject of the same set, from the fold's training rows; rows with no
       donor get none.
Head correction (d) (g10_fix: ridge from base ray-frame yaw / pitch and the 36 non-eye tokens in the virtual camera to truth-minus-base
  yaw / pitch, lambda by inner subject CV), fitted per fold on the fold's SJTUgaze device training rows with head truth only (no gaze
  label is read for it); applied to every row (device and float, and the board copies) as the minimal rotation taking the fitted
  forward axis to the corrected one in the ray frame; features and targets recomputed with the corrected R. Folds without SJTUgaze
  training rows (leave-SJTUgaze-out) use no correction.
Stages:
  prep  landmarks of every row (device mesh, device eye-net substituted, float) and the board copies' head fits ->
        build_models/gaze/rt3/g1b_prep.npz (CPU)
  run   the variants (GPU, under gpu.lock) -> tools/models/gaze/results/rt3/g1b_table.json, build_models/gaze/rt3/preds_g1b.npz

    .venv/bin/python -B -m tools.gaze_eval.arms.rt3_g1b prep
    flock .../gpu.lock .venv/bin/python -B -m tools.gaze_eval.arms.rt3_g1b run
"""
from __future__ import annotations

import json
import sys

import numpy as np
import torch

from tools.gaze_eval import geometry as G
from tools.gaze_eval import load_protocol
from tools.gaze_eval import score as S
from tools.gaze_eval.a1_ceiling import ray_rotation
from tools.gaze_eval.arms import data as D
from tools.gaze_eval.arms import devcache as DC
from tools.gaze_eval.arms import g10_fix as FX
from tools.gaze_eval.arms import rt3_feats as F
from tools.gaze_eval.arms import rt3_g1 as G1
from tools.gaze_eval.arms.run import folds

PREP = D.WT / "build_models/gaze/rt3/g1b_prep.npz"
OUT = D.WT / "tools/models/gaze/results/rt3/g1b_table.json"
PREDS = D.WT / "build_models/gaze/rt3/preds_g1b.npz"
N_COPY = 2
P_BOARD, P_TRANS = 0.5, 0.5
NOISE_SEED = 20261207
CHUNK = 20000


# ------------------------------------------------------------------------------------------------ prep
def eyenet_lm(lm_mesh, pts):
    """The eye-net substituted landmarks exactly as rt3_eyenet.work (contour, iris centre, edges by the angle rule)."""
    sys.path.insert(0, str(D.WT / "tools" / "models" / "eye"))
    import build_data as BD
    from tools.gaze_eval.arms import rt3_eyenet as EN
    out = lm_mesh.copy()
    for k in range(len(lm_mesh)):
        dv = lm_mesh[k, :, :2].astype(np.float64) * [640.0, 480.0] - 0.5
        for side, e in EN.SIDES:
            cc, ex, w = BD.eye_frame(dv, side)
            mirror = side == "R"
            fp = pts[k, e].astype(np.float64)
            cont = BD.EYE_R if side == "R" else BD.EYE_L
            iris = F.EYES[e]["iris"]
            new = np.empty((21, 2))
            new[:17] = fp[:17]
            mo = EN.edge_order(BD.to_crop_units(dv[iris], cc, ex, w, mirror))
            for q in range(4):
                new[17 + mo[q]] = fp[17 + q]
            ids = list(cont) + list(iris)
            out[k, ids, 0] = (new[:, 0] + 0.5) / 640.0
            out[k, ids, 1] = (new[:, 1] + 0.5) / 480.0
    return out


def prep():
    from tools.gaze_eval.arms import rt3_eyenet as EN
    from tools.gaze_eval.arms.v9 import board_residuals
    p = load_protocol()
    z = np.load(F.OUT, allow_pickle=False)
    en = np.load(G1.EYENET, allow_pickle=False)
    lm, K = [], []
    for s, sub, _ in DC.plan(p):
        c = np.load(DC.path(s, sub), allow_pickle=False)
        i = EN.valid_rows(c)
        lm.append(c["lm"][i].astype(np.float32))
        K.append(c["lens"][i][:, :4].astype(np.float64))
    lm, K = np.concatenate(lm), np.concatenate(K)
    assert len(lm) == len(z["device__row_index"])
    lm_en = eyenet_lm(lm, en["pts_px"]).astype(np.float32)
    # check: features of the reconstruction equal the cached eye-net features
    g = np.flatnonzero(en["ok"])[:300]
    e_chk, _, _, _ = F.features(lm_en[g].astype(np.float64), np.full(len(g), 640.0), np.full(len(g), 480.0), K[g],
                                z["device__ray_used"][g], z["device__Rfit"][g])
    print("eye-net reconstruction max |diff|", float(np.nanmax(np.abs(e_chk - en["device__eng_fit"][g]))), flush=True)
    fl = F.float_rows(p)
    assert (fl["row_index"] == z["float__row_index"]).all() and (fl["subject"] == z["float__subject"]).all()
    # board copies: residual on the mesh's 98 tokens (pixels), rigid fit redone
    res = board_residuals()
    rng = np.random.default_rng(NOISE_SEED)
    n = len(lm)
    px = lm[:, :, :2].astype(np.float64) * [640.0, 480.0]
    iod = np.linalg.norm(px[:, 33] - px[:, 263], axis=-1)
    Rb = np.full((N_COPY, n, 3, 3), np.nan)
    pick = rng.integers(len(res), size=(N_COPY, n))
    ray = z["device__ray_used"]
    for c_ in range(N_COPY):
        lmb = lm.astype(np.float64).copy()
        lmb[:, D.TOK, 0] += res[pick[c_], :, 0] * iod[:, None] / 640.0
        lmb[:, D.TOK, 1] += res[pick[c_], :, 1] * iod[:, None] / 480.0
        Kfit = K - np.array([0, 0, 0.5, 0.5])
        Rb[c_] = F.fits(lmb, np.full(n, 640.0), np.full(n, 480.0), Kfit, ray)
        print("board copy", c_, "fits finite", int(np.isfinite(Rb[c_]).all((1, 2)).sum()), flush=True)
    np.savez(PREP, lm_dev=lm, lm_en=lm_en, K_dev=K, lm_fl=fl["lm"].astype(np.float32), W_fl=fl["W"], H_fl=fl["H"], K_fl=fl["K"],
             Rb=Rb, board_pick=pick, n_board_stills=len(res))


# ------------------------------------------------------------------------------------------------ run helpers
def featurize(lm, W, H, K, ray, Rcam):
    n = len(lm)
    eng = np.full((n, 2, 15), np.nan, np.float32)
    raw = np.full((n, 2, 58), np.nan, np.float32)
    vis = np.full((n, 2), np.nan, np.float32)
    Hr = np.full((n, 3, 3), np.nan)
    ok = np.isfinite(Rcam).all((1, 2)) & np.isfinite(lm).all((1, 2)) & np.isfinite(ray).all(1)
    idx = np.flatnonzero(ok)
    for a in range(0, len(idx), CHUNK):
        j = idx[a:a + CHUNK]
        e, r, v, g = F.features(lm[j].astype(np.float64), W[j], H[j], K[j], ray[j], Rcam[j])
        eng[j], raw[j], vis[j], Hr[j] = e, r, v, g["Hr"]
    return eng, raw, vis, Hr


def rot_between(f, f2):
    """Minimal rotations taking unit f to unit f2 (n, 3) -> (n, 3, 3)."""
    v = np.cross(f, f2)
    c = (f * f2).sum(-1)
    vx = np.zeros((len(f), 3, 3))
    vx[:, 0, 1], vx[:, 0, 2], vx[:, 1, 0] = -v[:, 2], v[:, 1], v[:, 2]
    vx[:, 1, 2], vx[:, 2, 0], vx[:, 2, 1] = -v[:, 0], -v[:, 1], v[:, 0]
    return np.eye(3)[None] + vx + vx @ vx / (1 + c)[:, None, None]


def correct(R, ray, tok, model):
    """Apply the (d) correction to camera-frame head R: corrected ray-frame forward, minimal rotation in the ray frame."""
    base = FX.ray_angles(R, ray)
    ok = np.isfinite(base).all(1) & np.isfinite(tok).all(1)
    out = R.copy()
    d = dict(base=base[ok], tok=tok[ok])
    yp = FX.apply(model, d, np.ones(ok.sum(), bool))
    Rn = ray_rotation(ray[ok])
    f = np.einsum("nij,njk,k->ni", Rn, R[ok], np.array([0.0, 0.0, -1.0]))
    f2 = G.vec_from_yaw_pitch(yp[:, 0], yp[:, 1])
    Q = rot_between(f / np.linalg.norm(f, axis=-1, keepdims=True), f2 / np.linalg.norm(f2, axis=-1, keepdims=True))
    out[ok] = np.einsum("nji,njk,nkl,nlm->nim", Rn, Q, Rn, R[ok])          # Rn^T Q Rn R
    return out


def mesh_tokens(lm_mesh, W, H, Kcv, ray, chunk=CHUNK):
    """(d) tokens (n, 72): FX.virt_tokens of the mesh landmarks in pixels, in row chunks (row-independent; a single call over all
    478 points of every row holds several (n, 478, 3) float64 temporaries, about 4 GB at n = 106,791)."""
    n = len(lm_mesh)
    out = []
    for a in range(0, n, chunk):
        b = min(a + chunk, n)
        px = lm_mesh[a:b, :, :2].astype(np.float64) * np.stack([W[a:b], H[a:b]], 1)[:, None] - 0.5
        out.append(FX.virt_tokens(px, Kcv[a:b], ray[a:b]).reshape(b - a, -1))
        del px
    return np.concatenate(out)


def build_rows(t, nd, lm_all, W, H, K, ray, R):
    eng, raw, vis, Hr = featurize(lm_all, W, H, K, ray, R)
    return dict(eng=eng, raw=raw, vis=vis, Hr=Hr)


# ------------------------------------------------------------------------------------------------ run
def run():
    torch.set_num_threads(6)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    p = load_protocol()
    blk_ = G1.load("eyenet")
    t = G1.table(blk_)
    n = len(t["label"])
    nd = int((t["kind"] == 1).sum())
    for s in np.unique(t["set"]):
        assert not set(t["subject"][t["set"] == s].tolist()) & set(p["sets"][s]["subjects"]["sealed"])
    t["eyenet_unseen"] = np.zeros(n, bool)
    for s_ in G1.DEVSETS:
        t["eyenet_unseen"] |= (t["set"] == s_) & np.isin(t["subject"].astype(str), p["sets"][s_]["subjects"]["validation"])
    P = np.load(PREP, allow_pickle=False)
    lm_fl = P["lm_fl"]                                                  # read once (each P[...] access re-reads the array)
    lm_all = np.concatenate([P["lm_en"], lm_fl])
    lm_mesh = np.concatenate([P["lm_dev"], lm_fl])                      # tokens for (d): mesh on device rows, float landmarks on float rows
    del lm_fl
    W = np.concatenate([np.full(nd, 640.0), P["W_fl"]])
    H = np.concatenate([np.full(nd, 480.0), P["H_fl"]])
    K = np.concatenate([P["K_dev"], P["K_fl"]])
    Kcv = K - np.array([0, 0, 0.5, 0.5])
    ray = t["ray_used"]
    R0 = np.einsum("nji,njk->nik", ray_rotation(ray), t["Hr_fit"])     # camera-frame fit R (Rn^T Hr)
    R0[~np.isfinite(t["Hr_fit"]).all((1, 2))] = np.nan
    Rb = P["Rb"]                                                        # (N_COPY, nd, 3, 3)
    tok = mesh_tokens(lm_mesh, W, H, Kcv, ray)
    del lm_mesh                                                         # used only for the tokens
    # SJTUgaze head truth (convention as G1.0), ray-frame truth angles
    sj = (t["set"] == "sjtugaze") & (t["kind"] == 1) & np.isfinite(t["Rt"]).all((1, 2))
    C, conv = S.head_convention(t["Rt"][sj])
    truth = np.full((n, 2), np.nan)
    truth[sj] = FX.ray_angles(t["Rt"][sj] @ C, ray[sj])
    # transplant differences: eye-net device features minus float-landmark features of the same frame
    pair = blk_["pair"]
    dE = (t["eng_fit"][:nd] - pair["eng_fit"]).astype(np.float32)
    dR = (t["raw_fit"][:nd] - pair["raw_fit"]).astype(np.float32)
    dV = (t["vis_fit"][:nd] - pair["vis_fit"]).astype(np.float32)
    has_d = np.isfinite(dE).all((1, 2)) & np.isfinite(dR).all((1, 2)) & np.isfinite(dV).all(1)
    base = np.load(D.WT / "build_models/gaze/rt3/preds_g1_eyenet.npz", allow_pickle=False)
    common = base["common"]
    fl = folds(t)
    fl["lodo_lbw"] = (t["set"] != "lbw", t["set"] == "lbw")
    variants = (("aug", True, False), ("d", False, True), ("aug_d", True, True))
    arms = ("mlp", "pereye")
    preds = {f"{a}_{v}": {k: np.full((n, 3), np.nan) for k in ("cv", "loco", "lodo", "lbw_held_out")} for v, _, _ in variants for a in arms}
    info = dict(conv=conv, d_lambda={}, board_stills=int(P["n_board_stills"]), transplant_rows=int(has_d.sum()), d_rows={})
    feat0 = build_rows(t, nd, lm_all, W, H, K, ray, R0)
    featb0 = [featurize(lm_all[:nd], W[:nd], H[:nd], K[:nd], ray[:nd], Rb[c]) for c in range(N_COPY)]
    for fname, (tr, te) in fl.items():
        kd = "cv" if fname.startswith("cv") else "lbw_held_out" if fname == "lodo_lbw" else fname.split("_")[0]
        mfit = tr & sj & np.isfinite(truth).all(1) & np.isfinite(tok).all(1)
        model = None
        if mfit.sum() > 500:
            dd = dict(base=FX.ray_angles(R0, ray), tok=tok, truth=truth, sub=np.array([f"{a}:{b}" for a, b in zip(t["set"], t["subject"])]))
            okb = np.isfinite(dd["base"]).all(1)
            model = FX.fit({k: v[okb] for k, v in dd.items()}, mfit[okb])
            info["d_lambda"][fname] = model.get("lam")
        info["d_rows"][fname] = int(mfit.sum())
        if model is not None:
            Rc = correct(R0, ray, tok, model)
            featc = build_rows(t, nd, lm_all, W, H, K, ray, Rc)
            featbc = [featurize(lm_all[:nd], W[:nd], H[:nd], K[:nd], ray[:nd], correct(Rb[c], ray[:nd], tok[:nd], model)) for c in range(N_COPY)]
        else:
            featc, featbc = feat0, featb0
        for v, use_aug, use_d in variants:
            fe, fb = (featc, featbc) if use_d else (feat0, featb0)
            Y = np.einsum("nji,nj->ni", fe["Hr"], np.einsum("nij,nj->ni", ray_rotation(ray), t["label"]))
            ok = np.isfinite(fe["eng"]).all((1, 2)) & np.isfinite(fe["raw"]).all((1, 2)) & np.isfinite(fe["vis"]).all(1) & np.isfinite(Y).all(1)
            trm = tr & ok
            w = G1.weights(t, trm)
            Xm = np.concatenate([fe["eng"].reshape(n, -1), fe["raw"].reshape(n, -1)], 1).astype(np.float64)
            Xp = np.concatenate([fe["eng"], fe["raw"]], 2).astype(np.float64)
            Vv = fe["vis"].astype(np.float64)
            idx_tr = np.flatnonzero(trm)
            Xp_tr, V_tr, Y_tr, w_tr = Xp[idx_tr], Vv[idx_tr], Y[idx_tr], w[idx_tr]
            if use_aug:
                rng = np.random.default_rng([NOISE_SEED, len(fname), sum(map(ord, fname)), sum(map(ord, v))])
                dv_tr = idx_tr[idx_tr < nd]
                w_tr = w_tr.copy()
                w_tr[idx_tr < nd] /= (1 + N_COPY)
                # donor buckets per set: training device rows with a transplant difference
                donors = {s: np.flatnonzero(trm[:nd] & has_d & (t["set"][:nd] == s)) for s in G1.DEVSETS}
                Xa, Va, Ya, wa = [], [], [], []
                for c_ in range(N_COPY):
                    use_b = rng.random(len(dv_tr)) < P_BOARD
                    use_t = rng.random(len(dv_tr)) < P_TRANS
                    eng_b, raw_b, vis_b, Hr_b = fb[c_]
                    good_b = use_b & np.isfinite(eng_b[dv_tr]).all((1, 2)) & np.isfinite(Hr_b[dv_tr]).all((1, 2))
                    X_ = Xp[dv_tr].copy()
                    V_ = Vv[dv_tr].copy()
                    Hc = fe["Hr"][dv_tr].copy()
                    X_[good_b] = np.concatenate([eng_b, raw_b], 2)[dv_tr[good_b]]
                    V_[good_b] = vis_b[dv_tr[good_b]]
                    Hc[good_b] = Hr_b[dv_tr[good_b]]
                    for s in G1.DEVSETS:
                        m_s = np.flatnonzero(use_t & (t["set"][dv_tr] == s))
                        pool = donors[s]
                        if not len(m_s) or not len(pool):
                            continue
                        dj = pool[rng.integers(len(pool), size=len(m_s))]
                        same = t["subject"][dj] == t["subject"][dv_tr[m_s]]
                        for _ in range(20):                       # another subject only
                            if not same.any():
                                break
                            dj[same] = pool[rng.integers(len(pool), size=int(same.sum()))]
                            same = t["subject"][dj] == t["subject"][dv_tr[m_s]]
                        keep = ~same
                        mm, dk = m_s[keep], dj[keep]
                        X_[mm] += np.concatenate([dE[dk], dR[dk]], 2)
                        V_[mm] += dV[dk]
                    Y_ = np.einsum("nji,nj->ni", Hc, np.einsum("nij,nj->ni", ray_rotation(ray[dv_tr]), t["label"][dv_tr]))
                    Xa.append(X_); Va.append(V_); Ya.append(Y_); wa.append(w[dv_tr] / (1 + N_COPY))
                Xp_tr = np.concatenate([Xp_tr] + Xa)
                V_tr = np.concatenate([V_tr] + Va)
                Y_tr = np.concatenate([Y_tr] + Ya)
                w_tr = np.concatenate([w_tr] + wa)
            Xm_tr = np.concatenate([Xp_tr[:, :, :15].reshape(len(Xp_tr), -1), Xp_tr[:, :, 15:].reshape(len(Xp_tr), -1)], 1)
            assert np.allclose(Xm_tr[:5], Xm[idx_tr[:5]], equal_nan=True)
            idx = np.flatnonzero(te & ok)
            mu, sd = Xm_tr.mean(0), Xm_tr.std(0) + 1e-9
            m1 = G1.train_mlp((Xm_tr - mu) / sd, Y_tr, w_tr, "full", dev=dev)
            e = G1.pred_mlp(m1, (Xm[idx] - mu) / sd, "full", None, dev=dev)
            preds[f"mlp_{v}"][kd][idx] = G1.to_cam(e, fe["Hr"][idx], ray[idx])
            mup, sdp = Xp_tr.reshape(-1, 73).mean(0), Xp_tr.reshape(-1, 73).std(0) + 1e-9
            m2 = G1.train_mlp((Xp_tr - mup) / sdp, Y_tr, w_tr, "pereye", Vtr=V_tr, dev=dev)
            e = G1.pred_mlp(m2, (Xp[idx] - mup) / sdp, "pereye", Vv[idx], dev=dev)
            preds[f"pereye_{v}"][kd][idx] = G1.to_cam(e, fe["Hr"][idx], ray[idx])
        print(fname, "done", flush=True)
    for a in ("mlp", "pereye", "V9", "shipped"):
        preds[a if a in ("V9", "shipped") else f"{a}_base"] = {k: base[f"{a}__{k}"].astype(np.float64) for k in ("cv", "loco", "lodo", "lbw_held_out")}
    cm = common.copy()
    for a, Pp in preds.items():
        cm &= np.isfinite(Pp["cv"]).all(1)
    res = dict(what=__doc__.split("\n")[0], doc=__doc__, labels=dict(device="host device-path", float="host float"),
               rows=dict(common=int(cm.sum()), g1_common=int(common.sum())), info=info, table=G1.report(preds, t, cm))
    OUT.write_text(json.dumps(res, indent=1, default=float) + "\n")
    np.savez(PREDS, **{f"{a}__{k}": v.astype(np.float32) for a, Pp in preds.items() for k, v in Pp.items()}, common=cm)
    for a, r in res["table"].items():
        print(a, {s: round(r["cv"][s]["subject_mean"], 2) for s in ("lbw", "mpiifacegaze", "sjtugaze", "columbia")},
              "loco", round(r["loco_aggregate"], 2), round(r["loco_pooled_pitch"]["pitch_gain"], 2), "lodo", round(r["lodo_aggregate"], 2),
              "lbwheld", round(r["lbw_held_out"]["subject_mean"], 2), flush=True)


if __name__ == "__main__":
    {"prep": prep, "run": run}[sys.argv[1]]()
