"""Run-through 3, G2: vertical-shrinkage remedies on the per-eye single-stream model with the eye net's points (rt3_g1b.py rows,
features, folds and scoring; host device-path on device rows, host float on the float-only sets).

Stages:
  response  the measured vertical (and horizontal) response of the eye features against the device landmark noise, numbers only:
            per set, within-subject slope of each feature on the eye-in-head target angle (feature units = eye widths per degree)
            on the float landmarks of the device frames (pair block, the response without device noise), and the SD of the
            device-minus-float difference of the same feature on the same frames (the device noise); noise / slope = the noise
            in degrees of eye rotation. For the mesh's points and the eye net's points. Also the synthesis table's fitted
            iris / lid response (gaze-deploy cache/gaze2_ref/response_constants.json, 48 Columbia meshes) where it exists.
  prep      the focal sweep's refits: rigid fit and ray with fx, fy x {0.8, 0.9, 1.1, 1.2} (principal point kept) on the device rows
            -> build_models/gaze/rt3/g2_focal.npz (CPU)
  run       per-eye lines (GPU):
            base     per-eye on eye-net points (with G1b noise when --aug, as rt3_g1b 'aug'); the reference;
            lds      inverse-density pitch weights (label distribution smoothing, Yang et al. 2021): per set, density of the
                     eye-in-head target pitch in 1 deg bins smoothed by a Gaussian of SD 2 deg, weight 1 / density normalised to
                     mean 1 within the set and clipped to [0.2, 5] (design choices), set totals unchanged;
            bins     L2CS-style pitch head (Abdelrahman et al. 2022): each eye also outputs logits over eye-in-head pitch bins (3 deg,
                     -42 .. +42, design choice), visibility-weighted fusion of the log-probabilities as for the vectors; loss =
                     cosine + 0.05 CE (bin of the target pitch) + 0.5 MSE (expected pitch vs target, radians) (weights: design
                     choice, the MSE term at the cosine loss's small-angle scale); output = yaw of the fused vector, pitch = the
                     expected pitch;
            lds_bins both;
            post-hoc per-axis pitch gain (last step, LOCO only): for each held-out camera, pitch deviation from the mean scaled by
            1 / slope, slope = pitch gain of the CV predictions on the OTHER cameras' validation subjects (labels of the
            held-out camera never read); reported with its error effect;
            focal sweep: the CV fold models of 'base' re-run on device rows whose head fit, ray and features use fx, fy x f.
            Writes tools/models/gaze/results/rt3/g2_table.json, build_models/gaze/rt3/preds_g2.npz.

    .venv/bin/python -B -m tools.gaze_eval.arms.rt3_g2 response
    .venv/bin/python -B -m tools.gaze_eval.arms.rt3_g2 prep
    flock .../gpu.lock .venv/bin/python -B -m tools.gaze_eval.arms.rt3_g2 run [--aug]
"""
from __future__ import annotations

import json
import sys

import numpy as np
import torch

from tools.gaze_eval import geometry as G
from tools.gaze_eval import load_protocol
from tools.gaze_eval import score as S
from tools.gaze_eval.a1_ceiling import ray_rotation, unit
from tools.gaze_eval.arms import data as D
from tools.gaze_eval.arms import rt3_feats as F
from tools.gaze_eval.arms import rt3_g1 as G1
from tools.gaze_eval.arms import rt3_g1b as B
from tools.gaze_eval.arms.run import folds

OUT = D.WT / "tools/models/gaze/results/rt3/g2_table.json"
RESP = D.WT / "tools/models/gaze/results/rt3/g2_response.json"
FOCAL = D.WT / "build_models/gaze/rt3/g2_focal.npz"
PREDS = D.WT / "build_models/gaze/rt3/preds_g2.npz"
FACTORS = (0.8, 0.9, 1.1, 1.2)
BIN_W, BIN_LO, BIN_HI = 3.0, -42.0, 42.0
CENTERS = np.arange(BIN_LO + BIN_W / 2, BIN_HI, BIN_W)
W_CE, W_MSE = 0.05, 0.5
FEAT_NAMES = {"iris_plane_x": 0, "iris_plane_y": 1, "eyeball_x": 2, "eyeball_y": 3, "upper_lid_mean": slice(4, 9),
              "lower_lid_mean": slice(9, 14), "iris_ratio": 14}


def yaw_pitch_t(e):
    return torch.rad2deg(torch.atan2(e[:, 0], -e[:, 2])), torch.rad2deg(torch.asin(torch.clamp(-e[:, 1], -1, 1)))


# ------------------------------------------------------------------------------------------------ response
def response():
    blk = G1.load("mesh")
    with np.load(G1.EYENET, allow_pickle=False) as en:
        en_eng = en["device__eng_fit"]                                   # read once, not once per set and feature
    dv, pr = blk["device"], blk["pair"]
    # eye-in-head target angles in the FLOAT head frame (pair rows), the response's own frame
    y = np.einsum("nij,nj->ni", ray_rotation(pr["ray_used"]), dv["label"])
    e = np.einsum("nji,nj->ni", pr["Hr_fit"], y)
    yaw, pitch = G.yaw_pitch_deg(e)
    out = dict(label="host device-path (device features) and host float landmarks of the same device frames (pair); slopes in eye "
                     "widths per degree of eye-in-head rotation, within subject; noise = SD of device minus float on the same frames; "
                     "noise_deg = noise / |slope|", sets={})
    for s in G1.DEVSETS:
        m0 = (dv["set"] == s) & np.isfinite(pr["eng_fit"]).all((1, 2)) & np.isfinite(e).all(1)
        rs = {}
        for name, j in FEAT_NAMES.items():
            for ax, ang in ((("yaw", yaw),) if name.endswith("_x") else (("pitch", pitch),)):
                f_pair = pr["eng_fit"][:, :, j].mean(-1) if isinstance(j, slice) else pr["eng_fit"][:, :, j]
                pm_ = np.array([1.0, -1.0]) if name.endswith("_x") else np.array([1.0, 1.0])   # undo eye 1's x mirror
                f_pair = (f_pair * pm_).mean(1)
                line = {}
                for tag, dev_f in (("mesh", dv["eng_fit"]), ("eyenet", en_eng)):
                    fd = dev_f[:, :, j].mean(-1) if isinstance(j, slice) else dev_f[:, :, j]
                    fd = (fd * pm_).mean(1)
                    m = m0 & np.isfinite(fd)
                    sub = dv["subject"][m]
                    a, fp, dd = ang[m].copy(), f_pair[m].copy(), (fd - f_pair)[m]
                    for u in np.unique(sub):
                        k = sub == u
                        a[k] -= a[k].mean()
                        fp[k] -= fp[k].mean()
                        dd[k] -= dd[k].mean()
                    slope = float(np.polyfit(a, fp, 1)[0])
                    noise = float(np.std(dd))
                    line[tag] = dict(noise=round(noise, 5), noise_deg=round(noise / max(abs(slope), 1e-9), 2))
                    line["float_slope_per_deg"] = round(slope, 5)
                    line["target_sd_deg"] = round(float(np.std(a)), 2)
                rs[f"{name}|{ax}"] = line
        out["sets"][s] = rs
    from pathlib import Path
    tab = Path("/home/lurpd/DevelopmentWSL2/gaze-deploy/cache/gaze2_ref/response_constants.json")
    if tab.exists():
        T = json.loads(tab.read_text())
        toks = T.get("P1", {}).get("tokens", [])
        out["synthesis_table"] = dict(source=str(tab), units="eye widths per degree of eye pitch, +y down (gen/eyeresp.py)",
                                      tokens={t["name"]: t.get("y_sym", {}).get("value") for t in toks})
    RESP.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1)[:6000])


# ------------------------------------------------------------------------------------------------ prep (focal sweep)
def prep():
    P = np.load(B.PREP, allow_pickle=False)
    lm = P["lm_dev"].astype(np.float64)
    K = P["K_dev"]
    n = len(lm)
    out = {}
    for f in FACTORS:
        Kf = K.copy()
        Kf[:, :2] *= f
        mid = 0.5 * (lm[:, 33, :2] + lm[:, 263, :2]) * [640.0, 480.0]
        ray = unit(np.stack([(mid[:, 0] - Kf[:, 2]) / Kf[:, 0], (mid[:, 1] - Kf[:, 3]) / Kf[:, 1], np.ones(n)], 1))
        R = F.fits(lm, np.full(n, 640.0), np.full(n, 480.0), Kf - np.array([0, 0, 0.5, 0.5]), ray)
        out[f"K_{f}"], out[f"ray_{f}"], out[f"R_{f}"] = Kf, ray, R
        print("focal", f, int(np.isfinite(R).all((1, 2)).sum()), flush=True)
    np.savez(FOCAL, **out)


# ------------------------------------------------------------------------------------------------ models
class EyeNet(torch.nn.Module):
    def __init__(self, n_in, h, nb):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(n_in, h), torch.nn.ReLU(), torch.nn.Linear(h, h), torch.nn.ReLU(),
                                       torch.nn.Linear(h, 3 + nb))
        with torch.no_grad():
            self.net[-1].bias.zero_()
            self.net[-1].bias[2] = -1.0

    def forward(self, x):
        return self.net(x)


MIRROR = torch.tensor([-1.0, 1.0, 1.0])


def fwd(m, X, V, nb):
    o0, o1 = m(X[:, 0]), m(X[:, 1])
    e0 = torch.nn.functional.normalize(o0[:, :3], dim=-1)
    e1 = torch.nn.functional.normalize(o1[:, :3], dim=-1) * MIRROR.to(X.device)
    w = V ** 2
    e = torch.nn.functional.normalize(w[:, :1] * e0 + w[:, 1:] * e1, dim=-1)
    if not nb:
        return e, None
    wn = w / w.sum(1, keepdim=True)
    lp = wn[:, :1] * torch.log_softmax(o0[:, 3:], -1) + wn[:, 1:] * torch.log_softmax(o1[:, 3:], -1)
    return e, lp


class Gate(torch.nn.Module):
    """Two per-eye nets (eye-net features, mesh features) mixed by a learned gate on the face size: out = a net_en + (1 - a) net_mesh,
    a = sigmoid(k * size + b), size = the standardised log outer-corner distance in image px (last input)."""
    def __init__(self, n_each, h, nb):
        super().__init__()
        self.n = n_each
        self.en, self.me = EyeNet(n_each, h, nb), EyeNet(n_each, h, nb)
        self.gate = torch.nn.Linear(1, 1)

    def forward(self, x):
        a = torch.sigmoid(self.gate(x[:, -1:]))
        return a * self.en(x[:, :self.n]) + (1 - a) * self.me(x[:, self.n:2 * self.n])


def train(X, Y, w, V, nb, steps=2500, batch=4096, dev="cuda", gate=False, pmask=None):
    """pmask (optional, n): 1 = pitch label usable, 0 = pitch masked (yaw-only loss: cosine of the x-z projections; no pitch-bin
    terms for those rows). None = every row usable (the original loss, unchanged)."""
    torch.manual_seed(G1.SEED)
    PM = None if pmask is None else torch.as_tensor(pmask, dtype=torch.float32, device=dev)
    X = torch.as_tensor(X, dtype=torch.float32, device=dev)
    Y = torch.as_tensor(Y, dtype=torch.float32, device=dev)
    V = torch.as_tensor(V, dtype=torch.float32, device=dev)
    p = torch.as_tensor(w / w.sum(), dtype=torch.float32, device=dev)
    ctr = torch.as_tensor(CENTERS, dtype=torch.float32, device=dev)
    m = (Gate(73, 32, len(CENTERS) if nb else 0) if gate else EyeNet(X.shape[-1], 32, len(CENTERS) if nb else 0)).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps, pct_start=0.05)
    g = torch.Generator(device=dev).manual_seed(G1.SEED)
    _, pt_all = yaw_pitch_t(Y)
    bins_all = torch.clamp(((pt_all - BIN_LO) / BIN_W).long(), 0, len(CENTERS) - 1)
    for _ in range(steps):
        j = torch.multinomial(p, batch, replacement=True, generator=g)
        e, lp = fwd(m, X[j], V[j], nb)
        if PM is None:
            loss = (1 - torch.nn.functional.cosine_similarity(e, Y[j], dim=-1)).mean()
            if nb:
                ce = torch.nn.functional.nll_loss(lp, bins_all[j])
                pe = (lp.exp() * ctr).sum(-1)
                loss = loss + W_CE * ce + W_MSE * (torch.deg2rad(pe - pt_all[j]) ** 2).mean()
        else:
            pm = PM[j]
            full = 1 - torch.nn.functional.cosine_similarity(e, Y[j], dim=-1)
            xz = 1 - torch.nn.functional.cosine_similarity(e[:, [0, 2]], Y[j][:, [0, 2]], dim=-1)
            loss = (pm * full + (1 - pm) * xz).mean()
            if nb:
                ce = torch.nn.functional.nll_loss(lp, bins_all[j], reduction="none")
                pe = (lp.exp() * ctr).sum(-1)
                den = pm.sum().clamp(min=1.0)
                loss = loss + (W_CE * (pm * ce).sum() + W_MSE * (pm * torch.deg2rad(pe - pt_all[j]) ** 2).sum()) / den
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sch.step()
    m.eval()
    return m


@torch.no_grad()
def predict(m, X, V, nb, dev="cuda"):
    out = []
    for a in range(0, len(X), 65536):
        Xt = torch.as_tensor(X[a:a + 65536], dtype=torch.float32, device=dev)
        Vt = torch.as_tensor(V[a:a + 65536], dtype=torch.float32, device=dev)
        e, lp = fwd(m, Xt, Vt, nb)
        if nb:
            yw, _ = yaw_pitch_t(e)
            pe = (lp.exp() * torch.as_tensor(CENTERS, dtype=torch.float32, device=dev)).sum(-1)
            yr, pr = torch.deg2rad(yw), torch.deg2rad(pe)
            e = torch.stack([torch.cos(pr) * torch.sin(yr), -torch.sin(pr), -torch.cos(pr) * torch.cos(yr)], -1)
        out.append(e.cpu().numpy().astype(np.float64))
    return np.concatenate(out)


def lds_weights(w, pitch, sets, m):
    w = w.copy()
    for s in np.unique(sets[m]):
        k = m & (sets == s)
        tot = w[k].sum()
        edges = np.arange(-60, 61, 1.0)
        h, _ = np.histogram(np.clip(pitch[k], -59.9, 59.9), edges)
        x = np.arange(-6, 7)
        ker = np.exp(-0.5 * (x / 2.0) ** 2)
        dens = np.convolve(h.astype(float), ker / ker.sum(), mode="same")
        b = np.clip(np.digitize(np.clip(pitch[k], -59.9, 59.9), edges) - 1, 0, len(dens) - 1)
        q = 1.0 / np.maximum(dens[b], 1e-9)
        q = np.clip(q / q.mean(), 0.2, 5.0)
        w[k] = w[k] * q
        w[k] *= tot / w[k].sum()
    return w


# ------------------------------------------------------------------------------------------------ run
def run():
    aug = "--aug" in sys.argv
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
    P = np.load(B.PREP, allow_pickle=False)
    lm_dev = P["lm_en"] if aug or FOCAL.exists() else None          # device rows' landmarks (only these are featurized here)
    W = np.concatenate([np.full(nd, 640.0), P["W_fl"]])
    H = np.concatenate([np.full(nd, 480.0), P["H_fl"]])
    K = np.concatenate([P["K_dev"], P["K_fl"]])
    ray = t["ray_used"]
    Xp = np.concatenate([t["eng_fit"], t["raw_fit"]], 2).astype(np.float64)
    Vv = t["vis_fit"].astype(np.float64)
    Hr = t["Hr_fit"]
    Y = np.einsum("nji,nj->ni", Hr, np.einsum("nij,nj->ni", ray_rotation(ray), t["label"]))
    ok = np.isfinite(Xp).all((1, 2)) & np.isfinite(Vv).all(1) & np.isfinite(Y).all(1)
    _, pitch_t = G.yaw_pitch_deg(np.where(np.isfinite(Y), Y, [[0, 0, -1.0]]))
    if aug:
        pair = blk_["pair"]
        dE = np.concatenate([t["eng_fit"][:nd] - pair["eng_fit"], t["raw_fit"][:nd] - pair["raw_fit"]], 2).astype(np.float32)
        dV = (t["vis_fit"][:nd] - pair["vis_fit"]).astype(np.float32)
        has_d = np.isfinite(dE).all((1, 2)) & np.isfinite(dV).all(1)
        Rb = P["Rb"]
        fb = [B.featurize(lm_dev, W[:nd], H[:nd], K[:nd], ray[:nd], Rb[c]) for c in range(B.N_COPY)]
        del Rb
    Fz = np.load(FOCAL, allow_pickle=False) if FOCAL.exists() else None
    focal = {}
    if Fz is not None:
        for f in FACTORS:
            e_, r_, v_, h_ = B.featurize(lm_dev, W[:nd], H[:nd], Fz[f"K_{f}"], Fz[f"ray_{f}"], Fz[f"R_{f}"])
            focal[f] = (np.concatenate([e_, r_], 2).astype(np.float64), v_.astype(np.float64), h_, Fz[f"ray_{f}"])
    base = np.load(D.WT / "build_models/gaze/rt3/preds_g1_eyenet.npz", allow_pickle=False)
    fl = folds(t)
    fl["lodo_lbw"] = (t["set"] != "lbw", t["set"] == "lbw")
    lines = (("base", False, False), ("lds", True, False), ("bins", False, True), ("lds_bins", True, True))
    preds = {f"pereye_{v}": {k: np.full((n, 3), np.nan) for k in ("cv", "loco", "lodo", "lbw_held_out")} for v, _, _ in lines}
    fpred = {f: np.full((nd, 3), np.nan) for f in FACTORS}
    for fname, (tr, te) in fl.items():
        kd = "cv" if fname.startswith("cv") else "lbw_held_out" if fname == "lodo_lbw" else fname.split("_")[0]
        trm = tr & ok
        w = G1.weights(t, trm)
        idx_tr = np.flatnonzero(trm)
        X_tr, V_tr, Y_tr, w_tr, pt_tr = Xp[idx_tr], Vv[idx_tr], Y[idx_tr], w[idx_tr], pitch_t[idx_tr]
        set_tr = t["set"][idx_tr]
        if aug:
            rng = np.random.default_rng([B.NOISE_SEED, sum(map(ord, fname))])
            dv_tr = idx_tr[idx_tr < nd]
            w_tr = w_tr.copy()
            w_tr[idx_tr < nd] /= (1 + B.N_COPY)
            donors = {s: np.flatnonzero(trm[:nd] & has_d & (t["set"][:nd] == s)) for s in G1.DEVSETS}
            parts = []
            for c_ in range(B.N_COPY):
                use_b = rng.random(len(dv_tr)) < B.P_BOARD
                use_t = rng.random(len(dv_tr)) < B.P_TRANS
                eb, rb, vb, hb = fb[c_]
                gb = use_b & np.isfinite(eb[dv_tr]).all((1, 2)) & np.isfinite(hb[dv_tr]).all((1, 2))
                X_, V_, Hc = Xp[dv_tr].copy(), Vv[dv_tr].copy(), Hr[dv_tr].copy()
                X_[gb] = np.concatenate([eb, rb], 2)[dv_tr[gb]]
                V_[gb], Hc[gb] = vb[dv_tr[gb]], hb[dv_tr[gb]]
                for s in G1.DEVSETS:
                    ms = np.flatnonzero(use_t & (t["set"][dv_tr] == s))
                    pool = donors[s]
                    if not len(ms) or not len(pool):
                        continue
                    dj = pool[rng.integers(len(pool), size=len(ms))]
                    same = t["subject"][dj] == t["subject"][dv_tr[ms]]
                    for _ in range(20):
                        if not same.any():
                            break
                        dj[same] = pool[rng.integers(len(pool), size=int(same.sum()))]
                        same = t["subject"][dj] == t["subject"][dv_tr[ms]]
                    X_[ms[~same]] += dE[dj[~same]]
                    V_[ms[~same]] += dV[dj[~same]]
                Y_ = np.einsum("nji,nj->ni", Hc, np.einsum("nij,nj->ni", ray_rotation(ray[dv_tr]), t["label"][dv_tr]))
                parts.append((X_, V_, Y_, w[dv_tr] / (1 + B.N_COPY), G.yaw_pitch_deg(Y_)[1], t["set"][dv_tr]))
            X_tr = np.concatenate([X_tr] + [q[0] for q in parts])
            V_tr = np.concatenate([V_tr] + [q[1] for q in parts])
            Y_tr = np.concatenate([Y_tr] + [q[2] for q in parts])
            w_tr = np.concatenate([w_tr] + [q[3] for q in parts])
            pt_tr = np.concatenate([pt_tr] + [q[4] for q in parts])
            set_tr = np.concatenate([set_tr] + [q[5] for q in parts])
        mu, sd = X_tr.reshape(-1, 73).mean(0), X_tr.reshape(-1, 73).std(0) + 1e-9
        idx = np.flatnonzero(te & ok)
        for v, use_lds, nb in lines:
            ww = lds_weights(w_tr, pt_tr, set_tr, np.ones(len(w_tr), bool)) if use_lds else w_tr
            m = train((X_tr - mu) / sd, Y_tr, ww, V_tr, nb, dev=dev)
            e = predict(m, (Xp[idx] - mu) / sd, Vv[idx], nb, dev=dev)
            preds[f"pereye_{v}"][kd][idx] = G1.to_cam(e, Hr[idx], ray[idx])
            if v == "base" and kd == "cv" and focal:
                di = idx[idx < nd]
                for f, (Xf, Vf, Hf, rf) in focal.items():
                    okf = np.isfinite(Xf[di]).all((1, 2)) & np.isfinite(Vf[di]).all(1) & np.isfinite(Hf[di]).all((1, 2))
                    dd = di[okf]
                    ef = predict(m, (Xf[dd] - mu) / sd, Vf[dd], False, dev=dev)
                    fpred[f][dd] = G1.to_cam(ef, Hf[dd], rf[dd])
        print(fname, "done", flush=True)
    for a in ("V9", "shipped"):
        preds[a] = {k: base[f"{a}__{k}"].astype(np.float64) for k in ("cv", "loco", "lodo", "lbw_held_out")}
    preds["pereye_g1"] = {k: base[f"pereye__{k}"].astype(np.float64) for k in ("cv", "loco", "lodo", "lbw_held_out")}
    cm = base["common"].copy()
    for a, Pp in preds.items():
        cm &= np.isfinite(Pp["cv"]).all(1)
    res = dict(what=__doc__.split("\n")[0], doc=__doc__, aug=aug, labels=dict(device="host device-path", float="host float"),
               rows=dict(common=int(cm.sum())), table=G1.report(preds, t, cm))
    # post-hoc per-axis pitch gain on LOCO (last step)
    lab, sub, cam = t["label"], t["subject"].astype(str), t["camera"].astype(str)
    sjm = cm & (t["set"] == "sjtugaze") & (t["kind"] == 1)
    val = np.isin(sub, p["sets"]["sjtugaze"]["subjects"]["validation"])
    gain = {}
    for v in [x for x in preds if x.startswith("pereye")]:
        Pl = preds[v]["loco"].copy()
        sl = {}
        for c in D.SJTU_CAMS:
            mo = sjm & val & (cam != c)
            g_ = S.pitch_gain_r(preds[v]["cv"][mo], lab[mo])["pitch_gain"]
            mc = sjm & (cam == c)
            yv, pv = G.yaw_pitch_deg(Pl[mc])
            pv = pv.mean() + (pv - pv.mean()) / g_
            Pl[mc] = G.vec_from_yaw_pitch(yv, pv)
            sl[c] = g_
        bl = {c: G1.blk(Pl, lab, sub, sjm & (cam == c)) for c in D.SJTU_CAMS}
        gain[v] = dict(slopes=sl, loco={c: {k: x[k] for k in ("subject_mean", "pitch_gain", "pitch_r")} for c, x in bl.items()},
                       loco_aggregate=float(np.mean([x["subject_mean"] for x in bl.values()])),
                       pooled=S.pitch_gain_r(Pl[sjm], lab[sjm]))
    res["posthoc_pitch_gain_loco"] = gain
    if focal:
        fs = {}
        for f in FACTORS:
            fs[str(f)] = {s: G1.blk(fpred[f], lab[:nd], sub[:nd], cm[:nd] & (t["set"][:nd] == s)) for s in G1.DEVSETS}
        fs["1.0"] = {s: G1.blk(preds["pereye_base"]["cv"][:nd], lab[:nd], sub[:nd], cm[:nd] & (t["set"][:nd] == s)) for s in G1.DEVSETS}
        res["focal_sweep_cv"] = fs
    OUT.write_text(json.dumps(res, indent=1, default=float) + "\n")
    np.savez(PREDS, **{f"{a}__{k}": v.astype(np.float32) for a, Pp in preds.items() for k, v in Pp.items()}, common=cm)
    for a, r in res["table"].items():
        print(a, {s: round(r["cv"][s]["subject_mean"], 2) for s in ("lbw", "mpiifacegaze", "sjtugaze", "columbia")},
              "loco", round(r["loco_aggregate"], 2), round(r["loco_pooled_pitch"]["pitch_gain"], 2), "lodo", round(r["lodo_aggregate"], 2),
              "lbwheld", round(r["lbw_held_out"]["subject_mean"], 2), flush=True)


BOTH_OUT = D.WT / "tools/models/gaze/results/rt3/g2_both_table.json"
BOTH_PREDS = D.WT / "build_models/gaze/rt3/preds_g2_both.npz"


def run_both():
    """pereye_bins with both point sets: per eye [eye-net features (73), the mesh's own features (73), log outer-corner distance in
    image px] ('bins_both', one net), and the gated pair ('bins_gate'); float rows carry their float landmarks in both slots. Same
    rows, folds and scoring; reference lines from preds_g2.npz."""
    torch.set_num_threads(6)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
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
    px_d = P["lm_dev"][:, [33, 263], :2].astype(np.float64) * [640.0, 480.0]
    px_f = P["lm_fl"][:, [33, 263], :2].astype(np.float64) * np.stack([P["W_fl"], P["H_fl"]], 1)[:, None]
    size = np.log(np.concatenate([np.linalg.norm(px_d[:, 0] - px_d[:, 1], axis=-1), np.linalg.norm(px_f[:, 0] - px_f[:, 1], axis=-1)]))
    Xe = np.concatenate([t["eng_fit"], t["raw_fit"]], 2).astype(np.float64)
    Xme = Xe.copy()
    Xme[:nd] = np.concatenate([mesh["eng_fit"], mesh["raw_fit"]], 2)
    Xb = np.concatenate([Xe, Xme, np.repeat(size[:, None, None], 2, 1)], 2)        # (n, 2, 147)
    Vv = t["vis_fit"].astype(np.float64)
    ray, Hr = t["ray_used"], t["Hr_fit"]
    Y = np.einsum("nji,nj->ni", Hr, np.einsum("nij,nj->ni", ray_rotation(ray), t["label"]))
    ok = np.isfinite(Xb).all((1, 2)) & np.isfinite(Vv).all(1) & np.isfinite(Y).all(1)
    fl = folds(t)
    fl["lodo_lbw"] = (t["set"] != "lbw", t["set"] == "lbw")
    lines = ("bins_both", "bins_gate")
    preds = {f"pereye_{v}": {k: np.full((n, 3), np.nan) for k in ("cv", "loco", "lodo", "lbw_held_out")} for v in lines}
    gates = {}
    for fname, (tr, te) in fl.items():
        kd = "cv" if fname.startswith("cv") else "lbw_held_out" if fname == "lodo_lbw" else fname.split("_")[0]
        trm = tr & ok
        w = G1.weights(t, trm)
        mu, sd = Xb[trm].reshape(-1, 147).mean(0), Xb[trm].reshape(-1, 147).std(0) + 1e-9
        idx = np.flatnonzero(te & ok)
        for v in lines:
            m = train((Xb[trm] - mu) / sd, Y[trm], w[trm], Vv[trm], True, dev=dev, gate=v == "bins_gate")
            e = predict(m, (Xb[idx] - mu) / sd, Vv[idx], True, dev=dev)
            preds[f"pereye_{v}"][kd][idx] = G1.to_cam(e, Hr[idx], ray[idx])
            if v == "bins_gate":
                k_, b_ = float(m.gate.weight.item()), float(m.gate.bias.item())
                gates[fname] = dict(k=k_, b=b_, size_mu=float(mu[-1]), size_sd=float(sd[-1]),
                                    eyenet_share_at_px={str(q): float(1 / (1 + np.exp(-(k_ * (np.log(q) - mu[-1]) / sd[-1] + b_))))
                                                        for q in (30, 45, 60, 90, 120)})
        print(fname, "done", flush=True)
    g2 = np.load(PREDS, allow_pickle=False)
    for a in ("pereye_bins", "pereye_base", "V9", "shipped"):
        preds[a] = {k: g2[f"{a}__{k}"].astype(np.float64) for k in ("cv", "loco", "lodo", "lbw_held_out")}
    base = np.load(D.WT / "build_models/gaze/rt3/preds_g1.npz", allow_pickle=False)
    preds["pereye_mesh_g1"] = {k: base[f"pereye__{k}"].astype(np.float64) for k in ("cv", "loco", "lodo", "lbw_held_out")}
    cm = g2["common"].copy()
    for a, Pp in preds.items():
        cm &= np.isfinite(Pp["cv"]).all(1)
    res = dict(what=run_both.__doc__.split("\n")[0], doc=run_both.__doc__, labels=dict(device="host device-path", float="host float"),
               rows=dict(common=int(cm.sum())), gates=gates,
               params=dict(bins_both=147 * 32 + 32 + 32 * 32 + 32 + 32 * (3 + len(CENTERS)) + 3 + len(CENTERS),
                           bins_gate=2 * (73 * 32 + 32 + 32 * 32 + 32 + 32 * (3 + len(CENTERS)) + 3 + len(CENTERS)) + 2),
               table=G1.report(preds, t, cm))
    BOTH_OUT.write_text(json.dumps(res, indent=1, default=float) + "\n")
    np.savez(BOTH_PREDS, **{f"{a}__{k}": v.astype(np.float32) for a, Pp in preds.items() for k, v in Pp.items()}, common=cm)
    for a, r in res["table"].items():
        print(a, {s: round(r["cv"][s]["subject_mean"], 2) for s in ("lbw", "mpiifacegaze", "sjtugaze", "columbia")},
              "loco", round(r["loco_aggregate"], 2), round(r["loco_pooled_pitch"]["pitch_gain"], 2), "lodo", round(r["lodo_aggregate"], 2),
              "lbwheld", round(r["lbw_held_out"]["subject_mean"], 2), flush=True)


if __name__ == "__main__":
    {"response": response, "prep": prep, "run": run, "both": run_both}[sys.argv[1]]()
