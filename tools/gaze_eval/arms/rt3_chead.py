"""Run-through 3: C-head export of a per-eye binned line on the R192 front (rt3_glance lines bins / bins_both / bins_gate).

Ship fit: every non-sealed training row (rt3_glance.setup('r192'): device rows on R192 points, eye-net points from R192's corners,
head = rigid fit on R192 relief 0.9; float rows as in G1), the same loss, steps and seed as the fold runs (rt3_g2.train).
Export (build_models/gaze/rt3/chead_<line>.npz), standardisation folded into the first layer so the caller passes raw features:
  per-eye MLP  W0 (n_in x 32), b0, W1 (32 x 32), b1, W2 (32 x 31), b2   (ReLU between; output o = [e (3), pitch logits (28)])
  gate         a second MLP (mesh-point features) and a size gate: o = a o_en + (1 - a) o_me, a = sigmoid(gk * log_px + gb)
  centers      the 28 pitch-bin centres (deg)
Arithmetic the firmware must run (the numpy reference below, float32):
  per eye s (left eye's features mirrored by the caller as rt3_feats does): o_s = MLP(x_s); if s = left: o_s[0] = -o_s[0]
  e = normalise(sum_s vis_s^2 o_s[:3] / |o_s[:3]|);  yaw = atan2(e_x, -e_z)
  lp = sum_s (vis_s^2 / sum vis^2) log_softmax(o_s[3:]);  pitch = sum_b exp(lp_b) centers_b   (no renormalisation)
  e' = (cos p sin y, -sin p, -cos p cos y);  g_cam = R_fit e'
Check: numpy reference vs the torch model on every row (max angle difference). Writes results/rt3/chead_<line>.json.

    .venv/bin/python -B -m tools.gaze_eval.arms.rt3_chead <line> [--exclude set:subject,...]   (npz / json tag <line>_x<subjects>)
        [--name <tag>]        npz / json written as chead_<tag> instead
        [--store <pt>]        also the angle between this export (numpy reference) and the store's '<line>|all' model (g5 layout,
                              e.g. g5_models_r192.pt) on the same rows: per set, median / p99
The json records the training device: the CPU and the GPU draw different minibatch sequences from the same seed (CPU vs CUDA
torch.Generator), so a CPU fit and a GPU fit of the same recipe are different nets (about 1 deg median apart for bins_both).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

import numpy as np
import torch

from tools.gaze_eval.a1_ceiling import ray_rotation
from tools.gaze_eval.arms import data as D
from tools.gaze_eval.arms import rt3_g1 as G1
from tools.gaze_eval.arms import rt3_g2 as G2
from tools.gaze_eval.arms import rt3_glance as GL

NPZ = D.WT / "build_models/gaze/rt3/chead_{}.npz"
OUT = D.WT / "tools/models/gaze/results/rt3/chead_{}.json"


def layers(net, mu, sd):
    lin = [m for m in net.net if isinstance(m, torch.nn.Linear)]
    W = [l.weight.detach().cpu().numpy().T.astype(np.float64) for l in lin]
    b = [l.bias.detach().cpu().numpy().astype(np.float64) for l in lin]
    b[0] = b[0] - (mu / sd) @ W[0]
    W[0] = W[0] / sd[:, None]
    return [w.astype(np.float32) for w in W], [x.astype(np.float32) for x in b]


def mlp(W, b, x):
    h = x.astype(np.float32)
    for i, (w, c) in enumerate(zip(W, b)):
        h = (h @ w + c).astype(np.float32)
        if i < len(W) - 1:
            h = np.maximum(h, 0)
    return h


def reference(ex, X, V, R):
    """numpy float32 forward of the exported head. X (n, 2, n_in) raw features, V (n, 2), R (n, 3, 3) head R in the output frame."""
    outs = []
    for s in (0, 1):
        o = mlp(ex["W"], ex["b"], X[:, s, :ex["n_each"]] if "W_me" in ex else X[:, s])
        if "W_me" in ex:
            a = 1 / (1 + np.exp(-(ex["gk"] * X[:, s, -1] + ex["gb"]))).astype(np.float32)
            o = a[:, None] * o + (1 - a[:, None]) * mlp(ex["W_me"], ex["b_me"], X[:, s, ex["n_each"]:2 * ex["n_each"]])
        if s == 1:
            o[:, 0] = -o[:, 0]
        outs.append(o)
    w = (V.astype(np.float32) ** 2)
    e = sum(w[:, s:s + 1] * outs[s][:, :3] / np.linalg.norm(outs[s][:, :3], axis=1, keepdims=True) for s in (0, 1))
    e = e / np.linalg.norm(e, axis=1, keepdims=True)
    yaw = np.arctan2(e[:, 0], -e[:, 2])
    wn = w / w.sum(1, keepdims=True)
    lp = 0
    for s in (0, 1):
        z = outs[s][:, 3:]
        z = z - z.max(1, keepdims=True)
        lp = lp + wn[:, s:s + 1] * (z - np.log(np.exp(z).sum(1, keepdims=True)))
    p = np.deg2rad((np.exp(lp) * ex["centers"]).sum(1))
    ee = np.stack([np.cos(p) * np.sin(yaw), -np.sin(p), -np.cos(p) * np.cos(yaw)], 1)
    return np.einsum("nij,nj->ni", R, ee)


def main():
    line = sys.argv[1]
    excl = [x.split(":") for x in sys.argv[sys.argv.index("--exclude") + 1].split(",")] if "--exclude" in sys.argv else []
    tag = line + ("_x" + "_".join(u for _, u in excl) if excl else "")
    if "--name" in sys.argv:
        tag = sys.argv[sys.argv.index("--name") + 1]
    torch.manual_seed(G1.SEED)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    p, t, n, nd, Xe, Xb = GL.setup("r192")
    V = t["vis_fit"].astype(np.float64)
    ray, Hr = t["ray_used"], t["Hr_fit"]
    Y = np.einsum("nji,nj->ni", Hr, np.einsum("nij,nj->ni", ray_rotation(ray), t["label"]))
    ok = np.isfinite(Xb).all((1, 2)) & np.isfinite(V).all(1) & np.isfinite(Y).all(1)
    X = Xe if line == "bins" else Xb
    k = X.shape[-1]
    for st_, u_ in excl:     # held-out subjects (e.g. the far-seat subjects): out of the fit, still in the numpy check
        ok = ok & ~((t["set"] == st_) & (t["subject"].astype(str) == u_))
    ok_all = np.isfinite(Xb).all((1, 2)) & np.isfinite(V).all(1) & np.isfinite(Y).all(1)
    w = G1.weights(t, ok)
    mu, sd = X[ok].reshape(-1, k).mean(0), X[ok].reshape(-1, k).std(0) + 1e-9
    m = G2.train((X[ok] - mu) / sd, Y[ok], w[ok], V[ok], True, dev=dev, gate=line == "bins_gate")
    m.eval()
    ex = dict(centers=G2.CENTERS.astype(np.float32))
    if line == "bins_gate":
        ne = m.n
        ex["W"], ex["b"] = layers(m.en, mu[:ne], sd[:ne])
        ex["W_me"], ex["b_me"] = layers(m.me, mu[ne:2 * ne], sd[ne:2 * ne])
        gw, gb = float(m.gate.weight.item()), float(m.gate.bias.item())
        ex["gk"], ex["gb"] = np.float32(gw / sd[-1]), np.float32(gb - gw * mu[-1] / sd[-1])
        ex["n_each"] = ne
    else:
        ex["W"], ex["b"] = layers(m, mu, sd)
    idx = np.flatnonzero(ok_all)
    e_t = G2.predict(m, (X[idx] - mu) / sd, V[idx], True, dev=dev)
    g_t = G1.to_cam(e_t, Hr[idx], ray[idx])
    Rcam = np.einsum("nji,njk->nik", ray_rotation(ray[idx]), Hr[idx])
    if line == "bins_gate":
        Xg = X[idx].astype(np.float32)          # the gate's net slices are taken inside reference()
        g_r = reference(ex, Xg, V[idx], Rcam.astype(np.float32))
    else:
        g_r = reference(ex, X[idx].astype(np.float32), V[idx], Rcam.astype(np.float32))
    ang = np.degrees(np.arccos(np.clip((g_t * g_r).sum(1) / np.linalg.norm(g_t, axis=1) / np.linalg.norm(g_r, axis=1), -1, 1)))
    npz = dict(line=line, excluded=np.array([":".join(x) for x in excl] or [""]), n_in=np.int32(ex["W"][0].shape[0]), centers=ex["centers"], mirror_left=np.int32(1))
    for i, (wl, bl) in enumerate(zip(ex["W"], ex["b"])):
        npz[f"W{i}"], npz[f"b{i}"] = wl, bl
    if line == "bins_gate":
        for i, (wl, bl) in enumerate(zip(ex["W_me"], ex["b_me"])):
            npz[f"Wm{i}"], npz[f"bm{i}"] = wl, bl
        npz["gk"], npz["gb"], npz["n_each"] = ex["gk"], ex["gb"], np.int32(ex["n_each"])
    path = NPZ.with_name(NPZ.name.format(tag))
    tmp = path.with_name(path.stem + ".tmp.npz")          # atomic: temp name, then rename
    np.savez(tmp, **npz)
    os.replace(tmp, path)
    nparam = int(sum(v.size for kk, v in npz.items() if kk[0] in "Wb" or kk in ("gk", "gb")))
    res = dict(what=__doc__.split("\n")[0], doc=__doc__, line=line, rows=int(len(idx)), params=nparam, float_kb=round(nparam * 4 / 1024, 1),
               input_per_eye=int(ex["W"][0].shape[0]) if line != "bins_gate" else 2 * int(ex["n_each"]) + 1,
               npz=str(path.relative_to(D.WT)), sha256=hashlib.sha256(path.read_bytes()).hexdigest()[:16],
               numpy_vs_torch_deg=dict(max=float(np.nanmax(ang)), p99=float(np.nanpercentile(ang, 99)), median=float(np.nanmedian(ang))),
               label="host float (ship fit); check on host device-path / host float rows")
    res["excluded_subjects"] = [":".join(x) for x in excl]
    res["train_device"] = dev + (f" ({torch.cuda.get_device_name(0)})" if dev == "cuda" else "")
    if "--store" in sys.argv:
        sp = sys.argv[sys.argv.index("--store") + 1]
        st = torch.load(sp, weights_only=False)["models"][f"{line}|all"]
        ms = G2.Gate(73, 32, len(G2.CENTERS)) if line == "bins_gate" else G2.EyeNet(k, 32, len(G2.CENTERS))
        ms.load_state_dict(st["state"])
        ms = ms.to(dev).eval()
        g_s = G1.to_cam(G2.predict(ms, (X[idx] - st["mu"]) / st["sd"], V[idx], True, dev=dev), Hr[idx], ray[idx])
        a2 = np.degrees(np.arccos(np.clip((g_s * g_r).sum(1) / np.linalg.norm(g_s, axis=1) / np.linalg.norm(g_r, axis=1), -1, 1)))
        sets_, kind_ = t["set"][idx].astype(str), t["kind"][idx]
        res["vs_store_all_deg"] = dict(store=sp, all=dict(median=float(np.median(a2)), p99=float(np.percentile(a2, 99))))
        for s_ in np.unique(sets_):
            for kd in (1, 0):
                mm = (sets_ == s_) & (kind_ == kd)
                if mm.sum() >= 20:
                    res["vs_store_all_deg"][f"{s_}|{'device' if kd else 'float'}"] = dict(median=float(np.median(a2[mm])), p99=float(np.percentile(a2[mm], 99)), rows=int(mm.sum()))
    jp = OUT.with_name(OUT.name.format(tag))
    jt = jp.with_name(jp.name + ".tmp")
    jt.write_text(json.dumps(res, indent=1) + "\n")
    os.replace(jt, jp)
    print(json.dumps({k: v for k, v in res.items() if k != "doc"}), flush=True)


if __name__ == "__main__":
    main()
