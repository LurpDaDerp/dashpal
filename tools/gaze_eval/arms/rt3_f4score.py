"""Run-through 3: score an exported per-eye head (rt3_chead npz, eye-net-point line 'bins') on the F4 firmware twin's device-path
caches (host device-path): the twin's stored landmarks (R192 mesh with the E64m points substituted), its lens, ray from the outer-
corner midpoint, rigid fit relief 0.9 on those landmarks, rt3_feats features, rt3_chead.reference. The twin keeps only the
substituted landmarks, so the rigid fit sees the eye net's four corners where the firmware would use R192's (and lines that need
R192's own eye points, bins_both / bins_gate, cannot be scored on these caches).

  pool   pool_k_f4 rows (LBW, MPIIFaceGaze, SJTUgaze): per-row angle between the head on the twin rows and on rt3_r192's rows
         (the same rows; host R192 chain vs firmware twin), and the error of each, rows valid in both (twin flags bit 2)
  far    (--far-head <tag>: a ship fit without the far-seat subjects, rt3_chead --exclude; --far-only keeps the pool block)
         far-seat caches shipped_iod{45,60}_{f3,f8}_s*_f4 (cli farseat with the F4 variant): error and pitch gain, valid frames
         (twin flags bit 2), next to the twin's shipped head on the same frames
Writes tools/models/gaze/results/rt3/f4score_<line>.json.

    .venv/bin/python -B -m tools.gaze_eval.arms.rt3_f4score bins
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from tools.gaze_eval import geometry as G
from tools.gaze_eval import score as S
from tools.gaze_eval.a1_ceiling import unit
from tools.gaze_eval.arms import data as D
from tools.gaze_eval.arms import rt3_chead as CH
from tools.gaze_eval.arms import rt3_feats as F
from tools.gaze_eval.arms import rt3_g1b as B

DEV = D.WT / "build_models/gaze/devpath"
OUT = D.WT / "tools/models/gaze/results/rt3/f4score_{}.json"


def load_head(tag):
    w = np.load(CH.NPZ.with_name(CH.NPZ.name.format(tag)), allow_pickle=False)
    n = sum(1 for k in w.files if k[0] == "W" and k[1:].isdigit())
    return dict(W=[w[f"W{i}"] for i in range(n)], b=[w[f"b{i}"] for i in range(n)], centers=w["centers"])


def head_on(ex, lm, K):
    n = len(lm)
    ok = np.isfinite(lm).all((1, 2)) & np.isfinite(K).all(1)
    W, H = np.full(n, 640.0), np.full(n, 480.0)
    mid = 0.5 * (lm[:, 33, :2] + lm[:, 263, :2]) * [640.0, 480.0]
    ray = np.full((n, 3), np.nan)
    ray[ok] = unit(np.stack([(mid[ok, 0] - K[ok, 2]) / K[ok, 0], (mid[ok, 1] - K[ok, 3]) / K[ok, 1], np.ones(ok.sum())], 1))
    R = np.full((n, 3, 3), np.nan)
    R[ok] = F.fits(lm[ok], W[ok], H[ok], K[ok] - np.array([0, 0, 0.5, 0.5]), ray[ok])
    g = np.full((n, 3), np.nan)
    good = ok & np.isfinite(R).all((1, 2))
    eng, raw, vis, Hr = B.featurize(lm[good], W[good], H[good], K[good], ray[good], R[good])
    X = np.concatenate([eng, raw], 2).astype(np.float32)
    g[good] = CH.reference(ex, X, vis, R[good].astype(np.float32))
    return g


def score(g, valid, c):
    const = S.constant_pred(c["ray_annot"], c["ray_float"])
    sc = S.score_path(g.astype(np.float64), valid & np.isfinite(g).all(1), c["label"].astype(np.float64), c["subject"], const)
    return dict(valid_share=sc["valid_share"], error_valid_subject_mean=sc["valid_frames"].get("subject_mean"),
                pitch_gain=sc.get("pitch_gain"))


def cat(files):
    cs = [dict(np.load(f, allow_pickle=False)) for f in files]
    keys = ("lm", "lens", "flags", "label", "gaze", "subject", "row_index", "ray_annot", "ray_float")
    return {k: np.concatenate([c[k] for c in cs]) for k in keys}


def main():
    line = sys.argv[1]
    ex = load_head(line)
    far_tag = sys.argv[sys.argv.index("--far-head") + 1] if "--far-head" in sys.argv else line
    ex_far = load_head(far_tag)
    res = dict(what=__doc__.split("\n")[0], doc=__doc__, line=line, far_head=far_tag, label="host device-path", pool={}, far={})
    if "--far-only" in sys.argv:
        prev = OUT.with_name(OUT.name.format(line))
        res["pool"] = json.loads(prev.read_text())["pool"] if prev.exists() else {}
    # pool rows: twin vs host R192 chain
    r = np.load(D.WT / "build_models/gaze/rt3/feats_r192.npz", allow_pickle=False)
    f = np.load(D.WT / "build_models/gaze/rt3/feats.npz", allow_pickle=False)
    sets, sub = f["device__set"].astype(str), f["device__subject"].astype(str)
    import tools.gaze_eval.arms.rt3_g1 as G1  # noqa: F401  (rt3_r192's K: the pool cache lens)
    P = np.load(B.PREP, allow_pickle=False)
    for s in (() if "--far-only" in sys.argv else ("lbw", "mpiifacegaze", "sjtugaze")):
        files = sorted((DEV / "pool_k_f4" / s).glob("*.npz"))
        c = cat(files)
        key = {(u, int(x)): i for i, (u, x) in enumerate(zip(sub, r["row_index"])) if sets[i] == s}
        j = np.array([key.get((str(u), int(x)), -1) for u, x in zip(c["subject"], c["row_index"])])
        m = j >= 0
        c = {k: v[m] for k, v in c.items()}
        j = j[m]
        g_twin = head_on(ex, c["lm"].astype(np.float64), c["lens"][:, :4].astype(np.float64))
        g_host = head_on(ex, r["lm_e"][j].astype(np.float64), P["K_dev"][j].astype(np.float64))
        both = np.isfinite(g_twin).all(1) & np.isfinite(g_host).all(1)
        ang = G.ang_err(g_twin[both], g_host[both])
        valid = (c["flags"].astype(int) & 2) > 0
        res["pool"][s] = dict(rows=int(m.sum()), both=int(both.sum()), twin_vs_host_deg=dict(median=float(np.median(ang)), p90=float(np.percentile(ang, 90)),
                              mean=float(ang.mean())), twin=score(g_twin, valid & both, c), host=score(g_host, valid & both, c),
                              shipped_head_twin=score(c["gaze"], valid & both, c))
        print("pool", s, json.dumps(res["pool"][s]), flush=True)
    for d in sorted(DEV.glob("shipped_iod*_f4")):
        c = cat(sorted(d.glob("*/*.npz")))
        g = head_on(ex_far, c["lm"].astype(np.float64), c["lens"][:, :4].astype(np.float64))
        valid = (c["flags"].astype(int) & 2) > 0
        face = (c["flags"].astype(int) & 1) > 0
        res["far"][d.name] = dict(subjects=sorted(set(c["subject"].astype(str).tolist())), stills=int(len(face)), face_share=float(face.mean()),
                                  model=score(g, valid, c), shipped_head=score(c["gaze"], valid, c))
        print("far", d.name, json.dumps(res["far"][d.name]), flush=True)
    OUT.with_name(OUT.name.format(line)).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
