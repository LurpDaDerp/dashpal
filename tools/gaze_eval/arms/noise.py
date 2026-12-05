"""Face-size noise model for the A3 augmentation (PROTOCOL 12.4: train with scale variation covering outer-corner IOD 40-120 px).

Source: the face-size sweep caches build_models/gaze/sweep/iod{45,60,90,120}/<set>/<subject>_stride*.npz (cli.py sweep_cache:
the dataset image resampled so the outer-corner distance is 45 / 60 / 90 / 120 px in a 640 x 480 frame, then float MediaPipe
again). They exist for the 18 LBW tune drivers and the 10 MPIIFaceGaze open subjects, all training-pool subjects.

Per row and level L we store the paired residual of a re-detection at that face size against the native-scale float landmarks:
  dF = F_L - F_native   (98 x 2, face-normalised units, so position and size drop out)
  dH = H_L H_native^T   (head rotation in the ray frame, device formula)
with the subject id, so each CV fold draws residuals only from subjects it trains on (no held-out subject's noise is used).

Augmentation (models.augment): a row whose native IOD is above the drawn target u (log-uniform 40-120 px) gets the residual of
a random same-fold-allowed row at the level nearest to u in log scale, scaled by (L / u) (noise in IOD units taken as
proportional to 1 / IOD between levels: a design choice, checked against the measured rms per level in results/a3/noise.json).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tools.gaze_eval.arms import data as D

WT = D.WT
SWEEP = WT / "build_models/gaze/sweep"
LEVELS = (45, 60, 90, 120)
OUT = WT / "build_models/gaze/arms/noise.npz"
OUT_JSON = WT / "tools/models/gaze/results/a3/noise.json"
MAX_PER_LEVEL = 40000


def build(pool=None, log=print):
    pool = pool if pool is not None else D.load_pool()[0]
    out, summ = {}, {}
    rng = np.random.default_rng(D.SEED)
    for s in ("lbw", "mpiifacegaze"):
        m = pool["set"] == s
        key = {int(r): i for i, r in zip(np.flatnonzero(m), pool["row_index"][m])}
        for L in LEVELS:
            dFs, dHs, subs = [], [], []
            for f in sorted((SWEEP / f"iod{L}" / s).glob("*.npz")):
                z = np.load(f)
                lm = z["lm"][:, D.TOK, :2].astype(np.float64) * np.array([640.0, 480.0])
                FL, iod = D.face_coords(lm)
                HL = D.head_ray_from_matrix(z["matrix"])
                j = np.array([key.get(int(r), -1) for r in z["row_index"]])
                ok = (j >= 0) & np.isfinite(FL).all((1, 2)) & np.isfinite(HL).all((1, 2))
                Fn = pool["F"][j[ok]].astype(np.float64)
                Hn = pool["H"][j[ok]].reshape(-1, 3, 3).astype(np.float64)
                dFs.append((FL[ok] - Fn).astype(np.float32))
                dHs.append(np.einsum("nij,nkj->nik", HL[ok], Hn).astype(np.float32))
                subs.append(np.array([f"{s}:{x}" for x in pool["subject"][j[ok]]]))
            dF, dH, sub = np.concatenate(dFs), np.concatenate(dHs), np.concatenate(subs)
            keep = rng.permutation(len(dF))[:MAX_PER_LEVEL]
            for k, v in (("dF", dF), ("dH", dH), ("sub", sub)):
                out.setdefault((L, k), []).append(v[keep])
            ang = np.degrees(np.arccos(np.clip((np.trace(dH, axis1=1, axis2=2) - 1) / 2, -1, 1)))
            summ[f"{s}_iod{L}"] = dict(rows=int(len(dF)), dF_rms=float(np.sqrt(np.mean(dF ** 2))),
                                       dF_rms_eye_tokens=float(np.sqrt(np.mean(dF[:, :62] ** 2))),
                                       dH_deg_median=float(np.median(ang)), dH_deg_p90=float(np.percentile(ang, 90)))
            log(s, L, summ[f"{s}_iod{L}"])
    arrays = {f"{k}_{L}": np.concatenate(v) for (L, k), v in out.items()}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT, **arrays)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(dict(
        what="Face-size residuals (re-detection at IOD L px against native-scale float landmarks), LBW tune + MPIIFaceGaze open",
        label="host float", levels=list(LEVELS), source="build_models/gaze/sweep (PROTOCOL 10.5 caches)", summary=summ), indent=1) + "\n")
    return arrays


def load(path=OUT):
    z = np.load(path)
    return {L: dict(dF=z[f"dF_{L}"], dH=z[f"dH_{L}"], sub=z[f"sub_{L}"]) for L in LEVELS}


if __name__ == "__main__":
    build()
