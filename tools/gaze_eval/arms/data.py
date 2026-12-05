"""Pooled FLOAT training rows for the A3 arms, their CV / LOCO / LODO folds, and the host device-path validation features.

Training data (PROTOCOL 10.3, 12.1): every non-sealed subject of LBW, MPIIFaceGaze, SJTUgaze (all cameras; p14 and p16 GP2
excluded by splits.json), Columbia (train + tune identities), Gaze4HRI, RGBDGaze and MobilePoG, from the float MediaPipe landmark
records (GD cache/records and /mnt/c/gaze-datasets/deploy/records). Sealed rows are never read: gdref.records.load_record only
returns open / tune / train roles, and build_pool asserts that no sealed id appears. IVGaze is not trained on (PROTOCOL 3).

Per row we keep only what the arms use:
  F      (98, 2) face-normalised token positions: pixels of gdref.landmarks.MODEL_LANDMARKS, centred on the outer-corner
         midpoint (33, 263) and divided by the outer-corner distance = features[..., 0:2] of landmarks_to_features. The eye-local
         features 2:4 are a function of F (features_from_F), so augmentation can perturb F and rebuild all 392 inputs;
  iod    outer-corner distance in dataset pixels (for the face-size augmentation);
  ray    unit camera -> eye-midpoint landmark ray (record K; nominal K = (w, w, w/2, h/2) where a set has none), as the rows files;
  H      head rotation in the ray frame, exactly the device's: Rn(ray) mpg_matrix_head(M, ray) = Rn(F t) F ortho(M3) F with M the
         face matrix (mpg_measure.c; independent of the landmark ray and of the lens);
  label  ground truth g_cam, the protocol main label (section 3) except LBW, which keeps the cache label (unit mean of the per-eye
         directions; differs from the eye-midpoint label by at most 0.024 deg, results/m1/lbw_refit.json).

Folds (PROTOCOL 12.1), one global assignment so ten trainings give a held-out prediction for every scored subject:
  LBW: the 18 tune drivers, 6 folds of 3 (the A1 rule: sorted ids, default_rng(20261205).permutation, consecutive triples) -> 0-5;
  MPIIFaceGaze: the 10 open subjects, leave one out (sorted) -> 0-9;
  every other set: sorted ids, default_rng([20261205, crc32(set)]).permutation, position mod 10;
  Columbia train identities (the shipped model's own training data, never scored): fold -1 = always in training.
"""
from __future__ import annotations

import json
import sys
import zlib
from pathlib import Path

import numpy as np

from tools.gaze_eval import load_protocol
from tools.gaze_eval.a1_ceiling import ortho, ray_rotation, unit

WT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(WT / "tools/models/gaze"))
from gdref import records as R  # noqa: E402
from gdref.landmarks import MODEL_LANDMARKS, TOKEN_SIDE  # noqa: E402
from gdref.splits import norm_id  # noqa: E402

SEED = 20261205
N_FOLDS = 10
GD_REC = Path("/home/lurpd/DevelopmentWSL2/gaze-deploy/cache/records")
DEP_REC = Path("/mnt/c/gaze-datasets/deploy/records")
RECORDS = {"lbw": GD_REC / "lbw__g2rec.npz", "mpiifacegaze": GD_REC / "mpiifacegaze__g2rec.npz",
           "sjtugaze": GD_REC / "sjtugaze__g2rec.npz", "columbia": GD_REC / "columbia__g2rec.npz",
           "mobilepog": GD_REC / "mobilepog__g2rec.npz", "gaze4hri": DEP_REC / "gaze4hri__mp122_vid_s3.npz",
           "rgbdgaze": DEP_REC / "rgbdgaze__mp122_img.npz"}
SHIPPED_FLOAT = {"lbw": "lbw__g2rec", "mpiifacegaze": "mpiifacegaze__g2rec", "sjtugaze": "sjtugaze__g2rec",
                 "columbia": "columbia__g2rec", "mobilepog": "mobilepog__g2rec", "gaze4hri": "gaze4hri__mp122_vid_s3",
                 "rgbdgaze": "rgbdgaze__mp122_img"}
TRAIN_SETS = tuple(RECORDS)
LODO_SETS = ("mpiifacegaze", "mobilepog", "sjtugaze", "gaze4hri", "rgbdgaze")   # splits.json lodo_sets
SJTU_CAMS = ("GP1", "GP2", "GP3", "GP4")
POOL = WT / "build_models/gaze/arms/pool.npz"
TOK = np.array(MODEL_LANDMARKS)
I33, I133, I263, I362 = (MODEL_LANDMARKS.index(i) for i in (33, 133, 263, 362))
SIDE = TOKEN_SIDE
FLIP = np.diag([1.0, -1.0, -1.0])


# ------------------------------------------------------------------------------------------------ geometry of the inputs
def face_coords(px):
    """(..., 478 or 98 token, 2) pixels -> (F (..., 98, 2), iod (...)). px may hold all 478 landmarks or the 98 tokens."""
    sel = px[..., TOK, :] if px.shape[-2] == 478 else px
    c = 0.5 * (sel[..., I33, :] + sel[..., I263, :])
    iod = np.linalg.norm(sel[..., I33, :] - sel[..., I263, :], axis=-1)
    return (sel - c[..., None, :]) / iod[..., None, None], iod


def features_from_F(F):
    """F (..., 98, 2) face-normalised (any centre / scale: renormalised here) -> the 392 gdref features (..., 98, 4), numpy or torch."""
    xp = np if isinstance(F, np.ndarray) else __import__("torch")
    c = 0.5 * (F[..., I33, :] + F[..., I263, :])
    d = F[..., I33, :] - F[..., I263, :]
    iod = (d ** 2).sum(-1) ** 0.5
    face = (F - c[..., None, :]) / iod[..., None, None]
    parts = []
    for side, (a, b) in enumerate(((I33, I133), (I263, I362))):
        ce = 0.5 * (face[..., a, :] + face[..., b, :])
        w = ((face[..., a, :] - face[..., b, :]) ** 2).sum(-1) ** 0.5
        parts.append(((face - ce[..., None, :]) / w[..., None, None], side))
    side = xp.asarray(SIDE) if xp is np else xp.as_tensor(SIDE, device=F.device)
    m0 = (side == 0)[..., None]
    m1 = (side == 1)[..., None]
    local = xp.where(m0, parts[0][0], xp.where(m1, parts[1][0], face))
    return xp.concatenate([face, local], -1) if xp is np else xp.cat([face, local], -1)


def head_ray_from_matrix(M):
    """Device head rotation in the ray frame from the face matrix (N, 4, 4): Rn(F t) F ortho(M3) F (mpg_matrix_head, then Rn(ray))."""
    M = np.asarray(M, np.float64)
    out = np.full((len(M), 3, 3), np.nan)
    ok = np.isfinite(M).all((1, 2))
    M = M[ok]
    Rmp = FLIP @ ortho(M[:, :3, :3]) @ FLIP
    t = np.stack([M[:, 0, 3], -M[:, 1, 3], -M[:, 2, 3]], -1)
    out[ok] = ray_rotation(unit(t)) @ Rmp
    return out


def ray_from_px(mid_px, K):
    K = np.asarray(K, np.float64)
    r = np.stack([(mid_px[:, 0] - K[:, 2]) / K[:, 0], (mid_px[:, 1] - K[:, 3]) / K[:, 1], np.ones(len(mid_px))], 1)
    return unit(r)


# ------------------------------------------------------------------------------------------------ folds
def fold_table(protocol=None):
    """{set: {subject: fold}} for every non-sealed subject (fold -1 = Columbia train identity, always trained on)."""
    p = protocol or load_protocol()
    out = {}
    for s in TRAIN_SETS:
        pool = sorted(p["sets"][s]["subjects"]["train_pool"])
        if s == "lbw":
            perm = np.random.default_rng(SEED).permutation(pool).tolist()
            out[s] = {sub: i // 3 for i, sub in enumerate(perm)}
        elif s == "mpiifacegaze":
            out[s] = {sub: i for i, sub in enumerate(pool)}
        else:
            scored = pool
            if s == "columbia":
                tune = set(p["sets"]["columbia"]["subjects"]["validation"]) | set(_columbia_tune(p))
                scored = sorted(tune)
            perm = np.random.default_rng([SEED, zlib.crc32(s.encode())]).permutation(scored).tolist()
            out[s] = {sub: i % N_FOLDS for i, sub in enumerate(perm)}
            if s == "columbia":
                out[s].update({sub: -1 for sub in pool if sub not in out[s]})
    return out


def _columbia_tune(p):
    import json as _j
    sp = _j.loads(Path("/home/lurpd/DevelopmentWSL2/gaze-deploy/data/splits.json").read_text())
    return sp["sets"]["columbia"]["tune"]


# ------------------------------------------------------------------------------------------------ pool
def _labels(s, rec):
    if s == "mpiifacegaze":
        g = unit(rec["x_target3d"].astype(np.float64) - rec["x_eye3d"])
        g[~rec["x_label_ok"].astype(bool)] = np.nan
    elif s == "sjtugaze":
        g = unit(unit(rec["x_gaze_left"].astype(np.float64)) + unit(rec["x_gaze_right"].astype(np.float64)))
    else:
        g = unit(rec["gaze_cam"].astype(np.float64))
        if s == "gaze4hri":
            g[~(rec["x_mocap_gap_ms"] <= 40)] = np.nan          # PROTOCOL 3: NaN where the mocap gap > 40 ms
    return g


LABEL_KEYS = {"mpiifacegaze": ("x_target3d", "x_eye3d", "x_label_ok"), "sjtugaze": ("x_gaze_left", "x_gaze_right"),
              "gaze4hri": ("gaze_cam", "x_mocap_gap_ms")}


def load_set(s, protocol=None):
    """Float rows of one set (non-sealed roles only), finite and detected."""
    p = protocol or load_protocol()
    keys = ["lm", "w", "h", "detected", "K", "matrix", "camera"] + list(LABEL_KEYS.get(s, ("gaze_cam",)))
    rec, info = R.load_record(RECORDS[s], keys, roles=("open", "tune", "train"))
    subj = np.array([norm_id(s, x) for x in rec["subject"]])
    sealed = set(p["sets"][s]["subjects"]["sealed"])
    assert not (set(subj.tolist()) & sealed), f"{s}: sealed subject loaded"
    pool = set(p["sets"][s]["subjects"]["train_pool"])
    keep = np.isin(subj, list(pool))
    w = rec["w"].astype(np.float64)
    h = rec["h"].astype(np.float64)
    lm = rec["lm"][:, TOK, :2].astype(np.float64)            # only the 98 tokens are ever used
    del rec["lm"]
    px = lm * np.stack([w, h], -1)[:, None, :]
    F, iod = face_coords(px)
    K = rec["K"].astype(np.float64)
    nomK = ~np.isfinite(K).all(1)
    K[nomK] = R.nominal_K(w[nomK], h[nomK])
    mid = 0.5 * (px[:, I33] + px[:, I263])
    ray = ray_from_px(mid, K)
    H = head_ray_from_matrix(rec["matrix"])
    g = _labels(s, rec)
    ok = keep & rec["detected"].astype(bool) & np.isfinite(F).all((1, 2)) & (iod > 1) & np.isfinite(H).all((1, 2)) \
        & np.isfinite(ray).all(1) & np.isfinite(g).all(1)
    cam = rec["camera"].astype(str)
    d = dict(F=F[ok].astype(np.float32), iod=iod[ok].astype(np.float32), ray=ray[ok].astype(np.float32),
             H=H[ok].reshape(-1, 9).astype(np.float32), label=g[ok].astype(np.float32), subject=subj[ok], camera=cam[ok],
             row_index=rec["row_index"][ok].astype(np.int64), set=np.full(int(ok.sum()), s))
    info = dict(rows_non_sealed=int(len(subj)), rows_used=int(ok.sum()), subjects=sorted(set(d["subject"].tolist())),
                nominal_K_rows=int((nomK & ok).sum()), record=str(RECORDS[s]))
    return d, info


def build_pool(sets=TRAIN_SETS, path=POOL, log=print):
    p = load_protocol()
    ft = fold_table(p)
    parts, infos = [], {}
    for s in sets:
        d, info = load_set(s, p)
        d["fold"] = np.array([ft[s][x] for x in d["subject"]], np.int16)
        parts.append(d)
        infos[s] = info
        log(f"pool {s}: {info['rows_used']} rows, {len(info['subjects'])} subjects")
    out = {k: np.concatenate([d[k] for d in parts]) for k in parts[0]}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **out, info=np.array(json.dumps(infos)))
    return out, infos


def load_pool(path=POOL):
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files if k != "info"}
    return d, json.loads(str(z["info"]))


def check_pool(d, protocol=None):
    """No sealed subject, every subject in its set's training pool. Returns the per-set subject lists."""
    p = protocol or load_protocol()
    out = {}
    for s in sorted(set(d["set"].tolist())):
        subs = set(d["subject"][d["set"] == s].tolist())
        assert not subs & set(p["sets"][s]["subjects"]["sealed"]), f"{s}: sealed subject in pool"
        assert subs <= set(p["sets"][s]["subjects"]["train_pool"]), f"{s}: subject outside the training pool"
        out[s] = sorted(subs)
    return out


# ------------------------------------------------------------------------------------------------ shipped model, float path
def shipped_float(s, row_index):
    """control_s0 float ONNX predictions g_cam (results/preds/score_float) joined to record rows; NaN where none."""
    stem = SHIPPED_FLOAT[s]
    r = np.load(WT / f"build_models/gaze/rows/score_{stem}.npz")
    pf = np.load(WT / f"tools/models/gaze/results/preds/score_float/{stem}.npz")
    rix = r["row_index"][r["pred_rows"]]
    g = pf["g_cam"].astype(np.float64)
    order = np.argsort(rix)
    pos = np.searchsorted(rix[order], row_index)
    pos = np.clip(pos, 0, len(rix) - 1)
    hit = rix[order][pos] == row_index
    out = np.full((len(row_index), 3), np.nan)
    out[hit] = g[order][pos[hit]]
    return out


# ------------------------------------------------------------------------------------------------ host device-path features
def device_rows(set_name, subjects, variant="shipped"):
    """Device-path inputs of the cached validation subjects (current front end): F from the device's own 392 features, H = Rn(ray)
    head_R (device matrix head), the device ray, the label, and the device validity bit. Label: host device-path."""
    from tools.gaze_eval import devpath as D
    c = D.load_cache(variant, set_name, subjects)
    feat = c["feat"].reshape(-1, 98, 4)
    ray = c["ray"].astype(np.float64)
    hR = c["head_R"].reshape(-1, 3, 3).astype(np.float64)
    okr = np.isfinite(ray).all(1)
    H = np.full_like(hR, np.nan)
    H[okr] = ray_rotation(ray[okr]) @ hR[okr]
    valid = ((c["flags"].astype(int) & 2) > 0) & np.isfinite(feat).all((1, 2)) & np.isfinite(H).all((1, 2)) & okr
    return dict(F=feat[..., :2].astype(np.float32), H=H.reshape(-1, 9).astype(np.float32), ray=ray.astype(np.float32),
                label=c["label"].astype(np.float64), subject=c["subject"].astype(str), camera=c["camera"].astype(str),
                valid=valid, shipped=c["gaze"].astype(np.float64), shipped_valid=(c["flags"].astype(int) & 2) > 0,
                ray_annot=c["ray_annot"], ray_float=c["ray_float"], feat=feat, row_index=c["row_index"].astype(np.int64))


if __name__ == "__main__":
    build_pool()
