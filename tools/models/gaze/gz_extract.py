"""Extracts model-input features from gaze-deploy's landmark records (read-only) into build_models/gaze/rows/.

Stages:
  diff     the 2,000 rows of gaze-deploy tools/m3_compute.py `diff` (and `sensitivity`): 400 random valid open/tune rows of each of
           SJTUgaze, MobilePoG, LBW, IVGaze and 100-Driver Day Cam1, numpy default_rng(20261127 + 100 + k), same code path.
           -> rows/diff2000.npz (features, set id per row, row_index).
  calib    calibration rows for post-training quantisation: real MediaPipe landmarks of many people, day and night, from sets that
           the diff rows do not use: MPIIFaceGaze open, Gaze4HRI open, RGBDGaze open, 100-Driver Day Cam2-4 and Night Cam1-4 tune
           rows (only person ids that gaze-deploy's split file marks tune). -> rows/calib.npz
  stress   held-out fidelity rows for the clipping check (review fix): 100-Driver Day and Night Cam1-4 tune rows that are neither
           calibration nor diff rows, 1,200 per file drawn with seed 20261127 + 900 + k; the first 400 of each file ("sel") may be
           used to choose a design, the other 800 ("chk") are only reported. Plus a synthetic extreme head-pose sweep of the canonical
           face (gz_golden.landmarks; yaw to +-60, pitch to +-40, roll to +-30, iris shifts). -> rows/stress_100driver.npz, rows/stress_poses.npz
  score    every role-filtered (open/tune) row of each gaze set in gaze-deploy runs/arms/records_all.txt, with what the deviation
           scorecard needs (label, detected, unit, camera group, subject, camera->face ray). -> rows/score_<record stem>.npz

Usage: $MEMCAP $PY_TF tools/models/gaze/gz_extract.py diff|calib|score|stress
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np

from paths import BUILD, CACHE_REC, DEP_REC, GD_RECORDS_ALL, GD, out_path
from gdref import records as R
from gdref.landmarks import landmarks_to_features

SEED = 20261127
DIFF = ((CACHE_REC / "sjtugaze__g2rec.npz", 400), (CACHE_REC / "mobilepog__g2rec.npz", 400), (CACHE_REC / "lbw__g2rec.npz", 400),
        (CACHE_REC / "ivgaze__g2rec.npz", 400), (DEP_REC / "100driver__mp122_img__Day_Cam1.npz", 400))
CALIB = ((CACHE_REC / "mpiifacegaze__g2rec.npz", 600, ("open",)), (DEP_REC / "gaze4hri__mp122_vid_s3.npz", 600, ("open",)),
         (DEP_REC / "rgbdgaze__mp122_img.npz", 600, ("open",)),
         *((DEP_REC / f"100driver__mp122_img__{s}.npz", 600, ("tune",)) for s in
           ("Day_Cam2", "Day_Cam3", "Day_Cam4", "Night_Cam1", "Night_Cam2", "Night_Cam3", "Night_Cam4")))
CHUNK = 16384
ROWS = BUILD / "rows"


def features(lm, w, h):
    out = []
    for i in range(0, len(lm), CHUNK):
        out.append(landmarks_to_features(np.asarray(lm[i:i + CHUNK]), np.asarray(w[i:i + CHUNK], np.float64),
                                         np.asarray(h[i:i + CHUNK], np.float64)).astype(np.float32))
    return np.concatenate(out) if out else np.zeros((0, 98, 4), np.float32)


def load_rows(path, n, seed, roles=None, keys=("lm", "w", "h", "detected", "K")):
    """gaze-deploy tools/m3_compute.py load_rows: n random valid rows of a record (open/tune by default)."""
    kw = {} if roles is None else dict(roles=roles)
    rec, info = R.load_record(path, keys, **kw)
    ok = np.flatnonzero(R.valid_rows(rec))
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(ok, min(n, len(ok)), replace=False))
    out = {k: rec[k][pick] for k in ("lm", "w", "h", "K") if k in rec}
    out["row_index"] = rec["row_index"][pick]
    out["roles"] = sorted(set(rec["role"][pick].tolist()))
    out["set"] = rec["set"]
    del rec
    gc.collect()
    return out, info


def cmd_diff():
    feats, sets, rows, names = [], [], [], []
    for k, (p, n) in enumerate(DIFF):
        r, _ = load_rows(p, n, SEED + 100 + k)
        assert set(r["roles"]) <= {"open", "tune"}, r["roles"]
        feats.append(features(r["lm"], r["w"], r["h"]))
        sets.append(np.full(len(r["lm"]), k, np.int16))
        rows.append(r["row_index"])
        names.append(Path(p).name)
        print(Path(p).name, len(r["lm"]), r["roles"], flush=True)
    np.savez(out_path(ROWS / "diff2000.npz"), features=np.concatenate(feats), set_id=np.concatenate(sets),
             row_index=np.concatenate(rows), set_files=np.array(names),
             meta=json.dumps(dict(rule="gaze-deploy tools/m3_compute.py diff rows: load_rows(path, 400, 20261127 + 100 + k), default roles open/tune")))


def calib_row_index():
    """{record file name: row_index values used as calibration rows} (same draws as cmd_calib)."""
    out = {}
    for k, (p, n, roles) in enumerate(CALIB):
        r, _ = load_rows(p, n, SEED + 500 + k, roles=roles)
        out.setdefault(Path(p).name, set()).update(r["row_index"].tolist())
    return out


def cmd_calib():
    feats, src = [], []
    for k, (p, n, roles) in enumerate(CALIB):
        r, _ = load_rows(p, n, SEED + 500 + k, roles=roles)
        assert set(r["roles"]) <= set(roles), r["roles"]
        feats.append(features(r["lm"], r["w"], r["h"]))
        src.append(np.full(len(r["lm"]), k, np.int16))
        print(Path(p).name, len(r["lm"]), r["roles"], flush=True)
    np.savez(out_path(ROWS / "calib.npz"), features=np.concatenate(feats), src=np.concatenate(src),
             src_files=np.array([Path(p).name for p, _, _ in CALIB]),
             meta=json.dumps(dict(rule="600 random valid rows per file, seed 20261127 + 500 + k; roles as listed in gz_extract.CALIB")))


STRESS = tuple(f"{t}_Cam{c}" for t in ("Day", "Night") for c in (1, 2, 3, 4))


def _calib_and_diff_rows(name):
    """row_index values of a 100-Driver file that the calibration or the diff rows use."""
    used = set()
    for k, (p, n, roles) in enumerate(CALIB):
        if p.name == name:
            r, _ = load_rows(p, n, SEED + 500 + k, roles=roles)
            used |= set(r["row_index"].tolist())
    for k, (p, n) in enumerate(DIFF):
        if p.name == name:
            r, _ = load_rows(p, n, SEED + 100 + k)
            used |= set(r["row_index"].tolist())
    return used


def cmd_stress():
    feats, cam, part, rows = [], [], [], []
    for k, s in enumerate(STRESS):
        p = DEP_REC / f"100driver__mp122_img__{s}.npz"
        used = _calib_and_diff_rows(p.name)
        rec, _ = R.load_record(p, ("lm", "w", "h", "detected"), roles=("tune",))
        ok = np.flatnonzero(R.valid_rows(rec))
        ok = ok[~np.isin(rec["row_index"][ok], np.array(sorted(used), dtype=rec["row_index"].dtype))]
        pick = np.random.default_rng(SEED + 900 + k).permutation(ok)[:1200]
        feats.append(features(rec["lm"][pick], rec["w"][pick], rec["h"][pick]))
        cam.append(np.full(len(pick), k, np.int16))
        part.append(np.where(np.arange(len(pick)) < 400, 0, 1).astype(np.int8))
        rows.append(rec["row_index"][pick])
        assert not (set(rec["row_index"][pick].tolist()) & used)
        print(s, len(pick), "excluded", len(used), flush=True)
        del rec
        gc.collect()
    np.savez(out_path(ROWS / "stress_100driver.npz"), features=np.concatenate(feats), cam=np.concatenate(cam), part=np.concatenate(part),
             row_index=np.concatenate(rows), cam_names=np.array(STRESS), part_names=np.array(["sel", "chk"]),
             meta=json.dumps(dict(rule="100-Driver tune rows minus calibration and diff rows; 1,200 per file, seed 20261127 + 900 + k; first 400 sel, rest chk")))
    import itertools
    import gz_golden
    import cside
    poses, fx = [], []
    for yaw, pitch, roll, ix, iy in itertools.product([-60, -45, -30, -15, 0, 15, 30, 45, 60], [-40, -20, 0, 20, 40], [-30, 0, 30],
                                                      [-0.3, 0, 0.3], [-0.15, 0, 0.15]):
        lm = gz_golden.landmarks((yaw, pitch, roll, (ix, iy)))
        fx.append(cside.features_from_landmarks(lm, gz_golden.W_IMG, gz_golden.H_IMG))
        poses.append((yaw, pitch, roll, ix, iy))
    np.savez(out_path(ROWS / "stress_poses.npz"), features=np.stack(fx), pose=np.array(poses, np.float32),
             meta=json.dumps(dict(rule="canonical face, yaw x pitch x roll x iris shift grid, 640 x 480 pinhole (gz_golden.landmarks)")))
    print("poses", len(fx))


GAZE_KEYS = ("subject", "session", "camera", "unit", "detected", "gaze_cam", "w", "h", "K", "lm", "x_target_cm", "x_task", "x_camera_group")


def cmd_score(only=None):
    recs = GD_RECORDS_ALL.read_text().split()
    for p in recs:
        p = Path(p if p.startswith("/") else GD / p)
        meta = R.read_meta(p)
        s = meta.get("set") or p.name.split("__")[0]
        if s not in R.GAZE_SETS:
            continue
        if only and p.stem not in only:
            continue
        out = ROWS / f"score_{p.stem}.npz"
        if out.exists():
            print("have", out.name)
            continue
        rec, info = R.load_record(p, GAZE_KEYS)
        name = "ivgaze_norm" if (rec["set"] == "ivgaze" and meta.get("config") == "g2rec_norm") else rec["set"]
        det = R.detected_rows(rec)
        grp, un = R.groups_and_units(rec)
        valid = R.valid_rows(rec)
        sel = np.flatnonzero(valid)
        lm, w, h = rec["lm"][sel], rec["w"][sel].astype(np.float64), rec["h"][sel].astype(np.float64)
        K = rec["K"][sel].astype(np.float64) if "K" in rec else np.full((len(sel), 4), np.nan)
        missing = ~np.isfinite(K).all(1)
        K[missing] = R.nominal_K(w[missing], h[missing])
        ray = R.ray_from_landmarks(lm, w, h, K) if len(sel) else np.zeros((0, 3))
        x = features(lm, w, h)
        np.savez(out_path(out), features=x, pred_rows=sel, ray=ray, nominal_lens=missing, label=rec["gaze_cam"].astype(np.float64), detected=det,
                 group=grp, unit=un, subject=rec["subject"].astype(str), row_index=rec["row_index"],
                 meta=json.dumps(dict(set=name, record=str(p), config=meta.get("config"), info=info)))
        print(p.name, name, "rows", len(det), "pred", len(sel), flush=True)
        del rec, lm, x
        gc.collect()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("diff", "calib", "score", "stress"))
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    {"diff": cmd_diff, "calib": cmd_calib, "score": lambda: cmd_score(a.only), "stress": cmd_stress}[a.stage]()


if __name__ == "__main__":
    main()
