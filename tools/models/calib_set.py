#!/usr/bin/env python3
"""Calibration sets of track T1, in one place, so the landmark model and the detector are calibrated on
the same people and never on held-out people.

Held-out people (build_crops.py): LBW subjects 21-28, 100-Driver persons P071-P100. Calibration people:
LBW subjects 01-20, 100-Driver persons P001-P070.

Landmark calibration (``landmark_calib``):
  * build_models_probe/t1/data/crops_calib.npz minus the validation slice of the precision search
    (mixed.py: 96 crops, numpy seed 3);
  * the rows of artifacts/calib_crops.npz whose session is LBW subject 01-20 (the subject 21-28 rows are
    dropped: they are held-out people);
  * with ``augment=True`` also re-crops of calibration frames that imitate what the device sees off the
    exact detector crop: ROI jitter (shift up to 10 % of the ROI side, zoom 0.85-1.2, roll up to 12 deg)
    and exposure changes (gain 1.3-2.0 with clipping, the IR glare / slow auto-exposure case, or gamma
    0.5-0.8). Seeded, so the set is reproducible.
Detector calibration (``detector_calib``): det_u8 of crops_calib.npz (all rows) plus the clean rows of
artifacts/calib_crops.npz.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

CALIB = C.WORK / "data" / "crops_calib.npz"
HELDOUT = C.WORK / "data" / "crops_heldout.npz"
EXTRA = C.ROOT / "artifacts" / "calib_crops.npz"
HELDOUT_LBW = set(range(21, 29))


def lbw_subject(session: str) -> int:
    m = re.match(r"Subject(\d+)", str(session))
    return int(m.group(1)) if m else -1


def extra_clean_mask(sessions: np.ndarray) -> np.ndarray:
    """True for artifacts/calib_crops.npz rows of LBW calibration subjects (01-20)."""
    s = np.array([lbw_subject(x) for x in sessions])
    return (s >= 1) & ~np.isin(s, list(HELDOUT_LBW))


def val_split(n: int, n_val: int = 96, seed: int = 3) -> tuple[np.ndarray, np.ndarray]:
    perm = np.random.default_rng(seed).permutation(n)
    return perm[:n_val], perm[n_val:]


def augmented_crops(z, idx: np.ndarray, n_jitter: int, n_expo: int, seed: int = 21) -> tuple[np.ndarray, list]:
    """Re-crop calibration frames (indices ``idx`` of crops_calib.npz) with ROI jitter and exposure changes."""
    import mpfront as F
    from build_crops import load_rgb
    rng = np.random.default_rng(seed)
    out, info = [], []
    pick = rng.choice(idx, n_jitter + n_expo, replace=False)
    for k, i in enumerate(pick):
        rgb = load_rgb(str(z["path"][i]), str(z["src"][i]))
        if rgb is None:
            continue
        cx, cy, w, h, rot = [float(v) for v in z["roi"][i]]
        rgb = rgb.astype(np.float32)
        if k < n_jitter:
            dx, dy = rng.uniform(-0.1, 0.1, 2) * w
            s = rng.uniform(0.85, 1.2)
            dr = np.radians(rng.uniform(-12, 12))
            roi = (cx + dx, cy + dy, w * s, h * s, rot + dr)
            kind = "jitter"
        else:
            roi = (cx, cy, w, h, rot)
            if rng.random() < 0.6:
                rgb = np.clip(rgb * rng.uniform(1.3, 2.0), 0, 255)
                kind = "gain"
            else:
                rgb = 255.0 * (rgb / 255.0) ** rng.uniform(0.5, 0.8)
                kind = "gamma"
        out.append(np.clip(np.round(F.crop(rgb, roi)), 0, 255).astype(np.uint8))
        info.append((int(i), kind, str(z["src"][i]), str(z["tod"][i])))
    return np.array(out), info


def landmark_calib(n_val: int = 96, augment: bool = True, n_jitter: int = 300, n_expo: int = 200) -> dict:
    z = np.load(CALIB)
    X = z["mesh_u8"]
    val_idx, cal_idx = val_split(len(X), n_val)
    parts = {"crops_calib": X[cal_idx]}
    e = np.load(EXTRA)
    keep = extra_clean_mask(e["sessions"])
    parts["calib_crops_lbw_s01_20"] = e["mesh_u8"][keep]
    info = []
    if augment:
        parts["augmented"], info = augmented_crops(z, cal_idx, n_jitter, n_expo)
    cal = np.concatenate(list(parts.values()))
    return {"cal": cal, "val": X[val_idx], "counts": {k: int(len(v)) for k, v in parts.items()},
            "extra_dropped_heldout_subjects": int((~keep).sum()), "aug_info": info}


def detector_calib() -> dict:
    z = np.load(CALIB)
    e = np.load(EXTRA)
    keep = extra_clean_mask(e["sessions"])
    cal = np.concatenate([z["det_u8"], e["detector_u8"][keep]])
    return {"cal": cal, "counts": {"crops_calib": int(len(z["det_u8"])), "calib_crops_lbw_s01_20": int(keep.sum())},
            "extra_dropped_heldout_subjects": int((~keep).sum())}


def check_disjoint() -> dict:
    """People in the calibration sets versus the held-out set (both must be empty)."""
    h = np.load(HELDOUT)
    c = np.load(CALIB)
    e = np.load(EXTRA)
    held = set(map(str, h["person"]))
    cal_people = set(map(str, c["person"])) | {f"Subject{lbw_subject(s):02d}" for s in e["sessions"][extra_clean_mask(e["sessions"])]}
    return {"overlap": sorted(held & cal_people), "heldout_people": len(held), "calib_people": len(cal_people)}


if __name__ == "__main__":
    print(check_disjoint())
    print(detector_calib()["counts"])
