"""Copied from gaze-deploy bench/records.py (role filter, camera groups and units, detected rows) and models/predict.py (valid_rows, nominal_K, ray_from_landmarks). Only open and tune rows are ever read (the sealed path is not copied). Unchanged maths."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import splits as splits_mod

DEFAULT_ROLES = ("open", "tune")
SPLIT_SET = {"gaze4hri_head": "gaze4hri"}
GAZE_SETS = ("columbia", "mpiifacegaze", "mobilepog", "sjtugaze", "gaze4hri", "rgbdgaze", "ivgaze", "lbw")
HEAD_SETS = ("biwi", "synthface", "gaze4hri_head")
OUTER_CORNERS = (33, 263)


def _check_roles(roles):
    roles = tuple(roles)
    bad = [r for r in roles if r not in ("open", "tune", "train")]
    if bad:
        raise ValueError(f"unknown or forbidden roles {bad} (sealed rows are never read here)")
    return roles

def split_set(set_name: str) -> str:
    return SPLIT_SET.get(set_name, set_name)


def role_of_rows(set_name: str, subject, x_split=None, splits=None) -> np.ndarray:
    """Role of every row ('open', 'tune', 'train', 'sealed', 'excluded'), from data/splits.json."""
    splits = splits or splits_mod.load()
    key = split_set(set_name)
    entry = splits["sets"][key]
    ids = x_split if entry.get("id_field") == "x_split" else subject
    ids = np.asarray(ids).astype(str)
    uniq, inv = np.unique(ids, return_inverse=True)
    roles = np.array([splits_mod.role(splits, key, u) if entry.get("id_field") != "x_split" else _id_field_role(entry, u) for u in uniq])
    return roles[inv]


def _id_field_role(entry, u):
    for r in ("sealed", "tune", "open"):
        v = entry.get(r)
        if isinstance(v, list) and u in v:
            return r
    raise KeyError(u)


def read_meta(path) -> dict:
    z = np.load(path, allow_pickle=False)
    try:
        return json.loads(str(z["meta"])) if "meta" in z.files else {}
    finally:
        z.close()


def load_record(path, keys=None, roles=DEFAULT_ROLES, splits=None):
    """Load a record file restricted to the allowed roles.

    Returns (rec, info). rec holds the requested per-row keys (all per-row keys if keys is None) for the kept rows, plus 'row_index' (indices into the file) and 'meta' (dict). info counts rows per role (counts only; no other value of a dropped row is kept).
    extra_exclude: optional callable(rec_partial) -> bool mask of rows to drop as 'excluded' (for example SJTUgaze excluded cameras).
    """
    roles = _check_roles(roles)
    z = np.load(path, allow_pickle=False)
    try:
        files = list(z.files)
        meta = json.loads(str(z["meta"])) if "meta" in files else {}
        set_name = meta.get("set") or Path(path).name.split("__")[0]
        N = len(z["subject"])
        subject = z["subject"].astype(str)
        x_split = z["x_split"].astype(str) if "x_split" in files else None
        role = role_of_rows(set_name, subject, x_split, splits)
        keep = np.isin(role, roles)
        if set_name == "sjtugaze":
            sp = (splits or splits_mod.load())["sets"]["sjtugaze"]
            cams = z["camera"].astype(str)
            for s, cl in sp.get("excluded_cameras", {}).items():
                keep &= ~((np.array([splits_mod.norm_id("sjtugaze", x) for x in subject]) == s) & np.isin(cams, cl))
        info = dict(file=str(path), set=set_name, config=meta.get("config"), n_file=int(N),
                    n_by_role={r: int((role == r).sum()) for r in np.unique(role)}, roles_used=list(roles), n_kept=int(keep.sum()))
        idx = np.flatnonzero(keep)
        want = files if keys is None else [k for k in keys if k in files]
        rec = {"row_index": idx, "meta": meta}
        for k in want:
            if k == "meta":
                continue
            v = z[k]
            if v.ndim >= 1 and len(v) == N:
                rec[k] = v[idx]
            else:
                rec[k] = v
            del v
        if "subject" not in rec:
            rec["subject"] = subject[idx]
        if x_split is not None and "x_split" not in rec:
            rec["x_split"] = x_split[idx]
    finally:
        z.close()
    rec["role"] = role[idx]
    rec["set"] = set_name
    rec["n_file"] = int(N)
    for k in ("subject", "session", "camera", "unit", "src"):
        if k in rec and rec[k].dtype.kind not in "U":
            rec[k] = rec[k].astype(str)
    return rec, info


def mobilepog_side(rec) -> np.ndarray:
    """Phone rotation = side of the camera the targets lie on (protocol_review support_labels.py): portrait -> below if target y > 0 else above; landscape -> right if target x > 0 else left."""
    T = rec["x_target_cm"]
    portrait = rec["w"] < rec["h"]
    return np.where(portrait, np.where(T[:, 1] > 0, "below", "above"), np.where(T[:, 0] > 0, "right", "left"))


def gaze4hri_group(rec) -> np.ndarray:
    """static = lighting_* and head_pose_* (one static camera); moving = line_movement_* (5.1 cells); circular = circular_movement (camera moves around a fixed target: a mount-change test, scored only under 5.3 and never in 5.1 / W_A)."""
    task = rec["x_task"].astype(str) if "x_task" in rec else np.full(len(rec["subject"]), "")
    return np.where(np.char.startswith(task, "line_movement"), "moving",
                    np.where(np.char.startswith(task, "circular"), "circular", "static"))


def gaze4hri_unit(rec, grp) -> np.ndarray:
    """Protocol section 2: static tasks -> subject | task (all target recordings of one task share one static camera); line_movement and circular -> subject | task | recording."""
    subj = rec["subject"].astype(str)
    task = rec["x_task"].astype(str)
    static = np.char.add(np.char.add(subj, "|"), task)
    return np.where(grp == "static", static, rec["unit"].astype(str))


def groups_and_units(rec):
    """(camera group, unit) per row for a gaze set, per the protocol's ledger."""
    s = rec["set"]
    n = len(rec["subject"])
    if "x_camera_group" in rec:
        grp = rec["x_camera_group"].astype(str)
    elif s == "mpiifacegaze":
        grp = np.full(n, "laptop")
    elif s == "mobilepog":
        grp = mobilepog_side(rec)
    elif s == "gaze4hri":
        grp = gaze4hri_group(rec)
    elif s == "rgbdgaze":
        grp = np.full(n, "phone")
    else:
        grp = rec["camera"].astype(str)
    un = rec["unit"].astype(str)
    if s == "mobilepog":
        un = np.char.add(np.char.add(un, "|"), grp)   # subject | pos-ori | rotation
    elif s == "gaze4hri":
        un = gaze4hri_unit(rec, grp)
    return grp.astype(str), un.astype(str)


def detected_rows(rec) -> np.ndarray:
    det = rec["detected"].astype(bool) if "detected" in rec else np.ones(len(rec["subject"]), bool)
    if "lm" in rec:
        det &= np.isfinite(rec["lm"][:, OUTER_CORNERS, :2]).all((1, 2))
    return det


def nominal_K(w, h):
    w = np.asarray(w, np.float64)
    h = np.asarray(h, np.float64)
    return np.stack([w, w, w / 2, h / 2], -1)


def valid_rows(rec):
    ok = np.isfinite(rec["lm"].reshape(len(rec["lm"]), -1)).all(1)
    if "detected" in rec:
        ok &= rec["detected"].astype(bool)
    return ok


def ray_from_landmarks(lm, w, h, K):
    """Unit camera->face ray through the pixel midpoint of landmarks 33 and 263 (gaze-deploy models/predict.py)."""
    lm = np.asarray(lm)
    px = 0.5 * (lm[:, OUTER_CORNERS[0], :2] + lm[:, OUTER_CORNERS[1], :2]).astype(np.float64) * np.stack([w, h], 1).astype(np.float64)
    K = np.asarray(K, np.float64)
    r = np.stack([(px[:, 0] - K[:, 2]) / K[:, 0], (px[:, 1] - K[:, 3]) / K[:, 1], np.ones(len(px))], 1)
    return r / np.linalg.norm(r, axis=1, keepdims=True)
