"""Dataset adapters for the gaze evaluation harness (PROTOCOL.md section 3).

`load(set_name, subjects)` returns a dict of per-row arrays for the requested subjects (labelled rows of the GD record), in the
protocol's conventions:
  label      (N, 3) main label, unit, OpenCV camera frame, eye -> target (PROTOCOL 3 "Main label")
  label_pub  (N, 3) the dataset's published convention (reported alongside, never instead)
  ray_annot  (N, 3) unit camera -> eye-midpoint ray from the annotation (the all-frames constant is -ray_annot); NaN if none
  eye_mm     (N, 3) annotated 3-D eye midpoint in mm (NaN if none; used for device face size and the fallback face box)
  K, dist    dataset intrinsics of the image `image(i)` returns (OpenCV convention), distortion (N, 5) or zeros
  lm         (N, 478, 3) float-cache MediaPipe landmarks, normalised to (w, h) of that same image; NaN where no face
  w, h, subject, unit, camera, row_index (index into the record file), src
  head_R     (N, 3, 3) ground-truth head rotation where the set has one (NaN otherwise)
plus `image(i)` -> RGB uint8 image and `flags` (pitch_unreliable, no_device_path, ...).

Sealed subjects are refused unless allow_sealed=True (only the cli `--sealed` path, which itself refuses without the
dashpal-impl confirmation flag).
"""
from __future__ import annotations

import json
import zipfile
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from tools.gaze_eval import load_protocol
from tools.gaze_eval.geometry import unit

WT = Path(__file__).resolve().parents[2]
REC = Path("/home/lurpd/DevelopmentWSL2/gaze-deploy/cache/records")
DATASETS = Path("/home/lurpd/DevelopmentWSL2/Datasets")
LBW_ROOT = DATASETS / "lbw" / "train"
COLUMBIA_ROOT = DATASETS / "columbia_gaze_data_set" / "Columbia Gaze Data Set"
CACHE = WT / "build_models/gaze/devpath"
M1 = WT / "tools/models/gaze/results/m1"
LBW_REFIT_JSON = M1 / "lbw_refit.json"
RECORD = {"lbw": "lbw__g2rec", "mpiifacegaze": "mpiifacegaze__g2rec", "sjtugaze": "sjtugaze__g2rec", "columbia": "columbia__g2rec",
          "ivgaze": "ivgaze__g2rec", "mobilepog": "mobilepog__g2rec"}
DEVICE_PATH_SETS = ("lbw", "mpiifacegaze", "sjtugaze", "columbia", "ivgaze")
IVGAZE_ROOT = DATASETS / "IVGazeDataset" / "Origin"
IVGAZE_EYE_OFFSET_MM = np.array([0.0, -37.9, 43.0])   # PROTOCOL 3: eye = nose + R_head (0, -37.9, 43.0) mm (GD gaze_cam)   # sets this adapter can render (others: float path only)


class SealedRefused(RuntimeError):
    pass


def check_subjects(set_name, subjects, allow_sealed=False, protocol=None):
    p = protocol or load_protocol()
    subs = p["sets"][set_name]["subjects"]
    sealed = set(subs["sealed"])
    bad = sorted(set(subjects) & sealed)
    if bad and not allow_sealed:
        raise SealedRefused(f"{set_name}: sealed subjects {bad} requested without the sealed-run authorisation")
    known = sealed | set(subs["train_pool"])
    unknown = sorted(set(subjects) - known)
    if unknown:
        raise ValueError(f"{set_name}: unknown subjects {unknown}")


def _record_rows(set_name, subjects, keys, allow_sealed):
    """Rows of the GD record for these subjects. Non-sealed rows go through gdref.records.load_record (open/tune/train roles,
    SJTUgaze excluded cameras applied); sealed rows are read directly only when allow_sealed."""
    import sys
    sys.path.insert(0, str(WT / "tools/models/gaze"))
    from gdref import records as R
    path = REC / f"{RECORD[set_name]}.npz"
    roles = ("open", "tune", "train")
    rec, _ = R.load_record(path, list(keys) + ["subject"], roles=roles)
    norm = np.array([s for s in rec["subject"]])
    keep = np.isin(norm, list(subjects))
    out = {k: (v[keep] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(keep) else v) for k, v in rec.items()}
    if allow_sealed:
        sealed = set(load_protocol()["sets"][set_name]["subjects"]["sealed"]) & set(subjects)
        if sealed:
            z = np.load(path, allow_pickle=False)
            subj = z["subject"].astype(str)
            idx = np.flatnonzero(np.isin(subj, list(sealed)))
            if set_name == "sjtugaze":
                cams = z["camera"].astype(str)
                ex = load_protocol()["sets"]["sjtugaze"].get("excluded_cameras", {})
                idx = np.array([i for i in idx if cams[i] not in ex.get(subj[i], [])], int)
            extra = {k: z[k][idx] for k in keys if k in z.files}
            extra["subject"] = subj[idx]
            extra["row_index"] = idx
            for k in list(out):
                if k in extra and isinstance(out[k], np.ndarray):
                    out[k] = np.concatenate([out[k], extra[k]])
    for k in ("subject", "unit", "camera", "src", "session"):
        if k in out and isinstance(out[k], np.ndarray):
            out[k] = out[k].astype(str)
    return out


# ------------------------------------------------------------------------------------------------ LBW raw annotations
def _parse_gaze_txt(path):
    f = {}
    for line in Path(path).read_text().splitlines():
        k, _, v = line.partition(":")
        f[k.strip()] = np.array(v.replace("[", " ").replace("]", " ").replace(",", " ").split(), dtype=np.float64)
    return f


def _lbw_parse_session(session):
    """Every labelled frame of one session: frame id, Gaze_Loc_3D, per-eye 3-D and 2-D locations, per-eye directions (NaN = absent)."""
    rows = []
    for p in sorted((LBW_ROOT / session / "gaze_info").glob("*_gaze.txt")):
        f = _parse_gaze_txt(p)
        r = dict(frame=p.name.split("_")[0], g3=f.get("Gaze_Loc_3D", np.full(3, np.nan)))
        for eye in ("Right", "Left"):
            for key, n in (("3D_Eye_Loc", 3), ("2D_Eye_Loc", 2), ("Gaze_Dir", 3)):
                v = f.get(f"{eye}_{key}")
                r[f"{eye}_{key}"] = v if v is not None and len(v) == n else np.full(n, np.nan)
        rows.append(r)
    return session, rows


def lbw_raw(drivers, workers=8):
    """Parsed raw LBW annotations of the given drivers' sessions, cached in build_models/gaze/devpath/lbw_raw_<hash>.npz."""
    drivers = sorted(drivers)
    tag = "_".join(drivers)
    import hashlib
    path = CACHE / f"lbw_raw_{hashlib.sha1(tag.encode()).hexdigest()[:10]}.npz"
    if path.exists():
        z = np.load(path)
        return {k: z[k] for k in z.files}
    sessions = sorted(p.name for p in LBW_ROOT.iterdir() if p.is_dir() and p.name[7:9] in drivers)
    with ProcessPoolExecutor(workers) as ex:
        parsed = list(ex.map(_lbw_parse_session, sessions))
    cols = {k: [] for k in ("session", "frame", "g3", "R3", "R2", "Rd", "L3", "L2", "Ld")}
    for s, rows in parsed:
        for r in rows:
            cols["session"].append(s)
            cols["frame"].append(r["frame"])
            cols["g3"].append(r["g3"])
            for e, E in (("R", "Right"), ("L", "Left")):
                cols[e + "3"].append(r[f"{E}_3D_Eye_Loc"])
                cols[e + "2"].append(r[f"{E}_2D_Eye_Loc"])
                cols[e + "d"].append(r[f"{E}_Gaze_Dir"])
    out = {k: np.array(v) for k, v in cols.items()}
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    return out


def lbw_fit_intrinsics(raw):
    """PROTOCOL 3.2: every eye with 3-D z > 0.2 and a 2-D location; u = fx X/Z + cx, v = fy Y/Z + cy by OLS, one axis at a time
    (gaze-2 eval/prepare_lbw.py fit_intrinsics)."""
    xyz = np.concatenate([raw["R3"], raw["L3"]])
    uv = np.concatenate([raw["R2"], raw["L2"]])
    ok = (xyz[:, 2] > 0.2) & np.isfinite(uv).all(1) & np.isfinite(xyz).all(1)
    xyz, uv = xyz[ok], uv[ok]
    sol, res = [], []
    for k in (0, 1):
        a = np.c_[xyz[:, k] / xyz[:, 2], np.ones(len(xyz))]
        c = np.linalg.lstsq(a, uv[:, k], rcond=None)[0]
        sol.append(c)
        res.append(uv[:, k] - a @ c)
    (fx, cx), (fy, cy) = sol
    rms = float(np.sqrt(np.mean(res[0] ** 2 + res[1] ** 2)))
    return np.array([fx, fy, cx, cy]), dict(rms_px=rms, n_eyes=int(ok.sum()))


def lbw_labels(raw):
    """Per raw frame: main label unit(Gaze_Loc_3D - mean valid 3-D eye), the cache convention unit(mean of the valid per-eye unit
    directions), the eye midpoint (m), and the number of valid eyes (z > 0.2)."""
    E = np.stack([raw["R3"], raw["L3"]], 1)              # (N, 2, 3)
    D = np.stack([raw["Rd"], raw["Ld"]], 1)
    ok = (E[..., 2] > 0.2) & np.isfinite(E).all(-1)
    n = ok.sum(1)
    w = ok[..., None].astype(np.float64)
    eye = np.where(n[:, None] > 0, (np.nan_to_num(E) * w).sum(1) / np.maximum(n, 1)[:, None], np.nan)
    main = unit(raw["g3"] - eye)
    pub = unit(np.where(n[:, None] > 0, (np.nan_to_num(unit(D)) * w).sum(1), np.nan))
    return main, pub, eye, n


def lbw_K(protocol=None):
    """The refit K (PROTOCOL 3.2): fitted on the raw annotations of the 18 tune drivers (deterministic; the parse is cached).
    `cli.py lbw-refit` records it with its RMS in tools/models/gaze/results/m1/lbw_refit.json."""
    p = protocol or load_protocol()
    return lbw_fit_intrinsics(lbw_raw(p["sets"]["lbw"]["subjects"]["train_pool"]))[0]


# ------------------------------------------------------------------------------------------------ image readers
@lru_cache(maxsize=4)
def _zip(path):
    return zipfile.ZipFile(path)


def read_src(set_name, src):
    if set_name == "mpiifacegaze":
        zp, member = src[len("zip:"):].split("::")
        data = np.frombuffer(_zip(zp).read(member), np.uint8)
        bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    elif set_name == "columbia":
        bgr = cv2.imread(str(COLUMBIA_ROOT / src), cv2.IMREAD_COLOR)
    else:
        bgr = cv2.imread(src.split("#")[0], cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(src)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# ------------------------------------------------------------------------------------------------ per set
def load(set_name, subjects, allow_sealed=False):
    subjects = sorted(str(s) for s in subjects)
    check_subjects(set_name, subjects, allow_sealed)
    fn = {"lbw": _load_lbw, "mpiifacegaze": _load_mpii, "sjtugaze": _load_sjtu, "columbia": _load_columbia,
          "ivgaze": _load_ivgaze}.get(set_name)
    if fn is None:
        raise NotImplementedError(f"{set_name}: no device-path adapter (float path only)")
    d = fn(subjects, allow_sealed)
    d["set"] = set_name
    n = len(d["subject"])
    for k in ("label", "label_pub", "ray_annot", "eye_mm"):
        d.setdefault(k, np.full((n, 3), np.nan))
    d.setdefault("head_R", np.full((n, 3, 3), np.nan))
    d.setdefault("dist", np.zeros((n, 5)))
    d.setdefault("flags", {})
    return d


BASE_KEYS = ("lm", "detected", "w", "h", "K", "gaze_cam", "src", "unit", "camera")


def _common(rec):
    lm = rec["lm"].astype(np.float32)
    lm[~rec["detected"].astype(bool)] = np.nan
    return dict(subject=rec["subject"], unit=rec["unit"], camera=rec["camera"], src=rec["src"], row_index=rec["row_index"],
                w=rec["w"].astype(int), h=rec["h"].astype(int), lm=lm)


def _load_lbw(subjects, allow_sealed):
    rec = _record_rows("lbw", subjects, BASE_KEYS + ("x_eye3d", "session"), allow_sealed)
    d = _common(rec)
    raw = lbw_raw(sorted({s for s in subjects}))
    main, pub, eye, n_eyes = lbw_labels(raw)
    key = {(s, f): i for i, (s, f) in enumerate(zip(raw["session"], raw["frame"]))}
    frames = [Path(s.split("#")[0]).name.split("_")[0] for s in rec["src"]]
    j = np.array([key.get((s, f), -1) for s, f in zip(rec["session"], frames)])
    assert (j >= 0).all(), "LBW record rows without a raw annotation"
    d["label"] = main[j]
    d["label_pub"] = unit(rec["gaze_cam"])
    d["label_pub_raw"] = pub[j]
    d["eye_mm"] = eye[j] * 1000.0
    d["ray_annot"] = unit(eye[j])
    d["n_eyes"] = n_eyes[j]
    d["K"] = np.tile(lbw_K(), (len(j), 1))
    d["K_cache"] = rec["K"]
    return d


def _load_mpii(subjects, allow_sealed):
    rec = _record_rows("mpiifacegaze", subjects, BASE_KEYS + ("x_eye3d", "x_target3d", "x_gaze_fc", "x_dist", "x_label_ok",
                                                              "x_head_R_annot"), allow_sealed)
    d = _common(rec)
    d["label"] = unit(rec["x_target3d"] - rec["x_eye3d"])
    d["label_pub"] = unit(rec["x_gaze_fc"])
    d["eye_mm"] = rec["x_eye3d"]
    d["ray_annot"] = unit(rec["x_eye3d"])
    d["K"] = rec["K"]
    d["dist"] = np.nan_to_num(rec["x_dist"])
    d["head_R"] = rec["x_head_R_annot"]
    bad = ~rec["x_label_ok"].astype(bool)
    d["label"][bad] = np.nan
    return d


def _load_sjtu(subjects, allow_sealed):
    rec = _record_rows("sjtugaze", subjects, BASE_KEYS + ("x_eye3d", "x_gaze_left", "x_gaze_right", "crop", "x_head_R_annot"),
                       allow_sealed)
    d = _common(rec)
    # the image on disk is the 224 crop: K_crop = K_full - crop offset; landmarks re-normalised to the crop
    x0, y0 = rec["crop"][:, 0].astype(np.float64), rec["crop"][:, 1].astype(np.float64)
    cw, ch = rec["crop"][:, 2].astype(np.float64), rec["crop"][:, 3].astype(np.float64)
    K = rec["K"].astype(np.float64).copy()
    K[:, 2] -= x0
    K[:, 3] -= y0
    lm = d["lm"].astype(np.float64)
    W, H = d["w"][:, None].astype(np.float64), d["h"][:, None].astype(np.float64)
    lm[..., 0] = (lm[..., 0] * W - x0[:, None]) / cw[:, None]
    lm[..., 1] = (lm[..., 1] * H - y0[:, None]) / ch[:, None]
    lm[..., 2] = lm[..., 2] * W / cw[:, None]
    d["lm"] = lm.astype(np.float32)
    d["w"], d["h"] = cw.astype(int), ch.astype(int)
    d["K"] = K
    d["label"] = unit(unit(rec["x_gaze_left"]) + unit(rec["x_gaze_right"]))
    d["label_pub"] = unit(rec["gaze_cam"])
    d["eye_mm"] = rec["x_eye3d"]
    d["ray_annot"] = unit(rec["x_eye3d"])
    d["head_R"] = rec["x_head_R_annot"]
    return d


def _load_columbia(subjects, allow_sealed):
    rec = _record_rows("columbia", subjects, BASE_KEYS + ("x_H", "x_V", "x_P", "x_gaze_ray", "head_R"), allow_sealed)
    d = _common(rec)
    # the full-resolution jpg is read: K expressed in its pixel grid (4x the quarter-resolution K, pixel centres aligned)
    K = rec["K"].astype(np.float64).copy()
    K[:, :2] *= 4
    K[:, 2:] = 4 * (K[:, 2:] + 0.5) - 0.5
    d["K"] = K
    d["w"], d["h"] = d["w"] * 4, d["h"] * 4
    d["label"] = unit(rec["gaze_cam"])
    d["label_pub"] = unit(rec["x_gaze_ray"])
    d["head_R"] = rec["head_R"]
    d["flags"] = {"direction_only_label": True, "k_approx": True}
    return d


def _ivgaze_labels():
    """Image path -> (nose origin mm, head Rodrigues) from Origin/label_class/train{1,2,3}.txt (fields by position)."""
    out = {}
    for f in sorted((IVGAZE_ROOT / "label_class").glob("train*.txt")):
        for line in f.read_text().splitlines()[1:]:
            t = line.split()
            if len(t) < 7:
                continue
            out[t[0]] = (np.array(t[5].split(","), np.float64), np.array(t[6].split(","), np.float64))
    return out


def _load_ivgaze(subjects, allow_sealed):
    """IVGaze 224 crops, no intrinsics (PROTOCOL 4): s = (f_dev 90 mm / Z) / d, Z = depth of the model eye (nose + R_head offset),
    d = float-cache outer-corner distance in crop px (rows without a float face: the subject's median s); the crop centre goes to
    the device principal point. Expressed as a pseudo-K (f_dev / s, crop centre) so Similarity.for_lens gives exactly that map.
    Rays: x_ray_annot only (ray_policy 'annot'); labels y-down as published; pitch unreliable."""
    rec = _record_rows("ivgaze", subjects, BASE_KEYS + ("x_ray_annot", "x_gaze_official", "x_head_R_annot"), allow_sealed)
    d = _common(rec)
    lab = _ivgaze_labels()
    n = len(d["subject"])
    eye = np.full((n, 3), np.nan)
    for i, src in enumerate(rec["src"]):
        key = "/".join(Path(src).parts[-3:])
        if key in lab:
            o, rv = lab[key]
            R = cv2.Rodrigues(rv.reshape(3, 1))[0]
            eye[i] = o + R @ IVGAZE_EYE_OFFSET_MM
    lm = d["lm"].astype(np.float64)
    dpx = np.linalg.norm((lm[:, 33, :2] - lm[:, 263, :2]) * 224.0, axis=1)
    from tools.gaze_eval.geometry import DEV_F, EYE_SPAN_MM
    s = (DEV_F * EYE_SPAN_MM / eye[:, 2]) / dpx
    for sub in set(d["subject"].tolist()):
        m = d["subject"] == sub
        med = np.nanmedian(s[m]) if np.isfinite(s[m]).any() else np.nan
        s[m & ~np.isfinite(s)] = med
    c = (rec["w"].astype(np.float64) - 1) / 2
    d["K"] = np.stack([DEV_F / s, DEV_F / s, c, c], 1)
    d["label"] = unit(rec["gaze_cam"])
    d["label_pub"] = unit(rec["x_gaze_official"])
    d["ray_annot"] = unit(rec["x_ray_annot"])
    d["eye_mm"] = eye
    d["head_R"] = rec["x_head_R_annot"]
    d["flags"] = {"pitch_unreliable": True, "ray_policy": "annot", "no_intrinsics": True}
    return d


def image(d, i):
    return read_src(d["set"], d["src"][i])
