"""Image sources for the landmark-student distillation set and the amendment-4 gate set (PROTOCOL.md section 13.1).

Distillation uses non-sealed images only, and never the gate set: for every set it takes the protocol's train_fit subjects
(training pool minus section 2 validation; sealed subjects are outside the pool by construction and are refused again here).
The gate set is the section 2 validation subjects of LBW, MPIIFaceGaze, SJTUgaze, Gaze4HRI and RGBDGaze (13.1).

    set           distillation subjects                      licence (gaze-deploy docs/LICENCES.md, checked 2026-11-27)
    lbw           train_fit (14 of the 18 tune drivers)       none stated: unclear, no grant
    mpiifacegaze  train_fit (8)                               CC BY-NC-SA 4.0 (non-commercial)
    sjtugaze      train_fit (8), 224 px crops on disk         CC BY-NC-SA 4.0 (non-commercial)
    columbia      train_fit (54: train 48 + tune 6)           custom, non-commercial only
    gaze4hri      train_fit (35)                              likely CC BY 4.0 (LICENSE.txt beside the release; README
                                                              carries an "all rights retained" notice)
    rgbdgaze      train_fit (28)                              GPL-2.0 for code and data (copyleft reach on models unclear)
    100driver     splits.json "tune" persons (60); the 40     research only; commercial use, including testing
                  sealed persons (id % 5 in {0, 1}) never      commercial systems, prohibited
    not used: ivgaze (PROTOCOL 3: report only, never trained on), mobilepog (raw images not on disk), biwi / ava256 /
    synthface (evaluation-only or not face-crop sources here).

Sealed lists come from gaze-deploy data/splits.json (SHA-256 pinned in protocol.json); `assert_clean` checks any row table
against them and against the gate set. Every set's rows carry: subject, src (image locator), K (fx, fy, cx, cy; NaN if none),
dist (5), w, h, lm (478 x 3 float-cache MediaPipe landmarks normalised to w x h; NaN where none), eye_mm (NaN if none).
"""
from __future__ import annotations

import hashlib
import os
import json
import struct
import zipfile
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np

WT = Path(__file__).resolve().parents[3]
SPLITS = Path("/home/lurpd/DevelopmentWSL2/gaze-deploy/data/splits.json")
DEPLOY_REC = Path("/mnt/c/gaze-datasets/deploy/records")
D100_ROOT = Path("/mnt/c/gaze-datasets/deploy/100driver")
ADAPTER_SETS = ("lbw", "mpiifacegaze", "sjtugaze", "columbia")      # tools/gaze_eval/adapters.py loaders
RECORD_SETS = ("gaze4hri", "rgbdgaze", "100driver")                  # gaze-deploy per-subject records on /mnt/c
DISTILL_SETS = ADAPTER_SETS + RECORD_SETS
GATE_SETS = ("lbw", "mpiifacegaze", "sjtugaze", "gaze4hri", "rgbdgaze")
NOT_USED = {"ivgaze": "PROTOCOL 3: report only, never trained on", "mobilepog": "raw images not on disk"}
LICENCE = {"lbw": "none stated (unclear, no grant)", "mpiifacegaze": "CC BY-NC-SA 4.0", "sjtugaze": "CC BY-NC-SA 4.0",
           "columbia": "custom non-commercial", "gaze4hri": "likely CC BY 4.0 (conflicting README notice)",
           "rgbdgaze": "GPL-2.0 (code and data)", "100driver": "research only, no commercial use or testing"}


class Refused(RuntimeError):
    pass


def protocol() -> dict:
    return json.loads((WT / "tools/gaze_eval/protocol.json").read_text())


@lru_cache(maxsize=1)
def splits() -> dict:
    p = protocol()["splits"]
    data = SPLITS.read_bytes()
    if hashlib.sha256(data).hexdigest() != p["sha256"]:
        raise Refused("splits.json does not match the SHA-256 pinned in protocol.json")
    return json.loads(data)


def sealed(set_name: str) -> set[str]:
    """The stored seal list of a set (gaze-deploy splits.json), as subject ids."""
    return {str(s) for s in splits()["sets"][set_name]["sealed"]}


def gate_subjects(set_name: str) -> list[str]:
    return list(protocol()["sets"][set_name]["subjects"]["validation"]) if set_name in GATE_SETS else []


def validation_subjects(set_name: str) -> list[str]:
    p = protocol()["sets"]
    return list(p[set_name]["subjects"]["validation"]) if set_name in p else []


def distill_subjects(set_name: str) -> list[str]:
    """train_fit (training pool minus every section 2 validation subject); 100driver: its splits.json tune persons."""
    if set_name in NOT_USED:
        raise Refused(f"{set_name}: {NOT_USED[set_name]}")
    if set_name == "100driver":
        subs = sorted(str(s) for s in splits()["sets"]["100driver"]["tune"])
    else:
        subs = list(protocol()["sets"][set_name]["subjects"]["train_fit"])
    bad = (set(subs) & sealed(set_name)) | (set(subs) & set(validation_subjects(set_name)))
    if bad:
        raise Refused(f"{set_name}: sealed or validation subjects {sorted(bad)} in the distillation list")
    return subs


def assert_clean(set_names, subjects) -> None:
    """Raise if any (set, subject) row is sealed or belongs to the gate set / section 2 validation."""
    set_names, subjects = np.asarray(set_names).astype(str), np.asarray(subjects).astype(str)
    for s in np.unique(set_names):
        subs = set(subjects[set_names == s].tolist())
        bad_s = subs & sealed(s)
        bad_v = subs & (set(validation_subjects(s)) | set(gate_subjects(s)))
        if bad_s or bad_v:
            raise Refused(f"{s}: sealed {sorted(bad_s)} / gate or validation {sorted(bad_v)} subjects in a distillation table")


# ------------------------------------------------------------------------------------------------ rows
def _adapter_rows(set_name, subjects, allow_gate=False):
    from tools.gaze_eval import adapters as A
    d = A.load(set_name, subjects)          # refuses sealed subjects itself
    n = len(d["subject"])
    return dict(set=np.full(n, set_name), subject=d["subject"].astype(str), src=np.asarray(d["src"]).astype(str),
                K=np.asarray(d["K"], np.float64), dist=np.asarray(d["dist"], np.float64), w=d["w"].astype(int),
                h=d["h"].astype(int), lm=d["lm"].astype(np.float32), eye_mm=np.asarray(d["eye_mm"], np.float64),
                camera=np.asarray(d.get("camera", np.full(n, ""))).astype(str))


def _record_files(set_name, subject):
    if set_name == "100driver":
        return sorted(DEPLOY_REC.glob("100driver__mp122_img__*.npz"))
    tag = {"gaze4hri": "gaze4hri__mp122_vid__", "rgbdgaze": "rgbdgaze__mp122_img__"}[set_name]
    return [DEPLOY_REC / f"{tag}{subject}.npz"]


def _record_rows(set_name, subjects):
    out = {k: [] for k in ("subject", "src", "K", "dist", "w", "h", "lm", "eye_mm", "camera")}
    files = sorted({f for s in subjects for f in _record_files(set_name, s)})
    want = set(subjects)
    for f in files:
        z = np.load(f, allow_pickle=False)
        subj = z["subject"].astype(str)
        keep = np.isin(subj, list(want))
        if not keep.any():
            continue
        n = int(keep.sum())
        lm = z["lm"][keep].astype(np.float32)
        lm[~z["detected"][keep].astype(bool)] = np.nan
        out["subject"].append(subj[keep])
        src = z["src"][keep].astype(str)
        if set_name == "100driver":
            src = np.array([str(D100_ROOT / s) for s in src])
        out["src"].append(src)
        out["K"].append(z["K"][keep].astype(np.float64))
        out["dist"].append(z["x_dist"][keep].astype(np.float64) if "x_dist" in z.files else np.zeros((n, 5)))
        out["w"].append(z["w"][keep].astype(int))
        out["h"].append(z["h"][keep].astype(int))
        out["lm"].append(lm)
        eye = (z["x_eye_cam"][keep] * (1000.0 if np.nanmedian(np.abs(z["x_eye_cam"][keep][:, 2])) < 10 else 1.0)
               if "x_eye_cam" in z.files else z["x_eye_cm"][keep] * 10.0 if "x_eye_cm" in z.files else np.full((n, 3), np.nan))
        out["eye_mm"].append(eye.astype(np.float64))
        out["camera"].append(z["camera"][keep].astype(str))
    cat = {k: np.concatenate(v) if v else np.zeros(0) for k, v in out.items()}
    cat["set"] = np.full(len(cat["subject"]), set_name)
    cat["dist"] = np.nan_to_num(cat["dist"])
    return cat


def rows(set_name: str, subjects) -> dict:
    """Row table of the given subjects. Sealed subjects are refused for every set."""
    subjects = sorted(str(s) for s in subjects)
    bad = set(subjects) & sealed(set_name)
    if bad:
        raise Refused(f"{set_name}: sealed subjects {sorted(bad)}")
    return _adapter_rows(set_name, subjects) if set_name in ADAPTER_SETS else _record_rows(set_name, subjects)


def subsample(d: dict, per_subject: int, seed: int) -> np.ndarray:
    """Row indices: at most per_subject rows of each subject, evenly spaced after a seeded offset (frames of a video are
    near-duplicates, so even spacing beats random picks)."""
    rng = np.random.default_rng(seed)
    idx = []
    for s in sorted(set(d["subject"].tolist())):
        r = np.flatnonzero(d["subject"] == s)
        if len(r) > per_subject:
            step = len(r) / per_subject
            r = r[(np.floor(rng.random() * step + np.arange(per_subject) * step)).astype(int).clip(0, len(r) - 1)]
        idx.append(r)
    return np.concatenate(idx) if idx else np.zeros(0, int)


# ------------------------------------------------------------------------------------------------ image readers
@lru_cache(maxsize=8)
def _zip(path):
    return zipfile.ZipFile(path)


@lru_cache(maxsize=64)
def _blocks_map(bin_path):
    return json.loads(Path(bin_path).with_suffix(".json").read_text())


def _read_block(bin_path, member) -> bytes:
    off, csize, usize, meth = _blocks_map(bin_path)[member]
    with open(bin_path, "rb") as f:
        f.seek(off)
        hdr = f.read(30)
        nlen, xlen = struct.unpack("<HH", hdr[26:30])
        f.seek(off + 30 + nlen + xlen)
        raw = f.read(csize)
    return zlib.decompress(raw, -15) if meth == 8 else raw


class VideoFrames:
    """Sequential frame access to mp4 members of a zip (Gaze4HRI): one open video, read forward, reopened on a backward step."""

    def __init__(self, tmp: Path):
        self.tmp = Path(tmp)
        self.key, self.cap, self.pos = None, None, -1

    def get(self, zpath, member, frame):
        import cv2
        key = (zpath, member)
        if key != self.key or frame < self.pos:
            if self.cap is not None:
                self.cap.release()
            self.tmp.mkdir(parents=True, exist_ok=True)
            local = self.tmp / f"cur_{os.getpid()}.mp4"
            local.write_bytes(_zip(zpath).read(member))
            self.cap, self.key, self.pos = cv2.VideoCapture(str(local)), key, -1
        img = None
        while self.pos < frame:
            ok, img = self.cap.read()
            self.pos += 1
            if not ok:
                raise FileNotFoundError(f"{member}#frame{frame}")
        return img


_VIDEO = None


def read_image(set_name: str, src: str, tmp: Path | None = None) -> np.ndarray:
    """RGB uint8 image of a row, in the frame its K and landmarks refer to (RGBDGaze: flipped back from the mirrored source)."""
    import cv2
    global _VIDEO
    if set_name in ADAPTER_SETS:
        from tools.gaze_eval import adapters as A
        return A.read_src(set_name, src)
    if src.startswith("blocks:"):
        b, member = src[len("blocks:"):].split("::")
        bgr = cv2.imdecode(np.frombuffer(_read_block(b, member), np.uint8), cv2.IMREAD_COLOR)
    elif src.startswith("zip:") and "#frame" in src:
        zp, rest = src[len("zip:"):].split("::")
        member, fr = rest.split("#frame")
        if _VIDEO is None:
            _VIDEO = VideoFrames(tmp or (WT / "build_models/student/tmp"))
        bgr = _VIDEO.get(zp, member, int(fr))
    else:
        bgr = cv2.imread(src.split("#")[0], cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(src)
    if set_name == "rgbdgaze":
        bgr = cv2.flip(bgr, 1)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
