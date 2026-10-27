"""Replays: recorded / synthetic feature streams through dms-core (spec "Validation plan"
stage 1 and 2).

* ``read_csv`` / ``write_csv``: the feature-log format (one ``features.FIELDS`` row per frame,
  header line first) - what the app and the ESP32 log, and what ``tools/replay_csv.py`` plays.
* ``load_lbw``: the 75 Look Both Ways sessions (28 drivers, 5 Hz) with single-pass landmarks and
  cached gaze predictions, turned into ``FrameInput`` streams (``lbw_inputs``).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import DmsConfig
from .engine import DmsCore, EngineOutput
from .features import FIELDS, FrameInput, extract, from_row, to_row

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data"
LBW_DENSE = Path("/home/lurpd/DevelopmentWSL2/distracted-driving-research/gaze-direct/artifacts/module1/lbw_dense_mesh15_track.npz")
LBW_FIXTURE = DATA / "lbw_single_pass_fixture.npz"
LBW_FOCAL = 1.1614
LBW_FRAME_HZ = 15.0   # release frame ids count 15 Hz frames; the release itself is every third (5 Hz)


def write_csv(path: str | Path, inputs: list[FrameInput]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for x in inputs:
            w.writerow([repr(v) for v in to_row(x)])


def read_csv(path: str | Path) -> list[FrameInput]:
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        header = next(r)
        idx = [header.index(name) if name in header else -1 for name in FIELDS]
        out = []
        for row in r:
            if len(row) != len(header):
                continue   # a line cut short by a power loss (the dashcam's log is append-only)
            try:
                vals = [float(row[i]) if i >= 0 and row[i] not in ("", "nan", "None") else float("nan") for i in idx]
            except ValueError:
                continue
            out.append(from_row(vals))
    return out


def replay(inputs: list[FrameInput], cfg: DmsConfig | None = None, core: DmsCore | None = None,
           keep: bool = True) -> tuple[DmsCore, list[EngineOutput]]:
    core = core or DmsCore(cfg)
    outs = []
    for x in inputs:
        o = core.step(x)
        if keep:
            outs.append(o)
    return core, outs


@dataclass
class Session:
    session_id: str
    subject_id: str
    t: np.ndarray                 # seconds from the session start
    landmarks: np.ndarray         # (N, 478, 3) normalized
    gaze_pred: np.ndarray         # (N, 3) unit, stored convention
    gaze_true: np.ndarray         # (N, 3)
    width: int
    height: int

    def __len__(self) -> int:
        return len(self.t)


def load_lbw(dense_path: Path = LBW_DENSE, fixture_path: Path = LBW_FIXTURE, sessions: list[str] | None = None,
             max_sessions: int | None = None) -> list[Session]:
    """The LBW sessions: single-pass landmarks (``landmarks_direct``) and the network's cached
    single-pass predictions (the fixture's ``gaze_pred_tta0``: what the ESP32 path computes)."""

    with np.load(dense_path, allow_pickle=False) as z:
        sid = z["session_ids"].astype(str)
        sub = z["subject_ids"].astype(str)
        fid = z["frame_ids"].astype(np.int64)
        lm = z["landmarks_direct"]
        gt = z["gaze_camera"].astype(np.float64)
        width, height = int(z["image_width"]), int(z["image_height"])
    with np.load(fixture_path, allow_pickle=False) as f:
        if not (np.array_equal(f["frame_ids"].astype(np.int64), fid) and np.array_equal(f["session_ids"].astype(str), sid)):
            raise ValueError("the prediction fixture does not match the landmark archive")
        pred = f["gaze_pred_tta0"].astype(np.float64)
    gt /= np.clip(np.linalg.norm(gt, axis=1, keepdims=True), 1e-9, None)
    t = fid / LBW_FRAME_HZ
    out: list[Session] = []
    for s in sorted(np.unique(sid)):
        if sessions is not None and s not in sessions:
            continue
        rows = np.flatnonzero(sid == s)
        rows = rows[np.argsort(fid[rows], kind="stable")]
        out.append(Session(s, sub[rows[0]], t[rows] - t[rows[0]], lm[rows], pred[rows], gt[rows], width, height))
        if max_sessions is not None and len(out) >= max_sessions:
            break
    return out


def lbw_inputs(session: Session, speed_kmh: float = float("nan")) -> list[FrameInput]:
    """FrameInputs of an LBW session (no vehicle context is recorded: speed / yaw rate unknown)."""

    xs = []
    for k in range(len(session)):
        lm = session.landmarks[k]
        face = bool(np.abs(lm[33, :2] - lm[263, :2]).sum() > 1e-6)
        xs.append(extract(float(session.t[k]), lm if face else None, session.width, session.height,
                          session.gaze_pred[k] if face else None, speed_kmh=speed_kmh))
    return xs


def lbw_cache_path(dense_path: Path = LBW_DENSE, fixture_path: Path = LBW_FIXTURE) -> Path:
    """The LBW input cache's file: keyed by the data files and the feature code (features.py and what it computes with)."""

    import hashlib

    from . import aim, face_geometry, features, gaze_inputs

    h = hashlib.sha256()
    for part in (dense_path, fixture_path, Path(features.__file__), Path(face_geometry.__file__), Path(gaze_inputs.__file__),
                 Path(aim.__file__)):
        h.update(str(part).encode())
        h.update(str(Path(part).stat().st_size).encode())
        if part.suffix == ".py":
            h.update(Path(part).read_bytes())
    return DATA / f"lbw_inputs_{h.hexdigest()[:10]}.npz"


def lbw_input_cache(dense_path: Path = LBW_DENSE, fixture_path: Path = LBW_FIXTURE) -> dict[str, tuple[str, list[FrameInput]]]:
    """``{session: (subject, inputs)}`` for all LBW sessions, cached as rows in ``tests/data``
    (feature extraction over 121,805 frames takes a few minutes)."""

    cache = lbw_cache_path(dense_path, fixture_path)
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as z:
            rows, sids, subs = z["rows"], z["session_ids"].astype(str), z["subject_ids"].astype(str)
    else:
        all_rows, sid_list, sub_list = [], [], []
        for s in load_lbw(dense_path, fixture_path):
            for x in lbw_inputs(s):
                all_rows.append(to_row(x))
                sid_list.append(s.session_id)
                sub_list.append(s.subject_id)
        rows = np.asarray(all_rows, dtype=np.float64)
        sids, subs = np.asarray(sid_list), np.asarray(sub_list)
        np.savez_compressed(cache, rows=rows, session_ids=sids, subject_ids=subs)
    out: dict[str, tuple[str, list[FrameInput]]] = {}
    for s in sorted(np.unique(sids)):
        idx = np.flatnonzero(sids == s)
        out[s] = (str(subs[idx[0]]), [from_row(r) for r in rows[idx]])
    return out
