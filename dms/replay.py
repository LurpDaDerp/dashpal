"""Replay recorded landmark streams through the monitor (docs/DESIGN.md §9).

A stream archive is an ``npz`` with ``session_ids`` (N,), ``frame_ids`` (N,), ``landmarks``
(N, 478, 3) MediaPipe-normalized, scalar ``image_width`` / ``image_height`` / ``release_hz``
and optionally ``gaze_camera`` (N, 3) labels and ``subject_ids``.  Predictions are cached
next to the archive in ``tests/data`` because the ONNX run over 121,805 frames takes minutes.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np

from .config import DmsConfig
from .gaze_inputs import camera_context, landmark_validity, row_statistics, weak3d_cloud, SubjectStatisticTracker
from .monitor import DriverMonitor, MonitorOutput, FrameFeatures, compute_features

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data"
# gaze-direct log §46: the stream the product now extracts - the ROI-framed mesh, mirror-averaged, framed
# from the PREVIOUS frame (dms/mesh_roi.py).  The pre-§46 single task-graph pass is the *_mponly_* archive.
LBW_DENSE = Path("/home/lurpd/DevelopmentWSL2/distracted-driving-research/gaze-direct/artifacts/module1/lbw_dense_mesh15_track.npz")
LBW_DENSE_TASK_GRAPH = Path("/home/lurpd/DevelopmentWSL2/distracted-driving-research/gaze-direct/artifacts/lbw_dense/lbw_dense_mponly_v10_avg.npz")
LBW_FIXTURE = DATA / "lbw_single_pass_fixture.npz"
LBW_FOCAL = 1.1614
LBW_SIDE = 800
LBW_FRAME_HZ = 15.0   # release frame ids count 15 Hz frames; the release itself is every third (5 Hz)


@dataclass
class Session:
    session_id: str
    subject_id: str
    t: np.ndarray                 # seconds
    landmarks: np.ndarray         # (N, 478, 3) normalized
    gaze_pred: np.ndarray         # (N, 3) unit, stored convention
    rotation: np.ndarray          # (N, 3, 3)
    gaze_true: np.ndarray | None  # (N, 3) or None
    width: int
    height: int
    focal_scale: float

    def __len__(self) -> int:
        return len(self.t)


def _sha8(path: Path) -> str:
    h = hashlib.sha256()
    h.update(str(path.resolve()).encode())
    h.update(str(path.stat().st_size).encode())
    return h.hexdigest()[:8]


def compute_predictions(landmarks: np.ndarray, session_ids: np.ndarray, t: np.ndarray, width: int, height: int,
                        focal_scale: float, config: DmsConfig | None = None, model=None) -> tuple[np.ndarray, np.ndarray]:
    """Single-pass predictions with the deployment statistic rule (eyes-open gating is not
    applied here: the archive has no drowsiness state; the causal median over all frames is
    what the research protocol measured)."""

    from .gaze_model import GazeModel

    cfg = config or DmsConfig()
    model = model or GazeModel(tta=cfg.front_end.tta)
    n = len(landmarks)
    gaze = np.zeros((n, 3), np.float32)
    rot = np.zeros((n, 3, 3), np.float32)
    order = np.lexsort((t, session_ids))
    tracker = None
    current = None
    for k in order:
        if session_ids[k] != current:
            current = session_ids[k]
            tracker = SubjectStatisticTracker(model.stats_training_mean, warmup=cfg.front_end.stat_warmup_frames, window_s=cfg.front_end.stat_window_s)
        lm = landmarks[k].astype(np.float64)
        try:
            cloud = weak3d_cloud(lm, width, height)
            ctx = np.concatenate([camera_context(lm, width, height, focal_scale), tracker.current()])
            g, r = model.predict(cloud, ctx, landmark_validity(lm))
            tracker.push(row_statistics(cloud), float(t[k]))
        except ValueError:
            g, r = np.asarray([0.0, 0.0, 1.0]), np.eye(3)
        gaze[k], rot[k] = g, r
    return gaze, rot


def load_lbw(dense_path: Path = LBW_DENSE, fixture_path: Path = LBW_FIXTURE, config: DmsConfig | None = None,
             sessions: list[str] | None = None, max_sessions: int | None = None) -> list[Session]:
    """The 75 Look Both Ways sessions with single-pass (direct) landmarks and cached predictions."""

    with np.load(dense_path, allow_pickle=False) as z:
        sid = z["session_ids"].astype(str)
        sub = z["subject_ids"].astype(str)
        fid = z["frame_ids"].astype(np.int64)
        lm = z["landmarks_direct"]
        gt = z["gaze_camera"].astype(np.float64)
        width, height = int(z["image_width"]), int(z["image_height"])
    gt /= np.clip(np.linalg.norm(gt, axis=1, keepdims=True), 1e-9, None)
    t = fid / LBW_FRAME_HZ
    pred = rot = None
    if fixture_path.is_file():
        with np.load(fixture_path, allow_pickle=False) as f:
            if np.array_equal(f["frame_ids"].astype(np.int64), fid) and np.array_equal(f["session_ids"].astype(str), sid):
                pred, rot = f["gaze_pred_tta0"].astype(np.float64), f["rotation"].astype(np.float64)
    if pred is None:
        cache = DATA / f"lbw_predictions_{_sha8(dense_path)}.npz"
        if cache.is_file():
            with np.load(cache) as c:
                pred, rot = c["gaze"].astype(np.float64), c["rotation"].astype(np.float64)
        else:
            pred, rot = compute_predictions(lm, sid, t, width, height, LBW_FOCAL, config)
            DATA.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache, gaze=pred, rotation=rot, frame_ids=fid, session_ids=sid)
    out: list[Session] = []
    for s in sorted(np.unique(sid)):
        if sessions is not None and s not in sessions:
            continue
        rows = np.flatnonzero(sid == s)
        rows = rows[np.argsort(fid[rows], kind="stable")]
        out.append(Session(s, sub[rows[0]], t[rows] - t[rows[0]], lm[rows], pred[rows], rot[rows], gt[rows], width, height, LBW_FOCAL))
        if max_sessions is not None and len(out) >= max_sessions:
            break
    return out


def session_features(session: Session, eye_gate=(0.45, 0.65)) -> list[FrameFeatures]:
    feats = []
    for k in range(len(session)):
        lm = session.landmarks[k].astype(np.float64)
        try:
            cloud = weak3d_cloud(lm, session.width, session.height)
            feats.append(compute_features(float(session.t[k]), lm, session.width, session.height, cloud, landmark_validity(lm), session.rotation[k], eye_gate))
        except ValueError:
            feats.append(FrameFeatures(t=float(session.t[k]), face_present=False))
    return feats


def replay_session(monitor: DriverMonitor, session: Session, feats: list[FrameFeatures] | None = None,
                   gaze_override: np.ndarray | None = None, keep_outputs: bool = True) -> list[MonitorOutput]:
    feats = feats if feats is not None else session_features(session, monitor.eye_gate)
    outs: list[MonitorOutput] = []
    gaze = session.gaze_pred if gaze_override is None else gaze_override
    for k in range(len(session)):
        f = feats[k]
        out = monitor.process_prediction(float(session.t[k]), gaze[k] if f.face_present else None, session.rotation[k] if f.face_present else None, f)
        if keep_outputs:
            outs.append(out)
    return outs
