"""``DriverMonitor``: the PC / phone front end around dms-core (spec "System architecture").

camera frame -> MediaPipe landmarks (``dms/mesh_roi.py`` or ``dms/landmarks.py``) ->
``DriverMonitor.process``: weak3d cloud + camera context + validity + the driver's subject
statistic -> gaze network (ONNX) -> ``features.extract`` (head pose, eyes, mouth, face geometry,
signature) + vehicle context -> ``DmsCore.step`` -> ``EngineOutput``.
"""

from __future__ import annotations

import math
import time

import numpy as np

from .config import DmsConfig
from .engine import DmsCore, EngineOutput
from .features import FrameInput, extract
from .gaze_inputs import SubjectStatisticTracker, camera_context, landmark_validity, row_statistics, weak3d_cloud
from .landmarks import LandmarkFrame
from .profiles import Profile


class DriverMonitor:
    def __init__(self, config: DmsConfig | None = None, gaze_model=None, models_dir=None,
                 profiles: list[Profile] | None = None) -> None:
        self.cfg = (config or DmsConfig()).validate()
        self.model = None
        if gaze_model is None:
            from .gaze_model import GazeModel

            self.model = GazeModel(models_dir, tta=self.cfg.front_end.tta) if models_dir is not None else GazeModel(tta=self.cfg.front_end.tta)
        elif gaze_model is not False:
            self.model = gaze_model
        if self.model is not None:
            training_mean = self.model.stats_training_mean
        else:
            try:
                from .gaze_model import load_metadata

                training_mean = np.asarray(load_metadata()["subject_stats"]["training_mean"], dtype=np.float64)
            except Exception:  # pragma: no cover - bundle missing
                training_mean = np.asarray([0.3148, -0.0214, -0.2120, -0.9027])
        self.eye_gate = self.model.eye_gate if self.model is not None else (0.45, 0.65)
        fe = self.cfg.front_end
        self.stats = SubjectStatisticTracker(np.asarray(training_mean, dtype=np.float64), warmup=fe.stat_warmup_frames,
                                             window_s=fe.stat_window_s, lo=fe.stat_hist_lo, hi=fe.stat_hist_hi,
                                             bin_width=fe.stat_hist_bin)
        self.core = DmsCore(self.cfg, profiles)
        self.speed_kmh = math.nan
        self.yaw_rate_dps = math.nan
        self.local_min = math.nan
        self.last: EngineOutput | None = None

    # ------------------------------------------------------------------ control
    def reset(self) -> None:
        """A new trip."""

        self.stats.reset()
        self.core.reset()
        self.last = None

    def force_recalibration(self, t: float) -> None:
        self.core.force_recalibration(t)

    reset_calibration = force_recalibration

    def tag_last_alert(self, t: float):
        return self.core.tag_last_alert(t)

    def set_vehicle_speed(self, kmh: float | None) -> None:
        """Speed from GPS / CAN / a simulator; None = no speed source (the assumed speed applies)."""

        self.speed_kmh = math.nan if kmh is None else float(kmh)

    def set_yaw_rate(self, dps: float | None) -> None:
        self.yaw_rate_dps = math.nan if dps is None else float(dps)

    def set_local_time(self, minutes_since_midnight: float | None) -> None:
        self.local_min = math.nan if minutes_since_midnight is None else float(minutes_since_midnight)

    def trip_summary(self) -> dict:
        return self.core.trip_summary()

    def export_profile(self, now: float | None = None) -> Profile | None:
        return self.core.export_profile(time.time() if now is None else now)

    # ------------------------------------------------------------------ frames
    def process(self, frame: LandmarkFrame, brightness: float = math.nan, sharpness: float = math.nan) -> EngineOutput:
        started = time.perf_counter()
        t = float(frame.t)
        x = FrameInput(t=t, speed_kmh=self.speed_kmh, yaw_rate_dps=self.yaw_rate_dps, local_min=self.local_min)
        if frame.face_present and frame.landmarks is not None:
            lm = np.asarray(frame.landmarks, dtype=np.float64)
            try:
                cloud = weak3d_cloud(lm, frame.width, frame.height)
            except ValueError:
                cloud = None
            if cloud is not None:
                gaze = None
                if self.model is not None:
                    context = np.concatenate([camera_context(lm, frame.width, frame.height, self.cfg.front_end.focal_scale),
                                              self.stats.current()])
                    gaze, _ = self.model.predict(cloud, context, landmark_validity(lm))
                x = extract(t, lm, frame.width, frame.height, gaze, det_score=frame.score if frame.score > 0 else 1.0,
                            brightness=brightness, sharpness=sharpness, speed_kmh=self.speed_kmh,
                            yaw_rate_dps=self.yaw_rate_dps, local_min=self.local_min, eye_gate=self.eye_gate, cloud=cloud)
                # the subject statistic learns from open-eye frames only (the network context of later frames)
                prev_open = self.last.openness if self.last is not None else 1.0
                if not (prev_open < self.cfg.front_end.stat_min_openness):
                    self.stats.push(row_statistics(cloud), t)
        out = self.core.step(x)
        out.latency_ms = 1000.0 * (time.perf_counter() - started)
        self.last = out
        return out

    def process_input(self, x: FrameInput) -> EngineOutput:
        out = self.core.step(x)
        self.last = out
        return out
