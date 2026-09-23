"""``DriverMonitor``: one landmark frame in, the full monitoring state out (docs/DESIGN.md §7).

Pipeline per frame: landmarks -> cloud / context / validity / subject statistic -> gaze network
-> causal median of the gaze angles -> landmark features -> drowsiness -> gaze quality ->
forward-reference calibration -> attention rules -> face-presence state machine -> alert
arbitration.  ``process_prediction`` enters after the network (replays, parity tests).
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
import math
import time

import numpy as np

from .alerts import Event, EventType, Severity
from .attention import AttentionRules, AttentionState
from .calibration import ForwardReference, ReferenceState
from .config import DmsConfig
from .gaze_inputs import SubjectStatisticTracker, camera_context, landmark_validity, weak3d_cloud
from .landmarks import LandmarkFrame
from .util import angles_to_vector, angular_distance_deg, vector_to_angles

try:  # the sibling modules; fallbacks keep the package importable and testable without them
    from .features import FrameFeatures, compute_features
except ImportError:  # pragma: no cover
    from ._features_fallback import FrameFeatures, compute_features
try:
    from .drowsiness import DrowsinessTracker
except ImportError:  # pragma: no cover
    from ._drowsiness_fallback import DrowsinessTracker

DROWSINESS_TYPES = {EventType.DROWSY, EventType.SEVERE_DROWSY, EventType.FREQUENT_YAWNING, EventType.SLOW_BLINKS}
FAST_REPEAT_TYPES = {EventType.MICROSLEEP, EventType.SLEEP, EventType.EYES_CLOSED}


@dataclass
class GazeQuality:
    face_present: bool = False
    in_frame_fraction: float = 0.0
    eyes_open: bool = False
    eye_visibility: tuple[float, float] = (1.0, 1.0)
    head_speed_deg_s: float = 0.0
    usable: bool = False


@dataclass
class MonitorOutput:
    t: float
    face_present: bool
    gaze: list[float] | None = None
    gaze_yaw: float = math.nan
    gaze_pitch: float = math.nan
    rel_left: float = math.nan
    rel_up: float = math.nan
    zone: str = "UNKNOWN"
    zone_kind: str = "unknown"
    reference_yaw: float = math.nan
    reference_pitch: float = math.nan
    confidence: str = "NONE"
    admitted_s: float = 0.0
    concentration: float = 0.0
    calib_weight: float = 0.0
    head_yaw: float = math.nan
    head_pitch: float = math.nan
    head_dev_deg: float = math.nan
    quality: dict = field(default_factory=dict)
    buffer_s: float = 0.0
    offroad_30s: float = 0.0
    glance_s: float = 0.0
    prc: float | None = None
    openness: float = 1.0
    perclos: float | None = None
    blink_rate_per_min: float = 0.0
    blink_mean_duration_s: float = 0.0
    yawn_count: int = 0
    yawn_active: bool = False
    closure_s: float = 0.0
    drowsiness_score: float = 0.0
    drowsiness_level: str = "ALERT"
    # --- behaviour rework (docs/DESIGN.md §5, §6) ---
    glance_class: str = "none"         # forward / driving_task / lateral / cabin of the current glance, "none" when unknown
    exposure_60s: float = 0.0          # severity-weighted off-road seconds over the last 60 s (display)
    offroad_glances_60s: int = 0       # non-forward glances started within the last 60 s
    road_share_60s: float | None = None  # forward share of the calibrated usable time over 60 s
    head_pitch_dev: float = math.nan   # head pitch relative to the resting head pose (+ up)
    perclos_long: float | None = None  # PERCLOS over the long window (180 s)
    eyes_readable: bool = True         # False while the face is present but the eyes are unmeasurable
    events: list[Event] = field(default_factory=list)
    voiced: Event | None = None
    active_alerts: list[str] = field(default_factory=list)
    latency_ms: float = 0.0

    def to_dict(self) -> dict:
        d = {k: v for k, v in asdict(self).items() if k not in ("events", "voiced")}
        d["events"] = [e.to_dict() for e in self.events]
        d["voiced"] = self.voiced.to_dict() if self.voiced is not None else None
        for k, v in list(d.items()):
            if isinstance(v, float) and not math.isfinite(v):
                d[k] = None
        return d


class AlertArbiter:
    """One voiced alert per frame at most: the highest-priority audible event that is not in
    its per-type cooldown.  ``active`` lists the types heard from in the last ``hold`` seconds."""

    ACTIVE_HOLD_S = 3.0
    CRITICAL_REPEAT_S = 1.5

    def __init__(self, config: DmsConfig) -> None:
        self.cfg = config.alerts
        self.reset()

    def reset(self) -> None:
        self.last_voiced: dict[EventType, float] = {}
        self.last_seen: dict[EventType, float] = {}
        self.suppressed_until: dict[EventType, float] = {}
        self.vehicle_speed_kmh: float | None = None
        self.ack_times: list[float] = []
        self.last_voiced_any: tuple[int, float] | None = None   # (priority, t) of the last voiced alert

    def acknowledge(self, t: float) -> list[str]:
        """The driver acknowledged the current alert(s): every type voiced or seen within the
        active hold stays silent for ``ack_suppress_s`` (it keeps being logged)."""

        self.ack_times = [x for x in getattr(self, "ack_times", []) if t - x <= self.cfg.ack_abuse_window_s]
        if len(self.ack_times) >= self.cfg.ack_abuse_count:
            return []  # repeated presses do not silence the device
        self.ack_times.append(t)
        # the critical family (closed eyes) and a blinded camera can never be acknowledged away
        acked = [k for k, ts in self.last_seen.items() if t - ts <= self.ACTIVE_HOLD_S
                 and k not in FAST_REPEAT_TYPES and k != EventType.DRIVER_NOT_VISIBLE]
        for k in acked:
            self.suppressed_until[k] = t + self.cfg.ack_suppress_s
        return [k.value for k in acked]

    def set_vehicle_speed(self, kmh: float | None) -> None:
        self.vehicle_speed_kmh = None if kmh is None else float(kmh)

    def speed_gated(self, event_type: EventType) -> bool:
        """True when the vehicle is known to be (almost) stationary and this alert should stay silent."""

        if self.vehicle_speed_kmh is None or self.vehicle_speed_kmh >= self.cfg.speed_gate_kmh:
            return False
        return event_type not in (EventType.DRIVER_NOT_VISIBLE, EventType.PROLONGED_CLOSURE, EventType.MICROSLEEP, EventType.SLEEP, EventType.EYES_CLOSED)

    def cooldown(self, event_type: EventType) -> float:
        if event_type in FAST_REPEAT_TYPES:
            return self.CRITICAL_REPEAT_S
        if event_type in DROWSINESS_TYPES:
            return self.cfg.drowsiness_cooldown_s
        return self.cfg.alert_cooldown_s

    def update(self, t: float, events: list[Event]) -> tuple[Event | None, list[str]]:
        voiced: Event | None = None
        for e in sorted(events, key=lambda e: -e.priority):
            if e.severity == Severity.INFO:
                continue
            self.last_seen[e.type] = t
            if not e.extra.get("audible", True):
                continue
            if voiced is None:
                last = self.last_voiced.get(e.type)
                if t < self.suppressed_until.get(e.type, -1.0) or self.speed_gated(e.type):
                    continue
                # one audible alert at a time: a lower-priority alert waits while a higher one was just voiced
                if self.last_voiced_any is not None and e.priority < self.last_voiced_any[0] \
                        and t - self.last_voiced_any[1] < self.ACTIVE_HOLD_S:
                    continue
                if last is None or t - last >= self.cooldown(e.type):
                    voiced = e
                    self.last_voiced[e.type] = t
                    self.last_voiced_any = (e.priority, t)
        active = [k.value for k, ts in self.last_seen.items() if t - ts <= self.ACTIVE_HOLD_S]
        from .alerts import PRIORITY
        active.sort(key=lambda name: -PRIORITY.get(EventType(name), 0))
        return voiced, active


class DriverMonitor:
    def __init__(self, config: DmsConfig | None = None, gaze_model=None, models_dir=None) -> None:
        self.cfg = config or DmsConfig()
        self.cfg.validate()
        self.model = None
        if gaze_model is None:
            from .gaze_model import GazeModel

            self.model = GazeModel(models_dir) if models_dir is not None else GazeModel(tta=self.cfg.front_end.tta)
            if models_dir is not None:
                self.model.tta = bool(self.cfg.front_end.tta)
                if self.model.tta and self.model.permutation is None:
                    from .gaze_model import load_permutation

                    self.model.permutation = load_permutation(models_dir)
        elif gaze_model is not False:
            self.model = gaze_model
        training_mean = self.model.stats_training_mean if self.model is not None else np.zeros(4)
        if self.model is None:
            try:
                from .gaze_model import load_metadata

                training_mean = np.asarray(load_metadata()["subject_stats"]["training_mean"], dtype=np.float64)
            except Exception:  # pragma: no cover - bundle missing
                training_mean = np.asarray([0.3148, -0.0214, -0.2120, -0.9027])
        self.training_mean = np.asarray(training_mean, dtype=np.float64)
        self.eye_gate = self.model.eye_gate if self.model is not None else (0.45, 0.65)
        fe = self.cfg.front_end
        self.stats = SubjectStatisticTracker(self.training_mean, warmup=fe.stat_warmup_frames, window_s=fe.stat_window_s,
                                             lo=fe.stat_hist_lo, hi=fe.stat_hist_hi, bin_width=fe.stat_hist_bin)
        self.calibration = ForwardReference(self.cfg)
        self.attention = AttentionRules(self.cfg)
        self.drowsiness = DrowsinessTracker(self.cfg)
        self.arbiter = AlertArbiter(self.cfg)
        self.reset_runtime()

    def reset_runtime(self) -> None:
        self.t_prev_step: float | None = None
        self.dt_typical: float | None = None
        self.t_last: float | None = None
        self.last_face_t: float | None = None
        self.absent_last_emit: float | None = None
        self.absent_voiced = False
        self.prev_head_dir: np.ndarray | None = None
        self.prev_head_t: float | None = None
        self.prev_head_dev: float | None = None
        self.prev_head_pitch_dev: float | None = None
        self.unreadable_since: float | None = None
        self.unreadable_emitted = False
        self.gaze_window: deque[tuple[float, float, float]] = deque()

    def reset(self) -> None:
        """Full reset (manual re-calibration): every tracker starts over."""

        self.stats.reset()
        self.calibration.reset()
        self.attention.reset()
        self.drowsiness.reset()
        self.arbiter.reset()
        self.reset_runtime()

    # ------------------------------------------------------------------ entry points
    def reset_calibration(self) -> None:
        """Forget the forward reference only (the demo's C key / a serial command on the ESP32)."""

        self.calibration.reset()

    def acknowledge(self, t: float) -> list[str]:
        """Driver acknowledged the active alert(s) (button / key): silence them for ack_suppress_s."""

        return self.arbiter.acknowledge(t)

    def set_vehicle_speed(self, kmh: float | None) -> None:
        """Optional vehicle speed (CAN / GPS); None = unknown, rules stay fully active."""

        self.arbiter.set_vehicle_speed(kmh)

    def process(self, frame: LandmarkFrame) -> MonitorOutput:
        started = time.perf_counter()
        t = float(frame.t)
        gaze = rotation = None
        feat = FrameFeatures(t=t, face_present=False)
        if frame.face_present and frame.landmarks is not None:
            try:
                lm = np.asarray(frame.landmarks, dtype=np.float64)
                cloud = weak3d_cloud(lm, frame.width, frame.height)
                context3 = camera_context(lm, frame.width, frame.height, self.cfg.front_end.focal_scale)
                validity = landmark_validity(lm)
                if self.model is not None:
                    context = np.concatenate([context3, self.stats.current()])
                    gaze, rotation = self.model.predict(cloud, context, validity)
                feat = compute_features(t, lm, frame.width, frame.height, cloud, validity, rotation, self.eye_gate)
            except ValueError:
                feat = FrameFeatures(t=t, face_present=False)
        out = self._step(t, gaze, rotation, feat)
        out.latency_ms = 1000.0 * (time.perf_counter() - started)
        return out

    def process_prediction(self, t: float, gaze_vec: np.ndarray | None, rotation: np.ndarray | None, feat) -> MonitorOutput:
        """Enter after the network: ``feat`` is a FrameFeatures (face_present False when no face)."""

        started = time.perf_counter()
        out = self._step(float(t), None if gaze_vec is None else np.asarray(gaze_vec, dtype=np.float64), rotation, feat)
        out.latency_ms = 1000.0 * (time.perf_counter() - started)
        return out

    # ------------------------------------------------------------------ the step
    def _filtered_gaze(self, t: float, gaze: np.ndarray | None) -> np.ndarray | None:
        window = self.cfg.front_end.gaze_median_window_s
        if gaze is None:
            self.gaze_window.clear()
            return None
        yaw, pitch = vector_to_angles(gaze)
        self.gaze_window.append((t, yaw, pitch))
        while self.gaze_window and self.gaze_window[0][0] < t - window:
            self.gaze_window.popleft()
        if len(self.gaze_window) < 2:
            return np.asarray(gaze, dtype=np.float64)
        ys = sorted(v[1] for v in self.gaze_window)
        ps = sorted(v[2] for v in self.gaze_window)
        n = len(ys)
        my = ys[n // 2] if n % 2 else 0.5 * (ys[n // 2 - 1] + ys[n // 2])
        mp = ps[n // 2] if n % 2 else 0.5 * (ps[n // 2 - 1] + ps[n // 2])
        return angles_to_vector(my, mp)

    def _step(self, t: float, gaze: np.ndarray | None, rotation, feat) -> MonitorOutput:
        # frame-period-proof accumulators: every tracker clips dt to max(max_dt_s, factor x the
        # typical period) so a 0.2-fps device still accumulates real seconds (review P0-1)
        fe = self.cfg.front_end
        if self.t_prev_step is not None and t < self.t_prev_step - 1.0:
            self.reset()   # the clock went backwards: a stream restart, every tracker starts over
        raw_dt = 0.0 if self.t_prev_step is None else max(0.0, t - self.t_prev_step)
        if raw_dt > 0.0 and (self.dt_typical is None or raw_dt <= max(1.0, fe.dt_gap_factor * self.dt_typical)):
            self.dt_typical = raw_dt if self.dt_typical is None else 0.9 * self.dt_typical + 0.1 * raw_dt
        self.t_prev_step = t
        eff_dt = max(fe.max_dt_s, fe.dt_clip_period_factor * (self.dt_typical or 0.0))
        self.calibration.max_dt = self.attention.max_dt = self.drowsiness.max_dt = eff_dt
        cfg = self.cfg
        events: list[Event] = []
        face_present = bool(getattr(feat, "face_present", False))
        out = MonitorOutput(t=t, face_present=face_present)
        self.t_last = t

        # drowsiness first: it decides whether the eyes are open (gaze usability).  It gets THIS
        # frame's head deviation against the resting head pose learned so far: a lowered-lid look
        # down must be recognised on the frame the lids drop, not a frame later (1 s on a slow device)
        head_dir = getattr(feat, "head_dir", None)
        pre_dev = self.calibration.head_deviation(head_dir) if face_present else None
        dstate = self.drowsiness.update(t, feat, None if pre_dev is None else pre_dev[0],
                                        head_pitch_dev=None if pre_dev is None else pre_dev[1])
        events.extend(getattr(dstate, "events", []) or [])
        eyes_open = bool(getattr(dstate, "eyes_open", True)) if face_present else False

        # head speed for the quality record
        head_speed = 0.0
        if head_dir is not None and self.prev_head_dir is not None and self.prev_head_t is not None and t - self.prev_head_t > 1e-3:
            head_speed = angular_distance_deg(head_dir, self.prev_head_dir) / (t - self.prev_head_t)
        if head_dir is not None:
            self.prev_head_dir, self.prev_head_t = np.asarray(head_dir, dtype=np.float64), t
        elif not face_present:
            self.prev_head_dir = None

        filtered = self._filtered_gaze(t, gaze if face_present else None)
        in_frame = float(getattr(feat, "in_frame_fraction", 0.0)) if face_present else 0.0
        quality = GazeQuality(
            face_present=face_present, in_frame_fraction=in_frame, eyes_open=eyes_open,
            eye_visibility=tuple(getattr(feat, "eye_visibility", (1.0, 1.0))), head_speed_deg_s=head_speed,
            usable=bool(face_present and filtered is not None and in_frame >= cfg.front_end.min_in_frame_fraction and eyes_open),
        )

        # subject statistic: eyes-open frames only (the context of the NEXT frames)
        stats = getattr(feat, "stats", None)
        if face_present and eyes_open and stats is not None and np.all(np.isfinite(stats)):
            self.stats.push(stats, t)

        # calibration
        rstate: ReferenceState = self.calibration.update(t, filtered if quality.usable else None, quality, feat)
        for e in rstate.events:
            events.append(e)
            if e.type == EventType.DRIVER_CHANGE:
                self.stats.reset()
                self.drowsiness.reset()
                self.attention.reset()
            elif e.type == EventType.CAMERA_MOVED:
                # a seat / camera move may be a driver swap without a face gap: the eye baselines
                # and the subject statistic belong to whoever sat there before
                self.stats.reset()
                self.drowsiness.reset()
                self.attention.reset()

        rel = None
        if quality.usable and rstate.reference is not None and filtered is not None:
            rel = self.calibration.relative_angles(filtered)
        head_dev = self.calibration.head_deviation(head_dir) if face_present else None
        self.prev_head_dev = head_dev[0] if head_dev is not None else None
        self.prev_head_pitch_dev = head_dev[1] if head_dev is not None else None

        astate: AttentionState = self.attention.update(
            t, rel, quality.usable, None if head_dev is None else head_dev[0], None if head_dev is None else head_dev[1], rstate.confidence,
            speed_kmh=self.arbiter.vehicle_speed_kmh,
        )
        events.extend(astate.events)

        # face-presence state machine
        if face_present:
            self.last_face_t = t
            self.absent_last_emit = None
            self.absent_voiced = False
        elif self.last_face_t is not None:
            absent = t - self.last_face_t
            due = (self.absent_last_emit is None and absent >= cfg.alerts.driver_absent_s) \
                or (self.absent_last_emit is not None and not self.absent_voiced and absent >= cfg.alerts.driver_absent_alert_s) \
                or (self.absent_voiced and t - self.absent_last_emit >= cfg.alerts.driver_absent_repeat_s)
            if due:
                self.absent_last_emit = t
                audible = absent >= cfg.alerts.driver_absent_alert_s
                self.absent_voiced = self.absent_voiced or audible
                events.append(Event(EventType.DRIVER_NOT_VISIBLE, t, self.last_face_t, value=absent, extra={"audible": audible}))

        # eyes unreadable (sunglasses, hidden iris): the face is tracked but no eye can be measured;
        # the gaze and closure rules are silent, only the head rules run - report it once per episode
        eyes_readable = True
        if face_present:
            ear_near = float(getattr(feat, "ear_near", math.nan))
            ear = float(getattr(feat, "ear", math.nan))
            eyes_readable = math.isfinite(ear_near) or math.isfinite(ear)
        if face_present and not eyes_readable:
            if self.unreadable_since is None:
                self.unreadable_since = t
            if not self.unreadable_emitted and t - self.unreadable_since >= cfg.alerts.eyes_unreadable_s:
                self.unreadable_emitted = True
                events.append(Event(EventType.EYES_UNREADABLE, t, self.unreadable_since, value=t - self.unreadable_since))
        else:
            self.unreadable_since, self.unreadable_emitted = None, False

        if self.cfg.alerts.microsleep_needs_calibration and rstate.confidence == "NONE":
            for e in events:
                if e.type == EventType.MICROSLEEP:
                    e.extra["audible"] = False  # not yet driving as far as we can tell (no speed input)
        voiced, active = self.arbiter.update(t, events)

        # assemble
        if filtered is not None:
            out.gaze = [float(v) for v in filtered]
            out.gaze_yaw, out.gaze_pitch = vector_to_angles(filtered)
        if rel is not None:
            out.rel_left, out.rel_up = astate.left_deg, astate.up_deg
        out.zone, out.zone_kind = astate.zone, astate.zone_kind
        out.reference_yaw, out.reference_pitch = rstate.yaw, rstate.pitch
        out.confidence, out.admitted_s, out.concentration, out.calib_weight = rstate.confidence, rstate.admitted_s, rstate.concentration, rstate.weight
        out.head_yaw = float(getattr(feat, "head_yaw", math.nan))
        out.head_pitch = float(getattr(feat, "head_pitch", math.nan))
        out.head_dev_deg = head_dev[0] if head_dev is not None else math.nan
        out.quality = asdict(quality)
        out.buffer_s, out.offroad_30s, out.glance_s, out.prc = astate.buffer_s, astate.offroad_30s, astate.glance_s, astate.prc
        out.openness = float(getattr(dstate, "openness", 1.0))
        out.perclos = getattr(dstate, "perclos", None)
        out.blink_rate_per_min = float(getattr(dstate, "blink_rate_per_min", 0.0))
        out.blink_mean_duration_s = float(getattr(dstate, "blink_mean_duration_s", 0.0))
        out.yawn_count = int(getattr(dstate, "yawn_count_window", 0))
        out.yawn_active = bool(getattr(dstate, "yawn_active", False))
        out.closure_s = float(getattr(dstate, "closure_duration_s", 0.0))
        out.drowsiness_score = float(getattr(dstate, "score", 0.0))
        out.drowsiness_level = str(getattr(dstate, "level", "ALERT"))
        out.glance_class = str(getattr(astate, "glance_class", "none"))
        out.exposure_60s = float(getattr(astate, "exposure_60s", 0.0))
        out.offroad_glances_60s = int(getattr(astate, "offroad_glances_60s", 0))
        out.road_share_60s = getattr(astate, "road_share_60s", None)
        out.head_pitch_dev = head_dev[1] if head_dev is not None else math.nan
        out.perclos_long = getattr(dstate, "perclos_long", None)
        out.eyes_readable = eyes_readable
        out.events, out.voiced, out.active_alerts = events, voiced, active
        return out
