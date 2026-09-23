"""dms-core: the decision engine (spec "System architecture").

One ``FrameInput`` (features + vehicle context) in, one ``EngineOutput`` (state + events + what
to sound) out.  It never sees pixels; the same logic runs in C on the ESP32
(``firmware/components/dms_core``, parity-tested against this file).  Per frame:

  timing (frame period, dt clip, stream gaps) -> vehicle context -> quality state
  (TRACKING / HEAD_ONLY / LOST) -> eye closure (openness, closure clock) -> gaze pipeline
  (median filter, blink hold, head-pose fallback, look-back after a fast turn) -> calibration
  (Stage 1, EMA, camera bump, driver change, profile warm start) -> driver-relative gaze and zone
  (hysteresis, widening, turn / curve extension) -> distraction D1-D3 -> drowsiness F1-F4, yawns,
  nods, PERCLOS -> fatigue score -> monitoring-limited notice -> alert manager (tiers, D4,
  F3 no-return, anti-annoyance) -> zone learning -> trip statistics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .alert_manager import AlertManager, AlertView
from .alerts import SOUND_NAMES, Event, EventType, Tier
from .calibration import CALIBRATED, CalibFrame, Calibration
from .config import DRAIN_FAR, ON_ROAD, DmsConfig
from .context import VehicleContext
from .distraction import HEAD, LOOK_BACK, NONE, VALID, Distraction, DistractionStats, GazeView
from .drowsiness import HEAD_ONLY, LOST, TRACKING, Drowsiness, EyeView
from .face_geometry import SIGNATURE_LEN
from .fatigue import Fatigue
from .features import FrameInput
from .profiles import Profile
from .util import angles_to_vector, reference_rotation, vector_to_angles
from .zone_learning import Fixation, ZoneLearner
from .windows import CAP_HEAD_SPEED, capped_append
from .zones import ZoneMap, driver_frame_sign, vehicle_left_sign

MEDIAN_CAP = 16
HEAD_SPEED_WINDOW_S = 0.5


@dataclass
class EngineOutput:
    t: float
    quality: str = LOST
    gaze_mode: str = NONE
    fps: float = 0.0
    gaze_yaw: float = math.nan          # smoothed camera-frame gaze
    gaze_pitch: float = math.nan
    head_yaw: float = math.nan          # camera frame
    head_pitch: float = math.nan
    head_roll: float = math.nan
    head_rel_yaw: float = math.nan      # driver-relative (passenger +) from the resting head pose
    head_rel_pitch: float = math.nan
    rel_yaw: float = math.nan           # driver-relative gaze (passenger +) from the road centre
    rel_pitch: float = math.nan
    zone: str = ""
    zone_category: str = ""
    calib_status: str = "NONE"
    calib_source: str = "none"
    calibrated: bool = False
    centre_yaw: float = math.nan
    centre_pitch: float = math.nan
    radius: float = math.nan
    calib_progress: float = 0.0
    warmup: bool = True
    speed_kmh: float = 0.0
    speed_known: bool = False
    buffer_s: float = 0.0
    buffer_max_s: float = 0.0
    glance_s: float = 0.0
    vats_s: float = 0.0
    prc: float = math.nan
    openness: float = math.nan
    eyes_closed: bool = False
    closure_s: float = 0.0
    perclos: float = math.nan
    blink_rate_pm: float = 0.0
    yawns_15min: float = 0.0
    fatigue_score: float = 0.0
    fatigue_level: str = "ALERT"
    fatigue_active: bool = False
    sound: int = 0                      # continuous pattern: none / warning / critical
    chime: bool = False                 # an advisory chime to play once, now
    critical_level: int = 0
    latency_ms: float = 0.0
    events: list = field(default_factory=list)

    @property
    def sound_name(self) -> str:
        return SOUND_NAMES[self.sound]

    def to_dict(self) -> dict:
        d = {}
        for k, v in self.__dict__.items():
            if k == "events":
                continue
            if isinstance(v, float):
                d[k] = round(v, 4) if math.isfinite(v) else None
            else:
                d[k] = v
        d["sound"] = self.sound_name
        d["events"] = [e.to_dict() for e in self.events]
        return d


class TripStats:
    def __init__(self) -> None:
        self.counts: dict[str, int] = {}
        self.audible: dict[str, int] = {}
        self.tags: dict[str, int] = {}
        self.first_calibrated_t = math.nan
        self.critical = 0
        self.warnings = 0

    def add(self, e: Event) -> None:
        k = e.type.value
        self.counts[k] = self.counts.get(k, 0) + 1
        if e.audible:
            self.audible[k] = self.audible.get(k, 0) + 1
            if e.tier == Tier.CRITICAL:
                self.critical += 1
            elif e.tier == Tier.WARNING:
                self.warnings += 1
        if e.type == EventType.NUISANCE_TAG:
            self.tags[e.detail] = self.tags.get(e.detail, 0) + 1


class DmsCore:
    def __init__(self, cfg: DmsConfig | None = None, profiles: list[Profile] | None = None) -> None:
        self.cfg = (cfg or DmsConfig()).validate()
        self.profiles: list[Profile] = list(profiles or [])
        self.zones = ZoneMap(self.cfg)
        self.context = VehicleContext(self.cfg)
        self.calibration = Calibration(self.cfg)
        self.distraction = Distraction(self.cfg, [z.name for z in self.cfg.zones])
        self.drowsiness = Drowsiness(self.cfg)
        self.fatigue = Fatigue(self.cfg)
        self.alerts = AlertManager(self.cfg)
        self.learner = ZoneLearner(self.cfg)
        self.sign = driver_frame_sign(self.cfg)
        self.left_sign = vehicle_left_sign(self.cfg)
        self.road_centre = next(i for i, z in enumerate(self.cfg.zones) if z.shape == "circle")
        self.reset()

    # ------------------------------------------------------------------ trip control
    def reset(self) -> None:
        """A new trip (power-on, a new drive in the app)."""

        self.context.reset()
        self.calibration.reset()
        self.distraction.reset()
        self.distraction.stats = DistractionStats()     # trip statistics (kept across a driver change, not across trips)
        self.drowsiness.reset()
        self.fatigue.reset()
        self.alerts.reset()
        self.zones.reset_learned()
        self.stats = TripStats()
        self.t_prev = math.nan
        self.period = 0.0
        self.pending_tag: Event | None = None
        self.pending_events: list[Event] = []
        self._reset_gaze()
        self.last_face_t = math.nan
        self.last_face_head = (math.nan, math.nan)
        self.head_hist: list[tuple[float, float]] = []
        self.prev_head: tuple[float, float, float] | None = None
        self.unmonitored_s = 0.0
        self.limited_emitted = False
        self.monitored_run = 0.0
        self.profile: Profile | None = None
        self.match_done = False
        self.learner.fixations = []
        self.learner.drive = 1
        self.learner.reset_candidate()
        self.learner.last_run_t = math.nan
        self.last_output: EngineOutput | None = None
        if self.profiles:
            self._apply_profile(max(self.profiles, key=lambda p: p.last_used), matched=False)

    def _reset_gaze(self) -> None:
        self.med: list[tuple[float, float, float]] = []
        self.held: tuple[float, float, int] | None = None     # (rel yaw, rel pitch, zone) of the last valid gaze
        self.zone = -1
        self.look_back_until = math.nan
        self.look_back_zone = -1
        self.last_rel_pitch = math.nan

    def force_recalibration(self, t: float) -> None:
        """Button long press / app: restart Stage 1 (driver baselines kept)."""

        self.calibration.force_restart()
        self.pending_events.append(Event(EventType.CALIBRATION_RESET, t, t))

    def tag_last_alert(self, t: float) -> Event | None:
        """The driver says the last alert was wrong: logged for tuning, never disables anything."""

        e = self.alerts.tag_last(t)
        if e is not None:
            self.pending_events.append(e)
        return e

    def _apply_profile(self, p: Profile, matched: bool) -> None:
        self.profile = p
        self.calibration.apply_profile(p.yaw, p.pitch, p.radius, p.head_yaw, p.head_pitch, p.ear_open, p.mar_neutral,
                                       p.mouth_w_neutral)
        self.zones.reset_learned()
        for name, (yc, pc, yr, pr) in p.zones.items():
            i = self.zones.index_of(name)
            if i < len(self.zones.zones):
                self.zones.set_learned(i, yc, pc, yr, pr)
        self.learner.fixations = [Fixation(*fx[:3], int(fx[3])) for fx in p.fixations]
        self.learner.drive = p.drives + 1

    def export_profile(self, now: float = 0.0) -> Profile | None:
        """The current driver's profile (None until calibrated once)."""

        cs = self.calibration.state
        if cs.status != CALIBRATED:
            return self.profile
        sig = self.calibration.signature()
        pid = self.profile.id if self.profile is not None else (max((p.id for p in self.profiles), default=0) + 1)
        p = Profile(id=pid)
        p.signature = list(sig) if sig is not None else (list(self.profile.signature) if self.profile else [math.nan] * SIGNATURE_LEN)
        p.yaw, p.pitch, p.radius = cs.yaw, cs.pitch, cs.radius
        p.head_yaw, p.head_pitch = cs.head_yaw, cs.head_pitch
        p.ear_open, p.mar_neutral, p.mouth_w_neutral = cs.ear_open, cs.mar_neutral, cs.mouth_w_neutral
        p.zones = {z.name: [z.yaw_c, z.pitch_c, z.yaw_r, z.pitch_r] for z in self.zones.zones if z.shape == "ellipse"}
        p.fixations = [[f.yaw, f.pitch, f.dur, f.drive] for f in self.learner.fixations]
        p.drives = self.learner.drive
        p.last_used = now
        return p

    def end_trip(self, t: float) -> list[Event]:
        """Trip end (power loss is handled by the periodic saves): final zone learning."""

        return self.learner.run(t, self.zones)

    # ------------------------------------------------------------------ helpers
    def _median_push(self, t: float, yaw: float, pitch: float) -> tuple[float, float]:
        sm = self.cfg.smoothing
        self.med.append((t, yaw, pitch))
        while self.med and (self.med[0][0] < t - sm.median_window_s or len(self.med) > sm.median_max_samples):
            del self.med[0]
        ys = sorted(m[1] for m in self.med)
        ps = sorted(m[2] for m in self.med)
        n = len(ys)
        if n % 2:
            return ys[n // 2], ps[n // 2]
        return 0.5 * (ys[n // 2 - 1] + ys[n // 2]), 0.5 * (ps[n // 2 - 1] + ps[n // 2])

    def _timing(self, t: float) -> tuple[float, bool]:
        tm = self.cfg.timing
        if not math.isfinite(self.t_prev):
            self.t_prev = t
            return 0.0, False
        raw = max(0.0, t - self.t_prev)
        self.t_prev = t
        if raw > 0.0 and (self.period <= 0.0 or raw <= max(1.0, tm.dt_gap_factor * self.period)):
            self.period = raw if self.period <= 0.0 else 0.9 * self.period + 0.1 * raw
        clip = max(tm.max_dt_s, tm.dt_clip_period_factor * self.period)
        gap = raw > clip and raw >= tm.gap_reset_s
        return min(raw, clip), gap

    # ------------------------------------------------------------------ the step
    def step(self, x: FrameInput) -> EngineOutput:
        cfg = self.cfg
        t = x.t
        if math.isfinite(self.t_prev) and t < self.t_prev - 1.0:
            self.reset()                                  # the clock went backwards: a new stream
        dt, gap = self._timing(t)
        out = EngineOutput(t=t)
        events: list[Event] = self.pending_events
        self.pending_events = []
        ctx = self.context.update(t, dt, x.speed_kmh, x.yaw_rate_dps, x.local_min)
        out.speed_kmh, out.speed_known = ctx.speed_kmh, ctx.speed_known
        out.fps = 1.0 / self.period if self.period > 0.0 else 0.0
        cs = self.calibration.state
        q = cfg.quality

        # --- quality state
        face = x.face and math.isfinite(x.head_yaw)
        if not face or not (x.det_score >= q.min_detector_score) or not (x.in_frame >= q.lost_in_frame_fraction):
            quality = LOST
        else:
            eyes_ok = ((math.isfinite(x.ear_r) and x.vis_r >= q.min_eye_visibility)
                       or (math.isfinite(x.ear_l) and x.vis_l >= q.min_eye_visibility))
            gaze_ok = math.isfinite(x.gaze_yaw) and math.isfinite(x.gaze_pitch) and x.gaze_age <= q.gaze_max_age_s
            light_ok = not (x.brightness < q.min_brightness) and not (q.min_sharpness > 0.0 and x.sharpness < q.min_sharpness)
            if abs(x.head_yaw) <= q.max_head_yaw_deg and eyes_ok and gaze_ok and light_ok and x.in_frame >= q.min_in_frame_fraction:
                quality = TRACKING
            else:
                quality = HEAD_ONLY
        out.quality = quality

        # --- head pose: relative to the resting pose, angular speed
        head_rel_yaw = head_rel_pitch = math.nan
        if face:
            out.head_yaw, out.head_pitch, out.head_roll = x.head_yaw, x.head_pitch, x.head_roll
            if math.isfinite(cs.head_yaw):
                head_rel_yaw = self.sign * (x.head_yaw - cs.head_yaw)
                head_rel_pitch = x.head_pitch - cs.head_pitch
            if self.prev_head is not None and t - self.prev_head[0] > 1e-6:
                a = angles_to_vector(x.head_yaw, x.head_pitch)
                b = angles_to_vector(self.prev_head[1], self.prev_head[2])
                dot = min(1.0, max(-1.0, a[0] * b[0] + a[1] * b[1] + a[2] * b[2]))
                capped_append(self.head_hist, (t, math.degrees(math.acos(dot)) / (t - self.prev_head[0])), CAP_HEAD_SPEED)
            self.prev_head = (t, x.head_yaw, x.head_pitch)
            self.last_face_t = t
            self.last_face_head = (head_rel_yaw, head_rel_pitch)
        else:
            self.prev_head = None
        while self.head_hist and self.head_hist[0][0] < t - HEAD_SPEED_WINDOW_S:
            del self.head_hist[0]
        head_speed = 0.0
        for _, v in self.head_hist:
            if v > head_speed:
                head_speed = v
        out.head_rel_yaw, out.head_rel_pitch = head_rel_yaw, head_rel_pitch

        # --- eyes (before the gaze: a closed eye holds or voids the gaze)
        d = cfg.drowsiness
        look_down = ((math.isfinite(head_rel_pitch) and head_rel_pitch < -d.look_down_deg)
                     or (math.isfinite(self.last_rel_pitch) and self.last_rel_pitch < -d.look_down_deg))
        ev, eye = self.drowsiness.eyes(EyeView(t, dt, quality, x.ear_r, x.ear_l, x.eye_w_r, x.eye_w_l, x.vis_r, x.vis_l,
                                               x.head_yaw, cs.ear_open, look_down, self.period, gap), ctx)
        events.extend(ev)
        out.openness, out.eyes_closed, out.closure_s = eye.openness, eye.closed, eye.closure_s

        # --- gaze pipeline
        mode = NONE
        gy = gp = math.nan
        fresh = False
        if gap:
            self._reset_gaze()
        if quality == TRACKING:
            if eye.closed:
                self.med = []
                if eye.closure_s < cfg.smoothing.blink_hold_s and self.held is not None:
                    mode = VALID
                elif eye.look_down and math.isfinite(head_rel_yaw) and cs.has_centre:
                    mode = HEAD       # lowered lids while looking down: the head still says where (spec: D1's job)
            else:
                gy, gp = self._median_push(t, x.gaze_yaw, x.gaze_pitch)
                mode, fresh = VALID, True
        else:
            self.med = []
            if quality == HEAD_ONLY and math.isfinite(head_rel_yaw) and cs.has_centre:
                mode = HEAD
            elif quality == LOST:
                if (math.isfinite(self.last_face_t) and t - self.last_face_t <= q.lost_turn_window_s
                        and not math.isfinite(self.look_back_until)):
                    ly = self.last_face_head[0]
                    if head_speed >= q.lost_turn_speed_dps or (math.isfinite(ly) and abs(ly) >= q.lost_turn_yaw_deg):
                        self.look_back_until = t + q.lost_turn_max_s
                        side = ly if math.isfinite(ly) else 0.0
                        self.look_back_zone = self.zones.index_of("FAR_LATERAL_PASSENGER" if side > 0.0 else "FAR_LATERAL_DRIVER")
                        events.append(Event(EventType.LOOK_BACK, t, self.last_face_t, value=head_speed))
                if math.isfinite(self.look_back_until) and t <= self.look_back_until and cs.has_centre:
                    mode = LOOK_BACK
        if quality != LOST:
            self.look_back_until = math.nan
        out.gaze_yaw, out.gaze_pitch = gy, gp

        # --- calibration
        frontal = math.isfinite(x.head_yaw) and abs(x.head_yaw) <= cfg.calibration.frontal_head_yaw_deg
        ear_read = math.nan
        if frontal:
            vals = [e for e, v in ((x.ear_r, x.vis_r), (x.ear_l, x.vis_l)) if math.isfinite(e) and v >= q.min_eye_visibility]
            if vals:
                ear_read = sum(vals) / len(vals)
        sig = x.sig if x.face and all(math.isfinite(v) for v in x.sig) else None
        cf = CalibFrame(t, dt, face, quality == TRACKING, fresh, gy, gp, x.head_yaw, x.head_pitch, frontal, ear_read,
                        x.mar, x.mouth_w, sig, x.iod, x.box_x, x.box_y, ctx.calib_ok, ctx.straight, ctx.stationary,
                        ctx.speed_known, self.period)
        cev = self.calibration.update(cf)
        for e in cev:
            if e.type == EventType.DRIVER_CHANGE:
                self._driver_change()
            elif e.type == EventType.CAMERA_BUMP:
                self._reset_gaze()
            elif e.type == EventType.CALIBRATED and not math.isfinite(self.stats.first_calibrated_t):
                self.stats.first_calibrated_t = ctx.trip_s
        events.extend(cev)
        cs = self.calibration.state
        events.extend(self._match_profile(t))

        # --- driver-relative direction and zone
        calibrated = cs.status == CALIBRATED
        warmup = ctx.drive_s < cfg.alerts.warmup_s
        out.calibrated, out.warmup = calibrated, warmup
        ry = rp = math.nan
        zone = -1
        if cs.has_centre:
            widen = (cfg.calibration.uncalibrated_widen_deg if (not calibrated or warmup) else 0.0)
            if mode == HEAD:
                widen += cfg.calibration.uncalibrated_widen_deg
            ext_left, ext_right = ctx.ext_left_deg, ctx.ext_right_deg
            ext_pos, ext_neg = (ext_left, ext_right) if self.left_sign > 0 else (ext_right, ext_left)
            if mode == VALID and fresh:
                rel = reference_rotation(angles_to_vector(cs.yaw, cs.pitch)).T @ angles_to_vector(gy, gp)
                a, b = vector_to_angles(rel)
                ry, rp = self.sign * a, b
                self.last_rel_pitch = rp
                gain = cfg.distraction.head_pitch_gaze_gain
                if (gain > 0.0 and math.isfinite(head_rel_pitch) and head_rel_pitch <= -cfg.distraction.head_pitch_fuse_deg
                        and rp <= -cfg.distraction.head_pitch_fuse_gaze_deg and gain * head_rel_pitch < rp):
                    rp = gain * head_rel_pitch
                zone = self.zones.classify(ry, rp, cs.radius, widen, ext_pos, ext_neg, self.zone)
                self.held = (ry, rp, zone)
            elif mode == VALID and self.held is not None:
                ry, rp, zone = self.held
            elif mode == VALID:
                mode = NONE            # a camera bump reset the held gaze during a blink
            elif mode == HEAD:
                ry, rp = q.head_only_gain * head_rel_yaw, q.head_only_gain * head_rel_pitch
                zone = self.zones.classify(ry, rp, cs.radius, widen, ext_pos, ext_neg, self.zone)
            elif mode == LOOK_BACK:
                zone = self.look_back_zone
        else:
            if mode != NONE:
                mode = NONE
        if mode == NONE:
            zone = -1
        if zone >= 0:
            self.zone = zone
        info = self.zones.info(zone) if zone >= 0 else None
        out.gaze_mode = mode
        out.rel_yaw, out.rel_pitch = ry, rp
        out.zone = info.name if info else ""
        out.zone_category = info.category if info else ""
        out.calib_status, out.calib_source = cs.status, cs.source
        out.centre_yaw, out.centre_pitch = (cs.yaw, cs.pitch) if cs.has_centre else (math.nan, math.nan)
        out.radius = cs.radius
        out.calib_progress = 1.0 if calibrated else min(1.0, cs.qual_s / cfg.calibration.collect_s)

        # --- distraction
        gv = GazeView(t, dt, mode, zone, info.name if info else "", info.category if info else "",
                      info.drain if info else "none", ry, rp, head_speed, calibrated, gap)
        dev, ds = self.distraction.update(gv, ctx)
        events.extend(dev)
        out.buffer_s, out.buffer_max_s, out.glance_s, out.vats_s, out.prc = ds.buffer_s, ds.buffer_max_s, ds.glance_s, ds.vats_s, ds.prc

        # --- drowsiness (rest) and fatigue
        rev, dstate = self.drowsiness.rules(t, dt, quality, x.mar, x.mouth_w, cs.mar_neutral, cs.mouth_w_neutral,
                                            head_rel_pitch, self.period, gap, ctx)
        events.extend(rev)
        out.perclos, out.blink_rate_pm, out.yawns_15min = dstate.perclos, dstate.blink_rate_pm, dstate.yawns_15min
        gaze_rel = (ry, rp) if (mode == VALID and fresh and calibrated) else None
        fev, fstate = self.fatigue.update(t, ctx, dstate.perclos, self.drowsiness.new_blinks, self.drowsiness.new_nod,
                                          self.drowsiness.new_yawn, gaze_rel, out.fps, self.drowsiness.last_microsleep_t,
                                          self.drowsiness.last_repeat_t)
        self.drowsiness.new_blinks = []
        events.extend(fev)
        out.fatigue_score, out.fatigue_level, out.fatigue_active = fstate.score, fstate.level, fstate.active

        # --- monitoring-limited notice (quality gate, Euro NCAP 10-s notice)
        unmonitored = quality == HEAD_ONLY or (quality == LOST and mode != LOOK_BACK)
        if unmonitored and ctx.alert_ok:
            self.unmonitored_s += dt
            self.monitored_run = 0.0
            if self.unmonitored_s >= q.occlusion_notice_s and not self.limited_emitted:
                self.limited_emitted = True
                events.append(Event(EventType.MONITORING_LIMITED, t, t - self.unmonitored_s, value=self.unmonitored_s,
                                    detail=quality, audible=True))
        elif quality == TRACKING:
            self.monitored_run += dt
            if self.monitored_run >= 2.0:
                if self.limited_emitted:
                    events.append(Event(EventType.MONITORING_RESTORED, t, t - self.monitored_run))
                self.unmonitored_s = 0.0
                self.limited_emitted = False

        # --- alerts
        forward_ok = mode in (VALID, HEAD) and info is not None and info.category == ON_ROAD
        eyes_open = quality != LOST and not eye.closed
        extra, ao = self.alerts.update(t, dt, events, AlertView(forward_ok, eyes_open, warmup), ctx)
        events.extend(extra)
        out.sound, out.chime, out.critical_level = ao.sound, ao.chime, ao.critical_level

        # --- zone learning (fresh tracked gaze only)
        if calibrated and cfg.zone_learning.enabled:
            if mode == VALID and fresh:
                self.learner.observe(t, dt, ry, rp, zone == self.road_centre)
            else:
                self.learner.observe(t, dt, None, None, False)
            if not math.isfinite(self.learner.last_run_t):
                self.learner.last_run_t = t
            elif t - self.learner.last_run_t >= cfg.zone_learning.run_interval_s:
                events.extend(self.learner.run(t, self.zones))

        for e in events:
            self.stats.add(e)
        out.events = events
        self.last_output = out
        return out

    # ------------------------------------------------------------------ driver identity
    def _driver_change(self) -> None:
        self.calibration.reset()
        self.drowsiness.reset()
        self.fatigue.reset()
        self.distraction.reset()
        self.zones.reset_learned()
        self.learner.fixations = []
        self.learner.drive = 1
        self.profile = None
        self.match_done = False
        self._reset_gaze()

    def _match_profile(self, t: float) -> list[Event]:
        if self.match_done:
            return []
        sig = self.calibration.signature()
        if sig is None:
            return []
        self.match_done = True
        best, best_d = None, math.inf
        for p in self.profiles:
            dd = p.distance(sig)
            if math.isfinite(dd) and dd < best_d:
                best, best_d = p, dd
        if best is not None and best_d <= self.cfg.calibration.profile_match:
            if self.profile is None or best.id != self.profile.id:
                self._apply_profile(best, matched=True)
            return [Event(EventType.PROFILE_MATCHED, t, t, value=best_d, detail=str(best.id))]
        if self.profile is not None:
            self.calibration.drop_warm()
            self.zones.reset_learned()
            self.learner.fixations = []
            self.learner.drive = 1
            self.profile = None
        return []

    # ------------------------------------------------------------------ summary
    def trip_summary(self) -> dict:
        ctx = self.context.state
        ds = self.distraction.stats
        hours = max(ctx.drive_s, 1.0) / 3600.0
        minutes = max(ctx.drive_s, 1.0) / 60.0
        glances = ds.glances_over_2s
        distraction_warnings = self.stats.audible.get("LONG_GLANCE", 0) + self.stats.audible.get("VATS", 0)
        score = 100.0 - (5.0 * distraction_warnings + 15.0 * self.stats.critical + 2.0 * glances) / hours
        return {
            "trip_s": round(ctx.trip_s, 1),
            "drive_s": round(ctx.drive_s, 1),
            "calibrated_after_s": None if not math.isfinite(self.stats.first_calibrated_t) else round(self.stats.first_calibrated_t, 1),
            "events": dict(sorted(self.stats.counts.items())),
            "audible": dict(sorted(self.stats.audible.items())),
            "nuisance_tags": dict(sorted(self.stats.tags.items())),
            "longest_glance_s": round(ds.longest_glance_s, 2),
            "longest_glance_zone": ds.longest_glance_zone,
            "glances_over_2s": glances,
            "eyes_off_road_share": round(ds.offroad_s / ds.valid_s, 4) if ds.valid_s > 0 else None,
            "non_driving_share": round(ds.nondriving_s / ds.valid_s, 4) if ds.valid_s > 0 else None,
            "mirror_checks_per_min": round(ds.mirror_checks / minutes, 3),
            "zone_seconds": {k: round(v, 1) for k, v in sorted(ds.zone_s.items())},
            "fatigue_timeline": [(round(a, 1), round(b, 1), c) for a, b, c in self.fatigue.timeline],
            "attention_score": round(min(100.0, max(0.0, score)), 1),
        }
