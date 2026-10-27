"""dms-core: the decision engine (spec "System architecture").

One ``FrameInput`` (features + vehicle context) in, one ``EngineOutput`` (state + events + what
to sound) out.  It never sees pixels; the same logic runs in C on the ESP32
(``firmware/components/dms_core``, parity-tested against this file).  Per frame:

  timing (frame period, dt clip, stream gaps) -> vehicle context -> quality state
  (TRACKING / HEAD_ONLY / LOST) -> eye closure (openness, closure clock) -> gaze pipeline
  (median filter, blink hold, head-pose fallback, look-back after a fast turn) -> calibration
  (Stage 1, EMA, re-anchoring, posture changes, camera bump, driver change) -> driver-relative gaze and zone
  (hysteresis, widening, turn / curve extension) -> distraction D1-D3 -> drowsiness F1-F4, yawns,
  nods, PERCLOS -> fatigue score -> monitoring-limited notice -> alert manager (tiers, D4,
  F3 no-return, anti-annoyance) -> zone learning -> trip statistics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .aim_watch import AimWatch
from .alert_manager import AlertManager, AlertView
from .alerts import SOUND_NAMES, Event, EventType, Tier
from .calibration import CALIBRATED, CalibFrame, Calibration
from .config import DRAIN_FAR, ON_ROAD, DmsConfig
from .context import VehicleContext
from .distraction import HEAD, LOOK_BACK, NONE, VALID, Distraction, DistractionStats, GazeView
from .drowsiness import HEAD_ONLY, LOST, TRACKING, Drowsiness, EyeView
from .fatigue import Fatigue
from .features import FrameInput
from .util import angles_to_vector, reference_rotation, vector_to_angles
from .zone_learning import ZoneLearner
from .windows import CAP_HEAD_SPEED, capped_append
from .zones import ZoneMap, driver_frame_sign, vehicle_left_sign

MEDIAN_CAP = 16
HEAD_SPEED_WINDOW_S = 0.5
OTHER_FACE_MAX_PERIOD_S = 0.5   # the other-face test needs >= 2 fps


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
    ready: bool = False                 # the initial calibration finished: every rule may alert
    look_down: bool = False             # look-down evidence on this frame
    eyes_lowered: bool = False          # lids lowered by a downward look (not a closure)
    other_face: bool = False            # the face in view is not the driver's (treated as no face)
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
    sound: int = 0                      # continuous pattern: none / warning / critical / no face
    chime: bool = False                 # an advisory chime to play once, now
    critical_level: int = 0
    aim_state: int = 0                  # the aim watch: 0 undecided, 1 the camera placed well enough, 2 it needs re-aiming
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
    def __init__(self, cfg: DmsConfig | None = None) -> None:
        self.cfg = (cfg or DmsConfig()).validate()
        self.zones = ZoneMap(self.cfg)
        self.context = VehicleContext(self.cfg)
        self.calibration = Calibration(self.cfg)
        self.distraction = Distraction(self.cfg, [z.name for z in self.cfg.zones])
        self.drowsiness = Drowsiness(self.cfg)
        self.fatigue = Fatigue(self.cfg)
        self.alerts = AlertManager(self.cfg)
        self.learner = ZoneLearner(self.cfg)
        self.aim_watch = AimWatch(self.cfg)
        self.sign = driver_frame_sign(self.cfg)
        self.left_sign = vehicle_left_sign(self.cfg)
        self.road_centre = next(i for i, z in enumerate(self.cfg.zones) if z.shape == "circle")
        self.reset()

    # ------------------------------------------------------------------ trip control
    def reset(self) -> None:
        """A new trip (power-on, a new drive in the app)."""

        self.context.reset()
        self.calibration.reset()
        self.aim_watch.reset()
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
        self.yaw_ema = math.nan                                  # the driver's usual head yaw (off-axis mounts) ...
        self.pitch_ema = math.nan                                # ... and pitch (the no-face rule's usual pose before a centre)
        self.ref_face = (math.nan, math.nan, math.nan, math.nan)  # the driver's face: box x, box y, IOD, head yaw (EMA)
        self.other_since = math.nan
        self.head_hist: list[tuple[float, float]] = []
        self.prev_head: tuple[float, float, float] | None = None
        self.unmonitored_s = 0.0
        self.limited_emitted = False
        self.monitored_run = 0.0
        self.face_seen_s = 0.0        # the no-face rule: how long the face has been in view ...
        self.face_lost_armed = False  # ... long enough to arm the rule (kept until the reset) ...
        self.face_gone_s = 0.0        # ... the absence clock: the counted time out of view, less the drain of return frames ...
        self.face_back_s = 0.0        # ... and back facing the road since, in a row (the absence ends at quality.face_back_s)
        self.lost_prev = False        # the last frame was a counted out-of-view frame (the next one is not a run's first)
        self.face_lost_logged = False          # FACE_LOST logged in this absence ...
        self.face_lost_logged_audible = False  # ... and an audible one
        self.slump = False            # this absence began right after closed eyes or a head dropped down (not turned aside) ...
        self.slump_logged = False     # ... and escalated (UNRESPONSIVE no_return)
        self.nf_judged = False        # this absence can be judged in a picture too dark or too bright (a cause was seen)
        self.last_face_closure_s = 0.0  # the running closure on the last frame with the face in view (0: eyes not closed)
        self.last_view_t = math.nan   # the last frame with the face in view: its time ...
        self.last_view_run_s = 0.0    # ... how long the face had then been in view in a row ...
        self.last_view_lit = False    # ... its picture inside the brightness limits ...
        self.last_view_cue = False    # ... and a sign of the driver leaving on it (turned away, a fast turn, dropped, eyes closed) ...
        self.last_view_slump = False  # ... of them a dropped head or a closure (a slump's sign, never bounded in the dark)
        self.nf_turn_only = False     # this absence was judged by a turn alone (no slump sign, no face rejected) ...
        self.nf_dark_s = 0.0          # ... and has had no face found in a picture too dark or too bright this long in a row
        self.nf_moving = False        # "moving" for the no-face rules (the phone's known speed) ...
        self.speed_unknown_s = 0.0    # ... the speed unknown this long in a row ...
        self.moving_s = 0.0           # ... and moving this long in total since the reset (arms a face never seen)
        self.move_start_t = math.nan  # the start hold: a known speed >= stationary_kmh since then (NaN: no hold runs) ...
        self.move_readings = 0        # ... with this many different values ...
        self.move_last_kmh = math.nan  # ... and the last frame's speed input
        self.absent_s = 0.0           # the face (any) gone this long ...
        self.absent_moving = False    # ... and a known speed >= stationary_kmh seen meanwhile (no critical stand-down)
        self.last_handheld_t = -1e9   # the last PHONE_HANDHELD
        self.learner.fixations = []
        self.learner.reset_candidate()
        self.learner.last_run_t = math.nan
        self.last_output: EngineOutput | None = None

    def _reset_gaze(self) -> None:
        self.med: list[tuple[float, float, float]] = []
        self.held: tuple[float, float, int] | None = None     # (rel yaw, rel pitch, zone) of the last valid gaze
        self.zone = -1
        self.look_back_until = math.nan
        self.look_back_zone = -1
        self.last_rel_pitch = math.nan
        self.last_rel_t = math.nan

    def force_recalibration(self, t: float) -> None:
        """Button long press / app: restart Stage 1 (driver baselines kept)."""

        self.calibration.force_restart()
        self.aim_watch.reset()
        self.pending_events.append(Event(EventType.CALIBRATION_RESET, t, t))

    def tag_last_alert(self, t: float) -> Event | None:
        """The driver says the last alert was wrong: logged for tuning, never disables anything."""

        e = self.alerts.tag_last(t)
        if e is not None:
            self.pending_events.append(e)
        return e

    def end_trip(self, t: float) -> list[Event]:
        """Trip end (power loss is handled by the periodic saves): final zone learning."""

        return self.learner.run(t, self.zones)

    # ------------------------------------------------------------------ helpers
    def _eye_reads(self, x: FrameInput) -> tuple[float, float]:
        """(lower-lid offset, eye-closure probability) of the readable eyes, as the openness reads
        them: past ``near_eye_yaw_deg`` of head yaw the eye nearer the camera only, else the mean
        lid of both and the closure probability of the more open eye (a closure needs both)."""

        q = self.cfg.quality
        rr = math.isfinite(x.ear_r) and x.vis_r >= q.min_eye_visibility
        rl = math.isfinite(x.ear_l) and x.vis_l >= q.min_eye_visibility
        if math.isfinite(x.head_yaw) and abs(x.head_yaw) > self.cfg.drowsiness.near_eye_yaw_deg:
            if x.eye_w_r >= x.eye_w_l:
                rl = False
            else:
                rr = False
        lids = [v for v, ok in ((x.lower_lid_r, rr), (x.lower_lid_l, rl)) if ok and math.isfinite(v)]
        ps = [v for v, ok in ((x.closed_p_r, rr), (x.closed_p_l, rl)) if ok and math.isfinite(v)]
        lid = sum(lids) / len(lids) if lids else math.nan
        p = min(ps) if ps else math.nan
        return lid, p

    def _other_face(self, t: float, dt: float, x: FrameInput) -> bool:
        """True when this frame's face is not the driver's: from one face frame to the next it JUMPED
        across the image (more than other_face_box) at a very different size - the detector
        picked a passenger while the driver looked away.  The driver moving, turning or a camera bump
        never jumps like that (a bump moves the face at an unchanged size and pose).  It stays other
        until a face is back near the driver's last one; a nearer face that stays other_face_closer_s
        (someone took the driver's seat) or any face that stays other_face_accept_s is accepted and the
        driver-change test runs on it."""

        q = self.cfg.quality
        if not (math.isfinite(x.box_x) and math.isfinite(x.box_y) and math.isfinite(x.iod) and x.iod > 0.0):
            return False
        cur = (x.box_x, x.box_y, x.iod, x.head_yaw)
        ref = self.ref_face
        if (not math.isfinite(ref[2]) or (math.isfinite(self.last_face_t) and t - self.last_face_t > q.other_face_accept_s)
                or self.period > OTHER_FACE_MAX_PERIOD_S):
            # the first face, one after a long absence, or a frame rate too low to tell a jump from a movement
            self.ref_face = cur
            self.other_since = math.nan
            return False
        ratio = x.iod / ref[2]
        jump = (math.hypot(x.box_x - ref[0], x.box_y - ref[1]) > q.other_face_box
                and (ratio < 1.0 - q.other_face_iod_ratio or ratio * (1.0 - q.other_face_iod_ratio) > 1.0))
        if not jump:
            if abs(x.head_yaw) <= q.max_head_yaw_deg:
                self.ref_face = cur                      # the driver: follow the face frame by frame (not a turned head)
            self.other_since = math.nan
            return False
        if not math.isfinite(self.other_since):
            self.other_since = t
        accept = q.other_face_closer_s if x.iod > ref[2] else q.other_face_accept_s
        if t - self.other_since >= accept:
            self.ref_face = cur
            self.other_since = math.nan
            self.calibration.begin_compare()
            return False
        return True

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

        # --- quality state (another face - a passenger - is no face: the driver is not in view)
        face = x.face and math.isfinite(x.head_yaw)
        if face and self._other_face(t, dt, x):
            face = False
            out.other_face = True
        if face:
            a = min(1.0, dt / 20.0)
            self.yaw_ema = x.head_yaw if not math.isfinite(self.yaw_ema) else self.yaw_ema + a * (x.head_yaw - self.yaw_ema)
            self.pitch_ema = (x.head_pitch if not math.isfinite(self.pitch_ema)
                              else self.pitch_ema + a * (x.head_pitch - self.pitch_ema))
        yaw_ok = False
        if not face or not (x.det_score >= q.min_detector_score) or not (x.in_frame >= q.lost_in_frame_fraction):
            quality = LOST
        else:
            eyes_ok = ((math.isfinite(x.ear_r) and x.vis_r >= q.min_eye_visibility)
                       or (math.isfinite(x.ear_l) and x.vis_l >= q.min_eye_visibility))
            gaze_ok = math.isfinite(x.gaze_yaw) and math.isfinite(x.gaze_pitch) and x.gaze_age <= q.gaze_max_age_s
            light_ok = not (x.brightness < q.min_brightness) and not (q.min_sharpness > 0.0 and x.sharpness < q.min_sharpness)
            # an off-axis mount (the driver's usual yaw past max - rel) tracks up to offaxis_head_yaw_deg
            usual = cs.head_yaw if math.isfinite(cs.head_yaw) else self.yaw_ema
            yaw_ok = abs(x.head_yaw) <= q.max_head_yaw_deg or (
                abs(x.head_yaw) <= q.offaxis_head_yaw_deg and abs(usual) >= q.offaxis_min_usual_deg
                and abs(x.head_yaw - usual) <= q.offaxis_rel_deg)
            if yaw_ok and eyes_ok and gaze_ok and light_ok and x.in_frame >= q.min_in_frame_fraction:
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
        lid, closed_p = self._eye_reads(x)
        lid_d = lid - cs.lower_lid if math.isfinite(lid) and math.isfinite(cs.lower_lid) else math.nan
        # look-down evidence: the lower lid dropped, or the head / the last open gaze is down - unless the
        # lower lid is clearly RAISED (the lids closing: a head that drops with closed eyes is nodding off)
        look_down = ((math.isfinite(lid_d) and lid_d >= d.look_down_lid)
                     or (((math.isfinite(head_rel_pitch) and head_rel_pitch <= -d.look_down_head_deg)
                          or (math.isfinite(self.last_rel_pitch) and t - self.last_rel_t <= d.look_down_gaze_age_s
                              and self.last_rel_pitch <= -d.look_down_deg))
                         and not (math.isfinite(lid_d) and lid_d <= -d.look_down_lid_veto)))
        ev, eye = self.drowsiness.eyes(EyeView(t, dt, quality, x.ear_r, x.ear_l, x.eye_w_r, x.eye_w_l, x.vis_r, x.vis_l,
                                               x.head_yaw, cs.ear_open, look_down, self.period, gap, closed_p,
                                               math.isfinite(cs.ear_open)), ctx)
        events.extend(ev)
        out.openness, out.eyes_closed, out.closure_s = eye.openness, eye.closed, eye.closure_s
        out.look_down, out.eyes_lowered = look_down, eye.lowered
        # the no-face rule's view of a frame with the face in view: a return frame (facing the road - the quality step's
        # camera-relative yaw test and under lost_turn_yaw_deg from the usual yaw - the eyes not closed, and not HEAD_ONLY
        # with the head nod_drop_deg below the usual pitch) and the cue of a driver leaving.  The usual pose is the head
        # centre, or before one the slow averages yaw_ema / pitch_ema.
        nf_return = nf_cue = nf_slump_cue = False
        if quality != LOST:
            nf_ry = head_rel_yaw if math.isfinite(head_rel_yaw) else x.head_yaw - self.yaw_ema
            nf_rp = head_rel_pitch if math.isfinite(head_rel_pitch) else x.head_pitch - self.pitch_ema
            facing = yaw_ok and math.isfinite(nf_ry) and abs(nf_ry) < q.lost_turn_yaw_deg
            dropped = math.isfinite(nf_rp) and nf_rp <= -d.nod_drop_deg
            nf_return = facing and not eye.closed and not (quality == HEAD_ONLY and dropped)
            nf_slump_cue = dropped or (quality == TRACKING and eye.closed and eye.closure_s >= q.slump_closure_s)
            nf_cue = not facing or head_speed >= q.lost_turn_speed_dps or nf_slump_cue
            self.last_face_closure_s = eye.closure_s if eye.closed else 0.0

        # --- gaze pipeline
        mode = NONE
        gy = gp = math.nan
        fresh = False
        if gap:
            self._reset_gaze()
        if quality == TRACKING:
            if eye.closed:
                self.med = []
                if eye.look_down and math.isfinite(head_rel_yaw) and cs.has_centre:
                    mode = HEAD       # lids going down with the gaze: the head and the lids say where (spec: D1's job)
                elif eye.closure_s < cfg.smoothing.blink_hold_s and self.held is not None:
                    mode = VALID
            elif eye.lowered:
                self.med = []
                if math.isfinite(head_rel_yaw) and cs.has_centre:
                    mode = HEAD       # lids lowered by a downward look: the head and the lids say where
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
        # frontal: the head facing the camera - or, on an off-axis mount (the resting yaw itself past
        # frontal_head_yaw_deg), the head near the driver's resting yaw
        ref_yaw = cs.head_yaw if math.isfinite(cs.head_yaw) and abs(cs.head_yaw) > cfg.calibration.frontal_head_yaw_deg else 0.0
        frontal = math.isfinite(x.head_yaw) and abs(x.head_yaw - ref_yaw) <= cfg.calibration.frontal_head_yaw_deg
        ear_read = lid_read = math.nan
        if frontal:
            vals = [e for e, v in ((x.ear_r, x.vis_r), (x.ear_l, x.vis_l)) if math.isfinite(e) and v >= q.min_eye_visibility]
            if vals:
                ear_read = sum(vals) / len(vals)
            lids = [e for e, v in ((x.lower_lid_r, x.vis_r), (x.lower_lid_l, x.vis_l)) if math.isfinite(e) and v >= q.min_eye_visibility]
            if lids:
                lid_read = sum(lids) / len(lids)
        sig = x.sig if x.face and all(math.isfinite(v) for v in x.sig) else None
        cf = CalibFrame(t, dt, face, quality == TRACKING, fresh, gy, gp, x.head_yaw, x.head_pitch, frontal, ear_read,
                        x.mar, x.mouth_w, sig, x.iod, x.box_x, x.box_y, ctx.calib_ok, ctx.straight, ctx.stationary,
                        ctx.speed_known, self.period, lid_read, x.iris_x, x.iris_y)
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
        # detection is ready once the initial calibration of this epoch passed (CALIBRATED, emitted once per
        # trip / driver / manual recalibration - never on a re-anchor, a camera bump or a posture change)
        ready = self.calibration.ready

        # --- driver-relative direction and zone
        calibrated = cs.status == CALIBRATED
        warmup = ctx.drive_s < cfg.alerts.warmup_s
        out.calibrated, out.warmup, out.ready = calibrated, warmup, ready
        ry = rp = math.nan
        zone = -1
        if cs.has_centre:
            unconfirmed = cfg.calibration.widen_until_confirmed and self.calibration.confirming
            widen = (cfg.calibration.uncalibrated_widen_deg if (not calibrated or warmup or cs.unsettled or unconfirmed) else 0.0)
            if ready:
                widen += cfg.calibration.tentative_widen_deg * (1.0 - cs.confidence)   # eases off as the centre is confirmed
            if mode == HEAD:
                widen += cfg.calibration.uncalibrated_widen_deg
            ext_left, ext_right = ctx.ext_left_deg, ctx.ext_right_deg
            ext_pos, ext_neg = (ext_left, ext_right) if self.left_sign > 0 else (ext_right, ext_left)
            if mode == VALID and fresh:
                rel = reference_rotation(angles_to_vector(cs.yaw, cs.pitch)).T @ angles_to_vector(gy, gp)
                a, b = vector_to_angles(rel)
                ry, rp = self.sign * a, b
                self.last_rel_pitch = rp
                self.last_rel_t = t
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
                if (eye.lowered or (eye.closed and eye.look_down)) and math.isfinite(eye.openness):
                    # lids lowered by a downward look: the eyes look below the head by about as much as
                    # the lids dropped (the upper lid follows the eye)
                    lid_pitch = head_rel_pitch - d.lid_pitch_gain_deg * max(0.0, 1.0 - eye.openness / d.lid_pitch_openness)
                    if lid_pitch < rp:
                        rp = lid_pitch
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
                      info.drain if info else "none", ry, rp, head_speed, calibrated, gap,
                      1.0 + cfg.calibration.tentative_budget_gain * (1.0 - cs.confidence), not cs.tentative)
        dev, ds = self.distraction.update(gv, ctx)
        events.extend(dev)
        # a handheld phone at the ear: the device's behaviour model and its k-of-n rule (NaN: no model, never fires)
        if x.phone_handheld >= 0.5 and t - self.last_handheld_t >= cfg.distraction.handheld_repeat_s:
            self.last_handheld_t = t
            events.append(Event(EventType.PHONE_HANDHELD, t, t, value=float(x.phone_handheld), audible=ctx.alert_ok))
        out.buffer_s, out.buffer_max_s, out.glance_s, out.vats_s, out.prc = ds.buffer_s, ds.buffer_max_s, ds.glance_s, ds.vats_s, ds.prc

        # --- drowsiness (rest) and fatigue
        rev, dstate = self.drowsiness.rules(t, dt, quality, x.mar, x.mouth_w, cs.mar_neutral, cs.mouth_w_neutral,
                                            head_rel_pitch, self.period, gap, ctx)
        events.extend(rev)
        out.perclos, out.blink_rate_pm, out.yawns_15min = dstate.perclos, dstate.blink_rate_pm, dstate.yawns_15min
        gaze_rel = (ry, rp) if (mode == VALID and fresh and calibrated) else None
        fev, fstate = self.fatigue.update(t, ctx, dstate.perclos, self.drowsiness.new_blinks, self.drowsiness.new_nod,
                                          self.drowsiness.new_yawn, gaze_rel, out.fps, self.drowsiness.last_microsleep_t,
                                          self.drowsiness.last_repeat_t, ready)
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

        # --- "moving" for the no-face rules: started once a known speed >= stationary_kmh has held
        # alerts.no_face_move_hold_s with alerts.no_face_move_readings different values, or no_face_move_hold_max_s
        # whatever the values (a GPS spike of one or two fixes, which the phone re-sends and the dashcam holds while the
        # STATE is fresh, never starts it); ended by a known stop (ctx.stopped) or the speed unknown for
        # alerts.no_face_unknown_s.  An assumed speed never starts it.  With no live phone (phone_live 0: none linked, a
        # disconnect, or the phone's STATE past its TTL) it ends at once and cannot start, whatever speed the context
        # still holds, so nothing out of view sounds after the phone is gone (the no-face alert, FACE_LOST's audible
        # flag, the slump escalation).  NaN: no phone link known, the speed alone decides.  Every path that ends it
        # also resets the start hold.
        al = cfg.alerts
        phone_gone = math.isfinite(x.phone_live) and x.phone_live < 0.5
        if gap or phone_gone:
            self.nf_moving, self.speed_unknown_s = False, 0.0
            self.move_start_t, self.move_readings = math.nan, 0
        if phone_gone:
            pass
        elif ctx.speed_known:
            self.speed_unknown_s = 0.0
            if not ctx.stationary:
                if not self.nf_moving:
                    if not math.isfinite(self.move_start_t):
                        self.move_start_t, self.move_readings = t, 1
                    elif x.speed_kmh != self.move_last_kmh:
                        self.move_readings += 1          # a new STATE value is a new reading
                    held = t - self.move_start_t
                    if ((held >= al.no_face_move_hold_s and self.move_readings >= al.no_face_move_readings)
                            or held >= al.no_face_move_hold_max_s):
                        self.nf_moving = True
                        self.move_start_t, self.move_readings = math.nan, 0
            else:
                self.move_start_t, self.move_readings = math.nan, 0
                if ctx.stopped:
                    self.nf_moving = False
        else:
            self.move_start_t, self.move_readings = math.nan, 0
            self.speed_unknown_s += dt
            if self.speed_unknown_s >= al.no_face_unknown_s:
                self.nf_moving = False
        self.move_last_kmh = x.speed_kmh
        if self.nf_moving:
            self.moving_s += dt
        moving = self.nf_moving
        nf_sound = moving and ctx.alert_ok     # the no-face sound (and FACE_LOST's audible flag) also needs the warnings' gate

        # --- no face: the driver's face out of view (turned around, slumped, left the seat, the camera knocked, covered
        # or aimed wrong).  It sounds only while moving (the phone's speed) at the warnings' speed gate (alert_ok).
        # The absence clock face_gone_s: a counted frame out of view adds its dt (the first of a run at most
        # timing.single_sample_s - a slow device cannot time a gap from one frame - also after a stream gap or a frame
        # that cannot be judged).  While it is under quality.face_drain_below_s (1 s) and face_lost_s, each return frame
        # takes off quality.face_drain_rate (0.5) x min(dt, single_sample_s), so short misses of a present driver do not
        # add up; from that clock on a return holds it, as any frame in view does.  The absence
        # ends when the clock is back at 0 or after quality.face_back_s of return frames in a row; any other frame with
        # the face in view (turned away, slumped, eyes closed) holds the clock and breaks a return.
        # A frame with no face found in a picture too dark or too bright (scene_luma outside blind_luma_lo..hi) cannot be
        # judged, unless the absence is judged: a face was found and rejected during it, or the last frame in view, at
        # most blind_onset_s before, showed the driver leaving (last_view_cue), or had the face in view
        # blind_cover_seen_s in a picture inside the limits (a covered or knocked camera).  A frame that cannot be judged
        # holds the clock and every absence flag and never ends an absence.  An absence judged by a turn alone (the last
        # view not facing the road or turning fast, with no dropped head or closure, and no face found and rejected
        # since) ends after quality.blind_turn_s in a row of frames with no face in such a picture: a driver who looked
        # back and faced the road again may not be found again in the dark.  The turn wins over a cover (a lit last
        # view after blind_cover_seen_s): a palm over the lens shows no turn on the last view, so it stays unbounded.  Arming survives FACE_LOST and stream
        # gaps.
        ss = cfg.timing.single_sample_s
        sl = x.scene_luma
        out_of_range = math.isfinite(sl) and (sl < q.blind_luma_lo or sl > q.blind_luma_hi)
        if gap:
            self.face_seen_s = 0.0
            self.lost_prev = False
            self.last_view_t = math.nan
            self._end_absence()
        if quality != LOST:
            self.lost_prev = False
            self.face_seen_s += dt
            if self.face_seen_s >= q.face_lost_arm_s:
                self.face_lost_armed = True
            self.last_view_t, self.last_view_run_s = t, self.face_seen_s
            self.last_view_lit, self.last_view_cue, self.last_view_slump = not out_of_range, nf_cue, nf_slump_cue
            self.nf_dark_s = 0.0
            if self.face_gone_s > 0.0:
                if nf_return:
                    step = min(dt, ss)
                    self.face_back_s += step if self.face_back_s == 0.0 else dt
                    if self.face_gone_s < min(q.face_lost_s, q.face_drain_below_s):
                        self.face_gone_s = max(0.0, self.face_gone_s - q.face_drain_rate * step)
                    if self.face_gone_s == 0.0 or self.face_back_s >= q.face_back_s:
                        self._end_absence()
                else:
                    self.face_back_s = 0.0
            else:
                self.nf_judged = False                    # no absence runs
        else:
            if not self.nf_judged:
                since = t - self.last_view_t
                recent = math.isfinite(since) and 0.0 <= since <= q.blind_onset_s
                cover = recent and self.last_view_lit and self.last_view_run_s >= q.blind_cover_seen_s
                self.nf_judged = x.face or (recent and self.last_view_cue) or cover
                self.nf_turn_only = (self.nf_judged and not x.face and recent and self.last_view_cue
                                     and not self.last_view_slump)
            if x.face:
                self.nf_turn_only = False
            if not x.face and out_of_range and self.nf_turn_only and not self.slump:
                self.nf_dark_s += dt
                if self.nf_dark_s >= q.blind_turn_s:
                    self._end_absence()          # judged by a turn alone, not found again in the dark: it ends here
            else:
                self.nf_dark_s = 0.0
            if not x.face and out_of_range and not self.nf_judged:
                # cannot be judged: the clock and every absence flag hold
                self.face_seen_s = self.face_back_s = 0.0
                self.lost_prev = False
            else:
                if self.face_gone_s == 0.0:      # a new absence: the slump signature, from the last in-view frame
                    ly, lp = self.last_face_head
                    self.slump = (math.isfinite(self.last_face_t) and 0.0 <= t - self.last_face_t <= q.lost_turn_window_s
                                  and (self.last_face_closure_s >= q.slump_closure_s
                                       or (math.isfinite(lp) and lp <= -cfg.drowsiness.nod_drop_deg
                                           and not (math.isfinite(ly) and abs(ly) >= q.lost_turn_yaw_deg))))
                first = not self.lost_prev
                self.lost_prev = True
                self.face_seen_s = self.face_back_s = 0.0
                self.face_gone_s += min(dt, ss) if first else dt
                if self.moving_s >= q.face_unseen_arm_s:
                    self.face_lost_armed = True
            # FACE_LOST and the slump escalation go by the clock as it stands (held on a frame that cannot be judged),
            # so the logged events follow the sound when the car starts moving in a picture too dark to judge
            if self.face_lost_armed and self.face_gone_s >= q.face_lost_s and (
                    not self.face_lost_logged or (nf_sound and not self.face_lost_logged_audible)):
                self.face_lost_logged = True
                self.face_lost_logged_audible = self.face_lost_logged_audible or nf_sound
                events.append(Event(EventType.FACE_LOST, t, t - self.face_gone_s, value=self.face_gone_s, audible=nf_sound))
            if (self.slump and moving and self.face_lost_armed and not self.slump_logged
                    and self.face_gone_s >= q.slump_escalate_s):
                # a slump out of view at speed: the no-response critical, as D4 after a warning would give
                self.slump_logged = True
                events.append(Event(EventType.UNRESPONSIVE, t, t - self.face_gone_s, value=self.face_gone_s,
                                    detail="no_return", audible=True, clip=True))
        no_face = self.face_lost_armed and self.face_gone_s >= q.face_lost_s
        # the critical stand-down clock: the face gone, the car never known to move meanwhile (the driver left)
        if quality == LOST:
            self.absent_s += dt
            if ctx.speed_known and not ctx.stationary:
                self.absent_moving = True
        else:
            self.absent_s = 0.0
            self.absent_moving = False

        # --- the aim watch: the camera's placement while the driver faces the road (the face in view, learning allowed, the
        # head near the resting pose once there is one), and the face out of view at speed
        cs = self.calibration.state
        observed = quality != LOST and (ctx.calib_ok or not ctx.speed_known)
        if observed and math.isfinite(cs.head_yaw) and math.isfinite(cs.head_pitch):
            observed = (abs(x.head_yaw - cs.head_yaw) <= cfg.aim.watch_head_deg
                        and abs(x.head_pitch - cs.head_pitch) <= cfg.aim.watch_head_deg)
        e = self.aim_watch.step(t, dt, observed, x.aim_place, x.aim_limit, no_face and nf_sound)
        if e is not None:
            events.append(e)
        out.aim_state = self.aim_watch.state

        # --- alerts
        forward_ok = mode in (VALID, HEAD) and info is not None and info.category == ON_ROAD
        eyes_open = quality != LOST and not eye.closed
        extra, ao = self.alerts.update(t, dt, events, AlertView(forward_ok, eyes_open, warmup, ready,
                                                                0.0 if self.absent_moving else self.absent_s,
                                                                in_view=quality != LOST, no_face=no_face, nf_moving=nf_sound,
                                                                absent_s=self.absent_s), ctx)
        events.extend(extra)
        out.sound, out.chime, out.critical_level = ao.sound, ao.chime, ao.critical_level

        # --- zone learning (fresh tracked gaze only; with a known speed only at >= 20 km/h, calib_ok)
        if calibrated and cfg.zone_learning.enabled:
            if mode == VALID and fresh and (ctx.calib_ok or not ctx.speed_known):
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

    def _end_absence(self) -> None:
        """The no-face rule's absence ends: the clock and every absence flag."""

        self.face_gone_s = self.face_back_s = 0.0
        self.face_lost_logged = self.face_lost_logged_audible = self.slump = self.slump_logged = self.nf_judged = False
        self.nf_turn_only = False
        self.nf_dark_s = 0.0

    # ------------------------------------------------------------------ driver identity
    def _driver_change(self) -> None:
        self.calibration.reset()
        self.aim_watch.reset()
        self.drowsiness.reset()
        self.fatigue.reset()
        self.distraction.reset()
        self.zones.reset_learned()
        self.learner.fixations = []
        self._reset_gaze()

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
