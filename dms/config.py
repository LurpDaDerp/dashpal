"""Single source of truth for every threshold of the driver monitoring stack.

Every value is in SI units (seconds, degrees, unit-less ratios).  The C firmware header
``firmware/components/dms_core/include/dms_config_gen.h`` is GENERATED from this file by
``tools/gen_config_header.py``; do not edit thresholds anywhere else.  See
``docs/DESIGN.md`` for what each rule does and where each value comes from.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any


@dataclass
class Zone:
    """A gaze zone in driver terms relative to the forward reference.

    ``left`` and ``up`` are inclusive degree ranges (driver's left positive, up positive);
    ``None`` means unbounded on that side.  ``kind`` is one of ``road``, ``road_wide``,
    ``mirror``, ``instrument``, ``secondary``, ``far`` (definitely off-road), ``other``.
    Ellipse zones (``ellipse=True``) use ``left``/``up`` as semi-axes centred on the
    reference (``center_up`` shifts the centre vertically).
    """

    name: str
    kind: str
    left: tuple[float | None, float | None] = (None, None)
    up: tuple[float | None, float | None] = (None, None)
    ellipse: bool = False
    center_up: float = 0.0


def default_zones() -> list[Zone]:
    """Left-hand-drive passenger car, camera facing the driver (docs/DESIGN.md §5).

    Order matters: the first matching zone wins, so the road ellipses come first, then the
    specific targets, then the catch-all far-off bands."""

    return [
        Zone("ROAD", "road", left=(15.0, 15.0), up=(10.0, 10.0), ellipse=True),
        Zone("ROAD_WIDE", "road_wide", left=(22.0, 22.0), up=(14.0, 14.0), ellipse=True),
        Zone("REARVIEW_MIRROR", "mirror", left=(-45.0, -15.0), up=(5.0, 25.0)),
        Zone("LEFT_MIRROR", "mirror", left=(35.0, 75.0), up=(-15.0, 5.0)),
        Zone("RIGHT_MIRROR", "mirror", left=(-80.0, -40.0), up=(-15.0, 5.0)),
        Zone("CLUSTER", "instrument", left=(-20.0, 20.0), up=(-32.0, -12.0)),
        Zone("CENTER_STACK", "secondary", left=(-55.0, -15.0), up=(-40.0, -12.0)),
        Zone("LAP", "far", left=(-30.0, 30.0), up=(None, -32.0)),
        Zone("PASSENGER", "far", left=(-95.0, -40.0), up=(-12.0, 15.0)),
        Zone("DRIVER_WINDOW", "far", left=(75.0, None), up=(-20.0, 20.0)),
        Zone("UP", "far", left=(None, None), up=(25.0, None)),
    ]


@dataclass
class FrontEndConfig:
    focal_scale: float = 0.75          # fx / image width of the camera (1.1614 for the LBW replay)
    tta: bool = False                  # network mirror TTA: measured worth <0.02 deg on single-pass landmarks; off = identical to the ESP32 path
    # Module 1 (gaze-direct log section 46).  "mesh_roi" = the attention mesh on a landmark-derived ROI,
    # each frame read as captured and flipped and the clouds averaged (dms/mesh_roi.py): 6.303 deg on the
    # LBW replay against 6.583 for one task-graph pass, at 5.9 ms against 5.3 per 800 px frame.
    # "task_graph" = the pre-section-46 single FaceLandmarker pass.
    extraction: str = "mesh_roi"
    min_in_frame_fraction: float = 0.9  # share of the 478 landmarks inside the image for a usable gaze
    stat_warmup_frames: int = 30       # frames before the subject statistic replaces the training mean
    stat_window_s: float = 120.0       # effective window (decaying histogram) of the running medians
    stat_hist_lo: float = -0.2         # iris_y_in_aperture histogram range (eye widths)
    stat_hist_hi: float = 0.2
    stat_hist_bin: float = 0.0025
    gaze_median_window_s: float = 0.15  # causal median over the last frames of the gaze angles (outlier guard)
    gaze_max_age_s: float = 1.0        # a reused gaze prediction (ESP32 skips the network on some frames) is unusable beyond this age
    dt_clip_period_factor: float = 2.5  # every accumulator clips dt to max(max_dt_s, factor x the typical frame period) so a slow device (0.2 fps) still accumulates real time
    dt_gap_factor: float = 6.0         # a frame period beyond max(1 s, factor x typical) is a stream gap and does not enter the typical-period estimate; 6 (not 3) keeps an alternating short/long cadence (skip_gaze duty cycling) inside the estimate
    max_dt_s: float = 0.5              # time step clip for every accumulator (frame drops, timestamp jumps)


@dataclass
class CalibrationConfig:
    yaw_range: tuple[float, float] = (-70.0, 70.0)
    pitch_range: tuple[float, float] = (-50.0, 50.0)
    bin_deg: float = 1.0               # histogram bin (the MCU uses 2.0)
    smooth_sigma_bins: float = 1.5     # Gaussian smoothing of the head-pose histogram before its mode search
    search_sigma_deg: float = 4.0      # coarse search: the densest road-sized region (Gaussian sigma) ...
    refine_radius_deg: float = 5.0     # ... refined by the mass centroid inside this radius
    max_reference_rate_deg_s: float = 0.1  # the reference follows the long mode at most this fast within recal_shift_deg;
    long_jump_persist_s: float = 60.0  # ... a larger disagreement that persists this long makes it jump to the long mode
    tau_long_s: float = 300.0          # decay time of the reference histogram
    tau_short_s: float = 45.0          # decay time of the shift-detector histogram
    max_head_speed_deg_s: float = 40.0  # admission: head must be still
    min_in_frame_fraction: float = 0.95
    # admission weight from the eye-in-head neutrality: flat (w = 1) inside +-band around the driver's
    # running median iris position, then Gaussian in the excess: w = exp(-0.5 * ((|dx| - band_x)+ / sigma_x)^2) * (same for y)
    iris_band_x: float = 0.03          # eye widths; road scanning stays inside the band
    iris_sigma_x: float = 0.03
    iris_band_y: float = 0.02
    iris_sigma_y: float = 0.02
    min_weight: float = 0.05           # frames below this weight are not admitted
    head_sigma_deg: float = 10.0       # admission weight from the head-pose deviation once the head mode is known
    head_weight_floor: float = 0.15    # the head gate only down-weights (a wrong early head mode must not starve admission)
    tau_head_s: float = 120.0          # the resting head pose adapts faster than the gaze reference
    head_mode_min_s: float = 15.0      # head-pose mode usable after this much admitted mass
    concentration_radius_deg: float = 5.0
    provisional_min_s: float = 15.0    # admitted mass (seconds) for PROVISIONAL
    provisional_min_concentration: float = 0.5   # sweep: 0.35 -> 0.5 halves the 60-s reference error (3.0 -> 1.8 deg), +2.5 s to PROVISIONAL
    confirmed_min_s: float = 60.0      # admitted mass (seconds) for CONFIRMED
    confirmed_min_concentration: float = 0.55
    confirmed_agreement_deg: float = 3.0  # short mode must agree with the long mode
    recal_shift_deg: float = 6.0       # persistent shift that replaces the reference ...
    recal_persist_s: float = 60.0      # ... after this long
    recal_min_concentration: float = 0.35
    recal_min_admitted_fraction: float = 0.6  # short mass / usable seconds: a stare admits little, a moved camera admits everything
    recal_agree_deg: float = 8.0       # admitted frames within this angle of the short mode count as "at the new location"
    absent_stale_s: float = 60.0       # face absent this long -> reference STALE, fast re-validation
    stale_agree_deg: float = 6.0
    stale_revalidate_s: float = 20.0   # admitted mass after return that must agree, else replace
    fast_replace_min_s: float = 15.0   # mass the short mode needs to replace a STALE reference
    geometry_iod_change: float = 0.25  # |IOD / median - 1| beyond this ...
    geometry_center_shift: float = 0.15  # ... or eye midpoint moved this many frame widths ...
    geometry_persist_s: float = 10.0   # ... for this long -> camera / driver moved
    stat_jump_eye_widths: float = 0.02  # subject statistic jump = a different driver


@dataclass
class AttentionConfig:
    image_right_is_driver_left: bool = True  # unmirrored capture of a driver facing the camera
    driver_side: str = "left"          # "left" (LHD) or "right" (RHD): mirrors every zone's left range
    provisional_margin_deg: float = 5.0  # widen far-off thresholds while the reference is only provisional
    # Measured on the Look Both Ways drivers (single pass, 800 px frames, glasses): the pipeline reads
    # relative yaw at a gain of ~0.74 and relative pitch at ~0.10, so a true 20 deg glance appears as
    # ~15 deg and vertical glances are read from the HEAD pose (A6), not the gaze.  These factors
    # multiply the relative angles before zone classification; 1.0 = trust the network as is.
    rel_yaw_gain: float = 1.0
    rel_pitch_gain: float = 1.0
    hard_left_deg: float = 60.0        # per-axis "definitely off road" limits (|left| > 60, up < -30, up > 30)
    hard_down_deg: float = -30.0
    hard_up_deg: float = 30.0
    far_glance_confirm_s: float = 0.4  # A1: far-off zone dwell that becomes an OFF_ROAD_GLANCE event (info: statistics only)
    phone_pattern_count: int = 3       # A1: glances into LAP / LOOK_DOWN ...
    phone_glance_min_s: float = 0.6    # ... each lasting at least this long ...
    phone_pattern_window_s: float = 30.0  # ... within this window -> PHONE_PATTERN (Euro NCAP phone use = a VATS pattern toward the phone)
    # A2 glance classes (docs/DESIGN.md §5): forward (ROAD / ROAD_WIDE = the windshield) never alerts;
    # driving_task (instruments), lateral (outside-world gaze through the side glass, mirrors: the gaze pitch
    # reads at gain ~0.1, so the mirror boxes also hold level side gaze at the road scene) and cabin
    # (secondary, far zones, LOOK_DOWN / LOOK_UP, beyond the hard limits) each have their own limit.
    long_glance_s: float = 3.0         # A2 cabin: Euro NCAP long distraction 3-4 s, EU ADDW 3.5 s (NHTSA: risk rises once total eyes-off-road exceeds 2 s in 6 s)
    long_glance_mirror_s: float = 4.0  # A2 driving_task: instrument zones (mirrors are lateral)
    lateral_glance_s: float = 12.0     # A2 lateral, speed unknown or slow: LBW road-scene side gaze lasts >= 12 s only 0.26 / h (intersections); NHTSA 12 s total eyes-off-road per task
    lateral_glance_moving_s: float = 4.0  # A2 lateral when the vehicle speed is known >= lateral_speed_kmh
    lateral_speed_kmh: float = 30.0
    glance_gap_tolerance_s: float = 0.3  # A2: a shorter return to the forward view does not end the glance (ADDW: no reset on in-out-in)
    escalation_s: float = 2.0          # A2: repeat the alert while it persists
    stare_after_s: float = 3.0         # A2: PROLONGED_STARE at the class limit + this (Euro NCAP unresponsive: no return within 3 s of the warning)
    # head-pitch vertical override: the gaze reads relative pitch at gain ~0.1 on real drivers (no gaze cue
    # predicts true pitch, LBW R^2 <= 0.04), the head pitch is read directly.  LBW awake drivers never hold
    # the head <= -10.5 deg from the resting pose for 1 s.
    look_down_deg: float = 12.0        # head pitch dev <= -this -> LOOK_DOWN (cabin); the drowsiness closure guard uses it too
    look_down_exit_deg: float = 9.0    # ... until the pitch dev is back above -this
    look_up_deg: float = 20.0          # head pitch dev >= this -> LOOK_UP (cabin)
    look_up_exit_deg: float = 15.0
    look_filter_s: float = 1.0         # causal median window of the head pitch dev feeding LOOK_DOWN / LOOK_UP (the aux head pitch jumps 5-28 deg frame to frame on some LBW drivers)
    # eye-head coupling: a lateral glance's LONG_GLANCE / PROLONGED_STARE needs this mean head deviation over
    # the glance (a sustained eccentric look turns the head; a "lateral" glance with the head at rest is a
    # reference offset, LBW Subject17_3: 3-8 deg; true LBW side looks >= 24 deg, synthetic side stares ~21 deg)
    lateral_head_min_deg: float = 10.0
    # display-only exposure (severity-weighted off-road seconds over exposure_window_s)
    exposure_window_s: float = 60.0
    exposure_w_driving_task: float = 0.25
    exposure_w_lateral: float = 0.5
    exposure_w_cabin: float = 1.0
    exposure_long_factor: float = 2.0  # weight multiplier for the part of a glance beyond exposure_long_after_s
    exposure_long_after_s: float = 2.0
    glance_count_min_s: float = 0.3    # a non-forward excursion shorter than this is not counted in offroad_glances_60s
    vats_window_s: float = 30.0        # A3: Euro NCAP short distraction (VATS)
    vats_offroad_s: float = 10.0
    vats_mirror_ignore_s: float = 1.0  # A3: mirror glances shorter than this do not count
    attend_buffer_s: float = 2.0       # A4: AttenD buffer
    attend_mirror_delay_s: float = 1.0
    attend_refill_latency_s: float = 0.1
    prc_window_s: float = 60.0         # A5: percent road centre window
    prc_cone_deg: float = 8.0
    prc_concentration: float = 0.92
    prc_max_sd_deg: float = 3.0
    mirror_check_s: float = 300.0      # A5: no mirror glance for this long -> NO_MIRROR_CHECK (info)
    head_turn_deg: float = 35.0        # A6
    head_down_deg: float = 20.0
    head_rule_s: float = 2.0           # head events are logged from here; audible only while the gaze is unreadable ...
    head_rule_audible_s: float = 4.0   # ... and from here (a normal mirror check turns the head 45 deg for < 4 s)
    head_mode_min_s: float = 15.0


@dataclass
class DrowsinessConfig:
    ear_open_percentile: float = 50.0  # running open-eye baseline = the MEDIAN EAR over ear_window_s (the 95th percentile was pulled up by transients, see DESIGN §6)
    ear_window_s: float = 120.0
    ear_closed_ratio: float = 0.35     # ear_closed = ratio * ear_open until closures are observed
    ear_hist_lo: float = 0.0
    ear_hist_hi: float = 0.8
    ear_hist_bin: float = 0.005
    close_enter: float = 0.3           # openness below -> closure starts
    close_exit: float = 0.5            # openness above -> closure ends
    eyes_open_threshold: float = 0.5   # gaze usable
    perclos_closed: float = 0.2        # P80: openness below this counts as closed
    blink_min_s: float = 0.06
    blink_max_s: float = 0.5
    long_blink_s: float = 0.4
    prolonged_closure_s: float = 0.5   # event from here ...
    prolonged_closure_alert_s: float = 1.0  # ... audible from here
    microsleep_s: float = 1.5          # Euro NCAP microsleep 1-2 s, Seeing Machines 1.5 s
    sleep_s: float = 3.0               # Euro NCAP sleep: continued closure >= 3 s
    eyes_closed_s: float = 6.0         # Euro NCAP unresponsive: >= 6 s
    microsleep_repeat_s: float = 2.0
    closure_head_turn_deg: float = 45.0  # closures during a head turn beyond this are ignored
    closure_min_frames_low_rate: int = 3  # when the frame period exceeds blink_max_s, a closure needs this many consecutive closed frames before any event (one closed frame 5 s apart is a blink, not a sleep)
    blink_window_s: float = 60.0
    slow_blink_mean_s: float = 0.4
    slow_blink_min_count: int = 5
    perclos_window_s: float = 60.0
    perclos_min_usable_s: float = 30.0
    perclos_drowsy: float = 0.15
    perclos_severe: float = 0.30
    yawn_mar: float = 0.6
    yawn_mar_exit: float = 0.4
    yawn_min_s: float = 1.5
    yawn_max_s: float = 12.0
    yawn_count: int = 3
    yawn_window_s: float = 600.0
    nod_drop_deg: float = 15.0
    nod_drop_s: float = 1.0
    nod_recover_s: float = 3.0
    nod_count: int = 2
    nod_window_s: float = 300.0
    score_drowsy: float = 50.0
    score_severe: float = 75.0
    # --- baseline seeding and guards (measured on the LBW drivers: open EAR median 0.29-0.32,
    # 95th percentile 0.33-0.36 across drivers; blink bottoms ~0.15 at 5 Hz) ---
    ear_open_prior: float = 0.30       # population open-eye EAR, a lower bound for the first ear_seed_s
    ear_near_ratio: float = 0.85       # closure read uses the near eye alone when the far/near corner-width ratio is below this
    stream_gap_s: float = 1.0          # a frame gap longer than max(this, stream_gap_factor x typical dt) aborts closure / yawn / nod timing
    stream_gap_factor: float = 3.0
    ear_seed_s: float = 2.0
    ear_open_floor: float = 0.20       # the open baseline never drops below this (eyes closed from frame 1)
    ear_closed_window_s: float = 600.0  # decay of the closed-frame EAR histogram
    ear_closed_min_mass: float = 5.0   # frames of observed closure before the 2nd percentile replaces the ratio
    ear_closed_max_ratio: float = 0.6  # observed closed level is capped at this share of the open level
    blink_rate_min_elapsed_s: float = 10.0  # blink rate reported after this much tracking
    slow_blink_repeat_s: float = 60.0
    frequent_yawn_repeat_s: float = 60.0
    nod_baseline_window_s: float = 30.0  # running median window of the head pitch
    nod_near_deg: float = 5.0          # 'near the baseline' band for the nod start / recovery
    drowsy_repeat_s: float = 30.0      # DROWSY / SEVERE_DROWSY re-emitted while the level persists
    score_window_s: float = 600.0      # yawns / microsleeps counted into the score over this window
    score_perclos_gain: float = 250.0  # PERCLOS 0.15 -> 37.5 points
    score_long_blink_share: float = 20.0
    score_yawn: float = 12.0
    score_nod: float = 15.0
    score_microsleep: float = 40.0
    # --- behaviour rework (docs/DESIGN.md §6) ---
    closure_deep_fraction: float = 0.5  # MICROSLEEP / SLEEP / EYES_CLOSED need this share of the closure's frames >= 80 % closed (openness < perclos_closed): lowered lids (looking down) do not escalate
    perclos_long_window_s: float = 180.0  # long-window PERCLOS (Dinges & Grace: 1-min PERCLOS is the least reliable; VTTI: > 10 % over 150 s = drowsy)
    perclos_long_bucket_s: float = 1.0    # accumulated in 1-s buckets (bounded memory on the MCU)
    perclos_long_min_usable_s: float = 90.0
    perclos_long_drowsy: float = 0.10     # DROWSY from PERCLOS needs the 60-s value >= perclos_drowsy AND the long value >= this
    perclos_recover: float = 0.08         # DROWSY -> ALERT needs the long PERCLOS below this (or invalid) ...
    perclos_severe_exit: float = 0.20     # SEVERE -> DROWSY needs the 60-s PERCLOS below this ...
    score_drowsy_exit: float = 40.0       # ... and the score below these ...
    score_severe_exit: float = 65.0
    level_recovery_s: float = 60.0        # ... after the level's entry condition has been false this long (hysteresis)
    nod_min_closed_s: float = 0.3         # a HEAD_NOD needs this much closed-eye time during the dip (a normal blink inside an open-eye dip is not a nod)


@dataclass
class AlertConfig:
    driver_absent_s: float = 5.0       # DRIVER_NOT_VISIBLE event ...
    driver_absent_alert_s: float = 10.0  # ... audible
    alert_cooldown_s: float = 4.0
    drowsiness_cooldown_s: float = 30.0
    ack_suppress_s: float = 30.0       # driver acknowledged (button / key): the acknowledged alert type stays silent this long (Euro NCAP allows suppression after acknowledgment)
    ack_abuse_count: int = 3           # acknowledgements beyond this many within ack_abuse_window_s are ignored
    ack_abuse_window_s: float = 120.0
    driver_absent_repeat_s: float = 30.0  # DRIVER_NOT_VISIBLE re-voiced at this interval while the face stays absent
    microsleep_needs_calibration: bool = True  # MICROSLEEP is voiced only once the forward reference is at least PROVISIONAL (a proxy for "driving" when the speed is unknown); SLEEP / EYES_CLOSED always
    speed_gate_kmh: float = 10.0       # when the vehicle speed is known and below this, only DRIVER_NOT_VISIBLE and closure alerts are voiced (Euro NCAP: distraction warnings from 20 km/h, learning allowed below)
    eyes_unreadable_s: float = 10.0    # face present but the eyes unmeasurable this long -> EYES_UNREADABLE (info, once per episode)


@dataclass
class DmsConfig:
    front_end: FrontEndConfig = field(default_factory=FrontEndConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    attention: AttentionConfig = field(default_factory=AttentionConfig)
    drowsiness: DrowsinessConfig = field(default_factory=DrowsinessConfig)
    alerts: AlertConfig = field(default_factory=AlertConfig)
    zones: list[Zone] = field(default_factory=default_zones)

    # --- serialisation -------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, path: Path | str) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "DmsConfig":
        return _from_dict(cls, value)

    @classmethod
    def from_json(cls, path: Path | str) -> "DmsConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def validate(self) -> None:
        a, c, d = self.attention, self.calibration, self.drowsiness
        if a.driver_side not in ("left", "right"):
            raise ValueError("attention.driver_side must be 'left' or 'right'")
        if not (0.0 < d.close_enter < d.close_exit <= 1.0):
            raise ValueError("drowsiness.close_enter < close_exit in (0, 1]")
        if not (self.front_end.focal_scale > 0.0 and self.front_end.max_dt_s > 0.0):
            raise ValueError("front_end.focal_scale and max_dt_s must be positive")
        if self.front_end.extraction not in ("mesh_roi", "task_graph"):
            raise ValueError("front_end.extraction must be 'mesh_roi' or 'task_graph'")
        if c.tau_short_s >= c.tau_long_s:
            raise ValueError("calibration.tau_short_s must be shorter than tau_long_s")
        if a.long_glance_s <= a.glance_gap_tolerance_s:
            raise ValueError("attention.long_glance_s must exceed glance_gap_tolerance_s")
        if not (0.0 < a.look_down_exit_deg <= a.look_down_deg and 0.0 < a.look_up_exit_deg <= a.look_up_deg):
            raise ValueError("attention: 0 < look_*_exit_deg <= look_*_deg")
        if not (0.0 <= a.look_filter_s <= 5.0 and a.lateral_head_min_deg >= 0.0):
            raise ValueError("attention: look_filter_s in [0, 5] and lateral_head_min_deg >= 0")
        if not (a.long_glance_s <= a.long_glance_mirror_s and a.lateral_glance_moving_s <= a.lateral_glance_s):
            raise ValueError("attention: long_glance_s <= long_glance_mirror_s and lateral_glance_moving_s <= lateral_glance_s")
        if not (0.0 <= d.closure_deep_fraction <= 1.0 and d.perclos_long_window_s > d.perclos_window_s and d.perclos_long_bucket_s > 0.0):
            raise ValueError("drowsiness: closure_deep_fraction in [0, 1], perclos_long_window_s > perclos_window_s, bucket > 0")
        if not (d.score_drowsy_exit < d.score_drowsy <= d.score_severe_exit < d.score_severe and d.perclos_severe_exit < d.perclos_severe):
            raise ValueError("drowsiness: exit thresholds must sit below the entry thresholds")
        names = [z.name for z in self.zones]
        if len(names) != len(set(names)):
            raise ValueError("zone names must be unique")
        if not any(z.kind == "road" for z in self.zones):
            raise ValueError("a 'road' zone is required")


def _from_dict(cls, value):
    if is_dataclass(cls) and isinstance(value, dict):
        kwargs = {}
        for f in fields(cls):
            if f.name not in value:
                continue
            v = value[f.name]
            if f.name == "zones":
                kwargs[f.name] = [Zone(**{k: (tuple(x) if isinstance(x, list) else x) for k, x in z.items()}) for z in v]
            elif is_dataclass(f.type) if isinstance(f.type, type) else False:
                kwargs[f.name] = _from_dict(f.type, v)
            elif isinstance(v, dict):
                sub = {"front_end": FrontEndConfig, "calibration": CalibrationConfig, "attention": AttentionConfig,
                       "drowsiness": DrowsinessConfig, "alerts": AlertConfig}.get(f.name)
                kwargs[f.name] = _from_dict(sub, v) if sub is not None else v
            elif isinstance(v, list) and not isinstance(v, str):
                kwargs[f.name] = tuple(v)
            else:
                kwargs[f.name] = v
        return cls(**kwargs)
    return value


DEFAULT = DmsConfig()
