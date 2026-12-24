"""DashPal 3.x engine settings (dms.legacy: firmware 4.0 still reads config.json into the C struct generated from this file,
dms_config_gen.h; the 4.0 engine's own settings are dms/config_default.json). The generator tools/gen_config_header.py and the
3.x engine went with the old pipeline; the original description follows.

Single source of truth for every threshold of the driver monitoring system.

All values are SI (seconds, degrees, km/h, unit-less ratios) and trace to the design spec
("Driver Monitoring System (DMS) Design Spec", summarised in docs/DESIGN.md) section named in
the comment.  Every value can be overridden at run time from JSON (``DmsConfig.from_json`` on
the PC, ``config.json`` on the ESP32's flash, edited over USB) without rebuilding anything: the C engine
reads the same dotted keys (``distraction.buffer_highway_s``) through the table that
``tools/gen_config_header.py`` generates from this file into ``dms_config_gen.h``.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

NAN = float("nan")

# --------------------------------------------------------------------------- zones

# zone categories (spec "The zones built from the road centre")
ON_ROAD = "on_road"
DRIVING = "driving"            # driving-related glance targets: mirrors, instrument cluster
NON_DRIVING = "non_driving"
CATEGORIES = (ON_ROAD, DRIVING, NON_DRIVING)

# drain groups of the attention buffer (spec Rule D1 table)
DRAIN_NONE = "none"            # on-road: refills
DRAIN_DRIVING = "driving"      # mirrors / cluster: 1 s grace, 1.0x
DRAIN_STANDARD = "standard"    # centre stack, passenger, other: 1.0x
DRAIN_LAP = "lap"              # lap / phone: 1.25x
DRAIN_FAR = "far"              # far lateral / behind: 1.5x (shoulder check: 1 s grace)
DRAIN_GROUPS = (DRAIN_NONE, DRAIN_DRIVING, DRAIN_STANDARD, DRAIN_LAP, DRAIN_FAR)

SHAPE_RECT = "rect"
SHAPE_CIRCLE = "circle"
SHAPE_ELLIPSE = "ellipse"
SHAPES = (SHAPE_RECT, SHAPE_CIRCLE, SHAPE_ELLIPSE)

UNBOUNDED = 1000.0             # a rectangle side at +-UNBOUNDED degrees is open


@dataclass
class Zone:
    """A gaze zone relative to the calibrated road centre.

    Coordinates: ``yaw`` degrees POSITIVE TOWARD THE PASSENGER (the spec's convention; the
    driver-side setting maps the camera read into it, so the table never changes), ``pitch``
    degrees positive up.  ``rect``: ``yaw_lo..yaw_hi`` x ``pitch_lo..pitch_hi`` (+-UNBOUNDED =
    open side).  ``circle``: centred on the road centre with the calibrated radius.
    ``ellipse``: centre ``(yaw_c, pitch_c)``, semi-axes ``(yaw_r, pitch_r)`` (learned mirror
    clusters).  ``widen``: grows with the uncalibrated / head-only margin and the turn / curve
    extension.  ``learnable``: DBSCAN zone learning may reshape it (the mirrors)."""

    name: str
    category: str
    drain: str
    shape: str = SHAPE_RECT
    yaw_lo: float = -UNBOUNDED
    yaw_hi: float = UNBOUNDED
    pitch_lo: float = -UNBOUNDED
    pitch_hi: float = UNBOUNDED
    yaw_c: float = 0.0
    pitch_c: float = 0.0
    yaw_r: float = 0.0
    pitch_r: float = 0.0
    widen: bool = False
    learnable: bool = False


def default_zones() -> list[Zone]:
    """The spec's default zone map in priority order (the first matching zone wins; anything
    that matches none is OTHER: non-driving, standard drain)."""

    return [
        Zone("ROAD_CENTRE", ON_ROAD, DRAIN_NONE, SHAPE_CIRCLE, widen=True),
        Zone("REARVIEW_MIRROR", DRIVING, DRAIN_DRIVING, yaw_lo=20.0, yaw_hi=35.0, pitch_lo=5.0, pitch_hi=15.0, learnable=True),
        Zone("DRIVER_MIRROR", DRIVING, DRAIN_DRIVING, yaw_lo=-60.0, yaw_hi=-30.0, pitch_lo=-12.0, pitch_hi=8.0, learnable=True),
        Zone("PASSENGER_MIRROR", DRIVING, DRAIN_DRIVING, yaw_lo=45.0, yaw_hi=60.0, pitch_lo=-12.0, pitch_hi=5.0, learnable=True),
        Zone("CLUSTER", DRIVING, DRAIN_DRIVING, yaw_lo=-15.0, yaw_hi=15.0, pitch_lo=-25.0, pitch_hi=-10.0),
        Zone("FORWARD_ROAD", ON_ROAD, DRAIN_NONE, yaw_lo=-25.0, yaw_hi=30.0, pitch_lo=-10.0, pitch_hi=12.0, widen=True),
        Zone("FAR_LATERAL_DRIVER", NON_DRIVING, DRAIN_FAR, yaw_hi=-60.0),
        Zone("FAR_LATERAL_PASSENGER", NON_DRIVING, DRAIN_FAR, yaw_lo=60.0),
        Zone("LAP", NON_DRIVING, DRAIN_LAP, pitch_hi=-30.0),
        Zone("CENTRE_STACK", NON_DRIVING, DRAIN_STANDARD, yaw_lo=15.0, yaw_hi=45.0, pitch_hi=-10.0),
    ]


# --------------------------------------------------------------------------- sections

@dataclass
class FrontEndConfig:
    """Per-frame perception on the PC (the ESP32 has its own constants in app_config.h)."""

    focal_scale: float = 0.75           # fx / image width (1.1614 for the LBW replay, 0.770 for the XIAO OV2640)
    tta: bool = False                   # network mirror TTA (measured worth < 0.02 deg on single-pass landmarks)
    extraction: str = "mesh_roi"        # "mesh_roi" (gaze-direct log Â§46, mirror-averaged) | "task_graph" (one pass)
    stat_warmup_frames: int = 30        # frames before the subject statistic replaces the training mean
    stat_window_s: float = 120.0
    stat_hist_lo: float = -0.2
    stat_hist_hi: float = 0.2
    stat_hist_bin: float = 0.0025
    stat_min_openness: float = 0.6      # the subject statistic learns only from open-eye frames


@dataclass
class VehicleConfig:
    """Install-time settings (spec "Stage 0: install" and "Setup without an app")."""

    driver_side: str = "LHD"            # "LHD" | "RHD": mirrors every left/right zone
    camera_mirrored: bool = False       # True when the frames are mirrored (image right = the driver's right)
    sensitivity: str = "normal"         # "low" | "normal" | "high": scales the look-away budget (anti-annoyance 9)
    assumed_speed_kmh: float = 50.0     # speed used while NO speed source reports (< 0: treat as stationary)
    tz_offset_min: float = 0.0          # legacy replay clock offset; unused by camera-only deployment
    units: str = "kmh"                  # "kmh" | "mph" (display / logs only)
    seed_yaw_deg: float = NAN           # optional install seed of the road centre, camera-frame yaw ...
    seed_pitch_deg: float = NAN         # ... and pitch (NaN = none)


@dataclass
class QualityConfig:
    """Per-frame quality state TRACKING / HEAD_ONLY / LOST (spec "Quality states")."""

    min_detector_score: float = 0.5
    min_in_frame_fraction: float = 0.9     # below: HEAD_ONLY ...
    lost_in_frame_fraction: float = 0.5    # ... below this: LOST
    max_head_yaw_deg: float = 40.0         # head yaw against the camera axis beyond this: eyes unreliable ...
    offaxis_head_yaw_deg: float = 55.0     # ... except up to this when the head is within offaxis_rel_deg of the driver's
    offaxis_rel_deg: float = 20.0          #     usual yaw and that usual yaw is past offaxis_min_usual_deg (an off-axis
    offaxis_min_usual_deg: float = 30.0    #     mount sees the normal pose turned; on LBW a 20-deg limit let big head turns
                                           #     of ordinary drivers into the calibration)
    other_face_box: float = 0.15           # another face: the face box jumped this many frame widths from the driver's ...
    other_face_iod_ratio: float = 0.4      # ... at a size this much smaller (or 1 / (1 - this) larger): treated as no face
                                           #     (a passenger seen from the driver's camera is ~60 % smaller; a turned head
                                           #     shrinks the projected IOD only by cos(yaw)) ...
    other_face_accept_s: float = 30.0      # ... until it stays this long (a farther face) ...
    other_face_closer_s: float = 3.0       # ... or this long (a nearer one: the driver's seat) - then the driver-change test runs
    min_eye_visibility: float = 0.5        # far-eye gate value for an eye to count as readable
    min_brightness: float = 20.0           # mean face luma (0-255) below this: HEAD_ONLY (NaN input = unknown = pass)
    min_sharpness: float = 0.0             # Laplacian variance of the face region (0 = test off: camera dependent)
    gaze_max_age_s: float = 1.0            # a reused gaze prediction (ESP32 skip frames) older than this is no gaze
    head_only_gain: float = 1.25           # HEAD_ONLY: gaze ~ this x the head turn (the head carries ~80 % of a large gaze shift)
    lost_turn_window_s: float = 0.6        # a face lost within this after ...
    lost_turn_speed_dps: float = 60.0      # ... a head turn this fast, or ...
    lost_turn_yaw_deg: float = 35.0        # ... with the head already this far from its resting pose, is a look back
    lost_turn_max_s: float = 8.0           # a look-back lasts at most this long; after it the loss counts as occlusion
    occlusion_notice_s: float = 10.0       # no usable face this long at speed -> MONITORING_LIMITED (Euro NCAP 10 s)
    face_lost_arm_s: float = 5.0           # a face in view this long arms the no-face rule (no road centre needed; kept until
                                           # the engine resets) ...
    face_lost_s: float = 4.0               # ... which logs FACE_LOST once the absence clock (the time the face has then been
                                           # counted out of view) reaches this (turned around, slumped, left the seat, the camera
                                           # knocked or covered)
    face_back_s: float = 1.0               # an absence ends once the face has been back facing the road this long in a row (one
                                           # in-view frame is flicker: a hand, glare)
    face_drain_rate: float = 0.5           # while the absence clock is under face_drain_below_s (and face_lost_s), each return
                                           # frame (in view, facing the road, the eyes not closed, not HEAD_ONLY with the head
                                           # dropped) takes off this many times its own time (at most timing.single_sample_s per
                                           # frame), so short misses of a present driver do not add up ...
    face_drain_below_s: float = 1.0        # ... and from this clock on nothing drains, so a real absence's alert comes at most this
                                           # much later (on 100-Driver a drain past 1 s, or faster than 0.5, delayed the alert for
                                           # real look-aways: tools/noface_eval.py)
    slump_escalate_s: float = 9.0          # a slump out of view escalates (UNRESPONSIVE no_return) once the absence reaches this
                                           # while moving
    slump_closure_s: float = 0.3           # the slump's closed-eyes half: the eyes closed at least this long on the last frame in
                                           # view (a blink during a head turn is not a slump)
    blind_luma_lo: float = 20.0            # a frame with no face found whose whole-frame mean luma (scene_luma) is below this ...
    blind_luma_hi: float = 235.0           # ... or above this cannot be judged ...
    blind_onset_s: float = 1.0             # ... unless the last in-view frame, at most this long before, showed a cause (not facing
                                           # the road, a turn at lost_turn_speed_dps, the head dropped, the eyes closed
                                           # slump_closure_s) ...
    blind_cover_seen_s: float = 2.0        # ... or the face had been in view this long in a picture inside the limits (a covered or
                                           # knocked camera), or a face was found and rejected during the absence; a frame that
                                           # cannot be judged holds the absence and never ends it
    blind_turn_s: float = 15.0             # an absence judged only by a turn (not facing the road or a fast turn on the last view:
                                           # no dropped head or closure, no cover, no face found and rejected) ends after this long
                                           # in a row of frames with no face found in a picture too dark or too bright (the driver
                                           # may face the road again where the detector cannot find the face); at least
                                           # face_lost_s, so a turn in the dark still alerts
    face_unseen_arm_s: float = 30.0        # the car known moving this long in total since the reset arms the no-face rule for
                                           # a face never seen (the camera aimed wrong, the driver out of frame)


@dataclass
class TimingConfig:
    """Frame-period handling: every rule works in seconds from the frame timestamps."""

    max_dt_s: float = 0.5                  # accumulator step clip (frame drops, timestamp jumps) ...
    dt_clip_period_factor: float = 2.5     # ... raised to factor x the typical frame period on a slow device
    dt_gap_factor: float = 6.0             # a step beyond max(1 s, factor x typical) is a stream gap
    gap_reset_s: float = 2.0               # a stream gap this long ends any running glance / closure
    single_sample_s: float = 0.5           # an off-road sample after an on-road / unknown one counts at most this long (at 0.15 fps one frame cannot prove a 7-s glance)
    low_rate_period_s: float = 0.25        # typical frame period above which ...
    low_rate_min_closed_frames: int = 3    # ... a closure needs this many consecutive closed frames
    blink_stats_min_fps: float = 15.0      # blink-duration features need this rate (spec "Frame-rate needs")


@dataclass
class SmoothingConfig:
    """Spec "Smoothing and debouncing"."""

    median_window_s: float = 0.3           # causal median over <= median_max_samples inside this window (lag < 150 ms)
    median_max_samples: int = 5
    zone_hysteresis_deg: float = 2.5       # a zone is left only this far beyond its boundary
    glance_end_s: float = 0.1              # a glance ends after this long back on the road
    blink_hold_s: float = 0.5              # the last valid gaze is held through closures shorter than this


@dataclass
class ContextConfig:
    """Vehicle context (spec "Vehicle context" and "Context adjustments")."""

    alert_min_speed_kmh: float = 20.0      # advisories / warnings (Tier 1 / 2, MICROSLEEP, the no-face alert) sound from here ...
    alert_off_kmh: float = 15.0            # ... and keep sounding until the speed has stayed below this ...
    alert_off_hold_s: float = 2.0          # ... this long (hysteresis: no flicker around 20 km/h)
    critical_min_speed_kmh: float = 0.0    # SLEEP and UNRESPONSIVE sound from this speed (0: at any speed, a known stop included)
    highway_speed_kmh: float = 50.0        # the highway budget from here, the city budget below
    stationary_kmh: float = 10.0           # distraction logging only below
    stop_hold_s: float = 3.0               # a KNOWN speed below stationary_kmh this long: a running distraction warning and a
                                           # pending D4 stop (the car has stopped; an unknown speed never counts as stopped)
    straight_max_yaw_rate_dps: float = 2.0  # straight-driving flag: yaw rate under this ...
    straight_hold_s: float = 3.0           # ... for this long ...
    straight_min_speed_kmh: float = 30.0   # ... at or above this speed
    turn_yaw_rate_dps: float = 8.0         # junction turn: yaw rate over this ...
    turn_max_speed_kmh: float = 40.0       # ... below this speed ...
    turn_extend_deg: float = 30.0          # ... extends the forward road toward the turn ...
    turn_hold_s: float = 2.0               # ... until this long after the yaw rate dropped
    curve_yaw_rate_dps: float = 2.5        # a curve at speed: sustained yaw rate over this ...
    curve_hold_s: float = 2.0              # ... for this long ...
    curve_extend_deg_per_dps: float = 2.5  # ... extends the forward road toward the inside by this x rate ...
    curve_max_extend_deg: float = 15.0     # ... up to this
    lane_change_min_dps: float = 1.0       # lane-change yaw pulse: |yaw rate| between these ...
    lane_change_max_dps: float = 8.0
    lane_change_min_speed_kmh: float = 40.0
    lane_change_window_s: float = 3.0      # ... within this of a far-lateral glance's start


@dataclass
class CalibrationConfig:
    """Road-centre calibration (spec "Calibration")."""

    yaw_lo: float = -70.0                  # histogram range, camera-frame degrees
    yaw_hi: float = 70.0
    pitch_lo: float = -50.0
    pitch_hi: float = 50.0
    bin_deg: float = 1.0                   # Stage 1 step 3
    smooth_sigma_deg: float = 2.0
    refine_deg: float = 4.0                # the peak is refined to the sample mean within this (sub-bin precision)
    sample_interval_s: float = 0.1         # samples at most at 10 Hz
    min_speed_kmh: float = 20.0            # Stage 1 learns at or above this speed
    min_collect_s: float = 20.0            # Stage 1 passes after this many qualifying seconds once the mode holds
    early_fraction: float = 0.8            # this share of the samples and is stable (the modes of the older and the
    stable_deg: float = 3.0                # newer half of the samples agree within this) ...
    collect_s: float = 60.0                # ... or after this many on confidence alone (the spec's 1-minute pass) ...
    ready_deadline_s: float = 55.0         # ... or, this long after the face appeared (wall time), with a stable mode
    deadline_fraction: float = 0.65        #     holding this share of the samples (a driver who keeps glancing around) ...
    ready_force_s: float = 55.0            # ... and at the latest this long after the face appeared: TENTATIVE readiness on the
                                           #     best estimate (the densest road-like mode) with conservative detection -
    tentative_widen_deg: float = 5.0       #     on-road zones widened by this more ...
    tentative_budget_gain: float = 2.0     #     ... the look-away budget x (1 + gain), VATS / phone pattern silent - easing
    confidence_ramp_s: float = 30.0        #     off over this once a confident mode confirms the centre
    plausible_up_deg: float = 8.0          # plausibility: a cluster this far ABOVE the mode ...
    plausible_share: float = 0.2           # ... holding this share of the samples ...
    plausible_ear_ratio: float = 1.08      # ... with eyes this much more open ...
    plausible_head_deg: float = 6.0        # ... or the head this much higher is the road: the dominant cluster is a
                                           #     phone / the lap (lowered lids and head), never learned as the road
    max_collect_s: float = 180.0           # no pass by then: low-confidence mode; the sample window slides
    check_interval_s: float = 1.0
    cluster_deg: float = 15.0              # main cluster and confidence radius
    confidence_fraction: float = 0.7
    radius_percentile: float = 85.0
    radius_min_deg: float = 8.0
    radius_max_deg: float = 15.0
    default_radius_deg: float = 10.0
    provisional_min_s: float = 15.0        # a provisional centre from the running histogram after this much (no seed)
    ema_tau_s: float = 180.0               # staying calibrated: EMA of on-road straight-driving samples ...
    max_drift_deg_per_min: float = 0.5     # ... moving the centre at most this fast
    recentre_window_s: float = 180.0       # re-anchoring: the Stage-1 mode of this many recent qualifying seconds ...
    recentre_min_s: float = 45.0           # ... (at least this many since the last calibration / re-anchor / posture change) ...
    recentre_min_samples: int = 30         # ... and at least this many samples (a slow camera: the window grows) ...
    recentre_interval_s: float = 15.0      # ... checked every this many qualifying seconds ...
    recentre_drift_deg: float = 2.0        # ... replaces the centre when it sits this far from it (drift the EMA is too slow for) ...
    recentre_posture_deg: float = 2.0      # ... or this far after a posture change (then from post-change samples only; LBW: 2 beats 1 / 1.5)
    recentre_refine_deg: float = 1.5       # ... or this far on the first check after a re-anchor (a clean post-anchor window; LBW: 1.5 beats 0.7 / 1 / off)
    glide_deg_per_s: float = 1.0           # a re-anchored centre glides to its new place at most this fast (no jumps)
    posture_short_s: float = 10.0          # posture change: medians of the last this-many seconds of on-road frames ...
    posture_iod_ratio: float = 0.10        # ... head distance changed by this share (IOD ratio) ...
    posture_box_shift: float = 0.06        # ... or the face moved this many frame widths (~5 cm) ...
    posture_persist_s: float = 10.0        # ... for this long, against the position at the last (re-)anchor (head rotation is no
                                           #     posture signal: on LBW it swings 6-12 deg while the gaze stays on the road)
    posture_hold_s: float = 180.0          # a posture change lowers the re-anchor threshold for this long
    uncalibrated_widen_deg: float = 5.0    # on-road zones widened by this until calibrated ...
    widen_until_confirmed: bool = True     # ... and until an early pass is confirmed by the full collection
    ear_open_percentile: float = 90.0      # open-eye EAR = this percentile of the on-road EAR during calibration
    mar_neutral_percentile: float = 50.0
    frontal_head_yaw_deg: float = 20.0     # eye / mouth / signature baselines learn only while the head is this frontal
    # Camera bump / re-aim (or the seat slid): the face JUMPS in the image while the landmark head pose
    # and the face size stay (a camera rotation only translates the face's image - measured by
    # re-projecting LBW landmarks: 10 deg of camera yaw move the face 10 deg of focal length and the
    # head pose < 1 deg; the gaze network follows only ~40 % of it).  Short medians ...
    bump_short_s: float = 3.0
    bump_long_s: float = 30.0              # ... against the preceding long ones:
    bump_ray_deg: float = 4.0              # the face moved this far (box shift / focal length) ...
    bump_iod_ratio: float = 0.1            # ... at an unchanged distance (IOD ratio within this) ...
    bump_head_deg: float = 6.0             # ... and an unchanged head pose (within this: a head turn is no bump) ...
    bump_persist_s: float = 3.0            # ... for this long
    bump_min_long_s: float = 20.0          # tracked seconds the long baseline needs
    bump_relock_s: float = 15.0            # then: the re-anchor window restarts, the on-road zones stay widened and the
                                           #     centre re-locks on this many post-bump qualifying seconds (any distance)
    change_gap_s: float = 5.0              # driver change: a face gap this long at a stop ...
    change_gap_unknown_speed_s: float = 30.0  # ... (this long when no speed source says the car stopped) ...
    change_compare_s: float = 8.0          # ... then this many tracked seconds compared with before:
    change_iod_ratio: float = 0.25         # seat / head position jump |IOD ratio - 1| ...
    change_box_shift: float = 0.15         # ... or face box moved this many frame widths ...
    change_signature: float = 4.0          # ... or the face-shape signature distance above this (within-driver sd; tools/signature_eval.py: 3 % of same-driver sessions exceed it)
    signature_min_s: float = 8.0           # frontal tracked seconds before a signature is trusted
    # Eye-centred road mode (road_mode): a driver looking at the road holds the pupils near the middle of the eyes, the
    # head facing the same way; glances turn the eyes in the head first.  A sample is eyes-centred when the pupils' place in
    # the head's own frame (FrameInput.iris_x / iris_y) lies near where it is for a driver looking straight ahead with that
    # head pose - a population reference, linear in the head pose (the face model's iris depth leaves part of the head
    # rotation in the offsets; LBW road-labelled frames: x tracks head yaw, y head pitch) ...
    eyes_ref_x: float = -0.0013            # ... x: this + eyes_ref_x_deg x head yaw (camera frame, deg) ...
    eyes_ref_x_deg: float = -0.0056
    eyes_ref_y: float = -0.0943            # ... y: this + eyes_ref_y_deg x head pitch ...
    eyes_ref_y_deg: float = 0.0090
    eyes_centred_x: float = 0.05           # ... within this many eye widths sideways ...
    eyes_centred_y: float = 0.05           # ... and this many up / down (LBW: 81 % of road frames, 25 % of looks > 15 deg off)
    eyes_weight: float = 1.0               # an eyes-centred sample counts this much in the mode (1: off, the default - on 75
                                           # LBW sessions 2 left the final centre error 0.02 deg worse in the mean, 0.09 at
                                           # p90, while it halved the worst 60-s error and lowered the tracking error:
                                           # artifacts/eyes_centred_eval*.json; 2 turns it on) ...
    eyes_min_samples: int = 10             # ... and when at least this many and ...
    eyes_min_share: float = 0.25           # ... this share of the samples are eyes-centred,
    eyes_agree_deg: float = 4.0            # a confident mode of those alone more than this from the weighted mode wins
                                           # (the early pass waits while it does)


@dataclass
class ZoneLearningConfig:
    """Zone learning: DBSCAN on off-road fixations (spec "Zone learning")."""

    enabled: bool = True
    fixation_min_s: float = 0.2            # gaze stable this long ...
    fixation_max_dev_deg: float = 2.0      # ... within this of the running fixation centre
    max_points: int = 400                  # fixation ring (this trip)
    eps_deg: float = 3.5
    min_pts: int = 6
    min_cluster_points: int = 10
    min_span_s: float = 300.0              # a cluster's fixations must span this long (recurring glances, not one long look)
    max_median_s: float = 1.0              # mirror glances are brief
    anchor_deg: float = 12.0               # cluster centre within this of the default mirror box centre
    min_axis_deg: float = 3.0              # learned ellipse semi-axis floor, else ...
    axis_sd: float = 2.0                   # ... this many standard deviations ...
    margin_deg: float = 1.5                # ... plus this
    run_interval_s: float = 300.0


@dataclass
class DistractionConfig:
    """Spec "Distraction detection rules" D1-D4."""

    buffer_highway_s: float = 3.5          # D1 buffer at >= highway speed (EU ADDW: 3.5 s above 50 km/h)
    buffer_city_s: float = 6.0             # D1 buffer at 20-50 km/h (and the logging buffer below 20)
    buffer_unknown_s: float = 3.5          # D1 buffer while no speed source reports (camera only: the speed could be anything)
    sensitivity_low: float = 1.15
    sensitivity_high: float = 0.85
    low_cap_highway_s: float = 4.0         # Low is capped here (highway and unknown speed) ...
    low_cap_city_s: float = 6.0            # ... and here (city: ADDW's 6 s)
    refill_rate: float = 1.0               # s per s after ...
    refill_delay_s: float = 0.1            # ... this long back on the road
    rearm_fraction: float = 0.5            # D1 re-alerts only after the buffer refilled to this share (anti-annoyance 2)
    grace_driving_s: float = 1.5           # mirrors / cluster
    grace_shoulder_s: float = 1.5          # far lateral that looks like a shoulder check
    drain_driving: float = 1.0
    drain_standard: float = 1.0
    drain_lap: float = 1.25
    drain_far: float = 1.25
    realert_min_s: float = 15.0            # a LONG_GLANCE within this of the last one that SOUNDED is logged without sound (it
                                           # still arms D4 and counts toward REPEATED_DISTRACTION exactly as if voiced)
    shoulder_head_speed_dps: float = 100.0  # shoulder check: a head turn this fast ...
    shoulder_after_mirror_s: float = 3.0   # ... or a glance following a mirror glance within this, or a lane-change yaw pulse
    head_pitch_gaze_gain: float = 1.5      # downward gaze from the head: pitch = min(gaze, gain x head pitch) ...
    head_pitch_fuse_deg: float = 20.0      # ... once the head is this far below its resting pitch (a phone in the lap; LBW drivers hold -16 deg on the road)
    head_pitch_fuse_gaze_deg: float = 5.0  # ... and the eyes read at least this far down too (the head alone drifts: one LBW driver holds -20 deg watching the road)
    tentative_onroad_share: float = 0.5    # while the calibration is tentative, D1 sounds only when the gaze was on the
    tentative_share_window_s: float = 30.0  # road (by the tentative centre) this share of the last this-many seconds - a
                                           # driver "off the road" most of the time means the tentative centre is wrong
    vats_window_s: float = 30.0            # D2
    vats_threshold_s: float = 10.0
    vats_rearm_fraction: float = 0.5
    vats_after_glance_s: float = 30.0      # VATS within this of a LONG_GLANCE that sounded: logged without sound (same meaning)
    phone_glance_s: float = 1.0            # D3: lap glances of >= this ...
    phone_count: int = 3                   # ... this many ...
    phone_window_s: float = 30.0           # ... within this
    phone_repeat_s: float = 600.0
    handheld_repeat_s: float = 60.0        # PHONE_HANDHELD (the device's behaviour model): logged at most once in this; it
                                           # sounds like any advisory (silent in the warm-up / before ready, alerts.advisory_repeat_s)
    unresponsive_s: float = 5.0            # D4: no forward-road gaze this long after a distraction warning (D1 / D2; also the
                                           # slump escalation's 4 + 5 s of absence) ...
    unresponsive_return_s: float = 2.0     # ... a return to the road at least this long cancels it (Euro NCAP: a return of
                                           # >= 2 s ends a glance sequence; shorter returns between looks away do not)
    repeat_count: int = 3                  # anti-annoyance 8: this many Tier-2 distraction warnings ...
    repeat_window_s: float = 600.0         # ... in this window give one Tier-1 voice line
    log_glance_s: float = 2.0              # logged only: single off-road glances longer than this (NHTSA)
    mirror_check_min_s: float = 0.2        # a mirror check lasts at least this
    prc_radius_deg: float = 8.0            # cognitive indicators (logged only): percent road centre cone ...
    prc_window_s: float = 60.0             # ... over this window ...
    prc_high: float = 0.92                 # ... concentration when PRC >= this ...
    prc_max_sd_deg: float = 3.0            # ... and the gaze SD < this
    no_scan_s: float = 15.0                # no glance outside the road centre this long at speed


@dataclass
class DrowsinessConfig:
    """Spec "Drowsiness detection rules": eye closure, fast rules F1-F4, yawns, nods."""

    closed_openness: float = 0.3           # closed below ...
    open_openness: float = 0.45            # ... open again above (hysteresis)
    near_eye_yaw_deg: float = 25.0         # past this head yaw only the eye nearer the camera is read
    closed_ear_prior: float = 0.25         # closed-eye EAR as a share of the open EAR (MediaPipe lids never meet; LBW blink minima 0.14-0.28)
    closed_ear_min: float = 0.15           # the learned closed level is clamped to this ...
    closed_ear_max: float = 0.6            # ... and this share of the open EAR
    closed_learn_count: int = 3            # closures before the learned closed level replaces the prior
    ear_open_prior: float = 0.30           # MediaPipe open-eye EAR before any baseline
    ear_open_window: int = 600             # open-eye baseline samples kept (1 Hz)
    ear_open_sample_s: float = 1.0
    # Looking down lowers the lids (the upper lid follows the eye): low openness alone cannot tell a
    # look at the lap / phone from a closure (100-Driver Cam3: a quarter of look-down frames read
    # openness < 0.08).  Look-down evidence on a frame: the head this far below its resting pitch ...
    look_down_head_deg: float = 8.0
    look_down_deg: float = 15.0            # ... or the last eyes-open gaze this far below the road centre ...
    look_down_gaze_age_s: float = 1.0      # ... (at most this old) ...
    look_down_lid: float = 0.012           # ... or the lower lid dropped this many eye widths below the driver's own
                                           #     on-road median (closing the eyes raises the lower lid instead) ...
    look_down_lid_veto: float = 0.03       # ... while a lower lid RAISED this much vetoes the head / gaze evidence (the
                                           #     lids closing; 100-Driver sleep frames: median -0.040)
    look_down_onset_s: float = 0.5         # A low-lid episode with look-down evidence on >= look_down_share of its
    look_down_share: float = 0.5           #     frames within this of its onset is a LOOK DOWN (eyes off the road: the
                                           #     distraction rules), not a closure; lids that close first and a head
                                           #     that drops after them (nodding off) stay a closure.  A look-down
                                           #     episode becomes a closure once this long passes without evidence.
    lid_pitch_gain_deg: float = 30.0       # lowered lids while looking down: eye-in-head pitch ~ -gain x (1 - openness /
    lid_pitch_openness: float = 0.6        #     lid_pitch_openness) (the gaze network under-reads vertical gaze)
    # Eye-closure probability input (eye model head, esp-eyestate; NaN = absent): thresholds tuned on the
    # 100-Driver drivers it was not tested on (person id % 5 != 0), tools/d100_lookdown_eval.py --eye-model
    closed_prob: float = 0.5               # closed at or above this ...
    open_prob: float = 0.3                 # ... open again below this ...
    deep_prob: float = 0.6                 # ... a deep (PERCLOS-grade) closed frame at or above this (P is no lid position:
                                           #     at 0.8 only ~46 % of closed frames qualify) ...
    look_down_prob: float = 0.7            # ... while looking down: closed at or above this ...
    look_down_open_prob: float = 0.5       # ... open again below this ...
    prob_max_openness: float = 0.6         # ... and the EAR must agree the lids are down: openness below this (a model glitch
                                           #     on an open eye cannot start a closure) ...
    look_down_openness: float = 1.0        # ... (while looking down: below this - 1 = off: the lids are low anyway) ...
    look_down_open_openness: float = 1.0   # ... (open again above this) ...
    look_down_min_s: float = 1.5           # ... and F1 counts from this long while looking down
    deep_share: float = 0.5                # F1-F3 need this share of the closure's frames >= 80 % closed (squints stay out)
    microsleep_s: float = 1.0              # F1
    sleep_s: float = 3.0                   # F2
    unresponsive_s: float = 6.0            # F3 (eyes closed)
    critical_return_s: float = 3.0         # F3 (no on-road gaze this long after a critical alert)
    repeat_count: int = 2                  # F4: this many F1 ...
    repeat_window_s: float = 600.0         # ... in this window force Severe fatigue
    microsleep_hold_s: float = 900.0       # a single F1 holds fatigue >= Drowsy this long
    long_blink_s: float = 0.5
    min_blink_s: float = 0.05
    perclos_openness: float = 0.2          # P80: >= 80 % closed ...
    perclos_min_s: float = 0.25            # ... in closures at least this long (ordinary blinks and one-frame glare
                                           #     dropouts are excluded - a spec-listed P80 variant)
    perclos_window_s: float = 60.0
    perclos_min_fps: float = 4.0           # below this frame rate PERCLOS is not reported (12 samples a minute at 0.2 fps are noise)
    yawn_ratio: float = 2.5                # yawn: mouth openness >= this x neutral ...
    yawn_hold_s: float = 2.0               # ... held this long ...
    yawn_max_s: float = 12.0               # ... but not longer (a held-open mouth)
    yawn_neutral_floor: float = 0.2        # neutral MAR floor (a closed mouth's inner-lip gap is ~0)
    yawn_neutral_prior: float = 0.05
    yawn_slow_ratio: float = 1.5           # slow open / close: from this ratio to yawn_ratio takes >= ...
    yawn_slow_s: float = 0.25              # ... this long (checked at >= yawn_slow_min_fps)
    yawn_slow_min_fps: float = 10.0
    speech_min_fps: float = 12.0           # the talking test needs this rate (3-8 Hz syllables)
    speech_rate_hz: float = 3.0            # ratio reversals per second at or above this: speech
    speech_swing: float = 0.4              # a reversal must swing this much (ratio units)
    smile_width_ratio: float = 1.12        # mouth corners this much wider than neutral during the opening: laughing
    half_yawn_pitch_deg: float = 10.0      # hand over mouth: head tilted back this much ...
    half_yawn_openness_lo: float = 0.2     # ... with squinting eyes ...
    half_yawn_openness_hi: float = 0.6
    half_yawn_hold_s: float = 2.0          # ... this long counts half a yawn
    nod_drop_deg: float = 15.0             # head nod: pitch this far below the on-road baseline ...
    nod_drop_s: float = 1.0                # ... reached within this ...
    nod_openness: float = 0.5              # ... with the eyes below this openness ...
    nod_recover_dps: float = 30.0          # ... then an upward pitch speed over this ...
    nod_recover_s: float = 2.0             # ... within this
    nod_closure_s: float = 0.5             # a nod with a closure this long is a microsleep (nod + closure = alert)


@dataclass
class FatigueConfig:
    """Spec "Fatigue score"."""

    min_speed_kmh: float = 20.0
    learn_s: float = 600.0                 # driving seconds that set the personal baseline; until then (from detection
                                           # ready on) the score runs against the population priors below
    prior_perclos: float = 0.02            # population baselines (an alert driver; PERCLOS without ordinary blinks) ...
    prior_long_blinks_pm: float = 1.0
    prior_blink_s: float = 0.25
    prior_nods: float = 0.5                # per nod_window_s
    prior_yawns: float = 0.5               # per yawn_window_s
    base_max_perclos: float = 0.05         # ... and the most a learned personal baseline may be: a driver drowsy from the
    base_max_long_blinks_pm: float = 2.0   #     start is not learned as "normal"
    base_max_blink_s: float = 0.35
    base_max_nods: float = 1.0
    base_max_yawns: float = 1.0
    update_s: float = 60.0
    perclos_target: float = 0.15
    perclos_weight: float = 0.30
    long_blink_window_s: float = 300.0
    long_blink_target_pm: float = 3.0
    long_blink_weight: float = 0.20
    blink_duration_window_s: float = 300.0
    blink_duration_target: float = 1.5     # x baseline
    blink_duration_weight: float = 0.15
    nod_window_s: float = 600.0
    nod_target: float = 2.0
    nod_weight: float = 0.15
    yawn_window_s: float = 900.0
    yawn_target: float = 3.0
    yawn_weight: float = 0.10
    dispersion_window_s: float = 300.0
    dispersion_target: float = 0.5         # x baseline (reduced scanning)
    dispersion_weight: float = 0.10
    dispersion_sample_s: float = 0.5
    long_trip_s: float = 7200.0
    long_trip_factor: float = 1.15
    night_start_min: float = 0.0           # local minutes since midnight
    night_end_min: float = 360.0
    night_factor: float = 1.15
    early_score: float = 40.0
    drowsy_score: float = 60.0
    severe_score: float = 80.0
    early_repeat_s: float = 1200.0
    drowsy_repeat_s: float = 300.0
    severe_repeat_s: float = 120.0


@dataclass
class AlertConfig:
    """Spec "Alert policy" and "Anti-annoyance rules"."""

    warning_beeps_s: float = 3.0           # a fatigue warning plays its two-tone pattern this long
    warning_max_s: float = 10.0            # a distraction warning (D1 / D2) sounds at most this long (D4 unaffected)
    critical_step_s: float = 2.0           # Tier 3 gets louder every this ...
    critical_levels: int = 4               # ... over this many steps
    critical_clear_s: float = 1.0          # Tier 3 stops after eyes open + on-road this long ...
    face_gone_stop_s: float = 30.0         # ... or (logged: CRITICAL_STAND_DOWN) once the face has been gone this long with the
                                           # speed unknown or known below context.stationary_kmh the whole time (the driver
                                           # left the car); a known speed at or above it during the absence keeps it sounding.
                                           # For a critical started with the face in view, or a slump escalation
    no_face_restart_s: float = 5.0         # the no-face sound, once stopped, starts again no sooner than this
    no_face_unknown_s: float = 3.0         # "moving" for the no-face rule ends after the speed has been unknown this long
    no_face_move_hold_s: float = 3.0       # "moving" for the no-face rule starts once a known speed >= context.stationary_kmh has
                                           # held this long ...
    no_face_move_readings: float = 3.0     # ... with at least this many different speed values (a spike of one or two GPS fixes,
                                           # which the phone re-sends and the dashcam holds, never starts it) ...
    no_face_move_hold_max_s: float = 6.0   # ... or has held this long whatever the values
    advisory_repeat_s: float = 600.0       # Tier 1: at most one per type in this
    warmup_s: float = 60.0                 # first minute of a drive: only Tier 3 and D1 (zones widened)
    shadow_mode: bool = False              # alerts computed and logged, never sounded (validation stage 3)
    calib_done_beep: bool = False          # dev / diagnostic: the device beeps once on CALIBRATED (detection ready);
                                           # read by the firmware's sound mapping, the engine itself does not sound it


@dataclass
class LogConfig:
    feature_rate_hz: float = 5.0           # feature records logged at most this often (the device: core 0 time, flash writes)
    fatigue_timeline_s: float = 60.0


@dataclass
class AimConfig:
    """The setup's aim score (dms/aim.py, dms_aim.c; docs/AIM_LIMITS.md): how well the camera is placed to follow the
    driver's gaze, the lowest of five linear ramps, each from its bad end (0) to its good end (1).  It feeds the phone's
    aiming picture; its placement part (every ramp but the light) feeds the engine's aim watch (watch_*)."""

    side_bad_iod: float = 0.0              # the landmark box's room to the picture's left / right side, in IODs ...
    side_good_iod: float = 0.55            # ... (p99 of the box sides' outward movement in real drives)
    top_bad_iod: float = 0.0               # room above the box, in IODs
    top_good_iod: float = 0.40
    bottom_bad_iod: float = -0.20          # room below the box (the chin may sit below the edge), in IODs
    bottom_good_iod: float = 0.10
    iod_bad: float = 0.072                 # face size: the outer-eye-corner distance, frame widths (acquisition fails below)
    iod_good: float = 0.090
    yaw_good_deg: float = 30.0             # |head yaw| against the camera while the driver looks ahead
    yaw_bad_deg: float = 50.0
    pitch_up_good_deg: float = 20.0        # head pitch up (the camera below the eyes); no data beyond +14 deg
    pitch_up_bad_deg: float = 30.0
    pitch_down_good_deg: float = -20.0     # head pitch down (the camera above the eyes)
    pitch_down_bad_deg: float = -35.0
    roll_good_deg: float = 35.0            # |head roll| (camera roll); no data beyond 35 deg
    roll_bad_deg: float = 55.0
    luma_bad: float = 20.0                 # mean face luma 0-255 (quality.min_brightness: HEAD_ONLY below it)
    luma_good: float = 30.0
    good_score: float = 0.90               # a good aim from this score (the AIM frame's good flag, hint GOOD)
    # The aim watch (dms/aim_watch.py): the placement (the score without its light part, FrameInput.aim_place) while the
    # driver faces the road ...
    watch_bad_score: float = 0.50          # ... below this is a bad frame (AIM_LIMITS: no unreliable placement reaches 0.60,
    watch_ok_score: float = 0.60           # ... reliable off-axis mounts score 0.55-0.65), from this a good one
    watch_head_deg: float = 15.0           # the head within this of the resting head pose (when one is known)
    watch_raise_s: float = 120.0           # bad seconds (less the good and neutral ones) that flag the camera (CAMERA_AIM) ...
    watch_clear_s: float = 120.0           # ... good seconds (less the bad ones) that clear it


SECTIONS = ("front_end", "vehicle", "quality", "timing", "smoothing", "context", "calibration", "zone_learning",
            "distraction", "drowsiness", "fatigue", "alerts", "log", "aim")


@dataclass
class DmsConfig:
    front_end: FrontEndConfig = field(default_factory=FrontEndConfig)
    vehicle: VehicleConfig = field(default_factory=VehicleConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    timing: TimingConfig = field(default_factory=TimingConfig)
    smoothing: SmoothingConfig = field(default_factory=SmoothingConfig)
    context: ContextConfig = field(default_factory=ContextConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    zone_learning: ZoneLearningConfig = field(default_factory=ZoneLearningConfig)
    distraction: DistractionConfig = field(default_factory=DistractionConfig)
    drowsiness: DrowsinessConfig = field(default_factory=DrowsinessConfig)
    fatigue: FatigueConfig = field(default_factory=FatigueConfig)
    alerts: AlertConfig = field(default_factory=AlertConfig)
    log: LogConfig = field(default_factory=LogConfig)
    aim: AimConfig = field(default_factory=AimConfig)
    zones: list[Zone] = field(default_factory=default_zones)

    # ------------------------------------------------------------------ validation
    def validate(self) -> "DmsConfig":
        v = self.vehicle
        if v.driver_side not in ("LHD", "RHD"):
            raise ValueError(f"vehicle.driver_side must be LHD or RHD, got {v.driver_side!r}")
        if v.sensitivity not in ("low", "normal", "high"):
            raise ValueError(f"vehicle.sensitivity must be low / normal / high, got {v.sensitivity!r}")
        if v.units not in ("kmh", "mph"):
            raise ValueError(f"vehicle.units must be kmh or mph, got {v.units!r}")
        if self.front_end.extraction not in ("mesh_roi", "task_graph"):
            raise ValueError("front_end.extraction must be mesh_roi or task_graph")
        d = self.drowsiness
        if not 0.0 < d.closed_openness < d.open_openness < 1.0:
            raise ValueError("drowsiness: need 0 < closed_openness < open_openness < 1")
        if not d.microsleep_s < d.sleep_s < d.unresponsive_s:
            raise ValueError("drowsiness: need microsleep_s < sleep_s < unresponsive_s")
        if not 0.0 < d.open_prob < d.closed_prob <= d.deep_prob <= 1.0 or not 0.0 < d.look_down_open_prob < d.look_down_prob <= 1.0:
            raise ValueError("drowsiness: need 0 < open_prob < closed_prob <= deep_prob <= 1 and 0 < look_down_open_prob < look_down_prob <= 1")
        c = self.calibration
        if not c.radius_min_deg <= c.default_radius_deg <= c.radius_max_deg:
            raise ValueError("calibration: default_radius_deg must lie within [radius_min_deg, radius_max_deg]")
        if not c.collect_s <= c.max_collect_s:
            raise ValueError("calibration: collect_s must not exceed max_collect_s")
        if not (c.eyes_weight >= 1.0 and 0.0 < c.eyes_centred_x < 0.5 and 0.0 < c.eyes_centred_y < 0.5
                and c.eyes_min_samples >= 3 and 0.0 <= c.eyes_min_share <= 1.0 and c.eyes_agree_deg > 0.0):
            raise ValueError("calibration: need eyes_weight >= 1, 0 < eyes_centred_x / _y < 0.5, eyes_min_samples >= 3, "
                             "0 <= eyes_min_share <= 1 and eyes_agree_deg > 0")
        f = self.fatigue
        if not f.early_score < f.drowsy_score < f.severe_score:
            raise ValueError("fatigue: need early < drowsy < severe scores")
        if self.smoothing.median_max_samples < 1 or self.smoothing.median_max_samples > 16:
            raise ValueError("smoothing.median_max_samples must be 1..16")
        names = [z.name for z in self.zones]
        if len(set(names)) != len(names) or "OTHER" in names:
            raise ValueError("zone names must be unique and OTHER is reserved")
        for z in self.zones:
            if z.category not in CATEGORIES or z.drain not in DRAIN_GROUPS or z.shape not in SHAPES:
                raise ValueError(f"zone {z.name}: bad category / drain / shape")
            if (z.category == ON_ROAD) != (z.drain == DRAIN_NONE):
                raise ValueError(f"zone {z.name}: on-road zones (and only they) have drain 'none'")
            if len(z.name) > 23:
                raise ValueError(f"zone {z.name}: names are at most 23 characters")
        circles = [z for z in self.zones if z.shape == SHAPE_CIRCLE]
        if len(circles) != 1 or circles[0].category != ON_ROAD:
            raise ValueError("exactly one circle zone (the on-road road centre) is required")
        if len(self.zones) > 15:
            raise ValueError("at most 15 zones (+ OTHER: the C engine's fixed table)")
        q = self.quality
        if not (q.face_drain_rate >= 0.0 and q.face_drain_below_s >= 0.0):
            raise ValueError("quality: need face_drain_rate >= 0 and face_drain_below_s >= 0")
        if not q.face_lost_s <= q.slump_escalate_s:
            raise ValueError("quality: need face_lost_s <= slump_escalate_s")
        if not q.blind_luma_lo < q.blind_luma_hi:
            raise ValueError("quality: need blind_luma_lo < blind_luma_hi")
        if not (q.blind_onset_s > 0.0 and q.blind_cover_seen_s >= 0.0):
            raise ValueError("quality: need blind_onset_s > 0 and blind_cover_seen_s >= 0")
        if not q.blind_turn_s >= q.face_lost_s:
            raise ValueError("quality: need blind_turn_s >= face_lost_s")
        a = self.alerts
        if not (a.no_face_move_hold_s >= 0.0 and a.no_face_move_readings >= 1.0
                and a.no_face_move_hold_max_s >= a.no_face_move_hold_s):
            raise ValueError("alerts: need no_face_move_hold_s >= 0, no_face_move_readings >= 1 and "
                             "no_face_move_hold_max_s >= no_face_move_hold_s")
        m = self.aim
        if not (m.side_bad_iod < m.side_good_iod and m.top_bad_iod < m.top_good_iod and m.bottom_bad_iod < m.bottom_good_iod
                and m.iod_bad < m.iod_good and m.yaw_good_deg < m.yaw_bad_deg and m.roll_good_deg < m.roll_bad_deg
                and m.pitch_down_bad_deg < m.pitch_down_good_deg <= m.pitch_up_good_deg < m.pitch_up_bad_deg
                and m.luma_bad < m.luma_good and 0.0 < m.good_score <= 1.0):
            raise ValueError("aim: need each bad end beyond its good end, pitch_down_good_deg <= pitch_up_good_deg and "
                             "0 < good_score <= 1")
        if not (0.0 <= m.watch_bad_score <= m.watch_ok_score <= 1.0 and m.watch_head_deg > 0.0 and m.watch_raise_s > 0.0
                and m.watch_clear_s > 0.0):
            raise ValueError("aim: need 0 <= watch_bad_score <= watch_ok_score <= 1, watch_head_deg > 0, watch_raise_s > 0 and "
                             "watch_clear_s > 0")
        return self

    # ------------------------------------------------------------------ JSON
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, path: str | Path | None = None) -> str:
        text = json.dumps(self.to_dict(), indent=2)
        if path is not None:
            Path(path).write_text(text + "\n", encoding="utf-8")
        return text

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DmsConfig":
        return cls().update(data).validate()

    @classmethod
    def from_json(cls, path: str | Path) -> "DmsConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def update(self, data: dict[str, Any]) -> "DmsConfig":
        """Apply a partial override: nested sections or dotted keys.  Unknown keys raise."""

        for key, value in data.items():
            if key == "zones":
                self.zones = [Zone(**z) if isinstance(z, dict) else z for z in value]
            elif "." in key:
                self.set(key, value)
            else:
                section = getattr(self, key, None) if key in SECTIONS else None
                if section is None:
                    raise KeyError(f"unknown config section {key!r}")
                if not isinstance(value, dict):
                    raise TypeError(f"config section {key!r} must be an object")
                for k, v in value.items():
                    self.set(f"{key}.{k}", v)
        return self

    def set(self, dotted: str, value: Any) -> None:
        section_name, _, name = dotted.partition(".")
        section = getattr(self, section_name, None) if section_name in SECTIONS else None
        if section is None or name not in {f.name for f in fields(section)}:
            raise KeyError(f"unknown config key {dotted!r}")
        current = getattr(section, name)
        if isinstance(current, bool):
            value = bool(value)
        elif isinstance(current, int):
            value = int(value)
        elif isinstance(current, float):
            value = NAN if value is None else float(value)
        elif isinstance(current, str):
            value = str(value)
        setattr(section, name, value)

    def numeric_items(self) -> list[tuple[str, float]]:
        """Every numeric / boolean leaf as ``(dotted key, value)``: the C engine's runtime table."""

        out: list[tuple[str, float]] = []
        for name in SECTIONS:
            section = getattr(self, name)
            for g in fields(section):
                v = getattr(section, g.name)
                if isinstance(v, (bool, int, float)):
                    out.append((f"{name}.{g.name}", float(v)))
        return out

    # ------------------------------------------------------------------ derived
    def budget_scale(self) -> float:
        s = self.vehicle.sensitivity
        d = self.distraction
        return d.sensitivity_low if s == "low" else d.sensitivity_high if s == "high" else 1.0


def finite(x: float | None) -> bool:
    return x is not None and math.isfinite(x)
