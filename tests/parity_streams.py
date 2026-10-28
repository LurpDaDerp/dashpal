"""Feature streams shared by the rule tests (tests/test_engine.py) and the C parity test
(tests/test_c_core_parity.py).

Every scenario of test_engine.py is built here once: ``build_*`` functions return the stream a
test replays (``Stream``: frames, the config it runs with, and the API calls made between
frames).  ``engine_streams()`` lists
all of them for the parity test, together with low-frame-rate resamplings and seeded fuzz
streams (random glances, closures, face losses, speed changes, NaN inputs, timestamp jumps).
"""

from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass, field

from scenarios import Driver

from dms.config import DmsConfig
from dms.features import FrameInput
from dms.util import angles_to_vector, reference_rotation


@dataclass
class Stream:
    frames: list[FrameInput]
    cfg: DmsConfig | None = None
    # (frame index, "tag" | "recal", t): DmsCore.tag_last_alert / force_recalibration before that frame
    actions: list[tuple[int, str, float]] = field(default_factory=list)
    end_t: float = math.nan            # the drive's end time (Driver.t after the last frame)
    end_trip: bool = False             # DmsCore.end_trip(end_t) after the last frame (final zone learning)


def calibrated_driver(fps: float = 100.0, speed: float = 60.0, seed: int = 3, **kw) -> Driver:
    d = Driver(fps=fps, speed=speed, seed=seed, noise=0.0, blinks=False, **kw)
    d.road(75.0)
    return d


def _stream(d: Driver, cfg: DmsConfig | None = None) -> Stream:
    return Stream(d.frames, cfg, end_t=d.t)


def _recentre(d: Driver, dyaw: float) -> None:
    d.centre = (d.centre[0] + dyaw, d.centre[1])
    d.rot = reference_rotation(angles_to_vector(*d.centre))


# ------------------------------------------------------------------ calibration
def build_stage1_mode() -> Stream:
    d = Driver(fps=30, centre=(14.0, -8.0), seed=5)
    d.road(40)
    d.glance(-40, 0, 3)      # a mirror glance must not pull the centre (mode, not mean)
    d.road(40)
    return _stream(d)


def build_provisional() -> Stream:
    return _stream(Driver(fps=30, seed=6).road(20))


def build_no_learning_below_20_kmh() -> Stream:
    return _stream(Driver(fps=30, speed=10.0, seed=7).road(90))


def build_low_confidence() -> Stream:
    d = Driver(fps=10, seed=8)
    for _ in range(40):      # alternate between two far-apart directions at one height: no dominant mode
        d.road(2.5)
        d.glance(40, 0, 2.5)
    return _stream(d)


def build_ema_drift() -> Stream:
    d = calibrated_driver(fps=20)
    _recentre(d, 5.0)        # the driver's forward gaze shifts 5 deg for good
    d.road(120)
    return _stream(d)


def build_camera_bump(bump: float = 10.0, gaze_gain: float = 1.0, pitch: bool = False, fps: float = 10.0) -> Stream:
    """The camera is knocked / re-aimed by ``bump`` deg at t = 120 s.  Physically (re-projected LBW
    landmarks, docs/DESIGN.md): the face's image moves by focal x angle, the landmark head pose and
    the face size stay, and the gaze network's camera-frame read follows ``gaze_gain`` of the rotation
    (the shipped network ~0.4 in yaw)."""

    d = Driver(fps=fps, seed=9, noise=0.3)
    d.road(120)
    cfg = DmsConfig()
    k = cfg.front_end.focal_scale * math.pi / 180.0
    if pitch:
        d.centre = (d.centre[0], d.centre[1] + gaze_gain * bump)
        d.rot = reference_rotation(angles_to_vector(*d.centre))
        d.box = (d.box[0], d.box[1] - k * bump)
    else:
        _recentre(d, gaze_gain * bump)
        d.box = (d.box[0] + k * bump, d.box[1])
    d.road(90)
    return _stream(d, cfg)


def build_head_turn_not_bump() -> Stream:
    d = Driver(fps=10, seed=10)
    d.road(100)
    d.glance(-45, 0, 25, head_share=0.9)      # a 25-s look out of the side window, box does not move
    d.road(30)
    return _stream(d)


def build_stop(seed: int, new_driver: bool) -> Stream:
    d = Driver(fps=10, seed=seed)
    d.road(90)
    d.lost(12, speed=0.0)
    if new_driver:
        d.signature = [s * 1.06 for s in d.signature]     # a different face shape
        d.iod = 0.10
    d.road(20, speed=0.0)
    return _stream(d)


def build_posture_shift(fps: float = 10.0, seed: int = 17) -> Stream:
    """The driver slides the seat back and sits lower at t = 180 s: the face moves 7 % of the frame,
    12 % farther, and the forward gaze read shifts (3, -2) deg."""

    d = Driver(fps=fps, seed=seed)
    d.road(180)
    d.shift_posture(3.0, -2.0, box=(0.06, 0.035), iod_ratio=1 / 1.12, head=(2.0, -3.0))
    d.road(240)
    return _stream(d)


def build_posture_shift_at_stop(speed: float = 0.0) -> Stream:
    """The posture shift of build_posture_shift (t = 181 s) at ``speed`` (a known 0, 60 or NaN) for 31 s, then 60 km/h
    for 30 s: with a known speed under 20 km/h the posture reference takes no samples, so the change counts only
    once it has held posture_persist_s at speed."""

    d = Driver(fps=10, seed=17)
    d.road(180)
    d.road(1, speed=speed)
    d.shift_posture(3.0, -2.0, box=(0.06, 0.035), iod_ratio=1 / 1.12, head=(2.0, -3.0))
    d.road(30, speed=speed)
    d.road(30, speed=60.0)
    return _stream(d)


def baselines_cfg() -> DmsConfig:
    """drowsiness.ear_open_window 30: the open-eye EAR follows the last 30 samples (a short window, a large effect)."""
    cfg = DmsConfig()
    cfg.drowsiness.ear_open_window = 30
    return cfg


def build_squint_at_speed(speed: float = 0.0) -> Stream:
    """Calibrated at 60 km/h, then 120 s of half-closed eyes (openness 0.6) facing the road at ``speed``: the driver
    baselines learn it only at 20 km/h or more, or with no speed."""
    d = calibrated_driver(fps=10)
    d.hold(120.0, openness=0.6, speed=speed)
    return _stream(d, baselines_cfg())


def build_mirror_glances_at_speed(speed: float = 0.0) -> Stream:
    """Calibrated at 60 km/h, then 10 driver-mirror glances (-40, -5) of 0.6 s, 2 s apart, at ``speed``: zone
    learning stores their fixations only at 20 km/h or more, or with no speed."""
    d = calibrated_driver(fps=10)
    for _ in range(10):
        d.glance(-40.0, -5.0, 0.6, speed=speed)
        d.road(2.0, speed=speed)
    return _stream(d)


def build_posture_large(seed: int = 18) -> Stream:
    """A posture change that moves the forward gaze read farther than the road radius (12 deg):
    Stage 1 re-opens from the new mode.  (The face moves the other way than a camera rotation would
    move it, so this is no camera bump.)"""

    d = Driver(fps=10, seed=seed)
    d.road(150)
    d.shift_posture(12.0, 0.0, box=(-0.10, 0.0), iod_ratio=1.15)
    d.road(240)
    return _stream(d)


def build_posture_not_drift(seed: int = 19) -> Stream:
    """Frequent glances inside the road radius (7 deg right, 3 deg down) for 6 minutes: the mode
    stays on the road, nothing re-anchors."""

    d = Driver(fps=10, seed=seed)
    d.road(80)
    for _ in range(45):
        d.road(6)
        d.glance(7.0, -3.0, 2.0)
    return _stream(d)


# ------------------------------------------------------------------ distraction
def build_glance(yaw, pitch, seconds, speed=60.0, head_share=0.5, cfg=None, **kw) -> Stream:
    d = calibrated_driver(speed=speed if speed >= 20.0 else 60.0, **kw)
    d.glance(yaw, pitch, seconds, head_share=head_share, speed=speed)
    d.road(8.0, speed=speed)
    return _stream(d, cfg)


def shoulder_cfg() -> DmsConfig:
    cfg = DmsConfig()
    cfg.distraction.shoulder_head_speed_dps = 1e9      # an instantaneous synthetic turn is not a shoulder check
    return cfg


def low_sensitivity_cfg() -> DmsConfig:
    cfg = DmsConfig()
    cfg.vehicle.sensitivity = "low"
    return cfg


def build_shoulder_check() -> Stream:
    d = calibrated_driver()
    for k in range(10):                       # 0.1 s head swing at > 100 deg/s
        d.frame(-7.5 * (k + 1), 0, head=(-7.0 * (k + 1), 0))
    d.glance(-75, 0, 3.4 - 0.1, head_share=0.8)   # 3.4 s far lateral: past the 2.8-s far budget, inside 1.5 s grace + 2.8
    d.road(8.0)
    return _stream(d)


def build_blink_hold_through() -> Stream:
    d = calibrated_driver()
    d.glance(30, -25, 1.8)
    d.hold(0.3, yaw_p=30, pitch=-25, openness=0.02)
    d.glance(30, -25, 1.6)
    d.road(5)
    d.hold(0.3, openness=0.02)
    d.road(5)
    return _stream(d)


def build_short_return() -> Stream:
    d = calibrated_driver()
    d.glance(30, -25, 2.0)
    d.hold(0.05)                          # 50 ms on the road: an artefact
    d.glance(30, -25, 2.0)
    d.road(5)
    return _stream(d)


def build_rearm() -> Stream:
    d = calibrated_driver()
    d.glance(30, -25, 3.8)
    d.road(1.2)                           # refills to ~1.1 s of 3.5: < 50 %
    d.glance(30, -25, 1.5)                # empties again, no second alert
    d.road(3.0)                           # >= 50 %
    d.glance(30, -25, 3.2)                # the second LONG_GLANCE, ~9 s after the first: logged without sound
    d.road(5)
    return _stream(d)


def build_realert(road_s: float) -> Stream:
    """Two 4-s infotainment glances at 60 km/h with ``road_s`` on the road between: the second LONG_GLANCE
    comes road_s + 4 s after the first (quiet within distraction.realert_min_s, 15 s)."""
    d = calibrated_driver()
    d.glance(30, -25, 4.0)
    d.road(road_s)
    d.glance(30, -25, 4.0)
    d.road(5)
    return _stream(d)


def build_vats() -> Stream:
    d = calibrated_driver(speed=35.0)
    for _ in range(4):
        d.glance(30, -25, 2.6, speed=35.0)
        d.road(2.0, speed=35.0)
    d.road(5, speed=35.0)
    return _stream(d)


def build_mirrors_vats() -> Stream:
    d = calibrated_driver(speed=35.0)
    for _ in range(6):
        d.glance(-45, 0, 2.5, speed=35.0)
        d.road(1.5, speed=35.0)
    return _stream(d)


def build_phone_pattern() -> Stream:
    d = calibrated_driver(speed=35.0)
    for _ in range(3):
        d.glance(0, -40, 1.2, speed=35.0)
        d.road(5, speed=35.0)
    return _stream(d)


def build_glance_then_road(seconds: float, road_s: float, cfg: DmsConfig | None = None) -> Stream:
    d = calibrated_driver()
    d.glance(30, -25, seconds)
    d.road(road_s)
    return _stream(d, cfg)


def build_vats_after_glance() -> Stream:
    """35 km/h (6-s budget): a 6.5-s look sounds a LONG_GLANCE; 2.5 s on the road (D4 cancelled), then short
    looks: VATS (10 s of non-driving gaze in 30 s) comes 13 s after the LONG_GLANCE - logged without sound - and
    the driver keeps looking away: D4 from the quiet VATS."""
    d = calibrated_driver(speed=35.0)
    d.glance(30, -25, 6.5, speed=35.0)
    d.road(2.5, speed=35.0)
    d.glance(30, -25, 2.0, speed=35.0)
    d.road(0.5, speed=35.0)
    d.glance(30, -25, 7.5, speed=35.0)
    d.road(5, speed=35.0)
    return _stream(d)


def build_glance_train(n: int = 3, look_s: float = 4.0, return_s: float = 1.5, speed: float = 100.0) -> Stream:
    """``n`` looks at the centre stack of ``look_s`` with ``return_s`` back on the road between them."""
    d = calibrated_driver(speed=speed)
    for _ in range(n):
        d.glance(30, -25, look_s, speed=speed)
        d.road(return_s, speed=speed)
    d.road(5, speed=speed)
    return _stream(d)


def warning_cap_cfg() -> DmsConfig:
    cfg = DmsConfig()
    cfg.distraction.unresponsive_s = 30.0        # D4 late: the distraction warning's own 10-s cap shows
    return cfg


def build_warning_cap() -> Stream:
    """A 40-s look away with D4 at 30 s (warning_cap_cfg): the warning sounds 10 s, D4 still fires."""
    d = calibrated_driver()
    d.glance(30, -25, 40.0)
    d.road(5)
    return _stream(d, warning_cap_cfg())


def build_turn() -> Stream:
    d = calibrated_driver()
    d.glance(45.0, 0, 6.0, speed=25.0, yaw_rate=-15.0)   # passenger side while turning right at a junction
    d.road(4, speed=25.0)
    return _stream(d)


def build_look_back() -> Stream:
    d = calibrated_driver()
    for k in range(10):
        d.frame(-8.0 * (k + 1), 0, head=(-8.0 * (k + 1), 0))
    d.lost(5.0)                            # far lateral (look back) with the shoulder grace: 1.5 + 2.8 s
    d.road(5)
    return _stream(d)


def build_warmup_d1() -> Stream:
    d = Driver(fps=30, seed=21, blinks=False, noise=0.0)
    d.road(20)
    d.glance(30, -25, 3.5)
    d.road(5)
    return _stream(d)


# ------------------------------------------------------------------ drowsiness
def build_warmup_microsleep() -> Stream:
    """A microsleep 20 s into the drive: inside the warm-up, before the gaze calibration."""
    d = Driver(fps=100.0, speed=60.0, seed=3, noise=0.0, blinks=False)
    d.road(20.0)
    d.closure(1.3)
    d.road(10.0)
    return _stream(d)


def build_closure(seconds, openness=0.02, speed=60.0, head=None, pitch=0.0) -> Stream:
    d = calibrated_driver(speed=speed)
    d.hold(seconds, openness=openness, speed=speed, head=head, pitch=pitch)
    d.road(4, speed=speed)
    return _stream(d)


def closure_prob(openness: float, eye_in_head_pitch: float) -> float:
    """A stand-in eye-closure model head: lids low at a level gaze are closed, lids low because the
    eyes look down are not."""

    return (0.95 if openness < 0.3 else 0.05) if eye_in_head_pitch > -8.0 else 0.05


def build_look_down(seconds, openness, prob: bool = False) -> Stream:
    d = calibrated_driver()
    if prob:
        d.closed_p = closure_prob
    d.look_down(seconds, openness)
    d.road(4)
    return _stream(d)


# ------------------------------------------------------------------ looking down vs eyes closed (realistic lids)
def _nod_off(d: Driver) -> None:
    """Falling asleep: the lids close first, then the head drops."""
    d.closure(0.8)
    n = d._n(0.5)
    for k in range(n):
        f = (k + 1) / n
        d.frame(0.0, -20 * f, head=(0.0, -20 * f), openness=0.03)
    d.hold(1.5, pitch=-20, head=(0.0, -20), openness=0.03)


def _head_down_closure(d: Driver) -> None:
    """Lids and head go down together (ambiguous without an eye-closure model)."""
    n = d._n(0.6)
    for k in range(n):
        f = (k + 1) / n
        d.frame(0.0, -20 * f, head=(0.0, -20 * f), openness=1.0 - 0.97 * f)
    d.hold(3.0, pitch=-20, head=(0.0, -20), openness=0.03)


GAZE_DOWN_KINDS = ("lizard_glance", "lizard_text", "owl_text", "texting", "cluster", "deep_cluster", "microsleep", "nod_off",
                   "head_down_closure")


def build_gaze_down(kind: str, fps: float = 15.0, prob: bool = False, seed: int = 71) -> Stream:
    """Calibrated driving, then a downward look with lids that follow the eyes (Driver.gaze_down) or
    a closure; the gaze network reads vertical gaze at a gain of 0.3."""

    d = Driver(fps=fps, seed=seed, pitch_gain=0.3)
    if prob:
        d.closed_p = closure_prob
    d.road(80)
    if kind == "lizard_glance":          # eyes-only look at a phone 2 s (eyes 30 deg down, head 3)
        d.gaze_down(2.0, -30, -3)
    elif kind == "lizard_text":          # eyes-only texting 5 s
        d.gaze_down(5.0, -35, -4)
    elif kind == "owl_text":             # head and eyes down 5 s
        d.gaze_down(5.0, -40, -25)
    elif kind == "texting":              # five 1.5-s looks at the phone within 30 s
        for _ in range(5):
            d.gaze_down(1.5, -35, -6)
            d.road(4)
    elif kind == "cluster":              # speedometer checks
        for _ in range(10):
            d.gaze_down(1.5, -18, -5)
            d.road(8)
    elif kind == "deep_cluster":
        for _ in range(5):
            d.gaze_down(2.0, -24, -3)
            d.road(8)
    elif kind == "microsleep":
        d.closure(1.5)
    elif kind == "nod_off":
        _nod_off(d)
    elif kind == "head_down_closure":
        _head_down_closure(d)
    d.road(10)
    return _stream(d)


# ------------------------------------------------------------------ calibration edge cases
def build_calib_glances(fps: float = 15.0) -> Stream:
    """The first minute: mirror, cluster and phone checks between looks at the road."""
    d = Driver(fps=fps, seed=81)
    for _ in range(6):
        d.road(6)
        d.glance(-45, 0, 1.2)
        d.road(3)
        d.gaze_down(1.0, -18, -5)
        d.road(2)
        d.gaze_down(1.5, -35, -8)
    d.road(60)
    return _stream(d)


def build_calib_phone_start(fps: float = 15.0) -> Stream:
    """Distracted from the start: 70 % of the first 50 s on a phone held low (head down), then driving."""
    d = Driver(fps=fps, seed=82, pitch_gain=0.6)
    for _ in range(10):
        d.gaze_down(3.5, -35, -20)
        d.road(1.5)
    d.road(90)
    return _stream(d)


def eyes_on_cfg() -> DmsConfig:
    """The eye-centred road mode switched on (calibration.eyes_weight 2; the default 1 is off)."""
    cfg = DmsConfig()
    cfg.calibration.eyes_weight = 2.0
    return cfg


def build_eyes_screen(screen_s: float = 6.5, road_s: float = 3.5, fps: float = 10.0, cfg: DmsConfig | None = None,
                      target: tuple[float, float] = (15.0, -8.0)) -> Stream:
    """A driver who keeps looking at a screen beside the road (``target``, driver-relative deg) with the eyes alone (the
    head stays on the road), most of the time: the gaze mode is the screen, the eyes are centred only on the road (the
    eye-centred road mode)."""
    d = Driver(cfg=cfg, fps=fps, seed=91)
    d.iris_gain = 0.007
    for _ in range(14):
        d.glance(target[0], target[1], screen_s, head_share=0.0)
        d.road(road_s)
    return _stream(d, cfg)


def build_eyes_all_centred(fps: float = 15.0) -> Stream:
    """build_calib_phone_start with every pupil exactly at the head-pose reference: every sample eyes-centred, so the
    eye-centred road mode equals the plain one (the phone guard as without pupils)."""
    s = build_calib_phone_start(fps)
    s.cfg = eyes_on_cfg()
    c = s.cfg.calibration
    for x in s.frames:
        if x.face:
            x.iris_x = c.eyes_ref_x + c.eyes_ref_x_deg * x.head_yaw
            x.iris_y = c.eyes_ref_y + c.eyes_ref_y_deg * x.head_pitch
    return s


def build_eyes_gaps(fps: float = 10.0) -> Stream:
    """Pupils read with more noise and lost on every 7th frame (NaN), a mirror and a screen glance with the eyes, then
    the forward gaze shifting 4 deg for good: the eye-centred mode through Stage 1, the confirmation and re-anchoring."""
    d = Driver(cfg=eyes_on_cfg(), fps=fps, seed=92)
    d.iris_gain = 0.007
    d.iris_noise = 0.03
    d.road(30)
    d.glance(-35, 0, 2.0, head_share=0.3)
    d.road(20)
    d.glance(12, -10, 3.0, head_share=0.0)
    d.road(30)
    _recentre(d, 4.0)
    d.road(150)
    for k, x in enumerate(d.frames):
        if k % 7 == 0:
            x.iris_x = x.iris_y = math.nan
    return _stream(d, d.cfg)


def build_aim_watch(fps: float = 10.0) -> Stream:
    """The aim watch: a bad view (the frame part) raises CAMERA_AIM, a good one clears it, a middling one drains it, a
    head turned away counts nothing, then the face out of view at speed raises it again after a recalibration at 300 s
    (the advisory repeat limit keeps that one silent)."""
    d = Driver(fps=fps, seed=93)
    d.aim = (0.30, 0)
    d.road(125)
    d.aim = (0.80, 2)
    d.road(125)
    d.aim = (0.55, 3)
    d.road(20)
    d.aim = (0.20, 1)
    d.glance(45, 0, 4.0, head_share=1.0)
    d.road(26)
    d.lost(140)
    s = _stream(d)
    s.actions = [(next(k for k, x in enumerate(d.frames) if x.t >= 300.0), "recal", 300.0)]
    return s


def build_aim_watch_old(fps: float = 10.0) -> Stream:
    """A recording from before the placement existed (aim_place / aim_limit NaN on every frame) with the face out of view
    at speed again and again: the aim watch counts nothing, so the stream's events are the old engine's."""
    d = Driver(fps=fps, seed=94)
    d.road(20)
    for _ in range(5):
        d.lost(40)
        d.road(260)
    d.lost(150)
    return _stream(d)


def build_aim_away_from_start(fps: float = 10.0) -> Stream:
    """A camera aimed away from the start: the face never seen at speed (aim_limit -1 on every frame) raises
    CAMERA_AIM, detail no_face."""
    d = Driver(fps=fps, seed=95, speed=40.0)
    d.aim = (0.95, 0)
    d.lost(220)
    return _stream(d)


def build_calib_side_start(fps: float = 15.0) -> Stream:
    """A long look to the side at a junction right at the start (18 s), then driving."""
    d = Driver(fps=fps, seed=83)
    d.road(4)
    d.glance(-30, 0, 18, head_share=0.8)
    d.road(120)
    return _stream(d)


def build_offaxis(mount: float = 45.0, fps: float = 15.0) -> Stream:
    """A camera far to the side: the driver's straight-ahead pose reads ``mount`` deg of head yaw."""
    d = Driver(fps=fps, seed=84, centre=(mount, -6.0), head_base=(mount, -4.0))
    d.road(90)
    d.glance(30, -25, 4.0)        # an infotainment glance: must still be detected
    d.road(10)
    return _stream(d)


def build_glare(fps: float = 15.0) -> Stream:
    """Glasses glare / sun flicker: 10 % of the frames read one or both eyes nearly shut."""
    import random
    d = Driver(fps=fps, seed=85)
    d.road(150)
    rng = random.Random(85)
    for x in d.frames:
        if x.face and rng.random() < 0.10:
            x.ear_r *= 0.3
            if rng.random() < 0.5:
                x.ear_l *= 0.3
    return _stream(d)


def build_occlusion(fps: float = 15.0) -> Stream:
    """A hand / cup in front of the face during calibration: short losses and unreadable eyes."""
    d = Driver(fps=fps, seed=86)
    for _ in range(6):
        d.road(7)
        d.lost(1.5)
        n0 = len(d.frames)
        d.road(1.5)
        for x in d.frames[n0:]:
            x.vis_r = x.vis_l = 0.1          # eyes covered: HEAD_ONLY
    d.road(60)
    return _stream(d)


def build_face_regained(fps: float = 15.0) -> Stream:
    """The face is lost 20 s during calibration and 12 s later in the drive (not long enough for a driver change)."""
    d = Driver(fps=fps, seed=87)
    d.road(15)
    d.lost(20)
    d.road(70)
    d.lost(12)
    d.road(20)
    return _stream(d)


def build_passenger(fps: float = 15.0) -> Stream:
    """Calibrated; the driver turns away and the detector picks the passenger (another place, size
    and head yaw) for 8 s, looking at a phone; then the driver is back."""
    d = Driver(fps=fps, seed=88)
    d.road(90)
    d.lost(0.5)
    n0 = len(d.frames)
    d.glance(20, -30, 8.0, head_share=0.2)
    for x in d.frames[n0:]:
        x.box_x += 0.35
        x.iod *= 0.45
        x.head_yaw -= 30.0
    d.road(20)
    return _stream(d)


def build_passenger_first(fps: float = 15.0) -> Stream:
    """The passenger's face is in view first (20 s), then the driver (nearer) sits down."""
    d = Driver(fps=fps, seed=89)
    n0 = len(d.frames)
    d.road(20)
    for x in d.frames[n0:]:
        x.box_x += 0.35
        x.iod *= 0.45
        x.head_yaw -= 30.0
        x.sig = [v * 1.06 for v in x.sig]
    d.road(90)
    return _stream(d)


def build_lighting(fps: float = 15.0) -> Stream:
    """Tunnels (8 s too dark for the eyes) and sun flicker (dark every other 0.2 s for 5 s), the eyes
    reading 15 % narrower in the dim light."""
    d = Driver(fps=fps, seed=90)
    d.road(80)
    for _ in range(2):
        n0 = len(d.frames)
        d.road(8)
        for x in d.frames[n0:]:
            x.brightness = 12.0
            x.ear_r *= 0.85
            x.ear_l *= 0.85
        d.road(20)
    n0 = len(d.frames)
    d.road(5)
    for x in d.frames[n0:]:
        if int(x.t / 0.2) % 2:
            x.brightness = 15.0
            x.ear_r *= 0.85
            x.ear_l *= 0.85
    d.road(20)
    return _stream(d)


def mirrored_cfg() -> DmsConfig:
    cfg = DmsConfig()
    cfg.vehicle.camera_mirrored = True
    return cfg


def build_mirrored(fps: float = 15.0) -> Stream:
    cfg = mirrored_cfg()
    d = Driver(cfg=cfg, fps=fps, seed=91)
    d.road(80)
    for _ in range(5):
        d.glance(-45, 0, 1.5)        # driver-side mirror checks: no alert
        d.road(6)
    d.glance(30, -25, 4.0)           # the centre stack: LONG_GLANCE
    d.road(10)
    return _stream(d, cfg)


def build_fps_change() -> Stream:
    """15 fps, then 5 fps (the USB viewer), then 20 fps with jitter and dropped frames; a microsleep
    at 5 fps and an infotainment glance at 20 fps."""
    import random
    d = Driver(fps=15.0, seed=92)
    d.road(70)
    d.fps = 5.0
    d.road(20)
    d.closure(1.5)
    d.road(20)
    d.fps = 20.0
    d.road(20)
    d.glance(30, -25, 4.0)
    d.road(10)
    rng = random.Random(92)
    out = []
    for x in d.frames:
        if x.t > 110.0 and rng.random() < 0.05:
            continue                                        # a dropped frame
        if x.t > 110.0:
            x.t = round(x.t + rng.uniform(-0.015, 0.015), 9)   # timestamp jitter
        out.append(x)
    return Stream(out, None, end_t=d.t)


def build_stationary_phone(fps: float = 10.0) -> Stream:
    """Calibrated; then 3 minutes at a stop looking at a phone in the lap most of the time (camera
    only: the stop is unknown, so distraction alerts sound), then driving again: the road centre must
    never move to the phone."""
    d = Driver(fps=fps, seed=93, pitch_gain=0.6)
    d.road(90)
    t_end = d.t + 180
    while d.t < t_end:
        d.gaze_down(8.0, -40, -22)
        d.road(2.0)
    d.road(60)
    return _stream(d)


def build_look_around_start(fps: float = 15.0, stare_s: float = 0.0) -> Stream:
    """The first minute: the driver keeps looking around (road only ~45 % of the time: mirrors, side
    windows, the cluster, the centre stack, a phone), then drives normally.  ``stare_s`` > 0 adds a
    stare at the centre stack 92 s in (while the calibration is still tentative); two infotainment
    glances of 4 s follow at 170 s and 230 s."""

    d = Driver(fps=fps, seed=95)
    for _ in range(5):
        d.road(5.0)
        d.glance(-45, 0, 1.5)
        d.glance(-70, 0, 2.0, head_share=0.8)
        d.road(1.5)
        d.glance(55, -5, 1.5, head_share=0.7)
        d.gaze_down(1.0, -18, -5)
        d.glance(30, -25, 1.5)
    d.road(max(0.0, 92.0 - d.t))
    if stare_s:
        d.glance(30, -25, stare_s)
    d.road(max(0.0, 170.0 - d.t))
    d.glance(30, -25, 4.0)
    d.road(56.0)
    d.glance(30, -25, 4.0)
    d.road(10)
    return _stream(d)


def build_phone_first_minute(fps: float = 15.0) -> Stream:
    """The first minute mostly on a phone held low (~80 %: lowered lids and head), the road between,
    then driving; a lap / phone glance of 3 s at 150 s must be detected."""

    d = Driver(fps=fps, seed=96, pitch_gain=0.6)
    while d.t < 58.0:
        d.gaze_down(5.0, -35, -18)
        d.road(1.2)
    d.road(max(0.0, 150.0 - d.t))
    d.glance(0, -40, 3.0, head_share=0.6)
    d.road(10)
    return _stream(d)


def build_eyes_unreadable(fps: float = 15.0) -> Stream:
    """Dark glasses: the eyes never readable (HEAD_ONLY all drive); a 12-s head turn to the side at 120 s."""
    d = Driver(fps=fps, seed=97)
    d.road(120)
    d.glance(-75, 0, 12.0, head_share=0.9)
    d.road(15)
    for x in d.frames:
        if x.face:
            x.vis_r = x.vis_l = 0.1
    return _stream(d)


def build_drowsy_start(fps: float = 15.0) -> Stream:
    """Drowsy from the start: 0.7-s closures every 2.5 s for 13 minutes (PERCLOS ~0.25)."""
    d = Driver(fps=fps, seed=94, noise=0.3)
    t_end = d.t + 780
    while d.t < t_end:
        d.road(1.8)
        d.closure(0.7, openness=0.05)
    return _stream(d)


def edge_streams() -> list[tuple[str, Stream]]:
    out: list[tuple[str, Stream]] = []
    for kind in GAZE_DOWN_KINDS:
        for fps in (8.0, 15.0, 20.0):
            out.append((f"gaze_down_{kind}_{fps:g}", build_gaze_down(kind, fps)))
        out.append((f"gaze_down_{kind}_prob", build_gaze_down(kind, 15.0, prob=True)))
    out += [
        ("camera_bump_gain04", build_camera_bump(10.0, 0.4)),
        ("camera_bump_pitch", build_camera_bump(8.0, 1.0, pitch=True)),
        ("calib_glances", build_calib_glances()),
        ("calib_phone_start", build_calib_phone_start()),
        ("calib_side_start", build_calib_side_start()),
        ("offaxis", build_offaxis()),
        ("glare", build_glare()),
        ("occlusion", build_occlusion()),
        ("face_regained", build_face_regained()),
        ("passenger", build_passenger()),
        ("passenger_first", build_passenger_first()),
        ("lighting", build_lighting()),
        ("mirrored", build_mirrored()),
        ("fps_change", build_fps_change()),
        ("stationary_phone", build_stationary_phone()),
        ("drowsy_start", build_drowsy_start()),
        ("look_around_start", build_look_around_start()),
        ("look_around_start_stare", build_look_around_start(stare_s=12.0)),
        ("look_around_start_8fps", build_look_around_start(fps=8.0)),
        ("phone_first_minute", build_phone_first_minute()),
        ("phone_first_minute_20fps", build_phone_first_minute(fps=20.0)),
        ("eyes_unreadable", build_eyes_unreadable()),
    ]
    return out


def build_repeat_microsleep() -> Stream:
    d = calibrated_driver()
    d.closure(1.3)
    d.road(60)
    d.closure(1.3)
    d.road(5)
    return _stream(d)


def build_low_rate_closures() -> Stream:
    d = Driver(fps=2, seed=31, blinks=False, noise=0.0)
    d.road(80)
    d.closure(1.0)         # two closed frames: not counted
    d.road(10)
    d.closure(1.5)         # three
    d.road(10)
    return _stream(d)


def build_yawn_talk_laugh() -> Stream:
    d = calibrated_driver(fps=30)
    d.yawn(high_s=2.5, ramp_s=1.2)
    d.road(3)
    d.talk(6.0)
    d.road(3)
    d.laugh(3.0)
    d.road(3)
    return _stream(d)


def build_short_mouth_opening() -> Stream:
    d = calibrated_driver(fps=30)
    d.yawn(high_s=1.0, ramp_s=1.2)
    d.road(3)
    return _stream(d)


def build_covered_yawn(hold_s: float = 2.5, talking: bool = False) -> Stream:
    """The covered (hand-over-mouth) yawn proxy: the head tilts back 15 deg past its calibrated pitch, the eyes stay on
    the road and squint to openness 0.4, and the mouth (behind the hand) never reads open: held >= 2 s it is half a
    yawn (YAWN value 0.5 detail "covered").  talking: the same pose while the mouth moves (opens past the yawn ratio
    several times a second), which resets the hold."""

    d = calibrated_driver(fps=30)
    if talking:
        d.talk(hold_s, head=(0.0, 15.0), openness=0.4)
    else:
        d.hold(hold_s, head=(0.0, 15.0), openness=0.4)
    d.road(3)
    return _stream(d)


def build_nod(openness: float) -> Stream:
    d = calibrated_driver(fps=30)
    d.nod(depth=22.0, openness=openness, low_s=0.6)
    d.road(3)
    return _stream(d)


def build_slow_look_down() -> Stream:
    d = calibrated_driver(fps=30)
    for k in range(60):
        d.frame(0, -0.4 * k, head=(0, -0.4 * k), openness=0.4)
    d.road(3)
    return _stream(d)


# ------------------------------------------------------------------ fatigue, alerts, zones, config
def build_fatigue_rise() -> Stream:
    d = Driver(fps=20, seed=41, noise=0.3)
    d.road(620)                              # 10 min of personal baseline
    t_end = d.t + 300
    while d.t < t_end:                       # then 25 % of the time >= 80 % closed, in 0.6-s closures
        d.road(1.8)
        d.closure(0.6, openness=0.05)
    return _stream(d)


def build_fatigue_early(gap_s: float = 3.0) -> Stream:
    """Milder closures than build_fatigue_rise: the score passes through Early before Drowsy."""

    d = Driver(fps=20, seed=43, noise=0.3)
    d.road(620)
    t_end = d.t + 300
    while d.t < t_end:
        d.road(gap_s)
        d.closure(0.6, openness=0.05)
    return _stream(d)


def build_drowsy_blinking(fps: float, minutes: float = 5.0) -> Stream:
    """tools/scenario_battery.py "drowsy blinking": calibrated driving, then 0.6-s closures every 2.4 s (PERCLOS ~0.25)
    on the population priors, at a given frame rate (below 15 fps the blink rows drop out: PERCLOS carries them)."""

    d = Driver(fps=fps, seed=7)
    d.road(80)
    t_end = d.t + 60.0 * minutes
    while d.t < t_end:
        t0 = d.t
        d.road(1.8)
        d.closure(0.6, openness=0.05)
        if d.t == t0:
            d.road(1.0 / d.fps)
    return _stream(d)


def build_fatigue_learning() -> Stream:
    return _stream(Driver(fps=10, seed=42).road(300))


def shadow_cfg() -> DmsConfig:
    cfg = DmsConfig()
    cfg.alerts.shadow_mode = True
    return cfg


def build_repeated_distraction() -> Stream:
    d = calibrated_driver()
    for _ in range(3):
        d.glance(30, -25, 4.0)
        d.road(20)
    return _stream(d)


def build_monitoring_limited() -> Stream:
    d = calibrated_driver(fps=30)
    d.lost(12)
    d.road(5)
    return _stream(d)


def build_face_lost(seconds: float, fps: float = 30.0) -> Stream:
    """A tracked, calibrated driver turns out of the camera's view for ``seconds``, then faces the road."""
    d = calibrated_driver(fps=fps)
    d.lost(seconds)
    d.road(6)
    return _stream(d)


def build_face_lost_rearm() -> Stream:
    """FACE_LOST, back for 3 s (not re-armed: a second loss is silent), then back for 6 s (re-armed)."""
    d = calibrated_driver(fps=30)
    d.lost(5)
    d.road(3)
    d.lost(5)
    d.road(6)
    d.lost(5)
    d.road(6)
    return _stream(d)


def build_face_gone(seconds: float = 60.0, speed: float = 80.0, after=None) -> Stream:
    """Calibrated at ``speed`` (NaN: camera only), then the face is gone ``seconds`` (FACE_LOST, D4: a critical)
    at that speed - or, with ``after``, at ``speed`` for the first 10 s and ``after`` from then on."""
    d = calibrated_driver(fps=10, speed=60.0 if not math.isfinite(speed) else speed)
    if not math.isfinite(speed):
        for x in d.frames:
            x.speed_kmh = math.nan
    if after is None:
        d.lost(seconds, speed=speed)
    else:
        d.lost(10.0, speed=speed)
        d.lost(seconds - 10.0, speed=after)
    d.road(5, speed=speed if after is None else after)
    return _stream(d)


def build_left_after_microsleep(seconds: float = 60.0) -> Stream:
    """A microsleep at 60 km/h (a critical), the car stops and the driver leaves: the face gone ``seconds`` at 0."""
    d = calibrated_driver(fps=10)
    d.closure(2.0)
    d.lost(seconds, speed=0.0)
    d.road(5, speed=0.0)
    return _stream(d)


def build_parked_look(speed: float = 0.0) -> Stream:
    """Calibrated at 60 km/h, the car stops (``speed``: 0 known, NaN unknown), then at the stop: a 10-s look at
    the phone in the lap, a 7-s eye closure."""
    d = calibrated_driver(fps=10)
    d.road(10.0, speed=speed)
    d.glance(0, -40, 10.0, head_share=0.6, speed=speed)
    d.road(10.0, speed=speed)
    d.closure(7.0, speed=speed)
    d.road(10.0, speed=speed)
    return _stream(d)


def build_stop_link_drop() -> Stream:
    """Driving at 60 km/h, a stop with the speed known 0 (a 4-s lap look there is silent); the link drops: the
    firmware holds the last speed (0) for 10 s, then reports none - the camera-only policy: a 4-s lap look sounds."""
    d = calibrated_driver(fps=10)
    d.road(5.0, speed=0.0)
    d.glance(0, -40, 4.0, head_share=0.6, speed=0.0)
    d.road(5.0, speed=0.0)
    d.road(10.0, speed=0.0)                 # the hold after the link drop
    d.road(5.0, speed=math.nan)             # no speed source
    d.glance(0, -40, 4.0, head_share=0.6, speed=math.nan)
    d.road(10.0, speed=math.nan)
    return _stream(d)


def build_stop_during_warning() -> Stream:
    """A 30-km/h look that sounds the warning (the buffer still holds the highway budget's 3.5 s); the car stops
    (known 0) while the driver still looks away: 3 s later the warning stops and D4 is cancelled."""
    d = calibrated_driver(fps=10)
    d.glance(30, -25, 4.0, speed=30.0)
    d.glance(30, -25, 10.0, speed=0.0)
    d.road(5, speed=0.0)
    return _stream(d)


def build_hysteresis() -> Stream:
    """60 km/h, then 17 (alerts stay on: never below 15), a 7-s look sounds; 12 km/h for 3 s (off), 17 again
    (stays off: not back to 20), the same look is silent."""
    d = calibrated_driver(fps=10)
    d.road(3.0, speed=17.0)
    d.glance(30, -25, 7.0, speed=17.0)
    d.road(10.0, speed=17.0)
    d.road(3.0, speed=12.0)
    d.road(3.0, speed=17.0)
    d.glance(30, -25, 7.0, speed=17.0)
    d.road(5.0, speed=17.0)
    return _stream(d)


def build_parked_start(park_s: float = 90.0) -> Stream:
    """The face in view at a known 0 km/h for ``park_s`` (the calibration cannot learn), then driving."""
    d = Driver(fps=10, seed=23)
    d.road(park_s, speed=0.0)
    d.road(90.0, speed=60.0)
    return _stream(d)


def build_parked_start_closure() -> Stream:
    """A parked start, never driven, at a known 0 km/h: a 4-s eye closure after 30 s. The driver baselines exist
    (their first estimate is taken at any speed), so the closure sounds as SLEEP from 3 s."""
    d = Driver(fps=10, speed=0.0, seed=3, noise=0.0, blinks=False)
    d.road(30.0)
    d.closure(4.0)
    d.road(5.0)
    return _stream(d)


def build_critical_no_return() -> Stream:
    """A microsleep, then the eyes open but stay off the road: F3 (no_return_critical)."""
    d = calibrated_driver()
    d.closure(1.5)
    d.glance(30, -25, 5.0)
    d.road(5)
    return _stream(d)


def build_face_lost_unarmed() -> Stream:
    """A face seen only 3 s (under quality.face_lost_arm_s) before it goes: no FACE_LOST."""
    d = Driver(fps=30, seed=5, blinks=False, noise=0.0)
    d.lost(5)
    d.road(3)
    d.lost(6)
    d.road(3)
    return _stream(d)


# ------------------------------------------------------------------ no face (the phone's speed gates the sound)
def _nan_speed(d: Driver) -> None:
    for x in d.frames:
        x.speed_kmh = math.nan


def build_no_face_parked() -> Stream:
    """Parked (a known 0 km/h, never calibrated): the face in view 10 s, then gone 20 s - a silent FACE_LOST."""
    d = Driver(fps=10, speed=0.0, seed=81, noise=0.0, blinks=False)
    d.road(10.0)
    d.lost(20.0)
    d.road(3.0)
    return _stream(d)


def build_no_face_parked_then_drives() -> Stream:
    """The face in view 10 s at a known 0, then gone 20 s: 8 s still at 0, then 30 km/h (the car drives off)."""
    d = Driver(fps=10, speed=0.0, seed=82, noise=0.0, blinks=False)
    d.road(10.0)
    d.lost(8.0, speed=0.0)
    d.lost(12.0, speed=30.0)
    d.road(3.0, speed=30.0)
    return _stream(d)


def build_no_face_speed_drop() -> Stream:
    """An absence at 60 km/h: a 1.5-s dip to 5 km/h (the warnings' gate holds), 60 again, a 6-s dip to 5 km/h (the
    gate closes after 2 s), 60 again, then 14.9 km/h (below the gate's 15 km/h)."""
    d = calibrated_driver(fps=10)
    d.lost(8.0, speed=60.0)
    d.lost(1.5, speed=5.0)
    d.lost(6.0, speed=60.0)
    d.lost(6.0, speed=5.0)
    d.lost(8.0, speed=60.0)
    d.lost(6.0, speed=14.9)
    d.road(4.0, speed=60.0)
    return _stream(d)


def build_no_face_flap() -> Stream:
    """An absence of 30 s with the speed alternating 11 / 9 km/h every second (GPS jitter at the moving latch's
    threshold, below the warnings' gate), then the face back at 11 km/h."""
    d = calibrated_driver(fps=10)
    for k in range(30):
        d.lost(1.0, speed=11.0 if k % 2 == 0 else 9.0)
    d.road(3.0, speed=11.0)
    return _stream(d)


def build_no_face_flap_alert_gate() -> Stream:
    """An absence of 30 s with the speed alternating 16 / 14 km/h every second (jitter at the warnings' gate's 15
    km/h: below it never lasts 2 s), then the face back at 16 km/h."""
    d = calibrated_driver(fps=10)
    for k in range(30):
        d.lost(1.0, speed=16.0 if k % 2 == 0 else 14.0)
    d.road(3.0, speed=16.0)
    return _stream(d)


def build_no_face_slow_then_faster() -> Stream:
    """Calibrated at 60 km/h, then 10 s facing the road at 12 km/h; the face out of view 10 s at 12 km/h (moving,
    below the warnings' gate), then 10 s at 25 km/h; then the road at 25."""
    d = calibrated_driver(fps=10)
    d.road(10.0, speed=12.0)
    d.lost(10.0, speed=12.0)
    d.lost(10.0, speed=25.0)
    d.road(5.0, speed=25.0)
    return _stream(d)


def build_no_face_rise_to_20() -> Stream:
    """Calibrated at 60 km/h, then 10 s facing the road at a known 0; the face out of view 6 s at 0, 8 s at 19.9 km/h
    and 4 s at exactly 20.0; then the road at 20."""
    d = calibrated_driver(fps=10)
    d.road(10.0, speed=0.0)
    d.lost(6.0, speed=0.0)
    d.lost(8.0, speed=19.9)
    d.lost(4.0, speed=20.0)
    d.road(3.0, speed=20.0)
    return _stream(d)


def build_no_face_speed_valid_blips() -> Stream:
    """An absence at 60 km/h with a single frame without a speed every 2.5 s (speed_valid dropped for one STATE),
    then 4 s without a speed, then 60 again for 9 s (one value: "moving" again after 6 s)."""
    d = calibrated_driver(fps=10)
    for k in range(200):
        d.frame(face=False, speed=math.nan if k % 25 == 12 else 60.0)
    d.lost(4.0, speed=math.nan)
    d.lost(9.0, speed=60.0)
    d.road(3.0)
    return _stream(d)


def build_no_face_flicker() -> Stream:
    """At 60 km/h the face is out of view 4.5 s, then one in-view frame (a hand, glare), three times, then out of
    view 4.5 s more and back for good."""
    d = calibrated_driver(fps=10)
    for _ in range(3):
        d.lost(4.5)
        d.road(0.1)
    d.lost(4.5)
    d.road(3.0)
    return _stream(d)


def build_no_face_unseen() -> Stream:
    """No face from the first frame (the camera aimed wrong), the speed unknown 5 s, then a known 60 km/h."""
    d = Driver(fps=10, speed=60.0, seed=83, noise=0.0, blinks=False)
    d.lost(5.0, speed=math.nan)
    d.lost(40.0, speed=60.0)
    d.road(5.0, speed=60.0)
    return _stream(d)


def build_glance_then_gone(speed: float = 60.0) -> Stream:
    """A LONG_GLANCE (60 km/h; NaN: the speed unknown throughout), the face leaves the view 1 s after the warning
    for 12 s, then comes back still looking away 3 s, then the road."""
    d = calibrated_driver(fps=10)
    if not math.isfinite(speed):
        _nan_speed(d)
    d.glance(30, -25, 4.5, speed=speed)
    d.lost(12.0, speed=speed)
    d.glance(30, -25, 3.0, speed=speed)
    d.road(5.0, speed=speed)
    return _stream(d)


def build_glance_then_left() -> Stream:
    """A LONG_GLANCE with the speed unknown throughout (no phone); the face leaves the view 1 s after the warning
    for 60 s (the driver got out), then the driver is back in the seat looking down 3 s, then the road."""
    d = calibrated_driver(fps=10)
    _nan_speed(d)
    d.glance(30, -25, 4.5, speed=math.nan)
    d.lost(60.0, speed=math.nan)
    d.glance(0, -35, 3.0, speed=math.nan)
    d.road(5.0, speed=math.nan)
    return _stream(d)


def build_glance_short_loss() -> Stream:
    """A LONG_GLANCE at 60 km/h; the gaze stays away, the face is out of view 2.5 s around the D4 deadline, then
    back still looking away 3 s, then the road."""
    d = calibrated_driver(fps=10)
    d.glance(30, -25, 7.0)
    d.lost(2.5)
    d.glance(30, -25, 3.0)
    d.road(5.0)
    return _stream(d)


def build_slump_quick_drop(speed: float = 80.0) -> Stream:
    """At ``speed`` (NaN: unknown throughout) the head drops 25 degrees in 0.3 s and the face leaves the view
    for 15 s (a slump), then the driver faces the road."""
    d = calibrated_driver(fps=10, speed=80.0 if not math.isfinite(speed) else speed)
    if not math.isfinite(speed):
        _nan_speed(d)
    for k in range(3):
        f = (k + 1) / 3.0
        d.frame(0.0, -25.0 * f, head=(0.0, -25.0 * f), speed=speed)
    d.lost(15.0, speed=speed)
    d.road(5.0, speed=speed)
    return _stream(d)


def _phone_stops(d: Driver, t_last: float, ttl_s: float = 3.0, hold_s: float = 10.0) -> None:
    """The phone live throughout (phone_live 1) until its last state update at ``t_last``, as the firmware gives the
    engine: live within the lease (``ttl_s``), the speed held while the update is fresh (``hold_s``), then unknown."""
    for x in d.frames:
        x.phone_live = 1.0 if x.t <= t_last + ttl_s else 0.0
        if x.t > t_last + hold_s:
            x.speed_kmh = math.nan


def build_slump_phone_stopped() -> Stream:
    """At 80 km/h the phone's updates stop (out of range, Bluetooth off) and 2 s later the head drops 25 degrees in
    0.3 s and the face leaves the view for 15 s (a slump), then the driver faces the road."""
    d = calibrated_driver(fps=10, speed=80.0)
    t_last = d.t
    d.road(2.0)
    for k in range(3):
        f = (k + 1) / 3.0
        d.frame(0.0, -25.0 * f, head=(0.0, -25.0 * f))
    d.lost(15.0)
    d.road(5.0)
    _phone_stops(d, t_last)
    return _stream(d)


def build_face_gone_phone_dropped() -> Stream:
    """At 80 km/h the face is out of view 20 s; the phone disconnects cleanly 10 s into the absence (phone_live 0 and
    the speed unknown on the same frame), then the road."""
    d = calibrated_driver(fps=10, speed=80.0)
    t0 = d.t
    d.lost(20.0)
    d.road(5.0)
    for x in d.frames:
        x.phone_live = 1.0 if x.t < t0 + 10.0 else 0.0
        if x.t >= t0 + 10.0:
            x.speed_kmh = math.nan
    return _stream(d)


def build_glance_phone_stopped_left() -> Stream:
    """At 80 km/h the phone's updates stop (the app killed, the phone dead); a LONG_GLANCE follows and the face leaves
    the view 1 s after the warning for 60 s (the driver pulled over and got out), the absence starting while the speed
    from the dead phone is still held; then the driver is back in the seat looking down 3 s, then the road."""
    d = calibrated_driver(fps=10, speed=80.0)
    t_last = d.t
    d.glance(30, -25, 4.5)
    d.lost(60.0)
    d.glance(0, -35, 3.0)
    d.road(5.0)
    _phone_stops(d, t_last)
    return _stream(d)


def build_glance_gone_phone_dropped() -> Stream:
    """At 80 km/h a LONG_GLANCE and the face leaves the view 1 s after the warning for 60 s; the phone disconnects
    cleanly 2 s into the absence (phone_live 0 and the speed unknown on the same frame), before the no-face alert can
    take over; then the driver is back in the seat looking down 3 s, then the road."""
    d = calibrated_driver(fps=10, speed=80.0)
    d.glance(30, -25, 4.5)
    t0 = d.t
    d.lost(60.0)
    d.glance(0, -35, 3.0)
    d.road(5.0)
    for x in d.frames:
        x.phone_live = 1.0 if x.t < t0 + 2.0 else 0.0
        if x.t >= t0 + 2.0:
            x.speed_kmh = math.nan
    return _stream(d)


# ------------------------------------------------------------------ no face: what counts as an absence (tests/test_engine.py
# TestNoFaceAbsence); the engine's defaults unless a builder says otherwise
def drain_cfg(rate: float = 2.0) -> DmsConfig:
    """The drain up to face_lost_s: each return frame takes off rate x its time until the absence reaches face_lost_s
    (by default 0.5 x, only while the clock is under quality.face_drain_below_s = 1 s)."""
    cfg = DmsConfig()
    cfg.quality.face_drain_rate = rate
    cfg.quality.face_drain_below_s = cfg.quality.face_lost_s
    return cfg


def no_drain_cfg() -> DmsConfig:
    """quality.face_drain_rate 0: a return frame only holds the clock."""
    cfg = DmsConfig()
    cfg.quality.face_drain_rate = 0.0
    return cfg


def _luma(frames: list[FrameInput], value: float, start: int = 0, end: int | None = None) -> None:
    """The whole frame's mean luma (scene_luma) on frames[start:end]."""
    for x in frames[start:end]:
        x.scene_luma = value


def _seconds(d: Driver, seconds: float) -> int:
    return int(round(seconds * d.fps))


def uncalibrated_driver(fps: float = 10.0, speed: float = 30.0, seed: int = 91, **kw) -> Driver:
    """A driver who is never calibrated (its stream runs with uncal_cfg: calibration.min_speed_kmh 1000): 10 s facing
    the road at 30 km/h arms the no-face rule and starts "moving" (one speed value: 6 s; the moving latch from 10 km/h
    and its sound from 20)."""
    d = Driver(fps=fps, speed=speed, seed=seed, noise=0.0, blinks=False, **kw)
    d.road(10.0)
    return d


def uncal_cfg(cfg: DmsConfig | None = None) -> DmsConfig:
    """A copy of cfg (or the defaults) whose calibration never learns: calibration.min_speed_kmh 1000."""
    out = copy.deepcopy(cfg) if cfg is not None else DmsConfig()
    out.calibration.min_speed_kmh = 1000.0
    return out


def _driver(calibrated: bool, speed: float = 80.0, fps: float = 10.0) -> Driver:
    return calibrated_driver(fps=fps, speed=speed) if calibrated else uncalibrated_driver(fps=fps)


def _driver_cfg(calibrated: bool, cfg: DmsConfig | None = None) -> DmsConfig | None:
    """The config a _driver(calibrated) stream runs with: cfg, or uncal_cfg(cfg) for the never-calibrated driver."""
    return cfg if calibrated else uncal_cfg(cfg)


def _profile(d: Driver, seconds: float, **kw) -> None:
    """The face in view as a profile turned away: camera yaw 60 (past max_head_yaw_deg), 48 from the usual yaw."""
    d.hold(seconds, yaw_p=-60.0, head=(-48.0, 0.0), **kw)


def build_no_face_shoulder_checks(cfg: DmsConfig | None = None) -> Stream:
    """At 100 km/h, five looks over the shoulder of 1.3 s out of view with 0.6 s back facing the road between them."""
    d = calibrated_driver(fps=10, speed=100.0)
    for _ in range(5):
        d.lost(1.3)
        d.road(0.6)
    d.road(5.0)
    return _stream(d, cfg)


def build_no_face_intermittent(p_lost: float = 0.6, seed: int = 5, cfg: DmsConfig | None = None) -> Stream:
    """At 80 km/h for 40 s an upright driver facing the road whose face the detector misses on a random p_lost of the
    frames (glare, a hand, motion blur), then the road."""
    d = calibrated_driver(fps=10, speed=80.0)
    rng = random.Random(seed)
    for _ in range(_seconds(d, 40.0)):
        if rng.random() < p_lost:
            d.lost(0.1)
        else:
            d.road(0.1)
    d.road(5.0)
    return _stream(d, cfg)


def build_no_face_profile_intermittent(calibrated: bool = True, cfg: DmsConfig | None = None, seed: int = 7) -> Stream:
    """For 30 s the face is missed on a random 60 % of the frames and in view on the others only as a profile turned
    away (calibrated at 80 km/h, or never calibrated at 30 km/h), then the road."""
    d = _driver(calibrated)
    rng = random.Random(seed)
    for _ in range(_seconds(d, 30.0)):
        if rng.random() < 0.6:
            d.lost(0.1)
        else:
            _profile(d, 0.1)
    d.road(5.0)
    return _stream(d, _driver_cfg(calibrated, cfg))


def build_no_face_profile_return(calibrated: bool = True) -> Stream:
    """The face out of view 8 s, then back in view 5 s as a profile turned away, then the road."""
    d = _driver(calibrated)
    d.lost(8.0)
    _profile(d, 5.0)
    d.road(5.0)
    return _stream(d, _driver_cfg(calibrated))


def build_no_face_glare_sweeps(cfg: DmsConfig | None = None) -> Stream:
    """At 80 km/h, eight glare sweeps: 3 s out of view, then 0.4 s back facing the road; then the road."""
    d = calibrated_driver(fps=10, speed=80.0)
    for _ in range(8):
        d.lost(3.0)
        d.road(0.4)
    d.road(5.0)
    return _stream(d, cfg)


def build_no_face_short_misses(cfg: DmsConfig | None = None) -> Stream:
    """At 80 km/h for 40 s an upright driver facing the road whose face is missed for 0.3 s in every second (a hand
    passing while eating), then the road."""
    d = calibrated_driver(fps=10, speed=80.0)
    for _ in range(40):
        d.lost(0.3)
        d.road(0.7)
    d.road(5.0)
    return _stream(d, cfg)


def build_no_face_miss_then_gone(cfg: DmsConfig | None = None) -> Stream:
    """At 80 km/h: 0.9 s out of view, 0.5 s back facing the road, then out of view 10 s, then the road."""
    d = calibrated_driver(fps=10, speed=80.0)
    d.lost(0.9)
    d.road(0.5)
    d.lost(10.0)
    d.road(5.0)
    return _stream(d, cfg)


def build_no_face_drain_then_lost(cfg: DmsConfig | None = None) -> Stream:
    """At 80 km/h: 3.5 s out of view, 0.8 s back facing the road, 3 s out of view, then the road."""
    d = calibrated_driver(fps=10, speed=80.0)
    d.lost(3.5)
    d.road(0.8)
    d.lost(3.0)
    d.road(5.0)
    return _stream(d, cfg)


def build_sunglasses_return(calibrated: bool = False) -> Stream:
    """A driver in dark sunglasses (the eyes never readable: HEAD_ONLY), facing the road: never calibrated with them on
    from the start, or calibrated before putting them on; the face out of view 8 s, then back 3 s, then on."""
    d = _driver(calibrated)
    n0 = len(d.frames) if calibrated else 0      # calibrated without them; never calibrated with them on throughout
    d.lost(8.0)
    d.road(3.0)
    d.road(5.0)
    for x in d.frames[n0:]:
        if x.face:
            x.vis_r = x.vis_l = 0.0
    return _stream(d, _driver_cfg(calibrated))


def build_return_eyes_closed_after_alert() -> Stream:
    """At 80 km/h the face out of view 8 s (the no-face alert sounds), then back facing the road with the eyes closed
    5 s, then the road."""
    d = calibrated_driver(fps=10, speed=80.0)
    d.lost(8.0)
    d.closure(5.0)
    d.road(5.0)
    return _stream(d)


def build_return_lap_open_eyes() -> Stream:
    """At 80 km/h the face out of view 8 s, then back with open eyes looking at the lap 20 s, then the road."""
    d = calibrated_driver(fps=10, speed=80.0)
    d.lost(8.0)
    d.glance(0, -40, 20.0, head_share=0.6)
    d.road(5.0)
    return _stream(d)


# ------------------------------------------------------------------ no face: slumps
def _head_drop(d: Driver, depth: float = 25.0, frames: int = 3, **kw) -> None:
    for k in range(frames):
        f = (k + 1) / frames
        d.frame(0.0, -depth * f, head=(0.0, -depth * f), **kw)


def build_slump_bobbing(eyes: str = "closed", calibrated: bool = True) -> Stream:
    """The head drops 25 degrees in 0.3 s and the face leaves the view; then 8 times: 2.3 s out of view and 0.7 s back
    in view slumped (pitched 30 degrees down) with the eyes closed (``eyes`` "closed") or unreadable ("unreadable");
    then the road.  Calibrated at 80 km/h, or never calibrated at 30 km/h."""
    d = _driver(calibrated)
    _head_drop(d)
    bobs = []
    for _ in range(8):
        d.lost(2.3)
        n0 = len(d.frames)
        d.hold(0.7, pitch=-30.0, head=(0.0, -30.0), openness=0.02 if eyes == "closed" else 1.0)
        bobs.append((n0, len(d.frames)))
    d.road(5.0)
    if eyes != "closed":
        for a, b in bobs:
            for x in d.frames[a:b]:
                x.vis_r = x.vis_l = 0.0
    return _stream(d, _driver_cfg(calibrated))


def build_blink_turn_gone() -> Stream:
    """At 80 km/h (20 fps) the head turned 45 degrees toward the passenger, a 0.15-s blink, and the face leaves the
    view for 12 s at once (a look to the back seat starting with a blink), then the road."""
    d = calibrated_driver(fps=20, speed=80.0)
    d.hold(1.0, yaw_p=60.0, head=(45.0, 0.0))
    d.hold(0.15, yaw_p=60.0, head=(45.0, 0.0), openness=0.02)
    d.lost(12.0)
    d.road(5.0)
    return _stream(d)


def build_slump_long_closure() -> Stream:
    """At 80 km/h (20 fps) the eyes close for 0.4 s facing the road, then the face leaves the view for 12 s."""
    d = calibrated_driver(fps=20, speed=80.0)
    d.closure(0.4)
    d.lost(12.0)
    d.road(5.0)
    return _stream(d)


def build_slump_sideways() -> Stream:
    """At 80 km/h (20 fps) the eyes close for 0.5 s while the head falls sideways to 40 degrees, then the face leaves
    the view for 12 s."""
    d = calibrated_driver(fps=20, speed=80.0)
    n = _seconds(d, 0.5)
    for k in range(n):
        f = (k + 1) / n
        d.frame(0.0, 0.0, head=(40.0 * f, 0.0), openness=0.02)
    d.lost(12.0)
    d.road(5.0)
    return _stream(d)


# ------------------------------------------------------------------ no face: "moving" from the phone's speed
def build_stopped_spike(segments: list[tuple[float, float]], lost_s: float = 14.0) -> Stream:
    """Calibrated at 60 km/h, the car stops (a known 0, 10 s); the face leaves the view: 6 s at 0, then the speed
    ``segments`` [(km/h, seconds)] (GPS spikes, or the car pulling away), then 0 for the rest of ``lost_s``."""
    d = calibrated_driver(fps=10, speed=60.0)
    d.road(10.0, speed=0.0)
    d.lost(6.0, speed=0.0)
    used = 6.0
    for kmh, s in segments:
        d.lost(s, speed=kmh)
        used += s
    d.lost(max(0.0, lost_s - used), speed=0.0)
    d.road(5.0, speed=0.0)
    return _stream(d)


def build_move_hold_flap() -> Stream:
    """Parked (a known 0, never moving): the face in view 10 s, then out of view 30 s with the speed alternating 9 / 11
    km/h every second."""
    d = Driver(fps=10, speed=0.0, seed=84, noise=0.0, blinks=False)
    d.road(10.0)
    for k in range(30):
        d.lost(1.0, speed=9.0 if k % 2 == 0 else 11.0)
    d.road(3.0, speed=0.0)
    return _stream(d)


# ------------------------------------------------------------------ no face: a picture too dark or too bright
def build_no_face_dark_unseen(luma: float = 10.0) -> Stream:
    """No face from the first frame, the whole picture at ``luma`` (a dark cabin; 240: the sun in the lens), at a
    known 60 km/h for 200 s."""
    d = Driver(fps=10, speed=60.0, seed=85, noise=0.0, blinks=False)
    d.lost(200.0)
    _luma(d.frames, luma)
    return _stream(d)


def _dim_driver(scene: float, speed: float = 80.0) -> Driver:
    """Calibrated at ``speed``, the whole picture at ``scene`` throughout (the face itself still tracked)."""
    d = calibrated_driver(fps=10, speed=speed)
    _luma(d.frames, scene)
    return d


def build_no_face_dusk_fade() -> Stream:
    """Dusk: the face tracked facing the road in a picture at 15, then no face found at 14 for 120 s (the detection
    fades with the light), then the face back at 15."""
    d = _dim_driver(15.0)
    n0 = len(d.frames)
    d.lost(120.0)
    _luma(d.frames, 14.0, n0)
    n1 = len(d.frames)
    d.road(5.0)
    _luma(d.frames, 15.0, n1)
    return _stream(d)


def build_no_face_dim_turn() -> Stream:
    """A dim cabin (picture at 15): the head turns to 50 degrees at about 90 degrees/s and the face is lost, then no
    face found at 14 for 30 s, then the road."""
    d = _dim_driver(15.0)
    n0 = len(d.frames)
    for k in range(6):
        f = (k + 1) / 6
        d.frame(60.0 * f, 0.0, head=(50.0 * f, 0.0))
    _luma(d.frames, 15.0, n0)
    n1 = len(d.frames)
    d.lost(30.0)
    _luma(d.frames, 14.0, n1)
    n2 = len(d.frames)
    d.road(5.0)
    _luma(d.frames, 15.0, n2)
    return _stream(d)


def build_no_face_dim_turn_unfound(seen: float = 15.0, dark: float = 14.0) -> Stream:
    """A dim cabin (picture at ``seen`` while the face is tracked): a shoulder check (the head to 50 degrees in 0.3 s)
    and the face is lost; the driver faces the road again but no face is found at ``dark`` for 60 s (the detector
    cannot find the face again in the dark), then the face back at ``seen``.  With ``seen`` at 20 or brighter the frames
    with the face are inside the brightness limits and only the lost ones are too dark."""
    d = _dim_driver(seen)
    n0 = len(d.frames)
    for k in range(3):
        f = (k + 1) / 3
        d.frame(60.0 * f, 0.0, head=(50.0 * f, 0.0))
    _luma(d.frames, seen, n0)
    n1 = len(d.frames)
    d.lost(60.0)
    _luma(d.frames, dark, n1)
    n2 = len(d.frames)
    d.road(5.0)
    _luma(d.frames, seen, n2)
    return _stream(d)


def build_no_face_dim_slump(gone: float = 15.0) -> Stream:
    """A dim cabin (picture at 15): the head drops 25 degrees in 0.3 s and the face leaves the view for ``gone`` s at
    14."""
    d = _dim_driver(15.0)
    n0 = len(d.frames)
    _head_drop(d)
    _luma(d.frames, 15.0, n0)
    n1 = len(d.frames)
    d.lost(gone)
    _luma(d.frames, 14.0, n1)
    n2 = len(d.frames)
    d.road(5.0)
    _luma(d.frames, 15.0, n2)
    return _stream(d)


def build_no_face_cover(lit: float = 120.0, covered: float = 3.0) -> Stream:
    """At 80 km/h the face tracked facing the road in a picture at ``lit``, then the lens covered with a palm for 20 s
    (no face, the picture at ``covered``), then uncovered."""
    d = _dim_driver(lit)
    n0 = len(d.frames)
    d.lost(20.0)
    _luma(d.frames, covered, n0)
    n1 = len(d.frames)
    d.road(5.0)
    _luma(d.frames, lit, n1)
    return _stream(d)


def build_no_face_slump_then_dark() -> Stream:
    """A slump in daylight (picture at 120): out of view 2 s lit, 3 s at 8 (an underpass), then lit with no face 10 s."""
    d = _dim_driver(120.0)
    _head_drop(d)
    d.lost(2.0)
    n1 = len(d.frames)
    d.lost(3.0)
    n2 = len(d.frames)
    d.lost(10.0)
    d.road(5.0)
    _luma(d.frames, 120.0)
    _luma(d.frames, 8.0, n1, n2)
    return _stream(d)


def build_no_face_streetlights(cause: bool) -> Stream:
    """At night with no face found the picture goes 2.5 s dark (at 10) and 1.5 s lit (at 40) by turns for 32 s, the
    driver gone.  The absence starts with a turn away (``cause``) or with the face last seen facing the road in the
    dark between two streetlights."""
    d = _dim_driver(10.0)
    if cause:
        n0 = len(d.frames)
        for k in range(6):
            f = (k + 1) / 6
            d.frame(60.0 * f, 0.0, head=(50.0 * f, 0.0))
        _luma(d.frames, 10.0, n0)
    for _ in range(8):
        n0 = len(d.frames)
        d.lost(2.5)
        _luma(d.frames, 10.0, n0)
        n1 = len(d.frames)
        d.lost(1.5)
        _luma(d.frames, 40.0, n1)
    n0 = len(d.frames)
    d.road(5.0)
    _luma(d.frames, 40.0, n0)
    return _stream(d)


def build_no_face_streetlights_present() -> Stream:
    """At night (picture at 10) a driver facing the road whose face is found only in 0.5-s glimpses under streetlights
    (picture at 40) every 5 s, for 60 s."""
    d = _dim_driver(10.0)
    for _ in range(12):
        n0 = len(d.frames)
        d.lost(4.5)
        _luma(d.frames, 10.0, n0)
        n1 = len(d.frames)
        d.road(0.5)
        _luma(d.frames, 40.0, n1)
    return _stream(d)


def build_no_face_lit_to_unlit() -> Stream:
    """At night on a continuously lit road (picture at 40) the face tracked facing the road, then an unlit road
    (picture at 10) where no face is found for 60 s, then the face back."""
    d = _dim_driver(40.0)
    n0 = len(d.frames)
    d.lost(60.0)
    _luma(d.frames, 10.0, n0)
    n1 = len(d.frames)
    d.road(5.0)
    _luma(d.frames, 10.0, n1)
    return _stream(d)


def build_no_face_goes_dark() -> Stream:
    """The face last seen facing the road in a dark picture (at 15); no face found in a lit picture (at 30) for 8 s
    (the alert sounds), then the picture at 8 for 10 s, then at 30 again with no face 5 s, then the face back."""
    d = _dim_driver(15.0)
    n0 = len(d.frames)
    d.lost(8.0)
    _luma(d.frames, 30.0, n0)
    n1 = len(d.frames)
    d.lost(10.0)
    _luma(d.frames, 8.0, n1)
    n2 = len(d.frames)
    d.lost(5.0)
    d.road(5.0)
    _luma(d.frames, 30.0, n2)
    return _stream(d)


def build_no_face_dusk_flicker() -> Stream:
    """Dusk: the face last seen facing the road at 18; no face for 20 s while the picture flickers between 18 and 22
    on alternate frames, then the face back at 22."""
    d = _dim_driver(18.0)
    n0 = len(d.frames)
    d.lost(20.0)
    for k, x in enumerate(d.frames[n0:]):
        x.scene_luma = 18.0 if k % 2 == 0 else 22.0
    n1 = len(d.frames)
    d.road(5.0)
    _luma(d.frames, 22.0, n1)
    return _stream(d)


def build_no_face_passenger_dark() -> Stream:
    """At night (picture at 10) the face last seen facing the road; no face 2 s, then the detector finds the passenger
    (another place and size: rejected) for 3 s, then no face 10 s, then the driver back."""
    d = _dim_driver(10.0)
    d.lost(2.0)
    n0 = len(d.frames)
    d.glance(20, -30, 3.0, head_share=0.2)
    for x in d.frames[n0:]:
        x.box_x += 0.35
        x.iod *= 0.45
        x.head_yaw -= 30.0
    d.lost(10.0)
    d.road(5.0)
    _luma(d.frames, 10.0)
    return _stream(d)


def build_no_face_dark_drive_off() -> Stream:
    """Parked (a known 0): the face last seen facing the road in a dark picture (at 15); no face in a lit picture
    (at 30) for 6 s (a silent FACE_LOST), then the picture at 8 and the car pulls away (11, 13, 16, 20, 25, 30 km/h, one
    a second, then 30) for 15 s, then the face back."""
    d = Driver(fps=10, speed=0.0, seed=86, noise=0.0, blinks=False)
    d.road(10.0)
    _luma(d.frames, 15.0)
    n0 = len(d.frames)
    d.lost(6.0)
    _luma(d.frames, 30.0, n0)
    n1 = len(d.frames)
    for kmh in (11.0, 13.0, 16.0, 20.0, 25.0):
        d.lost(1.0, speed=kmh)
    d.lost(10.0, speed=30.0)
    _luma(d.frames, 8.0, n1)
    n2 = len(d.frames)
    d.road(5.0, speed=30.0)
    _luma(d.frames, 30.0, n2)
    return _stream(d)


# ------------------------------------------------------------------ no face: other edges
def build_gap_then_lost(fps: float = 0.4) -> Stream:
    """A calibrated driver at a slow frame rate, an 8-s stream gap, then the face out of view 20 s, then the road."""
    d = calibrated_driver(fps=fps, speed=80.0)
    d.t += 8.0
    d.lost(20.0)
    d.road(10.0)
    return _stream(d)


def build_d4_flicker(seed: int = 9) -> Stream:
    """A LONG_GLANCE at 80 km/h, then for 8 s the face missed on a random 60 % of the frames and in view as a profile
    turned away (off the road) on the others, then the road."""
    d = calibrated_driver(fps=10, speed=80.0)
    d.glance(30, -25, 4.5)
    rng = random.Random(seed)
    for _ in range(_seconds(d, 8.0)):
        if rng.random() < 0.6:
            d.lost(0.1)
        else:
            _profile(d, 0.1)
    d.road(5.0)
    return _stream(d)


def build_d4_full_absence() -> Stream:
    """A LONG_GLANCE at 80 km/h, then the face fully out of view 8 s, then back still looking away 3 s, then the road."""
    d = calibrated_driver(fps=10, speed=80.0)
    d.glance(30, -25, 4.5)
    d.lost(8.0)
    d.glance(30, -25, 3.0)
    d.road(5.0)
    return _stream(d)


def build_turn_aside_gone() -> Stream:
    """At 80 km/h the head turns 40 degrees aside and 20 down (reaching to the back seat), then the face is out of
    view 15 s: not a slump."""
    d = calibrated_driver(fps=10, speed=80.0)
    d.hold(0.5, yaw_p=60.0, pitch=-20.0, head=(40.0, -20.0))
    d.lost(15.0)
    d.road(5.0)
    return _stream(d)


def build_microsleep_then_gone(speed: float = 80.0) -> Stream:
    """A microsleep at ``speed`` (a critical), then the face out of view 40 s at that speed, then the road."""
    d = calibrated_driver(fps=10, speed=speed)
    d.closure(2.0)
    d.lost(40.0)
    d.road(5.0)
    return _stream(d)


def build_fatigue_hold_face_gone() -> Stream:
    """A microsleep holds FATIGUE_DROWSY (repeats every 5 min); the face is out of view when the repeat falls due."""
    d = calibrated_driver(fps=10)
    d.closure(1.3)
    d.road(290.0)
    d.lost(20.0)
    d.road(10.0)
    return _stream(d)


def build_nuisance_tag() -> Stream:
    """A LONG_GLANCE, then tag_last_alert + force_recalibration at the drive's end time, then one
    more frame (a copy of the next frame at end + 0.01 s)."""

    d = calibrated_driver()
    d.glance(30, -25, 4.0)
    d.road(2)
    frames = list(d.frames)
    t_tag = d.t
    d.road(1)
    extra = FrameInput(**{**d.frames[-1].__dict__, "t": d.t + 0.01})
    return Stream(frames + [extra], None, [(len(frames), "tag", t_tag), (len(frames), "recal", t_tag)], d.t + 0.01)


def build_mirror_learning() -> Stream:
    """Driver-side mirror checks at (-40, -2) recurring over 7 minutes of one trip."""

    d = Driver(fps=20, seed=50, noise=0.3)
    d.road(80)
    for _ in range(24):
        d.glance(-40.0, -2.0, 0.6)
        d.road(17)
    return Stream(d.frames, DmsConfig(), end_t=d.t, end_trip=True)


def rhd_cfg() -> DmsConfig:
    cfg = DmsConfig()
    cfg.vehicle.driver_side = "RHD"
    return cfg


def build_rhd() -> Stream:
    cfg = rhd_cfg()
    d = Driver(cfg=cfg, fps=100, seed=3, noise=0.0, blinks=False)
    d.road(75)
    d.glance(30, -25, 3.8)       # passenger side centre stack in RHD terms
    d.road(5)
    return _stream(d, cfg)


# ------------------------------------------------------------------ parity-only streams
def build_mixed(seed: int = 60, fps: float = 10.0) -> Stream:
    """A long varied drive (for the low-frame-rate resamplings)."""

    d = Driver(fps=fps, seed=seed, noise=0.5)
    d.road(90)
    for k in range(6):
        d.glance(30, -25, 3.5)
        d.road(20)
        d.glance(-45, 0, 1.5)
        d.road(15)
        d.closure(1.4 + 0.5 * k)
        d.road(25)
        d.glance(0, -40, 1.2 + 0.4 * k)
        d.road(10)
        d.yawn(high_s=3.0, ramp_s=1.0)
        d.road(20)
        d.lost(3.0 + 3.0 * k)
        d.road(20)
    return _stream(d)


def resample(stream: Stream, fps: float) -> Stream:
    """Keep the frames nearest a ``fps`` clock (at most one per tick)."""

    out, next_t = [], -math.inf
    for x in stream.frames:
        if x.t >= next_t - 1e-9:
            out.append(x)
            next_t = x.t + 1.0 / fps
    return Stream(out, stream.cfg, end_t=stream.end_t)


def fuzz_cfg(rng: random.Random) -> DmsConfig:
    cfg = DmsConfig()
    cfg.vehicle.driver_side = rng.choice(["LHD", "RHD"])
    cfg.vehicle.camera_mirrored = rng.random() < 0.3
    cfg.vehicle.sensitivity = rng.choice(["low", "normal", "high"])
    if rng.random() < 0.3:
        cfg.vehicle.seed_yaw_deg, cfg.vehicle.seed_pitch_deg = rng.uniform(-10, 20), rng.uniform(-12, 4)
    if rng.random() < 0.3:
        cfg.vehicle.assumed_speed_kmh = rng.choice([-1.0, 15.0, 80.0])
    cfg.alerts.shadow_mode = rng.random() < 0.2
    cfg.zone_learning.run_interval_s = rng.choice([60.0, 300.0])
    cfg.calibration.collect_s = rng.choice([30.0, 60.0])
    return cfg


def build_fuzz(seed: int, minutes: float = 8.0) -> Stream:
    """Random segments with random frame rates, speeds, yaw rates, NaN inputs and clock jumps,
    and a few force_recalibration / tag_last_alert calls."""

    rng = random.Random(1000 + seed)
    cfg = fuzz_cfg(rng)
    d = Driver(cfg=cfg, fps=rng.choice([30.0, 15.0, 10.0, 5.0]), seed=seed, noise=rng.uniform(0.2, 1.0),
               centre=(rng.uniform(-15, 20), rng.uniform(-12, 4)), head_base=(rng.uniform(-10, 25), rng.uniform(-10, 4)),
               speed=rng.choice([60.0, 35.0, math.nan]))
    d.local_min = rng.choice([math.nan, 120.0, 900.0])
    if seed % 3 == 1:
        d.closed_p = closure_prob            # an eye-closure probability input on a third of the streams
    actions: list[tuple[int, str, float]] = []
    d.road(rng.uniform(40, 90))
    t_stop = d.t + 60.0 * minutes
    while d.t < t_stop:
        r = rng.random()
        kw = {}
        if rng.random() < 0.3:
            kw["speed"] = rng.choice([0.0, 12.0, 25.0, 45.0, 70.0, math.nan])
        if rng.random() < 0.2:
            kw["yaw_rate"] = rng.choice([-15.0, -3.0, 1.5, 5.0, 12.0, math.nan])
        if r < 0.3:
            d.road(rng.uniform(2, 25), **kw)
        elif r < 0.5:
            d.glance(rng.uniform(-90, 90), rng.uniform(-50, 20), rng.uniform(0.1, 8), head_share=rng.uniform(0.2, 0.9), **kw)
        elif r < 0.6:
            d.closure(rng.uniform(0.05, 7), openness=rng.choice([0.02, 0.1, 0.25, 0.4]), **kw)
        elif r < 0.66:
            d.lost(rng.uniform(0.2, 15), **kw)
        elif r < 0.7:
            d.yawn(high_s=rng.uniform(0.5, 4), ramp_s=rng.uniform(0.3, 1.5))
        elif r < 0.73:
            d.nod(depth=rng.uniform(10, 30), openness=rng.choice([0.02, 0.3, 0.6]))
        elif r < 0.76:
            d.look_down(rng.uniform(0.5, 5), rng.choice([0.05, 0.2, 0.5]))
        elif r < 0.8:
            d.hold(rng.uniform(0.2, 4), gaze=False, **kw)                        # no gaze this frame (HEAD_ONLY)
        elif r < 0.83:
            d.glance(rng.uniform(-30, 30), 0, rng.uniform(1, 6), head_share=1.0, head_offset=(rng.choice([-55.0, 55.0]), 0.0))
        elif r < 0.86:                                                            # a timestamp jump
            d.t += rng.choice([-0.3, -0.05, 0.7, 3.0, 45.0]) if rng.random() < 0.85 else -rng.uniform(2, 30)
            d.road(rng.uniform(1, 5))
        elif r < 0.87:
            d.fps = rng.choice([30.0, 15.0, 5.0, 2.0, 0.5])
        elif r < 0.88:                                                            # the driver sits differently
            d.shift_posture(rng.uniform(-6, 6), rng.uniform(-4, 4), box=(rng.uniform(-0.1, 0.1), rng.uniform(-0.05, 0.05)),
                            iod_ratio=rng.uniform(0.85, 1.15), head=(rng.uniform(-6, 6), rng.uniform(-4, 4)))
            d.road(rng.uniform(20, 120), **kw)
        elif r < 0.9:
            i = len(d.frames)
            actions.append((i, rng.choice(["tag", "recal"]), d.t))
        else:                                                                     # degraded inputs
            n0 = len(d.frames)
            d.road(rng.uniform(1, 6), **kw)
            for x in d.frames[n0:]:
                u = rng.random()
                if not x.face:
                    continue
                if u < 0.15:
                    x.ear_r = math.nan
                elif u < 0.25:
                    x.vis_l = 0.1
                elif u < 0.35:
                    x.det_score = rng.choice([0.3, math.nan])
                elif u < 0.45:
                    x.in_frame = rng.choice([0.7, 0.4])
                elif u < 0.55:
                    x.brightness = rng.choice([5.0, math.nan])
                elif u < 0.65:
                    x.sig = [math.nan if k == 3 else s for k, s in enumerate(x.sig)]
                elif u < 0.75:
                    x.gaze_age = rng.choice([0.3, 1.5, math.nan])
                elif u < 0.85:
                    x.mar = math.nan
                    x.mouth_w = math.nan
                elif u < 0.9:
                    x.lower_lid_r = math.nan
                    x.closed_p_l = math.nan
                else:
                    x.gaze_yaw = math.nan
    if seed % 3 != 2:
        # the whole picture's mean luma on two thirds of the streams: segments of unknown, dark, dim, normal and
        # saturated pictures (the no-face rule's too-dark / too-bright test)
        lrng = random.Random(7000 + seed)
        k = 0
        while k < len(d.frames):
            n = lrng.randint(5, 300)
            v = lrng.choice([math.nan, 3.0, 15.0, 19.9, 20.0, 60.0, 120.0, 235.0, 240.0])
            for x in d.frames[k:k + n]:
                x.scene_luma = v
            k += n
    if seed % 2 == 0:
        # the device's behaviour model on half the streams: 0 on every frame it watched, 1 where its rule fired
        # (bursts, so the repeat limit and the advisory rate limit are exercised); NaN elsewhere (no model)
        prng = random.Random(5000 + seed)
        burst = 0
        for x in d.frames:
            x.phone_handheld = 0.0 if x.face or prng.random() < 0.5 else math.nan
            if burst == 0 and prng.random() < 0.004:
                burst = prng.choice([1, 3, 12])
            if burst and prng.random() < 0.4:
                x.phone_handheld = 1.0
                burst -= 1
    # the Driver writes t rounded to 1e-9; jumps backwards by < 1 s keep one stream, > 1 s start a new one
    return Stream(d.frames, cfg, actions, d.t)


def engine_streams() -> list[tuple[str, Stream]]:
    """Every stream of tests/test_engine.py (same configs), then the parity-only ones."""

    out: list[tuple[str, Stream]] = [
        ("stage1_mode", build_stage1_mode()),
        ("provisional", build_provisional()),
        ("no_learning_below_20", build_no_learning_below_20_kmh()),
        ("low_confidence", build_low_confidence()),
        ("ema_drift", build_ema_drift()),
        ("camera_bump", build_camera_bump()),
        ("head_turn_not_bump", build_head_turn_not_bump()),
        ("driver_change", build_stop(11, True)),
        ("same_driver_stop", build_stop(12, False)),
        ("posture_shift", build_posture_shift()),
        ("posture_shift_1fps", build_posture_shift(fps=1.0)),
        ("posture_large", build_posture_large()),
        ("posture_not_drift", build_posture_not_drift()),
        ("eyes_screen", build_eyes_screen(cfg=eyes_on_cfg())),
        ("eyes_screen_off", build_eyes_screen()),
        ("eyes_override", build_eyes_screen(screen_s=7.0, road_s=3.0, target=(9.0, -3.0), cfg=eyes_on_cfg())),
        ("eyes_all_centred", build_eyes_all_centred()),
        ("eyes_gaps", build_eyes_gaps()),
        ("aim_watch", build_aim_watch()),
        ("aim_watch_old", build_aim_watch_old()),
        ("aim_away_from_start", build_aim_away_from_start()),
    ]
    for args in ((30, -25, 3.49), (30, -25, 3.51), (-45, 0, 4.99), (-45, 0, 5.01), (0, -40, 2.79), (0, -40, 2.81)):
        out.append((f"glance{args}", build_glance(*args)))
    out += [
        ("far_lateral_2.79", build_glance(-75, 0, 2.79, head_share=0.8, cfg=shoulder_cfg())),
        ("far_lateral_2.81", build_glance(-75, 0, 2.81, head_share=0.8, cfg=shoulder_cfg())),
        ("shoulder_check", build_shoulder_check()),
        ("shoulder_check_off", Stream(build_shoulder_check().frames, shoulder_cfg())),
        ("city_5.99", build_glance(30, -25, 5.99, speed=35.0)),
        ("city_6.01", build_glance(30, -25, 6.01, speed=35.0)),
        ("below_alert_speed", build_glance(30, -25, 7.0, speed=12.0)),
        ("sens_low_3.99", build_glance(30, -25, 3.99, cfg=low_sensitivity_cfg())),
        ("sens_low_4.01", build_glance(30, -25, 4.01, cfg=low_sensitivity_cfg())),
        ("blink_hold", build_blink_hold_through()),
        ("short_return", build_short_return()),
        ("rearm", build_rearm()),
        ("realert_10", build_realert(10.0)),
        ("realert_12", build_realert(12.0)),
        ("vats", build_vats()),
        ("vats_after_glance", build_vats_after_glance()),
        ("mirrors_vats", build_mirrors_vats()),
        ("phone", build_phone_pattern()),
        ("d4", build_glance_then_road(10.0, 3)),
        ("warning_stops", build_glance_then_road(4.0, 2)),
        ("glance_train", build_glance_train()),
        ("glance_train_2s_returns", build_glance_train(return_s=2.5)),
        ("warning_cap", build_warning_cap()),
        ("parked_look_known_0", build_parked_look(0.0)),
        ("parked_look_unknown", build_parked_look(math.nan)),
        ("stop_link_drop", build_stop_link_drop()),
        ("stop_during_warning", build_stop_during_warning()),
        ("hysteresis", build_hysteresis()),
        ("parked_start", build_parked_start()),
        ("parked_start_closure", build_parked_start_closure()),
        ("posture_shift_at_stop_0", build_posture_shift_at_stop(0.0)),
        ("posture_shift_at_stop_60", build_posture_shift_at_stop(60.0)),
        ("posture_shift_at_stop_nan", build_posture_shift_at_stop(math.nan)),
        ("squint_at_0", build_squint_at_speed(0.0)),
        ("squint_at_15", build_squint_at_speed(15.0)),
        ("squint_at_60", build_squint_at_speed(60.0)),
        ("squint_at_nan", build_squint_at_speed(math.nan)),
        ("mirror_glances_at_0", build_mirror_glances_at_speed(0.0)),
        ("mirror_glances_at_60", build_mirror_glances_at_speed(60.0)),
        ("mirror_glances_at_nan", build_mirror_glances_at_speed(math.nan)),
        ("critical_no_return", build_critical_no_return()),
        ("turn", build_turn()),
        ("look_back", build_look_back()),
        ("warmup_d1", build_warmup_d1()),
        ("warmup_microsleep", build_warmup_microsleep()),
    ]
    for args in ((0.99,), (1.01,), (6.2,), (5.0,), (10.0, 0.4), (1.5, 0.02, 15.0), (3.5, 0.02, 12.0), (1.3,)):
        out.append((f"closure{args}", build_closure(*args)))
    for args in ((4.0, 0.2), (1.4, 0.05), (1.6, 0.05), (1.4, 0.05, True), (1.6, 0.05, True)):
        out.append((f"look_down{args}", build_look_down(*args)))
    out += [
        ("repeat_microsleep", build_repeat_microsleep()),
        ("low_rate_closures", build_low_rate_closures()),
        ("yawn_talk_laugh", build_yawn_talk_laugh()),
        ("short_mouth", build_short_mouth_opening()),
        ("covered_yawn", build_covered_yawn(2.5)),
        ("covered_yawn_1.9", build_covered_yawn(1.9)),
        ("covered_yawn_talking", build_covered_yawn(4.0, talking=True)),
        ("nod_0.4", build_nod(0.4)),
        ("nod_0.02", build_nod(0.02)),
        ("slow_look_down", build_slow_look_down()),
        ("fatigue_rise", build_fatigue_rise()),
        ("fatigue_learning", build_fatigue_learning()),
        ("drowsy_blinking_5fps", build_drowsy_blinking(5.0)),
        ("drowsy_blinking_15fps", build_drowsy_blinking(15.0, 4.0)),
        ("shadow", build_glance_then_road(4.0, 2, shadow_cfg())),
        ("repeated_distraction", build_repeated_distraction()),
        ("monitoring_limited", build_monitoring_limited()),
        ("face_lost_3.9", build_face_lost(3.9)),
        ("face_lost_4.1", build_face_lost(4.1)),
        ("face_lost_10", build_face_lost(10.0)),
        ("face_gone_60_known_80", build_face_gone(60.0, 80.0)),
        ("face_gone_60_known_80_then_unknown", build_face_gone(60.0, 80.0, after=math.nan)),
        ("face_gone_60_unknown", build_face_gone(60.0, math.nan)),
        ("left_after_microsleep", build_left_after_microsleep()),
        ("face_lost_1fps", build_face_lost(8.0, fps=1.0)),
        ("face_lost_0.2fps", build_face_lost(20.0, fps=0.2)),
        ("face_lost_rearm", build_face_lost_rearm()),
        ("face_lost_unarmed", build_face_lost_unarmed()),
        ("no_face_parked", build_no_face_parked()),
        ("no_face_parked_then_drives", build_no_face_parked_then_drives()),
        ("no_face_speed_drop", build_no_face_speed_drop()),
        ("no_face_flap", build_no_face_flap()),
        ("no_face_flap_alert_gate", build_no_face_flap_alert_gate()),
        ("no_face_slow_then_faster", build_no_face_slow_then_faster()),
        ("no_face_rise_to_20", build_no_face_rise_to_20()),
        ("no_face_speed_valid_blips", build_no_face_speed_valid_blips()),
        ("no_face_flicker", build_no_face_flicker()),
        ("no_face_unseen", build_no_face_unseen()),
        ("glance_then_gone", build_glance_then_gone()),
        ("glance_then_gone_nan", build_glance_then_gone(math.nan)),
        ("glance_then_left", build_glance_then_left()),
        ("glance_short_loss", build_glance_short_loss()),
        ("slump_quick_drop", build_slump_quick_drop()),
        ("slump_quick_drop_nan", build_slump_quick_drop(math.nan)),
        ("slump_phone_stopped", build_slump_phone_stopped()),
        ("face_gone_phone_dropped", build_face_gone_phone_dropped()),
        ("glance_phone_stopped_left", build_glance_phone_stopped_left()),
        ("glance_gone_phone_dropped", build_glance_gone_phone_dropped()),
        ("turn_aside_gone", build_turn_aside_gone()),
        ("nf_shoulder_checks", build_no_face_shoulder_checks()),
        ("nf_shoulder_checks_drain", build_no_face_shoulder_checks(drain_cfg())),
        ("nf_intermittent", build_no_face_intermittent()),
        ("nf_intermittent_drain", build_no_face_intermittent(cfg=drain_cfg())),
        ("nf_profile_intermittent", build_no_face_profile_intermittent(True)),
        ("nf_profile_intermittent_uncal", build_no_face_profile_intermittent(False)),
        ("nf_profile_intermittent_drain", build_no_face_profile_intermittent(True, drain_cfg())),
        ("nf_profile_intermittent_uncal_drain", build_no_face_profile_intermittent(False, drain_cfg())),
        ("nf_profile_return", build_no_face_profile_return(True)),
        ("nf_profile_return_uncal", build_no_face_profile_return(False)),
        ("nf_glare_sweeps", build_no_face_glare_sweeps()),
        ("nf_glare_sweeps_drain", build_no_face_glare_sweeps(drain_cfg())),
        ("nf_drain_then_lost", build_no_face_drain_then_lost()),
        ("nf_short_misses", build_no_face_short_misses()),
        ("nf_short_misses_no_drain", build_no_face_short_misses(no_drain_cfg())),
        ("nf_miss_then_gone", build_no_face_miss_then_gone()),
        ("nf_miss_then_gone_no_drain", build_no_face_miss_then_gone(no_drain_cfg())),
        ("nf_drain_then_lost_drain", build_no_face_drain_then_lost(drain_cfg())),
        ("nf_sunglasses_return_uncal", build_sunglasses_return(False)),
        ("nf_sunglasses_return", build_sunglasses_return(True)),
        ("nf_return_eyes_closed", build_return_eyes_closed_after_alert()),
        ("nf_return_lap_open_eyes", build_return_lap_open_eyes()),
        ("slump_bobbing_closed", build_slump_bobbing("closed", True)),
        ("slump_bobbing_unreadable", build_slump_bobbing("unreadable", True)),
        ("slump_bobbing_closed_uncal", build_slump_bobbing("closed", False)),
        ("slump_bobbing_unreadable_uncal", build_slump_bobbing("unreadable", False)),
        ("blink_turn_gone", build_blink_turn_gone()),
        ("slump_long_closure", build_slump_long_closure()),
        ("slump_sideways", build_slump_sideways()),
        ("stopped_spike_1x1s", build_stopped_spike([(22.0, 1.0)])),
        ("stopped_spike_1x2.9s", build_stopped_spike([(22.0, 2.9)])),
        ("stopped_spike_2x", build_stopped_spike([(22.0, 1.0), (24.0, 1.7)])),
        ("stopped_spike_3x", build_stopped_spike([(22.0, 1.0), (24.0, 1.0), (26.0, 1.5)])),
        ("stopped_spike_held_7s", build_stopped_spike([(22.0, 7.0)])),
        ("stopped_moving_slow_3x", build_stopped_spike([(12.0, 1.0), (14.0, 1.0), (16.0, 1.5)])),
        ("stopped_moving_slow_held_7s", build_stopped_spike([(12.0, 7.0)])),
        ("stopped_pull_away", build_stopped_spike([(10.0, 1.0), (12.0, 1.0), (15.0, 1.0), (18.0, 1.0), (21.0, 4.0)])),
        ("move_hold_flap", build_move_hold_flap()),
        ("nf_dark_unseen", build_no_face_dark_unseen(10.0)),
        ("nf_bright_unseen", build_no_face_dark_unseen(240.0)),
        ("nf_dusk_fade", build_no_face_dusk_fade()),
        ("nf_dim_turn", build_no_face_dim_turn()),
        ("nf_dim_slump", build_no_face_dim_slump()),
        ("nf_dim_turn_unfound", build_no_face_dim_turn_unfound()),
        ("nf_dim_slump_long", build_no_face_dim_slump(40.0)),
        ("nf_turn_lit_then_dark", build_no_face_dim_turn_unfound(22.0, 14.0)),
        ("nf_cover_lit", build_no_face_cover(120.0, 3.0)),
        ("nf_cover_dark", build_no_face_cover(15.0, 2.0)),
        ("nf_slump_then_dark", build_no_face_slump_then_dark()),
        ("nf_streetlights_cause", build_no_face_streetlights(True)),
        ("nf_streetlights_no_cause", build_no_face_streetlights(False)),
        ("nf_streetlights_present", build_no_face_streetlights_present()),
        ("nf_lit_to_unlit", build_no_face_lit_to_unlit()),
        ("nf_goes_dark", build_no_face_goes_dark()),
        ("nf_dusk_flicker", build_no_face_dusk_flicker()),
        ("nf_passenger_dark", build_no_face_passenger_dark()),
        ("nf_dark_drive_off", build_no_face_dark_drive_off()),
        ("gap_then_lost_0.4fps", build_gap_then_lost(0.4)),
        ("d4_flicker", build_d4_flicker()),
        ("d4_full_absence", build_d4_full_absence()),
        ("microsleep_then_gone", build_microsleep_then_gone()),
        ("fatigue_hold_face_gone", build_fatigue_hold_face_gone()),
        ("nuisance_tag", build_nuisance_tag()),
        ("mirror_learning", build_mirror_learning()),
        ("rhd", build_rhd()),
    ]
    mixed = build_mixed()
    out.append(("mixed_10fps", mixed))
    for fps in (5.0, 2.0, 0.2):
        out.append((f"mixed_{fps:g}fps", resample(mixed, fps)))
    out.append(("fatigue_early", build_fatigue_early()))
    for seed in range(12):
        out.append((f"fuzz{seed}", build_fuzz(seed, minutes=25.0 if seed < 3 else 8.0)))
    for seed in (20, 21):
        f = build_fuzz(seed, 12.0)
        f.end_trip = True
        out.append((f"fuzz_end_trip{seed}", f))
    out += edge_streams()
    return out
