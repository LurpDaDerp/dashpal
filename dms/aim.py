"""Camera placement score and the aim watch (CAMERA_AIM), from the FRAME's AIM inputs.

Placement = the setup aim score without its light part (dashpal dms/aim.py aim_placement, docs/AIM_LIMITS.md): the lowest of
four linear ramps - frame (room between the landmark box and each picture side, in IODs), size (IOD in frame widths), angle
(head yaw x head pitch against the camera), roll. Parts: 0 frame, 1 size, 2 angle, 3 roll (the earlier on a tie).

Aim watch (dashpal dms/aim_watch.py, unchanged semantics): on observed frames (face in view, head near its resting pose,
learning allowed: speed unknown or at least observe_min_kmh) a placement below watch_bad_score is bad, at watch_ok_score or more
good, in between neutral; the face out of view at speed (the runtime's face-lost condition while a live phone reports the
car moving and the speed gate is open, once the engine is ready: Adapter.face_out_moving) is bad with part 'no_face'. Two
leaky buckets of seconds: bad_s (fills on bad, drains on good and neutral, cap watch_raise_s) and good_s (fills on good,
drains on bad, cap watch_clear_s). state 0 undecided, 2 when bad_s reaches watch_raise_s (CAMERA_AIM, detail = the
part that limited most bad seconds), 1 when good_s reaches watch_clear_s. It changes only on those crossings.
"""
from __future__ import annotations

import math

PARTS = ("frame", "size", "angle", "roll", "no_face")
NO_FACE = 4


def ramp(v, bad, good):
    if not math.isfinite(v):
        return 0.0
    r = (v - bad) / (good - bad)
    return 0.0 if r < 0.0 else 1.0 if r > 1.0 else r


def placement(c: dict, lm_box, img_w, img_h, iod_px, yaw, pitch, roll):
    """(place, limit) from the FRAME's AIM inputs: lm_box (x0, y0, x1, y1) normalised to the frame, iod_px, head yaw / pitch /
    roll (deg, against the camera). (nan, -1) when anything needed is missing."""
    if lm_box is None or not img_w or not img_h:
        return math.nan, -1
    x0, y0, x1, y1 = (float(v) for v in lm_box)
    aspect = float(img_h) / float(img_w)
    iod = float(iod_px) / float(img_w) if iod_px is not None else math.nan
    if not (iod > 0.0) or not all(math.isfinite(v) for v in (x0, x1, y0, y1, yaw, pitch)):
        return math.nan, -1
    y0, y1 = y0 * aspect, y1 * aspect
    s_left = ramp(x0 / iod, c["side_bad_iod"], c["side_good_iod"])
    s_right = ramp((1.0 - x1) / iod, c["side_bad_iod"], c["side_good_iod"])
    s_top = ramp(y0 / iod, c["top_bad_iod"], c["top_good_iod"])
    s_bottom = ramp((aspect - y1) / iod, c["bottom_bad_iod"], c["bottom_good_iod"])
    s_frame = min(s_left, s_right, s_top, s_bottom)
    s_size = ramp(iod, c["iod_bad_frac"], c["iod_good_frac"])
    s_yaw = ramp(abs(yaw), c["yaw_bad_deg"], c["yaw_good_deg"])
    if pitch > c["pitch_up_good_deg"]:
        s_pitch = ramp(pitch, c["pitch_up_bad_deg"], c["pitch_up_good_deg"])
    elif pitch < c["pitch_down_good_deg"]:
        s_pitch = ramp(pitch, c["pitch_down_bad_deg"], c["pitch_down_good_deg"])
    else:
        s_pitch = 1.0
    s_angle = s_yaw * s_pitch
    s_roll = ramp(abs(roll), c["roll_bad_deg"], c["roll_good_deg"]) if math.isfinite(roll) else 1.0
    parts = (s_frame, s_size, s_angle, s_roll)
    limit = 0
    for i in range(1, 4):
        if parts[i] < parts[limit]:
            limit = i
    return parts[limit], limit


class AimWatch:
    def __init__(self, cfg: dict):
        self.cfg = dict(cfg)
        self.reset()

    def reset(self):
        self.bad_s = 0.0
        self.good_s = 0.0
        self.state = 0
        self.since = math.nan
        self.part_s = [0.0] * len(PARTS)

    def step(self, t, dt, observed, place, limit, no_face_moving):
        """Returns ('CAMERA_AIM', t_start, bad_s, part) on the raise crossing, else None."""
        a = self.cfg
        if no_face_moving:
            kind, part = 2, NO_FACE
        elif observed and math.isfinite(place):
            kind = 2 if place < a["watch_bad_score"] else 1 if place >= a["watch_ok_score"] else 0
            part = int(limit) if 0 <= limit < NO_FACE else 0
        else:
            return None
        if kind == 2:
            if self.bad_s == 0.0:
                self.since = t
                self.part_s = [0.0] * len(PARTS)
            self.bad_s = min(a["watch_raise_s"], self.bad_s + dt)
            self.good_s = max(0.0, self.good_s - dt)
            self.part_s[part] += dt
        elif kind == 1:
            self.good_s = min(a["watch_clear_s"], self.good_s + dt)
            self.bad_s = max(0.0, self.bad_s - dt)
        else:
            self.bad_s = max(0.0, self.bad_s - dt)
        if self.state != 2 and self.bad_s >= a["watch_raise_s"]:
            self.state = 2
            best = 0
            for i in range(1, len(PARTS)):
                if self.part_s[i] > self.part_s[best]:
                    best = i
            return ("CAMERA_AIM", self.since, self.bad_s, PARTS[best])
        if self.state != 1 and self.good_s >= a["watch_clear_s"]:
            self.state = 1
        return None
