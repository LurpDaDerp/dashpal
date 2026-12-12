"""Camera placement score, the face-clipping band and the aim watch (CAMERA_AIM), from the FRAME's AIM inputs.

Placement = the setup aim score without its light part (dashpal dms/aim.py aim_placement, docs/AIM_LIMITS.md): the lowest of
four linear ramps - frame (room between the landmark box and each picture side, in IODs), size (IOD in frame widths), angle
(head yaw x head pitch against the camera), roll. Parts: 0 frame, 1 size, 2 angle, 3 roll (the earlier on a tie). The aim
watch scores it without the frame part (placement(frame=False)): where the face sits in the picture is judged by the clip
band alone, so a face that is fully in the frame, even at an edge or off-centre, is never bad placement.

Clip band (docs/CLIP_BENCH.md; ClipBand): from the FRAME's lm_box (normalised x0, y0, x1, y1, not clamped) the overhang of
each side, in box widths (left = -x0 / w, right = (x1 - 1) / w) or box heights (top = -y0 / h, bottom = (y1 - 1) / h); <= 0
is inside. A frame's raw band: 3 red when a side passes clip_off_* (left / right 0.25, top 0.40, bottom 0.50); else 2 yellow
when a side passes the gaze cut-off clip_gaze_* (0.06, 0.25, 0.35) or the box shrank (sqrt(w h) below clip_shrink_ratio x
the held size of recent fully-inside frames, tested only with a side within clip_shrink_edge_box (0.10) of an edge as the
vision board's gate: a collapsed face mesh no longer shows its clip); else 1 gray when a side passes
clip_none_box (0.02); else 0 none. The band held (ClipBand.band) moves to a worse band after clip_worsen_frames (3)
consecutive face frames whose raw band is worse (to the least bad of them), and to a better band after clip_improve_s (1 s)
of face frames below it with every threshold lowered by clip_margin_box (0.03, not below 0: gray -> none needs every
overhang <= 0), to the worst band those frames still reach. Frames without a face or a usable box move nothing and break
both runs.

Aim watch (dashpal dms/aim_watch.py semantics, with the clip band): each counted frame is bad, good or neutral -
- a face frame with a usable box whose held band is gray or worse is bad (part 'frame', its band as level) while the speed
  allows observing (unknown, or at least observe_min_kmh); no head-pose gate and no need for the runtime to track the face:
  clipping is geometric, and a clipped face often has no head pose (the vision board withholds it past its cut-off);
- else the face out of view at speed (the runtime's face-lost condition while a live phone reports the car moving and the
  speed gate is open, once the engine is ready: Adapter.face_out_moving) is bad with part 'no_face' (level 3, red);
- else, on observed frames (face in view, head near its resting pose, learning allowed: speed unknown or at least
  observe_min_kmh) the placement without its frame part below watch_bad_score is bad (part size / angle / roll, level 2,
  yellow), at watch_ok_score or more good, in between neutral.
Two leaky buckets of seconds: bad_s (fills on bad, drains on good and neutral, cap watch_raise_s) and good_s (fills on good,
drains on bad, cap watch_clear_s). state 0 undecided, 2 when bad_s reaches watch_raise_s (CAMERA_AIM, detail = the part
that limited most bad seconds), 1 when good_s reaches watch_clear_s. It changes only on those crossings.

Level (AimWatch.level, the engine's aim_level while state is 2, else 0): lvl_s[b] holds the bad seconds in bad_s whose level
was b or worse (b = 1 gray, 2 yellow, 3 red). They fill with bad_s, and when bad_s drains or is held at its cap every one is
scaled by the same factor, so lvl_s[1] = bad_s and the shares describe the bad time the bucket holds now (O(1) memory). The
level is the highest b with lvl_s[b] >= level_share x lvl_s[1]; it is set at the raise and follows every bad, good or
neutral frame while the flag stays raised (held while bad_s is empty), with level_margin of hysteresis: up to a higher b
only at level_share + level_margin, the current level held down to level_share - level_margin.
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


def placement(c: dict, lm_box, img_w, img_h, iod_px, yaw, pitch, roll, frame=True):
    """(place, limit) from the FRAME's AIM inputs: lm_box (x0, y0, x1, y1) normalised to the frame, iod_px, head yaw / pitch /
    roll (deg, against the camera). (nan, -1) when anything needed is missing. frame=False leaves the frame part out (the aim
    watch: the clip band judges the face's position), so limit is 1, 2 or 3."""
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
    limit = 0 if frame else 1
    for i in range(limit + 1, 4):
        if parts[i] < parts[limit]:
            limit = i
    return parts[limit], limit


def overhang(lm_box):
    """(left, right, top, bottom) overhang of the landmark box in box widths / heights (<= 0 inside), or None when the box is
    not usable (not finite, or no width or height)."""
    if lm_box is None:
        return None
    x0, y0, x1, y1 = (float(v) for v in lm_box)
    w, h = x1 - x0, y1 - y0
    if not (math.isfinite(w) and math.isfinite(h) and w > 0.0 and h > 0.0):
        return None
    return (-x0 / w, (x1 - 1.0) / w, -y0 / h, (y1 - 1.0) / h)


def raw_band(c: dict, o, shrunk, margin=0.0):
    """The band one frame's overhangs o reach, every threshold lowered by margin (not below 0)."""
    def past(lr, top, bottom):
        lr, top, bottom = max(lr - margin, 0.0), max(top - margin, 0.0), max(bottom - margin, 0.0)
        return o[0] > lr or o[1] > lr or o[2] > top or o[3] > bottom
    if past(c["clip_off_side_box"], c["clip_off_top_box"], c["clip_off_bottom_box"]):
        return 3
    if shrunk or past(c["clip_gaze_side_box"], c["clip_gaze_top_box"], c["clip_gaze_bottom_box"]):
        return 2
    n = c["clip_none_box"]
    if past(n, n, n):
        return 1
    return 0


class ClipBand:
    """The face-clipping band with its hysteresis and the held box size (module text)."""

    def __init__(self, cfg: dict):
        self.cfg = dict(cfg)
        self.reset()

    def reset(self):
        self.band = 0
        self.worse_n = 0
        self.worse_min = 0
        self.better_t = math.nan
        self.better_max = 0
        self.size_ref = math.nan
        self.size_t = math.nan
        self.raw = -1                 # this frame's raw band (-1: no usable box)

    def step(self, t, lm_box):
        """One frame; lm_box None for a frame without a face. Returns the held band, -1 when this frame has no usable box
        (the held band is kept)."""
        c = self.cfg
        o = overhang(lm_box)
        if o is None:
            self.worse_n = 0
            self.better_t = math.nan
            self.raw = -1
            return -1
        x0, y0, x1, y1 = (float(v) for v in lm_box)
        size = math.sqrt((x1 - x0) * (y1 - y0))
        held = math.isfinite(self.size_ref) and t - self.size_t <= c["clip_shrink_hold_s"] + 1e-9
        near = max(o) > -c["clip_shrink_edge_box"]          # the shrink test only near an edge (as the vision board's gate)
        shrunk = held and near and size < c["clip_shrink_ratio"] * self.size_ref
        if not shrunk and o[0] <= 0.0 and o[1] <= 0.0 and o[2] <= 0.0 and o[3] <= 0.0:
            if held:
                a = 1.0 - math.exp(-(t - self.size_t) / c["clip_shrink_tau_s"])
                self.size_ref = self.size_ref + a * (size - self.size_ref)
            else:
                self.size_ref = size
            self.size_t = t
        e = raw_band(c, o, shrunk)
        self.raw = e
        if e > self.band:
            self.worse_min = e if self.worse_n == 0 else min(self.worse_min, e)
            self.worse_n += 1
            self.better_t = math.nan
            if self.worse_n >= c["clip_worsen_frames"]:
                self.band = self.worse_min
                self.worse_n = 0
            return self.band
        self.worse_n = 0
        s = raw_band(c, o, shrunk, c["clip_margin_box"])
        if s < self.band:
            if not math.isfinite(self.better_t):
                self.better_t = t
                self.better_max = s
            elif s > self.better_max:
                self.better_max = s
            if t - self.better_t >= c["clip_improve_s"] - 1e-9:
                self.band = self.better_max
                self.better_t = math.nan
        else:
            self.better_t = math.nan
        return self.band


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
        self.lvl_s = [0.0] * 4        # [unused, gray or worse, yellow or worse, red]
        self.level = 0

    def _level(self, share: float, m: float) -> int:
        """The highest b with lvl_s[b] >= share x bad seconds; past the first, up only at share + m, and the current
        level held down to share - m."""
        tot, cur = self.lvl_s[1], self.level
        if cur == 0:
            return 3 if self.lvl_s[3] >= share * tot else 2 if self.lvl_s[2] >= share * tot else 1
        for b in (3, 2):
            if b > cur and self.lvl_s[b] >= (share + m) * tot:
                return b
        if self.lvl_s[cur] >= (share - m) * tot:
            return cur
        for b in (2, 1):
            if b < cur and self.lvl_s[b] >= share * tot:
                return b
        return 1

    def _drain(self, dt):
        if self.bad_s > 0.0:
            nb = max(0.0, self.bad_s - dt)
            f = nb / self.bad_s
            for b in range(1, 4):
                self.lvl_s[b] = self.lvl_s[b] * f
            self.bad_s = nb

    def step(self, t, dt, observed, place, limit, no_face_moving, clip_band=-1, clip_observed=False):
        """Returns ('CAMERA_AIM', t_start, bad_s, part) on the raise crossing, else None. place / limit: the placement without
        its frame part; clip_band: the held clip band of a face frame with a usable box (-1 none); clip_observed: the speed
        allows observing (module text)."""
        a = self.cfg
        if clip_observed and clip_band >= 1:
            kind, part, lvl = 2, 0, int(clip_band)
        elif no_face_moving:
            kind, part, lvl = 2, NO_FACE, 3
        elif observed and math.isfinite(place):
            kind = 2 if place < a["watch_bad_score"] else 1 if place >= a["watch_ok_score"] else 0
            part = int(limit) if 0 <= limit < NO_FACE else 0
            lvl = 2
        else:
            return None
        if kind == 2:
            if self.bad_s == 0.0:
                self.since = t
                self.part_s = [0.0] * len(PARTS)
                self.lvl_s = [0.0] * 4
            cap = a["watch_raise_s"]
            b = self.bad_s + dt
            if b <= cap:
                f, add = 1.0, dt
            else:
                keep = max(0.0, cap - dt)
                f = keep / self.bad_s if self.bad_s > 0.0 else 0.0
                add = cap - keep
                b = cap
            for k in range(1, 4):
                self.lvl_s[k] = self.lvl_s[k] * f + (add if k <= lvl else 0.0)
            self.bad_s = b
            self.good_s = max(0.0, self.good_s - dt)
            self.part_s[part] += dt
        elif kind == 1:
            self.good_s = min(a["watch_clear_s"], self.good_s + dt)
            self._drain(dt)
        else:
            self._drain(dt)
        r = None
        if self.state != 2 and self.bad_s >= a["watch_raise_s"]:
            self.state = 2
            best = 0
            for i in range(1, len(PARTS)):
                if self.part_s[i] > self.part_s[best]:
                    best = i
            r = ("CAMERA_AIM", self.since, self.bad_s, PARTS[best])
        elif self.state != 1 and self.good_s >= a["watch_clear_s"]:
            self.state = 1
        if self.state == 2:
            if self.lvl_s[1] > 0.0:
                self.level = self._level(a["level_share"], a["level_margin"])
        else:
            self.level = 0
        return r
