"""The aim watch: is the camera still placed to see the driver? (spec "Calibration", "Re-aim").

Every engine step it looks at the camera's placement score of the frame (FrameInput.aim_place: the setup's aim score
without its light part, dms/aim.py aim_placement) while the driver faces the road - the face in view, not another face,
learning allowed (calib_ok, or any speed without a speed source) and the head within aim.watch_head_deg of the resting
head pose when one is known.  A frame below aim.watch_bad_score is bad, one at aim.watch_ok_score or more good, one in
between neutral.  The face out of view at speed (the engine's armed no-face state while the no-face alert may sound)
is bad too, on a frame whose placement was measured (aim_limit -1, no face): a camera aimed away never sees the face.
A recording from before the placement existed reads aim_place and aim_limit NaN on every frame, so the watch counts
nothing in it and its events stay as they were.  Any other frame is not observed and changes nothing.

Two leaky buckets of seconds: bad_s fills on bad frames and drains on good and neutral ones (0..watch_raise_s); good_s
fills on good frames and drains on bad ones (0..watch_clear_s).  ``state`` is 0 until one of them is full, then 2 (the
camera needs re-aiming) when bad_s reaches watch_raise_s - CAMERA_AIM, a tier-1 advisory, its detail the part that
limited the most bad seconds (frame, size, angle, roll or no_face) - and 1 (placed well enough) when good_s reaches
watch_clear_s.  It changes only on those crossings.  The firmware keeps the camera's flag across power cycles and
reports it to the phone (STATUS bit 7); the engine restarts the watch at every trip, driver change and
recalibration.  The C twin is dms_core_aimwatch.c.
"""

from __future__ import annotations

import math

from .alerts import Event, EventType
from .config import DmsConfig

PARTS = ("frame", "size", "angle", "roll", "no_face")
NO_FACE = 4


class AimWatch:
    def __init__(self, cfg: DmsConfig) -> None:
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self.bad_s = 0.0
        self.good_s = 0.0
        self.state = 0
        self.since = math.nan               # when bad_s last rose from 0 (the event's t_start)
        self.part_s = [0.0] * len(PARTS)    # bad seconds by limiting part since then

    def step(self, t: float, dt: float, observed: bool, place: float, limit: float, no_face_moving: bool) -> Event | None:
        a = self.cfg.aim
        if no_face_moving and math.isfinite(limit):     # NaN: a recording without the placement
            kind, part = 2, NO_FACE
        elif observed and math.isfinite(place):
            kind = 2 if place < a.watch_bad_score else 1 if place >= a.watch_ok_score else 0
            part = int(limit) if math.isfinite(limit) and 0 <= limit < NO_FACE else 0
        else:
            return None
        if kind == 2:                       # bad
            if self.bad_s == 0.0:
                self.since = t
                self.part_s = [0.0] * len(PARTS)
            self.bad_s = min(a.watch_raise_s, self.bad_s + dt)
            self.good_s = max(0.0, self.good_s - dt)
            self.part_s[part] += dt
        elif kind == 1:                     # good
            self.good_s = min(a.watch_clear_s, self.good_s + dt)
            self.bad_s = max(0.0, self.bad_s - dt)
        else:                               # neutral
            self.bad_s = max(0.0, self.bad_s - dt)
        if self.state != 2 and self.bad_s >= a.watch_raise_s:
            self.state = 2
            best = 0
            for i in range(1, len(PARTS)):
                if self.part_s[i] > self.part_s[best]:
                    best = i
            return Event(EventType.CAMERA_AIM, t, self.since, value=self.bad_s, detail=PARTS[best], audible=True)
        if self.state != 1 and self.good_s >= a.watch_clear_s:
            self.state = 1
        return None
