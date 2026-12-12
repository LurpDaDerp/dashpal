"""Synthetic driver streams for the dms engine tests: FRAME records built from a script of what the driver does.

The camera faces the driver; the driver's attentive gaze direction is `centre` (camera frame, pointing away from the face,
roughly towards the camera for a dash mount). A segment says, for a stretch of seconds, where the gaze and the head point
(deviation yaw / pitch in degrees from the centre, yaw + = the driver's left, pitch + = up, in the model's output degrees),
whether the eyes are closed, and whether the face is found; optionally the landmark box (a clipped face) and FRAME bits the
vision board leaves clear (a gaze-gated frame: bit 10 set, gaze, eye and lid bits clear). Lids are EAR values: open 0.30, closed 0.08; a 0.2 s blink every
blink_every_s seconds while the eyes are open. Gaze noise is a fixed pseudo-random sequence (seeded).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from dms import geometry as G
from dms.frame import (F_EYE_OK_L, F_EYE_OK_R, F_FACE, F_GAZE, F_GAZE_RAN, F_HEAD_PITCH, F_HEAD_R, F_LID, F_R_DROWSY, Context, Frame)

EAR_OPEN, EAR_CLOSED = 0.30, 0.08


@dataclass
class Seg:
    dur_s: float
    yaw: float = 0.0            # gaze deviation (model degrees)
    pitch: float = 0.0
    head_yaw: float = 0.0       # head deviation (head degrees)
    head_pitch: float = 0.0
    closed: bool = False
    face: bool = True
    eyes_ok: tuple = (True, True)
    mar: float = 0.2
    speed_kmh: float = math.nan
    phone_live: float = math.nan
    blinks: bool = True
    lm_box: tuple | None = None     # landmark box x0, y0, x1, y1 (normalised); None = the centred default
    gaze_ran: bool = False          # FRAME bit 10 (the gaze stage decided this frame)
    flags_off: int = 0              # FRAME bits left clear (e.g. the vision board's gaze gate past its cut-off)
    iod_px: float = 80.0


DEFAULT_BOX = (0.35, 0.25, 0.65, 0.75)


def clipped_box(side: str, o: float, box=DEFAULT_BOX):
    """The default box moved so that `side` ('left', 'right', 'top', 'bottom' or a corner 'top_left', ...) overhangs the frame
    by o box widths / heights (o <= 0: inside with a margin of -o)."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    for part in side.split("_"):
        if part == "left":
            x0 = -o * w
            x1 = x0 + w
        elif part == "right":
            x1 = 1.0 + o * w
            x0 = x1 - w
        elif part == "top":
            y0 = -o * h
            y1 = y0 + h
        elif part == "bottom":
            y1 = 1.0 + o * h
            y0 = y1 - h
        else:
            raise ValueError(side)
    return (x0, y0, x1, y1)


@dataclass
class Driver:
    centre: tuple = (0.0, 0.0, -1.0)
    centre_offset: tuple = (8.0, -6.0)     # mount: the attentive direction relative to looking into the camera
    ray: tuple = (0.12, 0.06, 1.0)
    fps: float = 15.0
    noise_deg: float = 0.8
    blink_every_s: float = 4.0
    seed: int = 1
    bump: np.ndarray | None = None          # camera rotation applied after bump_at_s
    bump_at_s: float = math.inf
    segs: list = field(default_factory=list)

    def frames(self, t0=0.0):
        rng = np.random.default_rng(self.seed)
        c0 = G.offset_dir(np.asarray(self.centre, float), *self.centre_offset)
        h0 = G.offset_dir(np.asarray(self.centre, float), *self.centre_offset)
        ray0 = G.unit(np.asarray(self.ray, float))
        out = []
        t = t0
        dtf = 1.0 / self.fps
        t_blink = 1.0
        for s in self.segs:
            n = int(round(s.dur_s * self.fps))
            for _ in range(n):
                t += dtf
                ctx = Context(speed_kmh=s.speed_kmh, phone_live=s.phone_live)
                if not s.face:
                    out.append((Frame.no_face(t), ctx))
                    continue
                ny, np_ = rng.normal(0, self.noise_deg, 2)
                g = G.offset_dir(c0, s.yaw + ny, s.pitch + np_)
                h = G.offset_dir(h0, s.head_yaw, s.head_pitch)
                R = G.q_of(h).T
                ray = ray0.copy()
                if t >= self.bump_at_s and self.bump is not None:
                    g, R, ray = self.bump @ g, self.bump @ R, self.bump @ ray
                closed = s.closed
                if s.blinks and not closed and t >= t_blink:
                    if t < t_blink + 0.2:
                        closed = True
                    else:
                        t_blink += self.blink_every_s
                ear = EAR_CLOSED if closed else EAR_OPEN
                fl = F_FACE | F_HEAD_R | F_LID | F_R_DROWSY | F_HEAD_PITCH
                if not closed:
                    fl |= F_GAZE
                fl |= (F_EYE_OK_R if s.eyes_ok[0] else 0) | (F_EYE_OK_L if s.eyes_ok[1] else 0)
                if s.gaze_ran:
                    fl |= F_GAZE_RAN
                fl &= ~s.flags_off
                hy, hp = G.deviation(G.q_of(np.asarray(self.centre, float)), R @ G.FWD)
                ypr = (hy, hp, 0.0) if fl & F_HEAD_R else (math.nan,) * 3
                fr = Frame(t=t, flags=fl, gaze=tuple(g), ray=tuple(ray), head_R=tuple(R.ravel()), lid=(ear, ear), resid=0.0, r_drowsy=ear,
                           head_pitch_deg=hp, iod_px=s.iod_px, head_ypr_deg=ypr, lm_box=s.lm_box or DEFAULT_BOX, mar=s.mar,
                           img_w=640, img_h=480)
                out.append((fr, ctx))
        return out


def run(engine, stream):
    outs = []
    for fr, ctx in stream:
        outs.append(engine.step(fr, ctx))
    return outs


def events(outs, typ=None):
    ev = [e for o in outs for e in o.events]
    return [e for e in ev if typ is None or e.type == typ]


def calibrated_driver(warm_s=40.0, **kw):
    """A driver who looks at the road for warm_s seconds first (calibration), then the given segments."""
    segs = kw.pop("segs", [])
    speed = kw.pop("speed_kmh", math.nan)
    phone = kw.pop("phone_live", math.nan)
    d = Driver(**kw)
    d.segs = [Seg(warm_s, speed_kmh=speed, phone_live=phone)] + segs
    return d
