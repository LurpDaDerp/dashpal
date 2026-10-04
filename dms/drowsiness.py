"""Drowsiness rules (spec "Drowsiness detection rules").

Eye closure: openness = (EAR - closed EAR) / (open EAR - closed EAR) per eye, 1 = the driver's
normal open eye, 0 = closed.  (The spec writes openness as EAR / open EAR, which assumes the EAR
of a closed eye is 0; MediaPipe's lid contour never meets - a closed eye reads ~0.35 x the open
EAR - so the closed level is subtracted: a prior share of the open EAR, replaced by the median
minimum of the driver's own blinks once enough were seen at >= 15 fps.)  The open EAR is the
90th percentile of on-road frontal EAR from the calibration.  Closed below 0.3 in both eyes (or
in the eye nearer the camera once the head is turned past 25 deg), open again above 0.45.
Looking down lowers the lids (the upper lid follows the eye), so a low-lid episode is classified
over its 0.5-s onset: with look-down evidence (the engine's: lower lid dropped, head or last open
gaze down) on most of its frames it is a LOOK DOWN (``lowered``: no closure, no blink, no PERCLOS;
the distraction rules take it), else a CLOSURE - which stays one if the head drops afterwards
(nodding off).  An eye-closure probability input, when present, decides instead (the EAR must
agree the lids are down; looking down needs openness < 0.15 and 1.5 s).  Closure alerts need the
driver's open-eye baseline.  Closure rules pause (the episode is dropped) while the quality is not
TRACKING.  At a low frame rate a closure needs three consecutive closed frames.

F1 MICROSLEEP >= 1 s (at >= 20 km/h), F2 SLEEP >= 3 s, F3 UNRESPONSIVE >= 6 s (the no-return
half of F3 is the alert manager's), F4 two F1 in 10 min -> REPEAT_MICROSLEEP (fatigue forced
Severe).  A head nod with the eyes closed >= 0.5 s is a microsleep too (spec: nod + closure =
alert).  Blinks, PERCLOS (P80, 60 s), yawns and nods feed the fatigue score.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .alerts import Event, EventType
from .config import DmsConfig
from .context import ContextState
from .windows import CAP_BLINKS, CAP_EVENTS_LIST, CAP_PITCH, CAP_SHORT, BucketWindow, capped_append, prune_before

TRACKING, HEAD_ONLY, LOST = "TRACKING", "HEAD_ONLY", "LOST"
NOD_SPEED_BASE_S = 0.1


@dataclass
class EyeView:
    t: float
    dt: float
    quality: str
    ear_r: float
    ear_l: float
    eye_w_r: float
    eye_w_l: float
    vis_r: float
    vis_l: float
    head_yaw: float              # camera frame
    ear_open: float              # driver baseline (NaN: prior)
    look_down: bool              # look-down evidence on this frame (head / last open gaze / lower lid)
    period: float                # typical frame period
    gap_reset: bool = False
    closed_p: float = math.nan   # eye-closure probability (eye model head), NaN = absent
    baseline: bool = True        # the driver's open-eye baseline is established (closure alerts may fire)


# low-lid episode kinds
EP_NONE, EP_PENDING, EP_CLOSED, EP_LOWERED = 0, 1, 2, 3


@dataclass
class EyeState:
    readable: bool = False
    openness: float = math.nan
    closed: bool = False
    closure_s: float = 0.0       # raw duration of the running closure
    counted_s: float = 0.0       # the same once it counts (low-rate frame guard)
    look_down: bool = False
    lowered: bool = False        # lids lowered because the eyes look down (not a closure)


@dataclass
class DrowsinessState:
    perclos: float = math.nan
    blink_rate_pm: float = 0.0
    blink_mean_s: float = math.nan
    yawns_15min: float = 0.0
    nods_10min: int = 0
    yawn_active: bool = False
    mouth_ratio: float = math.nan


class Drowsiness:
    def __init__(self, cfg: DmsConfig) -> None:
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        d = self.cfg.drowsiness
        self.eye = EyeState()
        self.state = DrowsinessState()
        self.closed_frac = d.closed_ear_prior
        self.closed_mins: list[float] = []
        self.last_p = math.nan
        self._reset_episode()
        self.blinks: list[tuple[float, float]] = []          # (t_end, duration)
        self.new_blinks: list[tuple[float, float]] = []
        self.microsleeps: list[float] = []
        self.last_microsleep_t = -1e9
        self.last_repeat_t = -1e9
        self.perclos = BucketWindow(int(round(d.perclos_window_s)), 1.0)
        self.yawns: list[tuple[float, float]] = []
        self.nods: list[float] = []
        self.new_yawn = 0.0
        self.new_nod = False
        self._reset_yawn()
        self.half_s = 0.0
        self.half_done = False
        self.pitch_hist: list[tuple[float, float]] = []
        self.nod_t = math.nan
        self.nod_depth = 0.0
        self.nod_low = 0.0
        self.nod_closure = 0.0

    def _reset_episode(self) -> None:
        self.eye.closed = False
        self.eye.lowered = False
        self.eye.closure_s = 0.0
        self.eye.counted_s = 0.0
        self.closed_frames = 0
        self.ep_look_down = False
        self.ep_min_ratio = math.inf
        self.ep_start = 0.0
        self.deep_frames = 0
        self.fired = [False, False, False]
        self.ep_kind = EP_NONE
        self.ep_t0 = 0.0             # episode onset (first low-lid frame)
        self.ep_frames = 0           # frames of the onset window ...
        self.ep_ld_frames = 0        # ... with look-down evidence
        self.ep_ld_last = 0.0        # last look-down evidence inside the episode

    def _reset_yawn(self) -> None:
        self.y_phase = 0
        self.y_open_t = 0.0
        self.y_high_first = math.nan
        self.y_high_last = math.nan
        self.y_run = 0.0
        self.y_best = 0.0
        self.y_smile = False
        self.y_rev = 0
        self.y_dir = 0
        self.y_ext = 0.0

    # ------------------------------------------------------------------ eyes (before the gaze pipeline)
    def _openness(self, ear: float, open_b: float) -> float:
        closed_b = self.closed_frac * open_b
        o = (ear - closed_b) / (open_b - closed_b)
        return min(1.5, max(0.0, o))

    def eyes(self, v: EyeView, ctx: ContextState) -> tuple[list[Event], EyeState]:
        d = self.cfg.drowsiness
        e = self.eye
        events: list[Event] = []
        open_b = v.ear_open if math.isfinite(v.ear_open) and v.ear_open > 0.05 else d.ear_open_prior
        q = self.cfg.quality
        rr = math.isfinite(v.ear_r) and v.vis_r >= q.min_eye_visibility
        rl = math.isfinite(v.ear_l) and v.vis_l >= q.min_eye_visibility
        combined = math.nan
        raw = math.nan
        if math.isfinite(v.head_yaw) and abs(v.head_yaw) > d.near_eye_yaw_deg:
            right_near = v.eye_w_r >= v.eye_w_l
            if right_near and rr:
                combined, raw = self._openness(v.ear_r, open_b), v.ear_r
            elif not right_near and rl:
                combined, raw = self._openness(v.ear_l, open_b), v.ear_l
        elif rr and rl:
            o_r, o_l = self._openness(v.ear_r, open_b), self._openness(v.ear_l, open_b)
            combined, raw = (o_r, v.ear_r) if o_r >= o_l else (o_l, v.ear_l)
        elif rr:
            combined, raw = self._openness(v.ear_r, open_b), v.ear_r
        elif rl:
            combined, raw = self._openness(v.ear_l, open_b), v.ear_l
        e.readable = math.isfinite(combined)
        e.openness = combined
        e.look_down = v.look_down
        self.last_p = v.closed_p
        if v.quality != TRACKING or not e.readable or v.gap_reset:
            self._reset_episode()
            return events, e
        if math.isfinite(v.closed_p):
            self._eyes_prob(v, combined, raw, open_b)
        else:
            self._eyes_ear(v, combined, raw, open_b)
        # a closure counts once it is confirmed (not while its onset may still turn out to be a look down)
        e.counted_s = (e.closure_s if (e.closed and self.ep_kind == EP_CLOSED and self.closed_frames >= self._need_frames(v.period))
                       else 0.0)
        if e.closed and e.counted_s > 0.0 and v.baseline and self.deep_frames >= d.deep_share * self.closed_frames:
            f1 = max(d.microsleep_s, d.look_down_min_s) if self.ep_look_down else d.microsleep_s
            if not self.fired[0] and e.counted_s >= f1:
                self.fired[0] = True
                events.extend(self._microsleep(v.t, self.ep_start, e.counted_s, "", ctx))
            if not self.fired[1] and e.counted_s >= d.sleep_s:
                self.fired[1] = True
                events.append(Event(EventType.SLEEP, v.t, self.ep_start, value=e.counted_s, audible=ctx.critical_ok))
            if not self.fired[2] and e.counted_s >= d.unresponsive_s:
                self.fired[2] = True
                events.append(Event(EventType.UNRESPONSIVE, v.t, self.ep_start, value=e.counted_s, detail="eyes_closed",
                                    audible=ctx.critical_ok, clip=True))
        return events, e

    # --- episode bookkeeping shared by both paths
    def _start(self, v: EyeView, raw: float, open_b: float, kind: int, deep: bool) -> None:
        e = self.eye
        e.closed = True
        e.lowered = False
        e.closure_s = v.dt
        self.closed_frames = 1
        self.deep_frames = 1 if deep else 0
        self.ep_look_down = v.look_down
        self.ep_min_ratio = raw / open_b
        self.fired = [False, False, False]
        self.ep_start = v.t - v.dt
        self.ep_kind = kind
        self.ep_t0 = v.t
        self.ep_frames = 1
        self.ep_ld_frames = 1 if v.look_down else 0
        self.ep_ld_last = v.t if v.look_down else -1e9

    def _continue(self, v: EyeView, raw: float, open_b: float, deep: bool) -> None:
        e = self.eye
        e.closure_s += v.dt
        self.closed_frames += 1
        if deep:
            self.deep_frames += 1
        r = raw / open_b
        if r < self.ep_min_ratio:
            self.ep_min_ratio = r

    def _end(self, v: EyeView) -> None:
        d = self.cfg.drowsiness
        dur = self.eye.closure_s
        if self.ep_kind != EP_LOWERED and dur >= d.min_blink_s and self.closed_frames >= self._need_frames(v.period):
            capped_append(self.blinks, (v.t, dur), CAP_BLINKS)
            capped_append(self.new_blinks, (v.t, dur), CAP_SHORT)
            fps_ok = v.period > 0.0 and 1.0 / v.period >= self.cfg.timing.blink_stats_min_fps
            if fps_ok and dur < d.microsleep_s and not self.ep_look_down and self.ep_ld_frames == 0:
                self.closed_mins.append(self.ep_min_ratio)
                if len(self.closed_mins) > 20:
                    del self.closed_mins[0]
                if len(self.closed_mins) >= d.closed_learn_count:
                    srt = sorted(self.closed_mins)
                    m = len(srt)
                    med = srt[m // 2] if m % 2 else 0.5 * (srt[m // 2 - 1] + srt[m // 2])
                    self.closed_frac = min(d.closed_ear_max, max(d.closed_ear_min, med))
        self._reset_episode()

    def _eyes_prob(self, v: EyeView, combined: float, raw: float, open_b: float) -> None:
        """An eye-closure probability is present: it separates a closure from lids lowered by a
        downward look.  The EAR must agree that the lids are down (a model glitch on an open eye
        cannot start a closure); while looking down the stricter openness / duration apply."""

        d = self.cfg.drowsiness
        e = self.eye
        p = v.closed_p
        if self.ep_kind != EP_CLOSED:
            enter = d.look_down_openness if v.look_down else d.prob_max_openness
            if p >= (d.look_down_prob if v.look_down else d.closed_prob) and combined < enter:
                self._start(v, raw, open_b, EP_CLOSED, p >= d.deep_prob)
            else:
                e.lowered = v.look_down and combined < d.closed_openness
            return
        leave = d.look_down_open_openness if self.ep_look_down else max(d.open_openness, d.prob_max_openness)
        if p < (d.look_down_open_prob if self.ep_look_down else d.open_prob) or combined > leave:
            self._end(v)
            e.lowered = v.look_down and combined < d.closed_openness
            return
        self._continue(v, raw, open_b, p >= d.deep_prob)
        self.ep_look_down = self.ep_look_down or v.look_down

    def _eyes_ear(self, v: EyeView, combined: float, raw: float, open_b: float) -> None:
        """Openness alone: a low-lid episode is classified over its onset window - lids that drop
        with look-down evidence (head / gaze down, lower lid dropped) are a look down, lids that
        close first are a closure, even if the head drops afterwards (nodding off)."""

        d = self.cfg.drowsiness
        e = self.eye
        deep = combined < d.perclos_openness
        if self.ep_kind == EP_NONE:
            if combined < d.closed_openness:
                self._start(v, raw, open_b, EP_PENDING, deep)
            return
        if combined > d.open_openness:
            self._end(v)
            return
        if v.look_down:
            self.ep_ld_last = v.t
        if self.ep_kind == EP_PENDING:
            self.ep_frames += 1
            if v.look_down:
                self.ep_ld_frames += 1
            self._continue(v, raw, open_b, deep)
            if v.t - self.ep_t0 >= d.look_down_onset_s and self.ep_frames >= 2:
                if self.ep_ld_frames >= d.look_down_share * self.ep_frames:
                    self.ep_kind = EP_LOWERED
                    e.closed = False
                    e.lowered = True
                    e.closure_s = 0.0
                    self.closed_frames = 0
                    self.deep_frames = 0
                else:
                    self.ep_kind = EP_CLOSED
                    self.ep_look_down = False
        elif self.ep_kind == EP_CLOSED:
            self._continue(v, raw, open_b, deep)
        elif v.t - self.ep_ld_last >= d.look_down_onset_s:
            # the lids stayed low after the look-down evidence ended (head back up, lower lid up):
            # from then on it is a closure
            self.ep_kind = EP_CLOSED
            e.closed = True
            e.lowered = False
            self.ep_start = self.ep_ld_last
            e.closure_s = v.t - self.ep_ld_last
            self.closed_frames = 1
            self.deep_frames = 1 if deep else 0
            self.fired = [False, False, False]
            self.ep_look_down = False
            self.ep_min_ratio = raw / open_b

    def _need_frames(self, period: float) -> int:
        t = self.cfg.timing
        return t.low_rate_min_closed_frames if period > t.low_rate_period_s else 1

    def _microsleep(self, t: float, t_start: float, dur: float, detail: str, ctx: ContextState) -> list[Event]:
        d = self.cfg.drowsiness
        out = [Event(EventType.MICROSLEEP, t, t_start, value=dur, detail=detail, audible=ctx.alert_ok, clip=True)]
        self.last_microsleep_t = t
        capped_append(self.microsleeps, t, CAP_SHORT)
        prune_before(self.microsleeps, t - d.repeat_window_s)
        if len(self.microsleeps) >= d.repeat_count:
            self.last_repeat_t = t
            out.append(Event(EventType.REPEAT_MICROSLEEP, t, self.microsleeps[0], value=float(len(self.microsleeps))))
            self.microsleeps = []
        return out

    # ------------------------------------------------------------------ the rest (after the gaze pipeline)
    def rules(self, t: float, dt: float, quality: str, mar: float, mouth_w: float, mar_neutral: float,
              mouth_w_neutral: float, head_pitch_rel: float, period: float, gap_reset: bool,
              ctx: ContextState) -> tuple[list[Event], DrowsinessState]:
        d = self.cfg.drowsiness
        s = self.state
        e = self.eye
        events: list[Event] = []
        self.new_yawn = 0.0
        self.new_nod = False
        tracking = quality == TRACKING
        fps = 1.0 / period if period > 0.0 else 0.0

        # PERCLOS (P80) over valid, not-looking-down tracked time (an eye-closure probability, when
        # present, must agree that the eye is closed)
        if tracking and e.readable and not e.look_down and not e.lowered:
            shut = (e.openness < d.perclos_openness and e.closed and e.closure_s >= d.perclos_min_s
                    and not (math.isfinite(self.last_p) and self.last_p < d.closed_prob))
            self.perclos.add(t, dt if shut else 0.0, dt)
        closed_s, valid_s = self.perclos.sums(t)
        s.perclos = closed_s / valid_s if (valid_s >= 0.5 * d.perclos_window_s and fps >= d.perclos_min_fps) else math.nan

        # yawn
        neutral = mar_neutral if math.isfinite(mar_neutral) else d.yawn_neutral_prior
        ratio = mar / max(neutral, d.yawn_neutral_floor) if math.isfinite(mar) else math.nan
        s.mouth_ratio = ratio
        wr = mouth_w / mouth_w_neutral if math.isfinite(mouth_w) and math.isfinite(mouth_w_neutral) and mouth_w_neutral > 0 else math.nan
        if not tracking or not math.isfinite(ratio) or gap_reset:
            self._reset_yawn()
        else:
            events.extend(self._yawn(t, dt, ratio, wr, fps))
        s.yawn_active = self.y_phase > 0

        # covered yawn (hand over the mouth): head tilted back + squinting, mouth not reading open
        if (tracking and math.isfinite(head_pitch_rel) and head_pitch_rel >= d.half_yawn_pitch_deg and e.readable
                and d.half_yawn_openness_lo <= e.openness <= d.half_yawn_openness_hi
                and (not math.isfinite(ratio) or ratio < d.yawn_ratio)):
            self.half_s += dt
            if self.half_s >= d.half_yawn_hold_s and not self.half_done:
                self.half_done = True
                events.append(self._yawn_event(t, t - self.half_s, 0.5, "covered"))
        else:
            self.half_s = 0.0
            self.half_done = False

        # head nod
        if tracking and math.isfinite(head_pitch_rel):
            capped_append(self.pitch_hist, (t, head_pitch_rel), CAP_PITCH)
            prune_before(self.pitch_hist, t - max(d.nod_drop_s, 2.0 * NOD_SPEED_BASE_S), key=lambda x: x[0])
            if math.isfinite(self.nod_t):
                self.nod_closure = max(self.nod_closure, e.counted_s)
                if head_pitch_rel < self.nod_low:
                    self.nod_low = head_pitch_rel
                # upward speed over >= 0.1 s (frame-to-frame differences at 30-100 fps are landmark noise)
                speed = 0.0
                for pt, pp in reversed(self.pitch_hist):
                    if t - pt >= NOD_SPEED_BASE_S:
                        speed = (head_pitch_rel - pp) / (t - pt)
                        break
                if speed >= d.nod_recover_dps and head_pitch_rel - self.nod_low >= 0.5 * self.nod_depth:
                    capped_append(self.nods, t, CAP_EVENTS_LIST)
                    self.new_nod = True
                    events.append(Event(EventType.HEAD_NOD, t, self.nod_t, value=self.nod_depth))
                    # (once: not when the closure itself already raised a microsleep during the nod)
                    if self.nod_closure >= d.nod_closure_s and not self.fired[0] and self.last_microsleep_t < self.nod_t:
                        self.fired[0] = True
                        events.extend(self._microsleep(t, self.nod_t, self.nod_closure, "nod", ctx))
                    self.nod_t = math.nan
                elif t - self.nod_t > d.nod_recover_s:
                    self.nod_t = math.nan
            if not math.isfinite(self.nod_t) and head_pitch_rel <= -d.nod_drop_deg and e.readable and e.openness < d.nod_openness:
                top = -1e9
                for pt, p in self.pitch_hist:
                    if pt >= t - d.nod_drop_s and p > top:
                        top = p
                if top - head_pitch_rel >= d.nod_drop_deg:
                    self.nod_t = t
                    self.nod_low = head_pitch_rel
                    self.nod_depth = top - head_pitch_rel
                    self.nod_closure = e.counted_s
        else:
            self.pitch_hist = []
            self.nod_t = math.nan

        # statistics
        prune_before(self.blinks, t - 300.0, key=lambda x: x[0])
        prune_before(self.yawns, t - self.cfg.fatigue.yawn_window_s, key=lambda x: x[0])
        prune_before(self.nods, t - self.cfg.fatigue.nod_window_s)
        n60 = 0
        for bt, _ in self.blinks:
            if bt >= t - 60.0:
                n60 += 1
        s.blink_rate_pm = float(n60)
        total = 0.0
        for _, bd in self.blinks:
            total += bd
        s.blink_mean_s = total / len(self.blinks) if self.blinks else math.nan
        yw = 0.0
        for _, w in self.yawns:
            yw += w
        s.yawns_15min = yw
        s.nods_10min = len(self.nods)
        return events, s

    def _yawn_event(self, t: float, t_start: float, weight: float, detail: str) -> Event:
        capped_append(self.yawns, (t, weight), CAP_EVENTS_LIST)
        self.new_yawn += weight
        return Event(EventType.YAWN, t, t_start, value=weight, detail=detail)

    def _yawn(self, t: float, dt: float, r: float, wr: float, fps: float) -> list[Event]:
        d = self.cfg.drowsiness
        out: list[Event] = []
        if self.y_phase == 0:
            if r >= d.yawn_slow_ratio:
                self._reset_yawn()
                self.y_phase = 1
                self.y_open_t = t - dt
                self.y_dir = 1
                self.y_ext = r
            else:
                return out
        # speech: count reversals of the mouth opening with a swing >= speech_swing
        if self.y_dir > 0:
            if r > self.y_ext:
                self.y_ext = r
            elif self.y_ext - r >= d.speech_swing:
                self.y_rev += 1
                self.y_dir, self.y_ext = -1, r
        else:
            if r < self.y_ext:
                self.y_ext = r
            elif r - self.y_ext >= d.speech_swing:
                self.y_rev += 1
                self.y_dir, self.y_ext = 1, r
        if self.y_phase == 1 and math.isfinite(wr) and wr >= d.smile_width_ratio:
            self.y_smile = True
        if r >= d.yawn_ratio:
            if not math.isfinite(self.y_high_first):
                self.y_high_first = t - dt
            self.y_phase = 2
            self.y_run += dt
            if self.y_run > self.y_best:
                self.y_best = self.y_run
            self.y_high_last = t
        else:
            self.y_run = 0.0
        if r < d.yawn_slow_ratio:
            if math.isfinite(self.y_high_first):
                length = t - self.y_open_t
                slow_ok = True
                if fps >= d.yawn_slow_min_fps:
                    slow_ok = (self.y_high_first - self.y_open_t >= d.yawn_slow_s) and (t - self.y_high_last >= d.yawn_slow_s)
                speech = fps >= d.speech_min_fps and length > 0.0 and self.y_rev / length >= d.speech_rate_hz
                if (self.y_best >= d.yawn_hold_s and self.y_high_last - self.y_high_first <= d.yawn_max_s
                        and slow_ok and not speech and not self.y_smile):
                    out.append(self._yawn_event(t, self.y_open_t, 1.0, ""))
            self._reset_yawn()
        return out
