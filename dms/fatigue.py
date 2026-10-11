"""Fatigue score (spec "Fatigue score").

Active after 10 minutes of driving at >= 20 km/h; those first 10 minutes set the driver's
baseline of every signal.  Every minute each signal gives a sub-score from 0 (at its baseline)
to 1 (clearly drowsy), ramping linearly; the score is 100 x the weighted sum, x1.15 on trips
longer than 2 h and x1.15 between 00:00 and 06:00 local time (capped at 100).  The three eye-closure
rows (PERCLOS, long blinks, blink duration) share one weight: a closure row that cannot be measured
gives its weight to the closure rows that can - below 15 fps the two blink-duration rows are dropped
and PERCLOS (measured down to 4 fps) carries the whole closure weight, so a driver whose eyes close
the same way scores the same at 5 and at 30 fps.  The weight of any other signal that cannot be
measured is spread over the rest.  Levels 40 / 60 / 80: an advisory once per 20 min, a
warning every 5 min, a warning every 2 min.  F1 holds the level at Drowsy or higher for 15 min;
F4 forces Severe for 15 min.  The weights and ramps are the spec's hand-set starting points.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .alerts import Event, EventType
from .config import DmsConfig
from .context import ContextState
from .windows import CAP_BLINKS, CAP_EVENTS_LIST, CAP_LEARN_PERCLOS, CAP_TIMELINE, SampleRing, capped_append, prune_before

LEVELS = ("ALERT", "EARLY", "DROWSY", "SEVERE")


def ramp(x: float, lo: float, hi: float) -> float:
    if not (math.isfinite(x) and math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
        return math.nan
    return min(1.0, max(0.0, (x - lo) / (hi - lo)))


@dataclass
class FatigueState:
    active: bool = False
    score: float = 0.0
    level: str = "ALERT"
    learn_progress: float = 0.0
    sub: dict = field(default_factory=dict)


class Fatigue:
    def __init__(self, cfg: DmsConfig) -> None:
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        f = self.cfg.fatigue
        self.state = FatigueState()
        self.blinks: list[tuple[float, float]] = []
        self.nods: list[float] = []
        self.yawns: list[tuple[float, float]] = []
        self.disp = SampleRing(int(f.dispersion_window_s / f.dispersion_sample_s) + 2, f.dispersion_sample_s)
        self.learning = True
        self.learn_perclos: list[float] = []
        self.learn_long = 0
        self.learn_bd_sum = 0.0
        self.learn_bd_n = 0
        self.learn_nods = 0
        self.learn_yawns = 0.0
        self.learn_n = 0
        self.learn_sx = self.learn_sy = self.learn_sxx = self.learn_syy = 0.0
        # until the personal baseline is learned the score runs against population priors
        self.base: dict[str, float] = {"perclos": f.prior_perclos, "long_blinks": f.prior_long_blinks_pm,
                                       "blink_s": f.prior_blink_s, "nods": f.prior_nods, "yawns": f.prior_yawns,
                                       "dispersion": math.nan}
        self.last_update_t = math.nan
        self.last_early_t = -1e9
        self.last_drowsy_t = -1e9
        self.last_severe_t = -1e9
        self.timeline: list[tuple[float, float, str]] = []

    def update(self, t: float, ctx: ContextState, perclos: float, new_blinks: list[tuple[float, float]], new_nod: bool,
               new_yawn: float, gaze_rel: tuple[float, float] | None, fps: float, last_microsleep_t: float,
               last_repeat_t: float, ready: bool = True) -> tuple[list[Event], FatigueState]:
        f = self.cfg.fatigue
        d = self.cfg.drowsiness
        s = self.state
        events: list[Event] = []
        driving = ctx.speed_kmh >= f.min_speed_kmh
        for b in new_blinks:
            capped_append(self.blinks, b, CAP_BLINKS)
            if self.learning and driving:
                if b[1] >= d.long_blink_s:
                    self.learn_long += 1
                self.learn_bd_sum += b[1]
                self.learn_bd_n += 1
        if new_nod:
            capped_append(self.nods, t, CAP_EVENTS_LIST)
            if self.learning and driving:
                self.learn_nods += 1
        if new_yawn > 0.0:
            capped_append(self.yawns, (t, new_yawn), CAP_EVENTS_LIST)
            if self.learning and driving:
                self.learn_yawns += new_yawn
        if gaze_rel is not None and driving:
            before = self.disp.last_t
            self.disp.push(t, gaze_rel[0], gaze_rel[1])
            if self.learning and self.disp.last_t != before:
                x, y = gaze_rel
                self.learn_n += 1
                self.learn_sx += x
                self.learn_sy += y
                self.learn_sxx += x * x
                self.learn_syy += y * y
        prune_before(self.blinks, t - max(f.long_blink_window_s, f.blink_duration_window_s), key=lambda x: x[0])
        prune_before(self.nods, t - f.nod_window_s)
        prune_before(self.yawns, t - f.yawn_window_s, key=lambda x: x[0])

        tick = not math.isfinite(self.last_update_t) or t - self.last_update_t >= f.update_s
        if tick:
            self.last_update_t = t
        s.learn_progress = min(1.0, ctx.drive_s / f.learn_s) if f.learn_s > 0 else 1.0
        if self.learning:
            if tick and driving and math.isfinite(perclos):
                capped_append(self.learn_perclos, perclos, CAP_LEARN_PERCLOS)
            if ctx.drive_s >= f.learn_s:
                self._finish_learning()
        score = s.score
        s.active = ready or not self.learning
        if s.active and tick:
            score = self._score(t, ctx, perclos, fps)
            s.score = score
            capped_append(self.timeline, (t, score, s.level), CAP_TIMELINE)

        level = 0
        if s.active:
            if score >= f.severe_score:
                level = 3
            elif score >= f.drowsy_score:
                level = 2
            elif score >= f.early_score:
                level = 1
        if t - last_repeat_t <= d.microsleep_hold_s:
            level = 3
        elif t - last_microsleep_t <= d.microsleep_hold_s:
            level = max(level, 2)
        name = LEVELS[level]
        if name != s.level:
            events.append(Event(EventType.FATIGUE_LEVEL, t, t, value=score, detail=name))
        entered = name != s.level
        s.level = name
        audible = ctx.alert_ok
        if level == 1 and t - self.last_early_t >= f.early_repeat_s:
            self.last_early_t = t
            events.append(Event(EventType.FATIGUE_EARLY, t, t, value=score, audible=audible))
        elif level == 2 and (entered or t - self.last_drowsy_t >= f.drowsy_repeat_s):
            self.last_drowsy_t = t
            events.append(Event(EventType.FATIGUE_DROWSY, t, t, value=score, audible=audible, clip=True))
        elif level == 3 and (entered or t - self.last_severe_t >= f.severe_repeat_s):
            self.last_severe_t = t
            events.append(Event(EventType.FATIGUE_SEVERE, t, t, value=score, audible=audible, clip=True))
        return events, s

    def _finish_learning(self) -> None:
        f = self.cfg.fatigue
        self.learning = False
        minutes = f.learn_s / 60.0
        pc = 0.0
        for x in self.learn_perclos:
            pc += x
        # the personal baseline, never above the most an alert driver shows (drowsy from the start is not normal)
        self.base["perclos"] = min(pc / len(self.learn_perclos) if self.learn_perclos else 0.0, f.base_max_perclos)
        self.base["long_blinks"] = min(self.learn_long / minutes, f.base_max_long_blinks_pm)
        self.base["blink_s"] = min(self.learn_bd_sum / self.learn_bd_n, f.base_max_blink_s) if self.learn_bd_n >= 3 else f.prior_blink_s
        self.base["nods"] = min(self.learn_nods * f.nod_window_s / f.learn_s, f.base_max_nods)
        self.base["yawns"] = min(self.learn_yawns * f.yawn_window_s / f.learn_s, f.base_max_yawns)
        if self.learn_n >= 20:
            n = float(self.learn_n)
            vx = self.learn_sxx / n - (self.learn_sx / n) ** 2
            vy = self.learn_syy / n - (self.learn_sy / n) ** 2
            self.base["dispersion"] = math.sqrt(max(0.0, vx + vy))
        else:
            self.base["dispersion"] = math.nan

    def _score(self, t: float, ctx: ContextState, perclos: float, fps: float) -> float:
        f = self.cfg.fatigue
        d = self.cfg.drowsiness
        b = self.base
        blink_ok = fps >= self.cfg.timing.blink_stats_min_fps
        long_n = 0
        bd_sum, bd_n = 0.0, 0
        for bt, dur in self.blinks:
            if bt >= t - f.long_blink_window_s and dur >= d.long_blink_s:
                long_n += 1
            if bt >= t - f.blink_duration_window_s:
                bd_sum += dur
                bd_n += 1
        long_pm = long_n / (f.long_blink_window_s / 60.0)
        bd = bd_sum / bd_n if bd_n >= 3 else math.nan
        yw = 0.0
        for _, w in self.yawns:
            yw += w
        disp = self.disp.dispersion(t, f.dispersion_window_s, 20)
        base_d = b["dispersion"]
        sub = {
            "perclos": ramp(perclos, b["perclos"], max(f.perclos_target, b["perclos"] + 0.05)),
            "long_blinks": ramp(long_pm, b["long_blinks"], max(f.long_blink_target_pm, b["long_blinks"] + 1.0)) if blink_ok else math.nan,
            "blink_duration": ramp(bd, b["blink_s"], f.blink_duration_target * b["blink_s"]) if blink_ok else math.nan,
            "nods": ramp(float(len(self.nods)), b["nods"], max(f.nod_target, b["nods"] + 1.0)),
            "yawns": ramp(yw, b["yawns"], max(f.yawn_target, b["yawns"] + 1.0)),
            "dispersion": ramp(base_d - disp, 0.0, (1.0 - f.dispersion_target) * base_d) if math.isfinite(base_d) and base_d > 0 else math.nan,
        }
        weights = {"perclos": f.perclos_weight, "long_blinks": f.long_blink_weight, "blink_duration": f.blink_duration_weight,
                   "nods": f.nod_weight, "yawns": f.yawn_weight, "dispersion": f.dispersion_weight}
        # the eye-closure rows share their weight: the measured ones carry the rows that cannot be measured (below
        # blink_stats_min_fps the blink rows: PERCLOS alone then stands for eye closure, as the blink rows would)
        closure_w = 0.0
        measured_w = 0.0
        for k in ("perclos", "long_blinks", "blink_duration"):
            closure_w += weights[k]
            if math.isfinite(sub[k]):
                measured_w += weights[k]
        if measured_w > 0.0:
            for k in ("perclos", "long_blinks", "blink_duration"):
                weights[k] = weights[k] * closure_w / measured_w
        wsum = 0.0
        acc = 0.0
        for k in ("perclos", "long_blinks", "blink_duration", "nods", "yawns", "dispersion"):
            if math.isfinite(sub[k]):
                wsum += weights[k]
                acc += weights[k] * sub[k]
        score = 100.0 * acc / wsum if wsum > 0 else 0.0
        if ctx.trip_s > f.long_trip_s:
            score *= f.long_trip_factor
        if ctx.night:
            score *= f.night_factor
        self.state.sub = {k: (round(v, 3) if math.isfinite(v) else None) for k, v in sub.items()}
        return min(100.0, score)
