"""Rule-based drowsiness detection from landmark features (docs/DESIGN.md §6).

Eye closure is read from the eye aspect ratio (EAR) normalised by the driver's own open-eye
baseline; PERCLOS, blink statistics, prolonged closures / microsleeps, yawns (mouth aspect
ratio) and head nods feed a 0–100 drowsiness score.  Everything is time-based: the tracker is
driven by frame timestamps, never by frame counts, so it runs unchanged at 5 Hz (the LBW
replay), 30 Hz (a webcam) or whatever the ESP32-S3 achieves.

Closure read.  The rules use ``FrameFeatures.ear_near`` (the near eye alone once the head is
turned, the mean of both eyes near frontal) — measured on the Look Both Ways drivers, the far
eye during a shoulder check is hallucinated by the mesh (EAR up to 0.75 at 54° of head yaw)
and the two-eye mean then swings by ±0.2 for no reason.

Baselines.  ``ear_open`` is the running MEDIAN of the closure read over the last 120 s (a
decaying histogram; the 95th percentile was measured to be pulled to 0.49 by a 10-s head
turn and then read every normal frame as a closure), clamped to at least ``ear_open_floor``
so eyes that are closed from the first frame are never mistaken for a narrow-eyed open
driver; until ``ear_seed_s`` of frames have been seen the population prior ``ear_open_prior``
is used as a lower bound so the very first blink already reads as a closure.  ``ear_closed``
is ``ear_closed_ratio × ear_open`` until real closures have been observed, then the 2nd
percentile of the read over closed frames.

Stream gaps.  A closure, a yawn or a nod is timed only across consecutive frames; when the
gap between two frames exceeds ``max(stream_gap_s, stream_gap_factor × typical dt)`` the
eye / mouth state during the gap is unknown, so any running episode is dropped without an
event (the release streams have gaps of up to 9 s, which otherwise became "microsleeps").

Behaviour guards (docs/DESIGN.md §6).  Looking down lowers the lids: while the head pitch
deviation is <= -attention.look_down_deg no closure may start and the frame is not
PERCLOS-usable, unless a closure that began at the baseline pose is running (nodding off
keeps its closure).  MICROSLEEP / SLEEP / EYES_CLOSED need a DEEP closure (at least
closure_deep_fraction of its frames >= 80 % closed); a HEAD_NOD needs closed eyes during the
dip.  The level uses the 60-s PERCLOS AND a 180-s PERCLOS (1-s buckets), rises at once and
falls one step at a time after level_recovery_s of recovery (hysteresis).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math

import numpy as np

from .alerts import Event, EventType
from .config import DmsConfig
from .features import FrameFeatures
from .util import BucketWindowSum, DecayingHistogram1D, EventCounter, TimeWindowSum

LEVELS = ("ALERT", "DROWSY", "SEVERE")


@dataclass
class DrowsinessState:
    openness: float = float("nan")
    eyes_open: bool = True
    ear_open_baseline: float | None = None
    ear_closed_baseline: float | None = None
    closure_active: bool = False
    closure_duration_s: float = 0.0
    blink_rate_per_min: float = 0.0
    blink_mean_duration_s: float = 0.0
    long_blink_count: int = 0
    perclos: float | None = None
    perclos_valid: bool = False
    perclos_long: float | None = None  # over perclos_long_window_s (180 s); None until valid
    perclos_long_valid: bool = False
    yawn_active: bool = False
    yawn_count_window: int = 0
    nod_count_window: int = 0
    score: float = 0.0
    level: str = "ALERT"
    events: list[Event] = field(default_factory=list)


def _clip(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


class DrowsinessTracker:
    """See the module docstring and docs/DESIGN.md §6."""

    def __init__(self, config: DmsConfig) -> None:
        self.cfg = config
        self.d = config.drowsiness
        self.max_dt = float(config.front_end.max_dt_s)
        self.look_down_deg = float(config.attention.look_down_deg)
        self.reset()

    # --- lifecycle -----------------------------------------------------------------------
    def reset(self) -> None:
        d = self.d
        self.t_prev: float | None = None
        self.t_first: float | None = None
        self.dt_typical: float | None = None
        self.ear_hist = DecayingHistogram1D(d.ear_hist_lo, d.ear_hist_hi, d.ear_hist_bin, d.ear_window_s)
        self.closed_hist = DecayingHistogram1D(d.ear_hist_lo, d.ear_hist_hi, d.ear_hist_bin, d.ear_closed_window_s)
        self.ear_seen_s = 0.0
        # closure state machine
        self.closure_active = False
        self.closure_start = 0.0
        self.closure_ignored = False       # a closure that began (or continues) during a head turn
        self.closure_prolonged_sent = False
        self.closure_alert_sent = False
        self.closure_microsleep_sent = False
        self.closure_sleep_sent = False
        self.closure_frames = 0
        self.closure_deep_frames = 0       # frames of the closure >= 80 % closed (openness < perclos_closed)
        self.closure_reads: list[float] = []
        self.closure_next_repeat = 0.0
        self.closure_eyes_closed_sent = False
        self.microsleeps = EventCounter(d.score_window_s)
        # blink statistics: (t_end, duration)
        self.blinks: deque[tuple[float, float]] = deque()
        self.slow_blink_last = -1e9
        # PERCLOS
        self.closed_time = TimeWindowSum(d.perclos_window_s)
        self.usable_time = TimeWindowSum(d.perclos_window_s)
        self.perclos_long_sum = BucketWindowSum(d.perclos_long_window_s, d.perclos_long_bucket_s)  # (closed, usable) seconds
        # yawns
        self.yawn_active = False
        self.yawn_start = 0.0
        self.yawn_sent = False
        self.yawns = EventCounter(d.yawn_window_s)
        self.yawns_score = EventCounter(d.score_window_s)
        self.frequent_yawn_last = -1e9
        # head nods
        self.pitch_hist = DecayingHistogram1D(-90.0, 90.0, 1.0, d.nod_baseline_window_s)
        self.pitch_recent: deque[tuple[float, float]] = deque()
        self.nod_drop_t: float | None = None
        self.nod_closed_s = 0.0            # closed-eye time since the running dip started
        self.nods = EventCounter(d.nod_window_s)
        # level / alerts
        self.level = "ALERT"
        self.level_last_event = -1e9
        self.level_calm_since: float | None = None   # the current level's entry condition false since (hysteresis)
        self.episode_start = 0.0           # the level left ALERT at this time
        self.state = DrowsinessState()

    # --- helpers -------------------------------------------------------------------------
    def _baselines(self) -> tuple[float, float]:
        d = self.d
        q = self.ear_hist.quantile(d.ear_open_percentile / 100.0)
        if q is None:
            q = d.ear_open_prior
        if self.ear_seen_s < d.ear_seed_s:
            q = max(q, d.ear_open_prior)
        ear_open = max(q, d.ear_open_floor)
        ear_closed = d.ear_closed_ratio * ear_open
        if self.closed_hist.mass() >= d.ear_closed_min_mass:
            observed = self.closed_hist.quantile(0.02)
            if observed is not None:
                ear_closed = _clip(observed, 0.0, d.ear_closed_max_ratio * ear_open)
        return ear_open, ear_closed

    def _blink_stats(self, t: float) -> tuple[float, float, int]:
        d = self.d
        while self.blinks and self.blinks[0][0] < t - d.blink_window_s:
            self.blinks.popleft()
        n = len(self.blinks)
        elapsed = d.blink_window_s if self.t_first is None else min(d.blink_window_s, max(t - self.t_first, 1e-6))
        rate = 60.0 * n / elapsed if elapsed >= d.blink_rate_min_elapsed_s else 0.0
        mean = float(np.mean([b[1] for b in self.blinks])) if n else 0.0
        long_count = sum(1 for b in self.blinks if b[1] > d.long_blink_s)
        return rate, mean, long_count

    def _end_closure(self, t: float, events: list[Event], *, counted: bool) -> None:
        d = self.d
        duration = t - self.closure_start
        if counted and not self.closure_ignored:
            if d.blink_min_s <= duration <= d.blink_max_s:
                self.blinks.append((t, duration))
                events.append(Event(EventType.BLINK, t, self.closure_start, duration))
                # the closed-eye level is learned from blinks only: a new driver's open eyes misread
                # as "closed" against a stale baseline must not teach the closed level
                for v in self.closure_reads:
                    self.closed_hist.add(v, t)
            elif duration > d.blink_max_s:
                # a prolonged closure also counts as a (long) blink for the statistics
                self.blinks.append((t, duration))
        self.closure_active = False
        self.closure_ignored = False
        self.closure_prolonged_sent = False
        self.closure_alert_sent = False
        self.closure_microsleep_sent = False
        self.closure_sleep_sent = False
        self.closure_eyes_closed_sent = False

    # --- main update ---------------------------------------------------------------------
    def update(self, t: float, feat: FrameFeatures, head_turn_deg: float | None,
               head_pitch_dev: float | None = None) -> DrowsinessState:
        d = self.d
        t = float(t)
        events: list[Event] = []
        raw_dt = 0.0 if self.t_prev is None else max(0.0, t - self.t_prev)
        dt = _clip(raw_dt, 0.0, self.max_dt)
        gap_limit = max(d.stream_gap_s, d.stream_gap_factor * (self.dt_typical or 0.0))
        gap = self.t_prev is not None and raw_dt > gap_limit
        if self.t_prev is not None and not gap and raw_dt > 0.0:
            self.dt_typical = raw_dt if self.dt_typical is None else 0.9 * self.dt_typical + 0.1 * raw_dt
        self.t_prev = t
        if self.t_first is None:
            self.t_first = t
        if gap:
            # unknown state across the gap: drop every running episode silently
            if self.closure_active:
                self.closure_ignored = True
                self._end_closure(t, events, counted=False)
            self.yawn_active = False
            self.nod_drop_t = None
            self.pitch_recent.clear()
        head_turned = head_turn_deg is not None and head_turn_deg > d.closure_head_turn_deg
        head_down = head_pitch_dev is not None and math.isfinite(head_pitch_dev) and head_pitch_dev <= -self.look_down_deg
        ear_read = feat.ear_near if math.isfinite(feat.ear_near) else feat.ear
        ear_ok = feat.face_present and math.isfinite(ear_read)
        # look-down guard: lowered lids while looking down neither start a closure nor count for
        # PERCLOS; a closure that began at the baseline pose keeps running (nodding off) ...
        if self.closure_active and head_down and t - self.closure_start < d.prolonged_closure_s:
            # ... unless it is younger than its first event: the eyes lead the head (and the pitch
            # arrives one frame late), so lids that dropped just before the head were a look down
            self.closure_ignored = True
            self._end_closure(t, events, counted=False)
        usable = ear_ok and not head_turned and (self.closure_active or not head_down)

        # ---- eye closure -------------------------------------------------------------
        openness = float("nan")
        ear_open: float | None = None
        ear_closed: float | None = None
        if ear_ok:
            if not self.closure_active and not head_down:   # long closures and lowered lids must not drag the open-eye baseline down
                self.ear_hist.add(ear_read, t)
            self.ear_seen_s += dt
            ear_open, ear_closed = self._baselines()
            openness = _clip((ear_read - ear_closed) / max(ear_open - ear_closed, 1e-6), 0.0, 1.0)
        if usable:
            closed = 1.0 if openness < d.perclos_closed else 0.0
            self.usable_time.push(t, 1.0, dt)
            self.closed_time.push(t, closed, dt)
            self.perclos_long_sum.push(t, closed * dt, dt)
            if self.closure_active:
                if openness > d.close_exit:
                    self._end_closure(t, events, counted=True)
            elif openness < d.close_enter:
                self.closure_active = True
                self.closure_start = t
                self.closure_frames = 0
                self.closure_deep_frames = 0
                self.closure_reads = []
                self.closure_ignored = False
                self.closure_next_repeat = d.microsleep_s + d.microsleep_repeat_s
            if self.closure_active:
                self.closure_reads.append(ear_read)
                self.closure_frames += 1
                if openness < d.perclos_closed:
                    self.closure_deep_frames += 1
                # deep closure (P80 / BERN ">= 80 % closed"): lowered lids hovering near close_enter do not escalate
                deep = self.closure_deep_frames >= d.closure_deep_fraction * self.closure_frames
                duration = t - self.closure_start
                low_rate = self.dt_typical is not None and self.dt_typical > d.blink_max_s
                if low_rate and self.closure_frames < d.closure_min_frames_low_rate:
                    duration = 0.0  # one or two closed frames seconds apart are blinks, not evidence of sleep
                if duration >= d.prolonged_closure_s and not self.closure_prolonged_sent:
                    self.closure_prolonged_sent = True
                    events.append(Event(EventType.PROLONGED_CLOSURE, t, self.closure_start, duration, extra={"audible": False}))
                if duration >= d.prolonged_closure_alert_s and not self.closure_alert_sent:
                    self.closure_alert_sent = True
                    events.append(Event(EventType.PROLONGED_CLOSURE, t, self.closure_start, duration, "alert", extra={"audible": False}))
                if duration >= d.microsleep_s and deep and not self.closure_microsleep_sent:
                    self.closure_microsleep_sent = True
                    self.microsleeps.push(t)
                    # a microsleep confirmed late (the closure deepened slowly) repeats from its own time
                    self.closure_next_repeat = max(self.closure_next_repeat, duration + d.microsleep_repeat_s)
                    events.append(Event(EventType.MICROSLEEP, t, self.closure_start, duration))
                elif self.closure_microsleep_sent and deep and duration >= self.closure_next_repeat:
                    self.closure_next_repeat += d.microsleep_repeat_s
                    events.append(Event(EventType.MICROSLEEP, t, self.closure_start, duration, "repeat"))
                if duration >= d.sleep_s and deep and not self.closure_sleep_sent:
                    self.closure_sleep_sent = True
                    events.append(Event(EventType.SLEEP, t, self.closure_start, duration))
                if duration >= d.eyes_closed_s and deep and not self.closure_eyes_closed_sent:
                    self.closure_eyes_closed_sent = True
                    events.append(Event(EventType.EYES_CLOSED, t, self.closure_start, duration))
        elif self.closure_active:
            # the eyes stopped being measurable (face lost, iris hidden, head turned away):
            # the closure cannot be scored, drop it without a blink event
            self.closure_ignored = True
            self._end_closure(t, events, counted=False)

        rate, mean_dur, long_count = self._blink_stats(t)
        if self.dt_typical is not None and self.dt_typical > d.blink_max_s:
            rate, mean_dur, long_count = 0.0, 0.0, 0  # a frame period longer than a blink cannot measure blinks
        if (len(self.blinks) >= d.slow_blink_min_count and mean_dur > d.slow_blink_mean_s
                and t - self.slow_blink_last >= d.slow_blink_repeat_s):
            self.slow_blink_last = t
            events.append(Event(EventType.SLOW_BLINKS, t, t - d.blink_window_s, mean_dur))

        # ---- PERCLOS -----------------------------------------------------------------
        usable_s = self.usable_time.total(t)
        perclos: float | None = None
        perclos_valid = usable_s >= d.perclos_min_usable_s
        if usable_s > 0.0:
            perclos = self.closed_time.total(t) / usable_s
        closed_long_s, usable_long_s = self.perclos_long_sum.totals(t)
        perclos_long_valid = usable_long_s >= d.perclos_long_min_usable_s
        perclos_long = closed_long_s / usable_long_s if perclos_long_valid else None

        # ---- yawns -------------------------------------------------------------------
        mar_ok = feat.face_present and math.isfinite(feat.mar)
        if mar_ok and feat.mar > d.yawn_mar:
            if not self.yawn_active:
                self.yawn_active = True
                self.yawn_start = t
                self.yawn_sent = False
        elif self.yawn_active and (not mar_ok or feat.mar < d.yawn_mar_exit or (not self.yawn_sent and feat.mar <= d.yawn_mar)):
            # not yet confirmed: any dip below the threshold restarts (talking guard);
            # confirmed: ends below the exit level or when the mouth is no longer measurable
            self.yawn_active = False
        if self.yawn_active:
            duration = t - self.yawn_start
            if duration > d.yawn_max_s:
                self.yawn_active = False      # a mouth held open is not a yawn
            elif duration >= d.yawn_min_s and not self.yawn_sent:
                self.yawn_sent = True
                self.yawns.push(t)
                self.yawns_score.push(t)
                events.append(Event(EventType.YAWN, t, self.yawn_start, duration))
                if self.yawns.count(t) >= d.yawn_count and t - self.frequent_yawn_last >= d.frequent_yawn_repeat_s:
                    self.frequent_yawn_last = t
                    events.append(Event(EventType.FREQUENT_YAWNING, t, self.yawn_start, float(self.yawns.count(t)),
                                        extra={"audible": self.state.level != "ALERT"}))  # singers yawn-count too: audible only with other evidence

        # ---- head nods ---------------------------------------------------------------
        if feat.face_present and math.isfinite(feat.head_pitch):
            self.pitch_hist.add(feat.head_pitch, t)
            baseline = self.pitch_hist.median()
            self.pitch_recent.append((t, feat.head_pitch))
            while self.pitch_recent and self.pitch_recent[0][0] < t - max(d.nod_drop_s, d.nod_recover_s):
                self.pitch_recent.popleft()
            if baseline is not None:
                near = baseline - d.nod_near_deg
                dropped = feat.head_pitch <= baseline - d.nod_drop_deg
                # a nod is a head drop with closed eyes: an open-eye dip (cluster glance) is not one
                eyes_shut = self.closure_active or (math.isfinite(openness) and openness < d.close_enter)
                if self.nod_drop_t is None:
                    if dropped and any(p >= near for (tt, p) in self.pitch_recent if tt >= t - d.nod_drop_s):
                        self.nod_drop_t = t
                        self.nod_closed_s = dt if eyes_shut else 0.0
                else:
                    if eyes_shut:
                        self.nod_closed_s += dt
                    if feat.head_pitch >= near:
                        if t - self.nod_drop_t <= d.nod_recover_s and self.nod_closed_s >= d.nod_min_closed_s:
                            self.nods.push(t)
                            events.append(Event(EventType.HEAD_NOD, t, self.nod_drop_t, t - self.nod_drop_t))
                        self.nod_drop_t = None
                    elif t - self.nod_drop_t > d.nod_recover_s:
                        self.nod_drop_t = None    # stayed down: HEAD_DOWN territory, not a nod
        else:
            self.nod_drop_t = None

        # ---- score and level ---------------------------------------------------------
        n_blinks = len(self.blinks)
        long_share = long_count / n_blinks if n_blinks >= d.slow_blink_min_count else 0.0
        p60 = perclos if perclos_valid else None
        score = 0.0
        if p60 is not None and perclos_long is not None:
            # both windows must agree: one bad minute (awake LBW driver: 60-s PERCLOS 0.189) is not drowsiness
            score += d.score_perclos_gain * min(p60, perclos_long)
        score += d.score_long_blink_share * long_share
        score += d.score_yawn * self.yawns_score.count(t)
        score += d.score_nod * self.nods.count(t)
        score += d.score_microsleep * max(0, self.microsleeps.count(t) - 1)  # the first episode has its own alert; the score needs a second one
        score = _clip(score, 0.0, 100.0)
        raw_drowsy = ((p60 is not None and p60 >= d.perclos_drowsy and perclos_long is not None
                       and perclos_long >= d.perclos_long_drowsy) or score >= d.score_drowsy)
        raw_severe = (p60 is not None and p60 >= d.perclos_severe) or score >= d.score_severe
        # level with hysteresis: rises at once; falls one step after the current level's entry
        # condition has been false for level_recovery_s AND the exit thresholds are met
        level = self.level
        risen = False
        if raw_severe and level != "SEVERE":
            level, risen = "SEVERE", True
        elif raw_drowsy and level == "ALERT":
            level, risen = "DROWSY", True
        extra = {"perclos": None if p60 is None else round(p60, 3),
                 "perclos_long": None if perclos_long is None else round(perclos_long, 3)}
        if risen:
            if self.level == "ALERT":
                self.episode_start = t
            self.level_calm_since = None
            self.level_last_event = t
            etype = EventType.SEVERE_DROWSY if level == "SEVERE" else EventType.DROWSY
            events.append(Event(etype, t, t - d.perclos_window_s, score, "", extra))
        elif level != "ALERT":
            holds = raw_severe if level == "SEVERE" else raw_drowsy
            if holds:
                self.level_calm_since = None
                if t - self.level_last_event >= d.drowsy_repeat_s:   # repeat only while the evidence persists
                    self.level_last_event = t
                    etype = EventType.SEVERE_DROWSY if level == "SEVERE" else EventType.DROWSY
                    events.append(Event(etype, t, t - d.perclos_window_s, score, "repeat", extra))
            else:
                if self.level_calm_since is None:
                    self.level_calm_since = t
                if t - self.level_calm_since >= d.level_recovery_s:
                    if level == "SEVERE":
                        if (p60 is None or p60 < d.perclos_severe_exit) and score < d.score_severe_exit:
                            level = "DROWSY"   # no new warning on the way down; DROWSY repeats only while raw_drowsy holds
                            self.level_calm_since = None if raw_drowsy else t
                    elif (perclos_long is None or perclos_long < d.perclos_recover) and score < d.score_drowsy_exit:
                        level = "ALERT"
                        self.level_calm_since = None
                        events.append(Event(EventType.DROWSINESS_RECOVERED, t, self.episode_start, t - self.episode_start,
                                            extra=extra))
        self.level = level

        self.state = DrowsinessState(
            openness=openness,
            eyes_open=(not math.isfinite(openness)) or openness >= d.eyes_open_threshold,
            ear_open_baseline=ear_open,
            ear_closed_baseline=ear_closed,
            closure_active=self.closure_active,
            closure_duration_s=(t - self.closure_start) if self.closure_active else 0.0,
            blink_rate_per_min=rate,
            blink_mean_duration_s=mean_dur,
            long_blink_count=long_count,
            perclos=perclos if perclos_valid else None,
            perclos_valid=perclos_valid,
            perclos_long=perclos_long,
            perclos_long_valid=perclos_long_valid,
            yawn_active=self.yawn_active,
            yawn_count_window=self.yawns.count(t),
            nod_count_window=self.nods.count(t),
            score=score,
            level=level,
            events=events,
        )
        return self.state
