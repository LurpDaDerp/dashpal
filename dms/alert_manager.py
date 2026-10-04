"""Alert manager (spec "Alert policy", "Anti-annoyance rules", D4 and the no-return half of F3).

Four tiers: 0 log, 1 advisory (one short beep), 2 warning (double beep every 1 s), 3 critical (fast
continuous beeping, faster every 2 s) - the KY-012 buzzer's rhythms (firmware buzzer_pattern.c).  A distraction warning stops the instant the gaze is back on the
forward road; a fatigue warning plays its pattern for a few seconds; a critical alert stops once
the eyes are open and on the road for 1 s.  Safety-critical alerts are never rate-limited;
advisories are (one per type per 10 min).  During the first minute of driving only Tier 3 and
D1 may sound.  If the gaze is not back on the road 3 s after a distraction warning (D4) or a
critical alert (F3), UNRESPONSIVE escalates to Tier 3.  Three Tier-2 distraction warnings in
10 min give one Tier-1 line instead of louder beeps.  Shadow mode computes and logs everything
but never sounds.  ``Event.audible`` means "would sound" (it stays set in shadow mode so the
validation logs count what a live device would have done).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .alerts import (DISTRACTION_WARNINGS, FATIGUE_WARNINGS, SOUND_CRITICAL, SOUND_NONE, SOUND_WARNING, Event,
                     EventType, Tier)
from .config import DmsConfig
from .context import ContextState
from .windows import CAP_SHORT, capped_append, prune_before


# Tier 1 / 2 events that sound during the warm-up (see AlertManager._voice).
WARMUP_AUDIBLE = frozenset({EventType.LONG_GLANCE, EventType.FACE_LOST, EventType.FATIGUE_EARLY, EventType.FATIGUE_DROWSY,
                            EventType.FATIGUE_SEVERE})
# Before the initial calibration is done (CALIBRATED: detection ready) only the eyes-closed rules may sound: they
# need no road centre, and the closure rules themselves wait for the driver's open-eye baseline
# (the fatigue warnings here can only be the hold that follows a microsleep).
PRE_READY_AUDIBLE = frozenset({EventType.MICROSLEEP, EventType.SLEEP, EventType.UNRESPONSIVE, EventType.FATIGUE_DROWSY,
                               EventType.FATIGUE_SEVERE})


@dataclass
class AlertView:
    forward_ok: bool          # gaze (or head proxy) known and on the forward road
    eyes_open: bool
    warmup: bool
    ready: bool = True        # the initial calibration is done


@dataclass
class AlertOutput:
    sound: int = SOUND_NONE             # the continuous pattern: none / warning / critical
    critical_level: int = 0
    chime: bool = False                 # an advisory chime to play once (after any running pattern)
    critical_active: bool = False
    warning_active: bool = False
    voiced: list = field(default_factory=list)


class AlertManager:
    def __init__(self, cfg: DmsConfig) -> None:
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self.critical = False
        self.critical_start = 0.0
        self.clear_run = 0.0
        self.critical_pending = math.nan      # F3 no-return deadline
        self.critical_seen_ok = False
        self.distraction_warning = False
        self.d4_deadline = math.nan
        self.fatigue_until = -1e9
        self.last_advisory: dict[EventType, float] = {}
        self.repeat_times: list[float] = []
        self.last_voiced: Event | None = None

    def _voice(self, e: Event, t: float, ctx: ContextState, view: AlertView, out: AlertOutput) -> None:
        tier = e.tier
        if tier == Tier.LOG or not e.audible:
            e.audible = False
            return
        if not view.ready and e.type not in PRE_READY_AUDIBLE:
            e.audible = False
            return
        # The warm-up (the first alerts.warmup_s of driving, while the gaze calibration settles)
        # silences the gaze-based advisories and warnings, except D1.  The tiredness alerts come
        # from eye closure, yawns and nods, and FACE_LOST from the face detector, not the gaze:
        # they sound during it.
        if view.warmup and tier in (Tier.ADVISORY, Tier.WARNING) and e.type not in WARMUP_AUDIBLE:
            e.audible = False
            return
        if tier == Tier.ADVISORY:
            last = self.last_advisory.get(e.type)
            if (last is not None and t - last < self.cfg.alerts.advisory_repeat_s) or self.critical:
                e.audible = False
                return
            self.last_advisory[e.type] = t
            out.chime = True
        elif tier == Tier.WARNING:
            e.clip = True
            if e.type in DISTRACTION_WARNINGS:
                self.distraction_warning = True
                if not math.isfinite(self.d4_deadline):
                    self.d4_deadline = t + self.cfg.distraction.unresponsive_s
                capped_append(self.repeat_times, t, CAP_SHORT)
            elif e.type in FATIGUE_WARNINGS:
                self.fatigue_until = t + self.cfg.alerts.warning_beeps_s
        elif tier == Tier.CRITICAL:
            e.clip = True
            if not self.critical:
                self.critical = True
                self.critical_start = t
                self.clear_run = 0.0
            if e.type != EventType.UNRESPONSIVE and not math.isfinite(self.critical_pending):
                self.critical_pending = t + self.cfg.drowsiness.critical_return_s
                self.critical_seen_ok = False
        out.voiced.append(e)
        self.last_voiced = e

    def update(self, t: float, dt: float, events: list[Event], view: AlertView, ctx: ContextState) -> tuple[list[Event], AlertOutput]:
        out = AlertOutput()
        extra: list[Event] = []
        # before the initial calibration no gaze can be judged: open eyes clear a critical alert
        ok = view.eyes_open and (view.forward_ok or not view.ready)
        for e in sorted(events, key=lambda x: -int(x.tier)):
            self._voice(e, t, ctx, view, out)

        # D4: no forward-road gaze within 3 s of a distraction warning
        if math.isfinite(self.d4_deadline):
            if view.forward_ok:
                self.d4_deadline = math.nan
            elif t >= self.d4_deadline:
                self.d4_deadline = math.nan
                e = Event(EventType.UNRESPONSIVE, t, t - self.cfg.distraction.unresponsive_s, value=self.cfg.distraction.unresponsive_s,
                          detail="no_return", audible=ctx.critical_ok, clip=True)
                extra.append(e)
                self._voice(e, t, ctx, view, out)
        # F3: no on-road gaze (eyes open) within 3 s of a critical alert
        if math.isfinite(self.critical_pending):
            if ok:
                self.critical_seen_ok = True
                self.critical_pending = math.nan
            elif t >= self.critical_pending:
                self.critical_pending = math.nan
                if not view.eyes_open:
                    return self._finish(t, dt, view, ctx, extra, out, ok)   # still closed: the closure rules escalate (F2 / F3)
                e = Event(EventType.UNRESPONSIVE, t, t - self.cfg.drowsiness.critical_return_s,
                          value=self.cfg.drowsiness.critical_return_s, detail="no_return", audible=ctx.critical_ok, clip=True)
                extra.append(e)
                self._voice(e, t, ctx, view, out)

        return self._finish(t, dt, view, ctx, extra, out, ok)

    def _finish(self, t: float, dt: float, view: AlertView, ctx: ContextState, extra: list[Event], out: AlertOutput,
                ok: bool) -> tuple[list[Event], AlertOutput]:
        # stop conditions
        if self.distraction_warning and view.forward_ok:
            self.distraction_warning = False
        if self.critical:
            self.clear_run = self.clear_run + dt if ok else 0.0
            if self.clear_run >= self.cfg.alerts.critical_clear_s:
                self.critical = False
                self.critical_pending = math.nan

        # anti-annoyance 8: repetition gives one advisory line instead of louder beeps
        prune_before(self.repeat_times, t - self.cfg.distraction.repeat_window_s)
        if len(self.repeat_times) >= self.cfg.distraction.repeat_count:
            self.repeat_times = []
            e = Event(EventType.REPEATED_DISTRACTION, t, t, value=float(self.cfg.distraction.repeat_count), audible=ctx.alert_ok)
            extra.append(e)
            self._voice(e, t, ctx, view, out)

        out.critical_active = self.critical
        out.warning_active = self.distraction_warning or t < self.fatigue_until
        a = self.cfg.alerts
        if self.critical:
            out.sound = SOUND_CRITICAL
            out.critical_level = min(a.critical_levels - 1, int((t - self.critical_start) / a.critical_step_s))
        elif out.warning_active:
            out.sound = SOUND_WARNING
        if a.shadow_mode:
            out.sound = SOUND_NONE
            out.chime = False
        return extra, out

    def tag_last(self, t: float) -> Event | None:
        """The driver says the last alert was wrong (it keeps sounding in future: tags only tune)."""

        if self.last_voiced is None:
            return None
        return Event(EventType.NUISANCE_TAG, t, self.last_voiced.t, value=t - self.last_voiced.t, detail=self.last_voiced.type.value)
