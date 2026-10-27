"""Alert manager (spec "Alert policy", "Anti-annoyance rules", D4 and the no-return half of F3).

Four tiers: 0 log, 1 advisory (one short beep), 2 warning (double beep every 1 s), 3 critical (fast
continuous beeping, faster every 2 s) - the KY-012 buzzer's rhythms (firmware buzzer_pattern.c).
A distraction warning stops the instant the gaze is back on the forward road, after
``alerts.warning_max_s`` (10 s) of sound, or when the car is known to have stopped; a fatigue
warning plays its pattern for a few seconds; a critical alert stops once the eyes are open and on
the road for 1 s - or, logged as CRITICAL_STAND_DOWN, once the face has been gone
``alerts.face_gone_stop_s`` (30 s) with no known speed >= 10 km/h meanwhile (the driver left the
car).  Safety-critical alerts are never rate-limited; advisories are (one per type per 10 min) and
FATIGUE_EARLY / REPEATED_DISTRACTION / MONITORING_LIMITED never sound (LOG_ONLY).  During the first
minute of driving only Tier 3 and D1 may sound.  A LONG_GLANCE within ``distraction.realert_min_s``
(15 s) of the last LONG_GLANCE that sounded, and a VATS within ``distraction.vats_after_glance_s``
(30 s) of it, are logged without sound - they still arm D4 and count toward the repeat advisory
exactly as if voiced.  If the gaze is not back on the road 5 s after a distraction warning (D4: a
return of >= 2 s cancels it) or 3 s after a critical alert (F3), UNRESPONSIVE escalates to Tier 3.
Three Tier-2 distraction warnings in 10 min give one Tier-1 line instead of louder beeps.

No face (the engine's no-face rule): the no-face sound (SOUND_NO_FACE, two beeps every 5 s) plays while
the armed absence clock is at 4 s (the face counted out of view, see DmsCore) and the car is "moving" by the
phone's speed (a known 10 km/h or more held 3 s with three readings or 6 s, ended by a known stop or 3 s without a
speed) at the warnings' speed gate (alert_ok: from 20 km/h, off below 15 km/h for 2 s); once stopped it starts again no sooner than
``alerts.no_face_restart_s``.  No tier-1 or tier-2 alert starts while the face is out of view except the
no-face alert (FACE_LOST): the others are logged with ``audible`` off; tier 3 is never muted by this.
While the face is out of view D4 holds (it fires on the face's return if the gaze is still off the
road), and when the no-face sound is wanted a pending D4 and the distraction warning end (the hand-over).
Output priority: critical, no face, warning.  Shadow
mode computes and logs everything but never sounds.  ``Event.audible`` means "would sound" (it
stays set in shadow mode so the validation logs count what a live device would have done).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .alerts import (DISTRACTION_WARNINGS, FATIGUE_WARNINGS, LOG_ONLY, SOUND_CRITICAL, SOUND_NO_FACE, SOUND_NONE,
                     SOUND_WARNING, Event, EventType, Tier)
from .config import DmsConfig
from .context import ContextState
from .windows import CAP_SHORT, capped_append, prune_before


# Tier 1 / 2 events that sound during the warm-up (see AlertManager._voice).  CAMERA_AIM is about the camera, not the
# gaze: it sounds during the warm-up, before the calibration is ready and with the face out of view (a camera aimed away
# never sees it).
WARMUP_AUDIBLE = frozenset({EventType.LONG_GLANCE, EventType.FACE_LOST, EventType.FATIGUE_EARLY, EventType.FATIGUE_DROWSY,
                            EventType.FATIGUE_SEVERE, EventType.CAMERA_AIM})
# Before the initial calibration is done (CALIBRATED: detection ready) only the eyes-closed rules may sound: they
# need no road centre, and the closure rules themselves wait for the driver's open-eye baseline
# (the fatigue warnings here can only be the hold that follows a microsleep); FACE_LOST needs no gaze either.
PRE_READY_AUDIBLE = frozenset({EventType.MICROSLEEP, EventType.SLEEP, EventType.UNRESPONSIVE, EventType.FATIGUE_DROWSY,
                               EventType.FATIGUE_SEVERE, EventType.FACE_LOST, EventType.CAMERA_AIM})


@dataclass
class AlertView:
    forward_ok: bool          # gaze (or head proxy) known and on the forward road
    eyes_open: bool
    warmup: bool
    ready: bool = True        # the initial calibration is done
    face_gone_s: float = 0.0  # the face gone this long with no known speed >= stationary_kmh meanwhile (0: face in view)
    in_view: bool = True      # the driver's face in view on this frame (quality != LOST)
    no_face: bool = False     # the armed no-face rule: the absence clock >= quality.face_lost_s (held through an
                              # unconfirmed return and through frames too dark or too bright to judge)
    nf_moving: bool = False   # "moving" for the no-face rule (the phone's known speed; see DmsCore) and at the warnings' speed gate
    absent_s: float = 0.0     # the face gone this long, whatever the speed meanwhile (0: face in view)


@dataclass
class AlertOutput:
    sound: int = SOUND_NONE             # the continuous pattern: none / warning / critical / no face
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
        self.warning_start = 0.0              # the distraction warning's sound started (alerts.warning_max_s)
        self.d4_deadline = math.nan
        self.d4_return = 0.0                  # on the road this long since D4 armed (distraction.unresponsive_return_s)
        self.last_glance_t = -1e9             # the last LONG_GLANCE that sounded (re-alert / VATS dedupe)
        self.fatigue_until = -1e9
        self.last_advisory: dict[EventType, float] = {}
        self.repeat_times: list[float] = []
        self.last_voiced: Event | None = None
        self.nf_on = False                    # the no-face sound is on ...
        self.nf_quiet_until = -1e9            # ... and once it stops, cannot start again before this

    def _voice(self, e: Event, t: float, ctx: ContextState, view: AlertView, out: AlertOutput) -> None:
        tier = e.tier
        if tier == Tier.LOG or not e.audible or e.type in LOG_ONLY:
            e.audible = False
            return
        # no tier-1 or tier-2 alert starts while the face is out of view, except the no-face alert itself
        if not view.in_view and tier < Tier.CRITICAL and e.type not in (EventType.FACE_LOST, EventType.CAMERA_AIM):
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
                d = self.cfg.distraction
                if not math.isfinite(self.d4_deadline):
                    self.d4_deadline = t + d.unresponsive_s
                    self.d4_return = 0.0
                capped_append(self.repeat_times, t, CAP_SHORT)
                # a repeat soon after a LONG_GLANCE that sounded: logged, D4 and the repeat counter armed, no sound
                if ((e.type == EventType.LONG_GLANCE and t - self.last_glance_t < d.realert_min_s)
                        or (e.type == EventType.VATS and t - self.last_glance_t < d.vats_after_glance_s)):
                    e.audible = False
                    return
                self.distraction_warning = True
                self.warning_start = t
                if e.type == EventType.LONG_GLANCE:
                    self.last_glance_t = t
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

        # the hand-over: when the no-face sound is wanted, it replaces a pending D4 and the distraction warning
        if view.no_face and view.nf_moving:
            self.distraction_warning = False
            self.d4_deadline = math.nan
        # D4: no forward-road gaze within 5 s of a distraction warning (a return of unresponsive_return_s cancels it;
        # shorter returns between looks away do not); the car known to have stopped cancels it too.  While the face is
        # out of view it holds: it fires on the face's return if the gaze is still off the road.  An absence of
        # face_gone_stop_s drops it, whatever the speed meanwhile, so it never fires minutes later on the driver
        # getting back in: moving with a live phone the hand-over above ended it at face_lost_s, so a hold this long
        # means the phone gave no live speed (none, or gone - a speed it left held, or one known before a disconnect,
        # proves nothing about now) or the car never moved (the driver left).
        if math.isfinite(self.d4_deadline):
            d = self.cfg.distraction
            if ctx.stopped:
                self.d4_deadline = math.nan
            elif view.forward_ok:
                self.d4_return += dt
                if self.d4_return >= d.unresponsive_return_s:
                    self.d4_deadline = math.nan
            elif not view.in_view:
                self.d4_return = 0.0
                if view.absent_s >= self.cfg.alerts.face_gone_stop_s:
                    self.d4_deadline = math.nan
            else:
                self.d4_return = 0.0
                if t >= self.d4_deadline:
                    t0 = self.d4_deadline - d.unresponsive_s      # the warning
                    self.d4_deadline = math.nan
                    e = Event(EventType.UNRESPONSIVE, t, t0, value=t - t0, detail="no_return", audible=ctx.critical_ok, clip=True)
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
                          value=self.cfg.drowsiness.critical_return_s, detail="no_return_critical", audible=ctx.critical_ok, clip=True)
                extra.append(e)
                self._voice(e, t, ctx, view, out)

        return self._finish(t, dt, view, ctx, extra, out, ok)

    def _finish(self, t: float, dt: float, view: AlertView, ctx: ContextState, extra: list[Event], out: AlertOutput,
                ok: bool) -> tuple[list[Event], AlertOutput]:
        # stop conditions
        a = self.cfg.alerts
        if self.distraction_warning and (view.forward_ok or ctx.stopped):
            self.distraction_warning = False
        if self.critical:
            self.clear_run = self.clear_run + dt if ok else 0.0
            if self.clear_run >= a.critical_clear_s:
                self.critical = False
                self.critical_pending = math.nan
            elif view.face_gone_s >= a.face_gone_stop_s:
                # the driver left the car (no known speed >= 10 km/h since the face went): stand down, logged
                self.critical = False
                self.critical_pending = math.nan
                self.distraction_warning = False
                self.d4_deadline = math.nan
                extra.append(Event(EventType.CRITICAL_STAND_DOWN, t, t - view.face_gone_s, value=view.face_gone_s,
                                   detail="face_gone"))

        # anti-annoyance 8: repetition gives one advisory line instead of louder beeps
        prune_before(self.repeat_times, t - self.cfg.distraction.repeat_window_s)
        if len(self.repeat_times) >= self.cfg.distraction.repeat_count:
            self.repeat_times = []
            e = Event(EventType.REPEATED_DISTRACTION, t, t, value=float(self.cfg.distraction.repeat_count), audible=ctx.alert_ok)
            extra.append(e)
            self._voice(e, t, ctx, view, out)

        # the no-face sound: wanted while the face is out of view and the car moving at the warnings' speed gate; once
        # stopped, quiet for no_face_restart_s (a sound already on is never held on by this)
        want = view.no_face and view.nf_moving
        if want and not self.nf_on and t < self.nf_quiet_until:
            want = False
        if self.nf_on and not want:
            self.nf_quiet_until = t + a.no_face_restart_s
        self.nf_on = want

        out.critical_active = self.critical
        # a distraction warning sounds at most warning_max_s (D4 keeps its own deadline)
        out.warning_active = (self.distraction_warning and t - self.warning_start < a.warning_max_s) or t < self.fatigue_until
        if self.critical:
            out.sound = SOUND_CRITICAL
            out.critical_level = min(a.critical_levels - 1, int((t - self.critical_start) / a.critical_step_s))
        elif self.nf_on:
            out.sound = SOUND_NO_FACE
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
