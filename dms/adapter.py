"""Output adapter: turns the engine core's per-frame results into DashPal's frozen BLE semantics - events (ids 0-32 with
tier, `audible`, detail, value), the continuous sound (none / warning / critical / no face), the advisory chime,
`critical_level`, and the inputs of STATUS. It reproduces today's alert-manager rules (dashpal 3.6 dms/alert_manager.py,
dms/context.py, the no-face 'moving' rule of dms/engine.py) where the architecture contract keeps them:

- `audible` = "the engine would sound it" given the speed gates and the rules, independent of mute, shadow mode and routing.
  Speed gate for advisories, warnings and MICROSLEEP (alert_ok): on from alert_gate_on_kmh (20), off after
  alert_gate_off_hold_s (2 s) below alert_gate_off_kmh (15); an unknown speed keeps the gate open (camera-only policy).
  SLEEP and UNRESPONSIVE sound at any speed. Before the attentive centre is provisional only MICROSLEEP, SLEEP,
  UNRESPONSIVE and CAMERA_AIM may be audible. LOG_ONLY tier-1 kinds (MONITORING_LIMITED) never sound. While the face is out
  of view no tier-1 / tier-2 alert starts except FACE_LOST, CAMERA_AIM and distraction warnings (a glance the runtime's
  face-lost rule attributed to a turn away is a real glance).
- Tier 1 (advisory): one chime; at most one per kind per advisory_repeat_s (600 s); never while a critical sounds.
- Tier 2 distraction warnings (LONG_GLANCE, VATS): the warning sound runs until the gaze is back on the road (for
  return_min_s, the blip tolerance, so a blink does not end it), the speed gate
  closes, the car is known to have stopped, or warning_max_s (10 s) has passed. A LONG_GLANCE within realert_min_s (15 s) of
  the last one that sounded, and a VATS within vats_after_glance_s (30 s) of it, are logged silent.
- Tier 3 (critical): starts on an audible MICROSLEEP / SLEEP / UNRESPONSIVE; critical_level steps every critical_step_s
  (2 s) up to critical_levels - 1 (3); clears after critical_clear_s (1 s) of open eyes on the road (before the centre is
  provisional, open eyes alone); stands down (CRITICAL_STAND_DOWN, detail face_gone) once the face has been gone
  face_gone_stop_s (30 s) with no known speed of stationary_kmh or more meanwhile.
- UNRESPONSIVE detail no_return (1): the alert machine's 'unresponsive' from a distraction warning whose gaze did not return
  within 3 s; eyes_closed (2): closure >= 6 s; no_return_critical (3): no open-eyed on-road gaze within critical_return_s (3 s)
  of a MICROSLEEP / SLEEP critical.
- FACE_LOST (tier 2) and the no-face sound (phone sound 6): only while a live phone reports the car moving (a known speed of
  stationary_kmh or more held no_face_move_hold_s with no_face_move_readings different values, or no_face_move_hold_max_s;
  ended by a known stop or no_face_unknown_s without a speed; never without a live phone) and the speed gate is open. Once
  stopped, the no-face sound restarts no sooner than no_face_restart_s. A wanted no-face sound ends the distraction warning.
- Shadow mode or mute: no sound and no chime; `audible` unchanged.
"""
from __future__ import annotations

import math

from . import events as E
from .events import Event


class Adapter:
    def __init__(self, cfg: dict):
        self.cfg = dict(cfg)
        self.reset()

    def reset(self):
        self.t_prev = None
        # speed context
        self.alert_ok = True
        self.alert_low_s = 0.0
        self.stop_s = 0.0
        self.stopped = False
        # no-face 'moving'
        self.nf_moving = False
        self.nf_sound_now = False
        self.speed_unknown_s = 0.0
        self.move_start_t = math.nan
        self.move_readings = 0
        self.move_last_kmh = math.nan
        self.nf_on = False
        self.nf_quiet_until = -1e9
        self.face_lost_logged = False
        self.face_lost_logged_audible = False
        # alert manager
        self.critical = False
        self.critical_start = 0.0
        self.clear_run = 0.0
        self.ok_prev = False          # the previous step's 'ok' (eyes open and on the road): the half-way critical clear
        self.critical_pending = math.nan
        self.distraction_warning = False
        self.warning_start = 0.0
        self.last_glance_t = -1e9
        self.last_advisory = {}
        self.last_voiced = None
        self.dist_unresp_prev = False
        # stand-down clock
        self.absent_s = 0.0
        self.absent_moving = False
        # monitoring limited / restored
        self.limited = False
        self.good_run = 0.0
        self.degraded_prev = False

    # ---- context
    def context(self, t, dt, speed_kmh, phone_live):
        c = self.cfg
        known = math.isfinite(speed_kmh)
        v = max(0.0, speed_kmh) if known else math.inf      # unknown: the camera-only policy (gates open)
        if v >= c["alert_gate_on_kmh"]:
            self.alert_ok, self.alert_low_s = True, 0.0
        elif self.alert_ok:
            self.alert_low_s = self.alert_low_s + dt if v < c["alert_gate_off_kmh"] else 0.0
            if self.alert_low_s >= c["alert_gate_off_hold_s"] - 1e-9:
                self.alert_ok, self.alert_low_s = False, 0.0
        stationary = known and v < c["stationary_kmh"]
        self.stop_s = self.stop_s + dt if stationary else 0.0
        self.stopped = stationary and self.stop_s >= c["stop_hold_s"] - 1e-9
        # 'moving' for the no-face rules
        phone_gone = math.isfinite(phone_live) and phone_live < 0.5
        if phone_gone:
            # no live phone: nothing out of view sounds (NaN = no link layer known: the speed alone decides)
            self.nf_moving, self.speed_unknown_s = False, 0.0
            self.move_start_t, self.move_readings = math.nan, 0
        elif known:
            self.speed_unknown_s = 0.0
            if not stationary:
                if not self.nf_moving:
                    if not math.isfinite(self.move_start_t):
                        self.move_start_t, self.move_readings = t, 1
                    elif speed_kmh != self.move_last_kmh:
                        self.move_readings += 1
                    held = t - self.move_start_t
                    if ((held >= c["no_face_move_hold_s"] - 1e-9 and self.move_readings >= c["no_face_move_readings"])
                            or held >= c["no_face_move_hold_max_s"] - 1e-9):
                        self.nf_moving = True
                        self.move_start_t, self.move_readings = math.nan, 0
            else:
                self.move_start_t, self.move_readings = math.nan, 0
                if self.stopped:
                    self.nf_moving = False
        else:
            self.move_start_t, self.move_readings = math.nan, 0
            self.speed_unknown_s += dt
            if self.speed_unknown_s >= c["no_face_unknown_s"] - 1e-9:
                self.nf_moving = False
        self.move_last_kmh = speed_kmh
        self.nf_sound_now = self.nf_moving and self.alert_ok
        return self.nf_sound_now

    # ---- voicing (today's AlertManager._voice)
    def _voice(self, e: Event, t, ready, in_view, out):
        c = self.cfg
        tier = e.tier
        if tier == 0 or not e.audible or e.type in E.LOG_ONLY:
            e.audible = False
            return
        if not in_view and tier < 3 and e.type not in ("FACE_LOST", "CAMERA_AIM") and e.type not in E.DISTRACTION_WARNINGS:
            e.audible = False
            return
        if not ready and e.type not in E.PRE_READY_AUDIBLE:
            e.audible = False
            return
        if tier == 1:
            last = self.last_advisory.get(e.type)
            if (last is not None and t - last < c["advisory_repeat_s"]) or self.critical:
                e.audible = False
                return
            self.last_advisory[e.type] = t
            out["chime"] = True
        elif tier == 2:
            if e.type in E.DISTRACTION_WARNINGS:
                if ((e.type == "LONG_GLANCE" and t - self.last_glance_t < c["realert_min_s"])
                        or (e.type == "VATS" and t - self.last_glance_t < c["vats_after_glance_s"])):
                    e.audible = False
                    return
                self.distraction_warning = True
                self.warning_start = t
                if e.type == "LONG_GLANCE":
                    self.last_glance_t = t
        elif tier == 3:
            if not self.critical:
                self.critical = True
                self.critical_start = t
                self.clear_run = 0.0
            if e.type != "UNRESPONSIVE" and not math.isfinite(self.critical_pending):
                self.critical_pending = t + c["critical_return_s"]
        self.last_voiced = e

    # ---- one step
    def step(self, t, dt, *, ready, in_view, face_lost_active, eyes_open, forward_ok, decision_gate_open, raw, speed_kmh,
             phone_live, muted, stalled=False, forward_sustained=None, context_done=False):
        """raw: list of Event (audible = the raw rule's speed condition, before the voicing rules). Returns (events, out) with
        out = dict(sound, chime, critical_level, nf_sound). context_done: the caller already ran context() for this step (the
        engine does, before it builds the raw events, so their `audible` uses this frame's speed gate)."""
        c = self.cfg
        nf_sound = self.nf_sound_now if context_done else self.context(t, dt, speed_kmh, phone_live)
        out = dict(sound=E.SOUND_NONE, chime=False, critical_level=0, nf_sound=nf_sound)
        evs = list(raw)
        # FACE_LOST: at the runtime's face-lost alert; logged again once audible if the first one was silent
        if face_lost_active and not stalled:
            aud = nf_sound and ready
            if not self.face_lost_logged or (aud and not self.face_lost_logged_audible):
                self.face_lost_logged = True
                self.face_lost_logged_audible = self.face_lost_logged_audible or aud
                evs.append(Event("FACE_LOST", t, t - self.absent_s, value=self.absent_s, audible=aud))
        elif not face_lost_active:
            self.face_lost_logged = self.face_lost_logged_audible = False
        for e in sorted(evs, key=lambda x: -x.tier):
            self._voice(e, t, ready, in_view, out)
        ok = eyes_open and (forward_ok or not ready)
        extra = []
        # F3: no open-eyed on-road gaze within critical_return_s of a closure critical
        if math.isfinite(self.critical_pending):
            if ok:
                self.critical_pending = math.nan
            elif t >= self.critical_pending - 1e-9:
                self.critical_pending = math.nan
                if eyes_open:
                    e = Event("UNRESPONSIVE", t, t - c["critical_return_s"], value=c["critical_return_s"], detail="no_return_critical",
                              audible=True)
                    extra.append(e)
                    self._voice(e, t, ready, in_view, out)
        # the no-face sound wanted: it replaces the distraction warning
        want_nf = face_lost_active and nf_sound and ready and not stalled
        if want_nf:
            self.distraction_warning = False
        back = forward_ok if forward_sustained is None else forward_sustained
        if self.distraction_warning and (back or self.stopped or not decision_gate_open or stalled):
            self.distraction_warning = False
        # the stand-down clock
        if not in_view:
            self.absent_s += dt
            if math.isfinite(speed_kmh) and speed_kmh >= c["stationary_kmh"]:
                self.absent_moving = True
        else:
            self.absent_s = 0.0
            self.absent_moving = False
        face_gone_s = 0.0 if self.absent_moving else self.absent_s
        if self.critical:
            # the first good frame counts from half-way after the last bad one (no frame-rate bias)
            self.clear_run = self.clear_run + (dt if self.ok_prev else 0.5 * dt) if ok else 0.0
            if self.clear_run >= c["critical_clear_s"] - 1e-9:
                self.critical = False
                self.critical_pending = math.nan
            elif face_gone_s >= c["face_gone_stop_s"] - 1e-9:
                self.critical = False
                self.critical_pending = math.nan
                self.distraction_warning = False
                extra.append(Event("CRITICAL_STAND_DOWN", t, t - face_gone_s, value=face_gone_s, detail="face_gone"))
        self.ok_prev = ok
        # the no-face sound with its restart quiet time
        if want_nf and not self.nf_on and t < self.nf_quiet_until:
            want_nf = False
        if self.nf_on and not want_nf:
            self.nf_quiet_until = t + c["no_face_restart_s"]
        self.nf_on = want_nf
        warning_active = self.distraction_warning and t - self.warning_start < c["warning_max_s"]
        if self.critical:
            out["sound"] = E.SOUND_CRITICAL
            out["critical_level"] = min(c["critical_levels"] - 1, int((t - self.critical_start) / c["critical_step_s"] + 1e-9))
        elif self.nf_on:
            out["sound"] = E.SOUND_NO_FACE
        elif warning_active:
            out["sound"] = E.SOUND_WARNING
        if c["shadow_mode"] or muted:
            out["sound"] = E.SOUND_NONE
            out["chime"] = False
        return evs + extra, out

    def critical_level_at(self, t):
        """The running critical's level at time t (0 when none), as step() computes it."""
        c = self.cfg
        if not self.critical:
            return 0
        return min(c["critical_levels"] - 1, int((t - self.critical_start) / c["critical_step_s"] + 1e-9))

    def tag_last(self, t):
        if self.last_voiced is None:
            return None
        return Event("NUISANCE_TAG", t, self.last_voiced.t, value=t - self.last_voiced.t, detail=self.last_voiced.type)
