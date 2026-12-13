"""DashPal 4.0 driver-monitoring engine (Python reference; the C twin is firmware/components/dms_engine/).

One FRAME (dms/frame.py: the WE2's per-frame measurements, time already in XIAO uptime seconds) plus the XIAO context in,
one EngineOut out. The engine never sees landmarks or pixels. Per frame:

  gaze outlier guard -> runtime (validity ladder, face-lost rule, attentive centre from the calibrator, driver axes)
  -> face-clipping band (dms/aim.py ClipBand; a clipped face without a gaze gets no on-road credit) -> decision layer (boundary, zones, speed-tiered single glance, VATS, glance log) -> drowsiness (EAR closure timers with
  look-down / non-frontal suspension, armed once the open-eye level rests on 30 s of samples; PERCLOS) -> PERCLOS advisory and yawns -> alert state machine -> aim watch
  (clip band, placement, face out of view at speed; aim_level) -> output adapter (BLE events, sounds, critical level, audible) -> STATUS state.

  from dms.engine import Engine
  from dms.frame import Frame, Context
  eng = Engine()                       # dms/config_default.json
  out = eng.step(frame, Context(speed_kmh=..., phone_live=1))
  out = eng.tick(t_now, ctx)           # no FRAME arrived (camera stall detection)
  out = eng.no_data(t, ctx)            # replay only: a time slot with no observation at all

DashPal rules at the engine level (each behind a config switch; reference_mode switches them off):
- learning gate (runtime.learn_gate_*): with a known speed the attentive-centre calibration (both calibrators and the
  runtime's head centre) learns only while the speed gate is open: from learn_gate_on_kmh (20), until the speed has stayed
  below learn_gate_off_kmh (15) for learn_gate_off_hold_s (2 s), as the decision layer's warning gate. While it is closed
  no sample, no face time, no shift persistence and no gap-check collection is taken (a parked driver reading a phone must
  not move the centre onto the phone). Unknown speed: it learns.
- mount quarter-turn (FRAME orient_k): when orient_k differs from the previous FRAME's, every later gaze, ray and head_R is
  in a virtual camera turned by 90 degrees, so the attentive centre, the head centre, the guard and the decision timers
  are learned again (as a forced recalibration, CALIBRATION_RESET, but the drowsiness state, the open-eye level and the
  alert machine are kept: a closure in progress keeps its timers).
- mirrored picture (FRAME bit 11): the frame is first brought back to the documented frame (Frame.unmirrored: x and the
  subject's sides flipped), so glance zones, the drive side and the eye pairing stay right on a mirrored sensor.
- closure after an off-road gaze (decision.closure_holds_offroad): a face frame inside a closure episode that began within
  drowsy.look_down_max_age_s of a readable gaze the decision layer judged off-road keeps that gaze's deviation until the
  eyes reopen (a blink inside an eyes-only glance does not end the glance). A closure after a downward look keeps the
  look-down rule (zone 'down').
- look-down or closure (dms/drowsy.py): the look-down closure cue takes its gaze only from frames read with open eyes
  (drowsy.look_down_open_z), and the raw head pitch from head_R (Frame.head_pitch_cam) feeds the calibration-free head-drop
  cue (drowsy.head_drop_*); a mount quarter-turn forgets it.
- unreadable eyes after a downward look (drowsy.look_down_unreadable): a face frame with no readable eye and no closure
  episode open, within drowsy.look_down_max_age_s of a readable gaze below the down boundary, starts a run that counts as
  off-road 'down' until a readable gaze returns or the face is lost (lids over the iris on a look at the lap, EAR still
  open). Blinks and closures are closure episodes and never start it; a closure that begins inside the run is a look-down
  closure (MICROSLEEP / SLEEP suspended, the 6 s eyes-closed UNRESPONSIVE not).
- return to the road (alerts.return_min_s) timed from half-way between the last off-road and the first on-road frame.

Time rule at the engine boundary (the C twin does the same): a FRAME (or no_data slot) whose time is not finite, or not
later than the last accepted one, is dropped before it touches any state; the output repeats the last state with no
events and dropped=True. Backward mapped times happen when the link's smallest-delay clock filter moves, and for up to
10 s after a WE2 reset (t_cap_us restarts while the filter still holds the old offset); the glue should reset its clock
filter when it sees the WE2 reboot (a new HELLO), so mapped time keeps increasing. A dropped frame is not a valid FRAME for
the liveness rule: the glue keeps calling tick(), which reports a camera stall after camera_stall_s without an accepted frame.

tick() before a stall returns a fresh output for that instant (no events, no chime: nothing is sent twice). While the
context says paused (overheat, aiming stream) the missing frames are not a stall: STATUS is 5 paused, camera_ok stays 1,
and the stall clock restarts when the pause ends.

`out.core` holds the reference-style per-frame outputs (alert state, urgency, causes, off-road, events in the reference's own
vocabulary), used by the equivalence test against the reference runtime.
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field

import numpy as np

from . import config as CFG
from . import events as E
from .adapter import Adapter
from .advisory import PerclosAdvisory, YawnDetector
from .aim import AimWatch, ClipBand, placement
from .alerts import AlertMachine
from .decision import DecisionLayer, FrameIn
from .drowsy import DrowsyMonitor
from .events import Event
from .frame import Context, Frame
from .guard import MedianGuard
from .runtime import Runtime


@dataclass
class EngineOut:
    t: float
    status: int = E.ST_BOOTING
    camera_ok: bool = True
    calibrated: bool = False
    quality: str = "lost"               # 'tracking' / 'head_only' / 'lost'
    level: str = "none"
    offroad: bool | None = None
    zone: str = ""
    category: str = ""
    dev_yaw: float = math.nan
    dev_pitch: float = math.nan
    head_yaw: float = math.nan
    head_pitch: float = math.nan
    glance_s: float = 0.0
    single_limit_s: float = math.nan
    vats_s: float = 0.0
    eye_openness: float = math.nan
    eyes_closed: int = -1               # 1 closed, 0 open, -1 no face (the LIVE bit input)
    closure_s: float = 0.0
    perclos: float = math.nan
    alert: str = "startup"
    urgency: int = 0
    degraded: bool = False
    sound: int = E.SOUND_NONE
    chime: bool = False
    critical_level: int = 0
    aim_state: int = 0
    aim_level: int = 0                  # the re-aim severity while aim_state is 2 (1 gray, 2 yellow, 3 red), else 0 (dms/aim.py)
    clip_band: int = -1                 # the held face-clipping band on a face frame with a usable landmark box, else -1
    drowsy_armed: bool = False          # closure alerts armed (the open-eye level rests on drowsy.arm_level_s of samples)
    dropped: bool = False               # this input was dropped by the time rule (no state changed)
    events: list = field(default_factory=list)
    core: dict = field(default_factory=dict)


class Engine:
    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg if cfg is not None else CFG.load()
        self.reset()

    # ---- life cycle
    def reset(self):
        """New trip: every state forgotten."""
        c = self.cfg
        self.guard = MedianGuard(c["guard"]["median_window_s"], c["guard"].get("median_frames", 0))
        self.rt = Runtime(c["runtime"], c["calibration"])
        self.dec = DecisionLayer(c["decision"])
        self.drowsy = DrowsyMonitor(c["drowsy"])
        self.alerts = AlertMachine(c["alerts"])
        self.perclos_adv = PerclosAdvisory(c["advisory"])
        self.yawn = YawnDetector(c["advisory"])
        self.aim = AimWatch(c["aim"])
        self.clip = ClipBand(c["aim"])
        self.adapter = Adapter(c["adapter"])
        self.t_prev = None
        self.t_frame = None              # last FRAME (face or not)
        self.last_gaze = (math.nan, math.nan)   # (t, dev_pitch) of the last readable gaze
        self.last_gaze_open = (math.nan, math.nan)   # the same, from a frame with open eyes (drowsy.look_down_open_z)
        self.pending_events = []
        self.limited = False
        self.good_run = 0.0
        self.onroad_since = None
        self.last_out = None
        self.t_last_in = None            # time of the last accepted step / no_data (strictly increasing)
        self.t_start = None              # first call of any kind (the stall clock's start before the first FRAME)
        self.t_paused = None             # last call that saw ctx.paused
        self.gaze_hold = None            # (t, gaze) from the last frame where the gaze model ran with a usable gaze
        self.n_dropped = 0
        self.last_in_view = False
        self.learn_open = False          # the learning gate (runtime.learn_gate_*)
        self.learn_low_s = 0.0
        self.t_learn = None
        self.orient_k = None             # orient_k of the last FRAME
        self.last_gaze_off = None        # (t, dev_yaw, dev_pitch) of the last readable-gaze frame, if the decision judged it off-road
        self.ds_closed_prev = False
        self.closure_hold = None         # (dev_yaw, dev_pitch) held through the current closure episode
        self.down_run = False            # inside an unreadable-eye run that began right after a downward look (drowsy.look_down_unreadable)
        self.zq = []                     # (t, z) of the frames of the last decision.down_lid_min_s (the fused down channel's lid term)
        self.t_run_prev = None           # time of the previous frame through the pipeline, and whether it was off-road
        self.off_prev = False

    def _down_deg(self, t, face, z, head_pitch):
        dc = self.cfg["decision"]
        if not dc.get("down_fused", False):
            return math.nan
        if not face:
            self.zq = []
            return math.nan
        self.zq = [(tq, zq) for tq, zq in self.zq if tq > t - dc["down_lid_min_s"] + 1e-9]
        self.zq.append((t, float(z)))
        zs = [zq for _, zq in self.zq]
        zmin = min(zs) if all(math.isfinite(v) for v in zs) else math.nan
        lid = 0.0
        if math.isfinite(zmin) and not self.rt.head_fb:
            lid = dc["down_lid_gain_deg"] * min(max(zmin - dc["down_lid_z0"], 0.0), dc["down_lid_zcap"])
        return -head_pitch + lid if math.isfinite(head_pitch) else math.nan

    def force_recalibration(self, t):
        """Button hold, console, app COMMAND 2, end of an aiming stream: the attentive centre is learned again, and (with
        drowsy.relearn_on_recalibration) the open-eye level and the closure-alert arming too."""
        self.rt.reset()
        if self.cfg["drowsy"].get("relearn_on_recalibration", False):
            self.drowsy.relearn()
        self.dec.reset()
        self.alerts.reset()
        self.aim.reset()
        self.clip.reset()
        self.down_run = False
        self.zq = []
        self.pending_events.append(Event("CALIBRATION_RESET", t, t))

    def _frame_changed(self, t):
        """The mount quarter-turn changed: the centres and the decision timers are learned again (see the module text)."""
        self.rt.reset()
        self.guard.reset()
        self.gaze_hold = None
        self.dec.reset()
        self.aim.reset()
        self.clip.reset()
        self.last_gaze = (math.nan, math.nan)
        self.last_gaze_open = (math.nan, math.nan)
        self.last_gaze_off = None
        self.closure_hold = None
        self.down_run = False
        self.zq = []
        self.drowsy.reset_head()
        self.pending_events.append(Event("CALIBRATION_RESET", t, t))

    def _learn_gate(self, t, v):
        """The calibration's speed gate (runtime.learn_gate_*): unknown speed or no gate = learn."""
        rc = self.cfg["runtime"]
        on = rc.get("learn_gate_on_kmh")
        dt = 0.0 if self.t_learn is None else max(0.0, t - self.t_learn)
        self.t_learn = t
        if on is None or not math.isfinite(on) or not math.isfinite(v):
            self.learn_open, self.learn_low_s = True, 0.0
            return True
        if v >= on:
            self.learn_open, self.learn_low_s = True, 0.0
        elif self.learn_open:
            self.learn_low_s = self.learn_low_s + dt if v < rc["learn_gate_off_kmh"] else 0.0
            if self.learn_low_s >= rc["learn_gate_off_hold_s"] - 1e-9:
                self.learn_open, self.learn_low_s = False, 0.0
        return self.learn_open

    def tag_last_alert(self, t):
        e = self.adapter.tag_last(t)
        if e is not None:
            self.pending_events.append(e)
        return e

    # ---- inputs
    def _time_ok(self, t):
        return math.isfinite(t) and (self.t_last_in is None or t > self.t_last_in)

    def _note_call(self, t, ctx):
        if self.t_start is None and math.isfinite(t):
            self.t_start = t
        if ctx.paused and math.isfinite(t):
            self.t_paused = t if self.t_paused is None else max(self.t_paused, t)

    def step(self, frame: Frame, ctx: Context | None = None) -> EngineOut:
        ctx = ctx or Context()
        t = float(frame.t)
        if not self._time_ok(t):
            return self._dropped(ctx)
        self._note_call(t, ctx)
        self.t_last_in = t
        self.t_frame = t
        frame = frame.unmirrored()        # bit 11: back to the documented frame (Frame.unmirrored)
        k = int(frame.orient_k)
        if self.orient_k is not None and k != self.orient_k:
            self._frame_changed(t)
        self.orient_k = k
        return self._run(t, True if frame.face else False, frame, ctx)

    def no_data(self, t, ctx: Context | None = None) -> EngineOut:
        ctx = ctx or Context()
        t = float(t)
        if not self._time_ok(t):
            return self._dropped(ctx)
        self._note_call(t, ctx)
        self.t_last_in = t
        return self._run(t, None, None, ctx)

    def _dropped(self, ctx):
        self.n_dropped += 1
        t = self.t_last_in if self.t_last_in is not None else 0.0
        out = self._hold(t, ctx)
        out.dropped = True
        return out

    def _hold(self, t, ctx):
        """A fresh output for instant t that repeats the last state: no events, no chime, the critical level and the warning
        time-out at t."""
        b = self.last_out
        if b is None:
            return EngineOut(t, status=self._status(ctx, stalled=False, face=False), eyes_closed=-1, aim_state=self.aim.state,
                             aim_level=self.aim.level)
        out = dataclasses.replace(b, t=t, events=[], chime=False, core={}, dropped=False)
        out.critical_level = self.adapter.critical_level_at(t)
        if out.sound == E.SOUND_WARNING and t - self.adapter.warning_start >= self.cfg["adapter"]["warning_max_s"]:
            out.sound = E.SOUND_NONE
        out.status = self._status(ctx, stalled=not b.camera_ok, face=self.last_in_view)
        return out

    def tick(self, t, ctx: Context | None = None) -> EngineOut:
        """Called by the XIAO when no FRAME arrived (at least every 0.5 s). Before camera_stall_s without an accepted FRAME it
        returns a fresh output for t (no events, no chime). After that it reports a camera stall: STATUS 6, camera_ok 0, and
        only the adapter's clocks run (the critical stand-down, the warning stop). While ctx.paused the missing frames are not
        a stall: STATUS 5, camera_ok 1, the adapter runs as during a stall (no warning); the stall clock
        restarts when the pause ends."""
        ctx = ctx or Context()
        t = float(t)
        if not math.isfinite(t):
            return self._hold(self.t_prev if self.t_prev is not None else 0.0, ctx)
        self._note_call(t, ctx)
        refs = [x for x in (self.t_frame, self.t_paused, self.t_start) if x is not None]
        stalled = not ctx.paused and t - max(refs) >= self.cfg["status"]["camera_stall_s"] - 1e-9
        if not stalled and not ctx.paused:
            return self._hold(t, ctx)
        dt = 0.0 if self.t_prev is None else max(0.0, t - self.t_prev)
        self.t_prev = max(t, self.t_prev) if self.t_prev is not None else t
        self.adapter.context(t, dt, ctx.speed_kmh, ctx.phone_live)
        evs, ao = self.adapter.step(t, dt, ready=self.rt.calibrated, in_view=False, eyes_open=False, forward_ok=False,
                                    decision_gate_open=True, raw=self._take_pending(), speed_kmh=ctx.speed_kmh, phone_live=ctx.phone_live,
                                    muted=ctx.muted, stalled=True, context_done=True)
        out = EngineOut(t, status=self._status(ctx, stalled=stalled, face=False), camera_ok=not stalled, calibrated=self.rt.calibrated,
                        sound=ao["sound"], chime=ao["chime"], critical_level=ao["critical_level"], aim_state=self.aim.state,
                        aim_level=self.aim.level, events=evs, eyes_closed=-1)
        out.alert = self.alerts.state
        self.last_in_view = False
        self.last_out = out
        return out

    def _take_pending(self):
        p, self.pending_events = self.pending_events, []
        return p

    # ---- the pipeline
    def _run(self, t, detected, frame, ctx):
        c = self.cfg
        t = float(t)
        dt = 0.0 if self.t_prev is None else max(0.0, t - self.t_prev)
        self.t_prev = t
        speed = ctx.speed_kmh
        # 0. the speed context first, so every event of this frame uses this frame's speed gate
        self.adapter.context(t, dt, speed, ctx.phone_live)
        learn = self._learn_gate(t, speed)
        # 1. guard + runtime
        if detected is None:
            o = self.rt.step(t, None)
            eok = np.zeros(2, bool)
        elif not detected:
            self.guard(t, None)
            self.gaze_hold = None
            o = self.rt.step(t, False, learn=learn)
            eok = np.zeros(2, bool)
        else:
            eok = frame.eye_ok()
            if frame.gaze_skipped:
                # the gaze model did not run on this frame: reuse the last gaze (guard untouched) if it is fresh enough
                hold = self.gaze_hold
                ok_hold = hold is not None and t - hold[0] <= c["guard"]["gaze_hold_max_s"] + 1e-9 and bool(np.any(eok))
                g = hold[1] if ok_hold else None
            else:
                g_raw = frame.gaze_vec()
                if g_raw is not None and bool(np.any(eok)):
                    g = self.guard(t, g_raw)
                    self.gaze_hold = (t, g)
                else:
                    self.guard(t, None)
                    self.gaze_hold = None
                    g = g_raw
            o = self.rt.step(t, True, g, frame.head_mat(), frame.lid_pair(), eok, frame.resid if math.isfinite(frame.resid) else None,
                             frame.ray_vec(), learn=learn)
        face = bool(detected)
        # the face-clipping band from the landmark box (dms/aim.py ClipBand: a few float operations, no new input)
        clip_band = self.clip.step(t, frame.lm_box if face else None)
        # a clipped face (some side past aim.clip_none_box on this frame) with no gaze reading gets no on-road credit: the
        # vision board withholds the gaze past its cut-off, and the head pose near the edge is degraded (docs/CLIP_BENCH.md)
        no_credit = face and self.clip.raw >= 1 and not o.gaze_ok
        # 2. drowsiness with the suspension cues (before the decision layer: a look-down closure is an off-road glance)
        dc = c["drowsy"]
        rd = frame.r_drowsy_val() if face else None
        if o.gaze_ok and math.isfinite(o.dev_pitch):
            self.last_gaze = (t, o.dev_pitch)
            # drowsy.look_down_open_z: the closure cue takes its gaze only from frames whose eyes were open (relative closure
            # against the open level so far under the limit); a gaze read through closing lids reads low
            oz = dc.get("look_down_open_z")
            zp = self.drowsy.z_of(rd) if oz is not None else math.nan
            if oz is None or not (math.isfinite(zp) and zp >= oz):
                self.last_gaze_open = (t, o.dev_pitch)
        ld = dc.get("look_down_deg")
        b_down = self.dec.gaze_bounds()[3] if ld is None or not math.isfinite(ld) else ld   # the look-down cue's own limit (null = the gaze down boundary)
        age = dc["look_down_max_age_s"] + 1e-9
        look_down = math.isfinite(self.last_gaze[0]) and t - self.last_gaze[0] <= age and self.last_gaze[1] < -b_down
        look_down_open = (math.isfinite(self.last_gaze_open[0]) and t - self.last_gaze_open[0] <= age
                          and self.last_gaze_open[1] < -b_down)
        # unreadable-eye downward fallback: a readable gaze or a frame without a face ends the run; a closure that begins
        # inside the run is a look-down closure (the driver is still taken to be looking down)
        if o.gaze_ok or o.level != "head":
            self.down_run = False
        look_cue = look_down_open or self.down_run
        hdd = dc.get("head_down_deg")
        b_head = c["decision"]["head_deg"][3] if hdd is None or not math.isfinite(hdd) else hdd   # the head-down cue's own limit (null = the head down boundary)
        head_down = math.isfinite(o.head_pitch) and o.head_pitch < -b_head
        yaw_cam = frame.head_yaw_cam() if face else math.nan
        non_frontal = face and math.isfinite(yaw_cam) and abs(yaw_cam) > dc["non_frontal_yaw_deg"]
        hp_raw = frame.head_pitch_cam() if face else math.nan
        ds = self.drowsy.step(t, rd, look_down_at_onset=look_cue, head_down=head_down, non_frontal=non_frontal, face=face, head_pitch=hp_raw)
        # the run starts on a face frame with no readable eye and no closure episode open (blinks and closures are episodes:
        # they belong to the closure path), within look_down_max_age_s of a readable gaze below the down boundary
        if (dc.get("look_down_unreadable", False) and not self.down_run and o.level == "head" and not ds.closed and look_down):
            self.down_run = True
        pc = ds.perclos.get(c["alerts"]["perclos_window_s"], math.nan)
        # the fused down estimate (decision.down_fused): degrees below the learned resting head pose plus a lid term from the
        # relative closure's minimum over the last down_lid_min_s (a blink adds nothing). It feeds only the decision layer's
        # third channel, nothing in the drowsiness path
        down_deg = self._down_deg(t, face, ds.z / ds.k if math.isfinite(ds.z) else math.nan, o.head_pitch)
        # 3. decision (a closure that began right after a downward look, with no readable gaze, is eyes off the road: down;
        # one that began right after another off-road gaze keeps that gaze until the eyes reopen)
        if ds.closed and not self.ds_closed_prev:
            lg = self.last_gaze_off
            fresh = lg is not None and t - lg[0] <= dc["look_down_max_age_s"] + 1e-9
            self.closure_hold = (lg[1], lg[2]) if (fresh and c["decision"].get("closure_holds_offroad", False)) else None
        elif not ds.closed:
            self.closure_hold = None
        self.ds_closed_prev = bool(ds.closed)
        force_down = bool((ds.lookdown_closure or self.down_run) and o.level == "head")
        lvl, dy, dp = o.level, o.dev_yaw, o.dev_pitch
        if not force_down and self.closure_hold is not None and o.level == "head":
            lvl, dy, dp = "both", self.closure_hold[0], self.closure_hold[1]
        d = self.dec.step(FrameIn(o.t, o.data, bool(o.calibrated), lvl, dy, dp, o.head_yaw, o.head_pitch,
                                  bool(o.lost_off), speed, force_down, no_credit, down_deg))
        if o.gaze_ok and math.isfinite(o.dev_yaw) and math.isfinite(o.dev_pitch):
            self.last_gaze_off = (t, o.dev_yaw, o.dev_pitch) if d.offroad is True else None
        # 4. alert machine
        face_ev = [e[0] for e in o.events if e[0].startswith("face_lost")]
        a = self.alerts.step(t, o.calibrated, d.active, d.offroad, ds.events, ds.closed, face_ev, o.level, pc,
                             d.single_limit_s if d.offroad is True else math.nan)
        # 5. advisory and yawns
        raw = self._take_pending()
        ac = c["advisory"]
        y = self.yawn.step(t, frame.mar if face else None)
        if y is not None:
            raw.append(Event("YAWN", t, y[2], value=y[3]))
        if ac["perclos_advisory"]:
            pa = self.perclos_adv.step(t, ds.perclos.get(ac["perclos_advisory_window_s"], math.nan), self.yawn.recent(t))
            if pa is not None:
                raw.append(Event("FATIGUE_DROWSY", t, t - ac["perclos_advisory_window_s"], value=100.0 * pa[2], audible=self.adapter.alert_ok,
                                 extra=dict(limit=pa[3])))
        # 6. raw BLE events from the core
        for kind, te, onset, dur in o.events:
            if kind == "calibrated":
                raw.append(Event("CALIBRATED", te, onset, value=dur))
            elif kind == "calibrated_head":
                raw.append(Event("CALIBRATED", te, onset, value=dur, detail="head_only"))
        for kind, te, val in o.cal_events:
            if kind == "recalibrated_mount":
                raw.append(Event("CAMERA_BUMP", te, te, value=val))
                raw.append(Event("RECENTRED", te, te, value=val, detail="bump"))
            elif kind in ("recalibrated_gap", "recalibrated_young", "recalibrated_shift"):
                raw.append(Event("RECENTRED", te, te, value=val, detail=kind.split("_")[1]))
        for e in d.events:
            if e.kind == "distraction_start":
                typ = "LONG_GLANCE" if e.cause == "long_glance" else "VATS"
                raw.append(Event(typ, e.t, e.t_onset, value=e.detail, detail=d.zone if typ == "LONG_GLANCE" else "",
                                 audible=self.adapter.alert_ok))
            elif e.kind == "glance":
                raw.append(Event("GLANCE", e.t, e.t_onset, value=e.detail, detail=e.cause))
        for e in ds.events:
            if e.kind == "microsleep":
                raw.append(Event("MICROSLEEP", e.t, e.onset, value=e.duration, audible=self.adapter.alert_ok))
            elif e.kind == "sleep":
                raw.append(Event("SLEEP", e.t, e.onset, value=e.duration, audible=True))
            elif e.kind == "unresponsive":
                raw.append(Event("UNRESPONSIVE", e.t, e.onset, value=e.duration, detail="eyes_closed", audible=True))
        if a.distraction_unresponsive and not self.adapter.dist_unresp_prev:
            t0 = self.alerts.dist_on if self.alerts.dist_on is not None else t
            raw.append(Event("UNRESPONSIVE", t, t0, value=t - t0, detail="no_return", audible=True))
        self.adapter.dist_unresp_prev = a.distraction_unresponsive
        # monitoring limited / restored (head-only view, or the runtime's head-only calibration fallback)
        # a gaze-skipped frame (no gaze model output of its own) blocks the start only while the held gaze is still fresh
        skipped = face and frame.gaze_skipped and self.gaze_hold is not None and t - self.gaze_hold[0] <= c["guard"]["gaze_hold_max_s"] + 1e-9
        head_fb = bool(self.rt.head_fb)
        if (a.degraded or head_fb) and not self.limited and not ds.closed and not skipped:   # closed eyes are a closure, not a head-only view
            self.limited = True
            hs = self.alerts.head_since if self.alerts.head_since is not None else t
            raw.append(Event("MONITORING_LIMITED", t, hs, value=t - hs, detail="head_only", audible=self.adapter.alert_ok))
            self.good_run = 0.0
        elif self.limited:
            self.good_run = self.good_run + dt if (o.level in ("both", "one") and not head_fb) else 0.0
            if self.good_run >= c["adapter"]["restored_hold_s"] - 1e-9:
                self.limited = False
                raw.append(Event("MONITORING_RESTORED", t, t - self.good_run))
        # 7. aim watch
        ac2 = c["aim"]
        in_view = o.data == "face"
        observed = in_view and (not math.isfinite(speed) or speed >= ac2["observe_min_kmh"])
        if observed and math.isfinite(o.head_yaw) and math.isfinite(o.head_pitch):
            observed = abs(o.head_yaw) <= ac2["watch_head_deg"] and abs(o.head_pitch) <= ac2["watch_head_deg"]
        place, limit = (math.nan, -1)
        if face:
            ypr = frame.head_ypr_deg
            place, limit = placement(ac2, frame.lm_box, frame.img_w, frame.img_h, frame.iod_px, ypr[0], ypr[1], ypr[2], frame=False)
        # the face out of view while the car is known to be moving counts as bad placement (part 'no_face')
        face_out = self.adapter.face_out_moving(self.rt.lost_alert, bool(o.calibrated))
        # a clipped face counts by its band while the speed allows observing (no head-pose gate, no need to be tracked)
        clip_observed = face and clip_band >= 0 and (not math.isfinite(speed) or speed >= ac2["observe_min_kmh"])
        r_aim = self.aim.step(t, dt, observed, place, limit, face_out, clip_band, clip_observed)
        if r_aim is not None:
            raw.append(Event("CAMERA_AIM", t, r_aim[1], value=r_aim[2], detail=r_aim[3], audible=True))
        # 8. adapter
        if d.offroad is False:
            if self.onroad_since is None:
                # the return starts half-way between the last off-road frame and this one (no frame-rate bias)
                self.onroad_since = 0.5 * (self.t_run_prev + t) if (self.off_prev and self.t_run_prev is not None) else t
        elif d.offroad is True or detected is not None:
            self.onroad_since = None if d.offroad is not False else self.onroad_since
        self.t_run_prev, self.off_prev = t, d.offroad is True
        rmin = c["alerts"].get("return_min_s", 0.0)
        sustained = self.onroad_since is not None and t - self.onroad_since >= rmin - 1e-9
        eyes_open = face and not ds.closed
        evs, ao = self.adapter.step(t, dt, ready=bool(o.calibrated), in_view=in_view, eyes_open=eyes_open,
                                    forward_ok=d.offroad is False, decision_gate_open=d.gate_open, raw=raw, speed_kmh=speed,
                                    phone_live=ctx.phone_live, muted=ctx.muted, forward_sustained=sustained, context_done=True)
        self.last_in_view = in_view
        quality = "lost" if o.level in ("lost", "none") else "head_only" if o.level == "head" else "tracking"
        out = EngineOut(t, status=self._status(ctx, stalled=False, face=in_view), camera_ok=True, calibrated=bool(o.calibrated), quality=quality,
                        level=o.level, offroad=d.offroad, zone=d.zone, category=d.category, dev_yaw=o.dev_yaw, dev_pitch=o.dev_pitch,
                        head_yaw=o.head_yaw, head_pitch=o.head_pitch, glance_s=d.glance_s, single_limit_s=d.single_limit_s, vats_s=d.vats_s,
                        eye_openness=(1.0 - ds.z) if math.isfinite(ds.z) else math.nan,
                        eyes_closed=(-1 if not face else 1 if ds.closed else 0 if rd is not None else -1), closure_s=ds.counted_s, perclos=pc, alert=a.state,
                        urgency=a.urgency, degraded=a.degraded, sound=ao["sound"], chime=ao["chime"], critical_level=ao["critical_level"],
                        aim_state=self.aim.state, aim_level=self.aim.level, clip_band=clip_band, drowsy_armed=ds.armed, events=evs)
        out.core = self._core(o, d, ds, a)
        self.last_out = out
        return out

    def _status(self, ctx, stalled, face):
        if not ctx.link_up:
            return E.ST_BOOTING
        if ctx.paused:
            return E.ST_PAUSED
        if stalled:
            return E.ST_CAMERA_ERROR
        if not face:
            return E.ST_NO_FACE
        if not self.rt.calibrated:
            return E.ST_CALIBRATING
        if self.aim.state == self.cfg["status"]["limited_aim_state"]:
            return E.ST_LIMITED
        return E.ST_MONITORING

    @staticmethod
    def _core(o, d, ds, a):
        """Reference-style outputs (the reference DriverMonitor's dict keys and event vocabulary)."""
        ev = []
        for kind, te, onset, dur in o.events:
            if kind in ("calibrated", "face_lost_start", "face_lost_end"):
                ev.append(dict(source="runtime", kind=kind, t=te, onset=onset))
        for e in d.events:
            if e.kind != "glance":
                ev.append(dict(source="decision", kind=e.kind, cause=e.cause, t=e.t, onset=e.t_onset, detail=e.detail))
        for e in ds.events:
            ev.append(dict(source="drowsy", kind=e.kind, t=e.t, onset=e.onset, duration=e.duration))
        for k, te, st in a.events:
            ev.append(dict(source="alert", kind=k, t=te, state=st))
        return dict(t=o.t, face=o.data == "face", level=o.level, degraded=a.degraded, calibrated=o.calibrated, centre=o.centre,
                    dev_yaw=o.dev_yaw, dev_pitch=o.dev_pitch, dev_total=o.dev_total, head_yaw=o.head_yaw, head_pitch=o.head_pitch,
                    head_total=o.head_total, offroad=d.offroad, zone=d.zone, category=d.category, glance_s=d.glance_s, vats_s=d.vats_s,
                    eye_openness=(1.0 - ds.z) if math.isfinite(ds.z) else math.nan, closed=ds.closed,
                    blink_rate_per_min=ds.blink_rate_per_min, perclos=dict(ds.perclos), alert=a.state, urgency=a.urgency,
                    causes=a.causes, events=ev)
