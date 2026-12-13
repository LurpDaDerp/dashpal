"""Runtime: validity ladder, face-lost rule with the hand-over-lens guard, fused off-road signal (gaze OR head) and
roll-compensated driver axes. Ported from the reference runtime (gaze-deploy dms/runtime_v2.py with dms/centre.py), product
path only: ladder on, face-lost rule 'extrap', fusion 'rule', roll compensation on, no lid cue, no logistic fusion, no
openness closure timers (drowsiness is dms/drowsy.py). The gaze centre comes from the calibrator (dms/calibration.py).

Per frame: t (s), detected (True / False / None = no observation), gaze (unit, camera frame, after the outlier guard),
head_R (3x3, X_cam = R X_head, head forward = R (0, 0, -1)), lid (2,) raw aperture per eye [subject right, left], eye_ok (2,)
readable flags, resid (unused while resid_max is inf), ray (camera -> face unit ray).

Levels: 'both' / 'one' (readable open eyes with a finite gaze), 'head' (no readable open eye; the head channel decides),
'lost' (no usable face), 'none' (no observation). All timers count seconds from the timestamps.

DashPal addition, head-pose calibration fallback (runtime.head_fallback; off in reference mode). The reference calibrates
only from readable-eye frames, so a driver whose eyes are never readable (dark sunglasses, infrared glare) never gets a
centre. Here a second calibrator (same class and settings: decaying histogram mode refined by the median within 8 deg, the
head-motion gate; no mount-shift, young or gap checks) learns the resting head direction from the head-forward vector of
every face frame with a valid head rotation, while the runtime is not calibrated. With the fallback on, the normal calibration
needs startup_s of readable-eye face time in the gaze calibrator (not only one readable-eye sample, as in the reference). When
the runtime has startup_s of face time but not that much readable-eye data and the head calibrator is calibrated, the runtime
calibrates in head-only mode:
the head centre and the head's resting roll (a decayed mean of the sampled head rotations, tau_s) come from the head
calibrator, the gaze deviation is not used (off-road is decided by the head boundary only), and the runtime reports the
event 'calibrated_head'. Readable-eye frames keep feeding the gaze calibrator; once it has head_fallback_handover_s of
readable-eye face time (decayed with tau_s: see Calibrator.recent_face_s; with head_fallback_handover_recent false, the
lifetime face time) and, with head_fallback_handover_agree, the head direction on the gaze samples (the gaze calibrator's
decayed mean head-forward vector) lies within the head boundary (degraded_thr_deg - head_hysteresis_deg) of the head-only
centre, the gaze centre takes over (event 'head_fallback_end') and the normal path runs. Sparse readable moments spread over
many minutes (light under sunglasses on short downward glances) therefore never hand over to a centre learned only from them.

Learning gate (DashPal): step(..., learn=False) feeds nothing: no calibrator sample, no face time, no shift persistence, no
gap-check collection and no runtime centre sample (the engine closes it with a known speed under 20 km/h); the calibrator
still notes the face for its gap check.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from . import geometry as G
from .calibration import Calibrator

EPS_T = 1e-6
FWD = G.FWD
DOWN = G.DOWN


@dataclass
class RuntimeOut:
    t: float
    data: str                    # 'face', 'face_lost' or 'none'
    calibrated: bool
    centre: np.ndarray
    dev_yaw: float
    dev_pitch: float
    dev_total: float
    offroad: bool
    level: str = "none"
    head_yaw: float = math.nan
    head_pitch: float = math.nan
    head_total: float = math.nan
    lid_rel: float = math.nan
    channel: str = ""
    lost_off: bool = False
    roll_g: float = math.nan
    events: list = field(default_factory=list)    # (kind, t, t_onset, duration)
    cal_events: list = field(default_factory=list)  # calibrator events (kind, t, value)
    gaze_ok: bool = False


class Runtime:
    def __init__(self, rcfg: dict, ccfg: dict):
        self.c = dict(rcfg)
        for k, v in (("fusion", "rule"), ("lost_motion_mode", "extrap"), ("extrap_to", "first_lost")):
            if self.c.get(k, v) != v:
                raise ValueError(f"runtime {k} {self.c.get(k)!r} is not ported (only {v!r})")
        if not self.c.get("ladder", True) or not self.c.get("face_lost_rule", True) or not self.c.get("roll_comp", True):
            raise ValueError("runtime: ladder, face_lost_rule and roll_comp must be on (the only ported path)")
        self.cal = Calibrator(ccfg)
        self.head_fb_on = bool(self.c.get("head_fallback", False))
        hc = dict(ccfg)
        hc.update(shift="off", young_s=0.0, gap_check=False)
        self.hcal = Calibrator(hc)
        self.tau_fb = float(ccfg["tau_s"])
        self.reset()

    def reset(self):
        self.buf_t, self.buf_g = deque(), deque()
        self.hbuf_t, self.hbuf_g, self.hbuf_R = deque(), deque(), deque()
        self.lbuf_t, self.lbuf_v = deque(), deque()
        self.centre = self.Qc = self.hcentre = self.Qh = self.R_rest = None
        self.phi_g = self.phi_h = 0.0
        self.lid_level = None
        self.t_update = self.t_sample = -math.inf
        self.t_due = -math.inf            # next sample due on the sample_dt_s grid (runtime.sample_grid)
        self.data_time, self.calibrated = 0.0, False
        self.t_last = self.t_data = None
        self.prev = {}
        self.prev_face = None
        self.off_on = None
        self.lost_on, self.lost_alert = None, False
        self.lost_off, self.lost_done, self.lost_tl = False, False, None
        self.motion = deque()
        self.t_face = None
        self._ray = None
        self._cal_ev = []
        self.cal.reset()
        # head-pose fallback
        self.hcal.reset()
        self.head_fb = False
        self.fb_face0 = 0.0
        self.fb_Rs, self.fb_Rm, self.fb_Rt = np.zeros((3, 3)), 0.0, None

    # ---- run endings
    def _end_off(self, t, ev):
        self.off_on = None

    def _end_lost(self, t, ev):
        if self.lost_alert:
            ev.append(("face_lost_end", t, self.lost_on, t - self.lost_on))
        self.lost_on, self.lost_alert = None, False
        self.lost_off = self.lost_done = False
        self.lost_tl = None

    def _gap(self, t, ev):
        if self.t_data is not None and t - self.t_data > self.c["gap_reset_s"]:
            self._end_off(self.t_data, ev)
            self._end_lost(self.t_data, ev)
            self.prev = {}
            self.prev_face = None
            self.motion.clear()

    # ---- centres
    def _feed(self, t, g, R, lid2):
        cs = self.cal.step(t, gaze=g, head=None if R is None else R @ FWD, ray=self._ray)
        self._cal_ev.extend(cs.events)
        c = self.c
        gate = c["threshold_deg"] if c.get("centre_gate_deg") is None else c["centre_gate_deg"]
        # runtime.sample_grid: samples due on a sample_dt_s grid (one per 0.2 s on average at any frame rate; the grid restarts
        # at the frame after a gap of a whole period or more); off (the reference): sample_dt_s since the last sample
        due = (t >= self.t_due - EPS_T) if c.get("sample_grid", False) else (t - self.t_sample >= c["sample_dt_s"] - EPS_T)
        if g is not None and due and (not self.calibrated or self.centre is None or G.ang_deg(g, self.centre) <= gate):
            self.buf_t.append(t)
            self.buf_g.append(g)
            self.t_sample = t
            nxt = self.t_due + c["sample_dt_s"]
            self.t_due = nxt if nxt > t + EPS_T else t + c["sample_dt_s"]
            if R is not None:
                self.hbuf_t.append(t)
                self.hbuf_g.append(R @ FWD)
                self.hbuf_R.append(R)
            if lid2 is not None:
                self.lbuf_t.append(t)
                self.lbuf_v.append(lid2)
        for bt, bvs in ((self.buf_t, (self.buf_g,)), (self.hbuf_t, (self.hbuf_g, self.hbuf_R)), (self.lbuf_t, (self.lbuf_v,))):
            while bt and bt[0] < t - c["window_s"]:
                bt.popleft()
                for bv in bvs:
                    bv.popleft()
        if self.buf_t and t - self.t_update >= c["update_dt_s"] - EPS_T:
            self._estimate(t)

    def _estimate(self, t):
        c = self.c
        # the runtime's own gaze median is replaced by the calibrator's centre (the reference computes it, then overwrites it)
        own = G.smedian(np.array(self.buf_g), init=self.centre)
        self.centre = own
        self.Qc = G.q_of_rt(self.centre)
        if self.hbuf_g and not self.head_fb:
            self.hcentre = G.smedian(np.array(self.hbuf_g), init=self.hcentre)
            self.Qh = G.q_of_rt(self.hcentre)
            self.R_rest = G.mean_rotation(np.array(self.hbuf_R))
            dn = self.R_rest @ DOWN
            self.phi_g = G.roll_of(self.Qc, dn)
            self.phi_h = G.roll_of(self.Qh, dn)
        if len(self.lbuf_v) >= c["lid_min_samples"]:
            L = np.array(self.lbuf_v, float)
            self.lid_level = np.array([np.nanquantile(L[:, e], c["lid_q"]) if np.isfinite(L[:, e]).any() else np.nan for e in range(2)])
        self.t_update = t
        cc = self.cal.centre
        if cc is not None:
            self.centre = cc.copy()
            self.Qc = G.q_of_rt(self.centre)
            if self.R_rest is not None:
                self.phi_g = G.roll_of(self.Qc, self.R_rest @ DOWN)

    # ---- head-pose fallback
    def _feed_head(self, t, R):
        """Feed the head calibrator (only while the runtime is not calibrated, or in head-only mode)."""
        if not self.head_fb_on or (self.calibrated and not self.head_fb) or R is None:
            return
        h = R @ FWD
        self.hcal.step(t, gaze=h, head=h, ray=self._ray)
        if self.hcal.t_sample == t:
            if self.fb_Rt is not None:
                f = math.exp(-max(0.0, t - self.fb_Rt) / self.tau_fb)
                self.fb_Rs = self.fb_Rs * f
                self.fb_Rm *= f
            self.fb_Rt = t
            self.fb_Rs = self.fb_Rs + R
            self.fb_Rm += 1.0

    def _fb_head_centre(self):
        """Head centre, its deviation frame and the resting roll from the head calibrator."""
        self.hcentre = self.hcal.centre.copy()
        self.Qh = G.q_of_rt(self.hcentre)
        if self.fb_Rm > 0:
            dn = G.mean_rotation(self.fb_Rs[None] / self.fb_Rm) @ DOWN
            self.phi_h = G.roll_of(self.Qh, dn)

    def _eyes_ready(self):
        """Enough readable-eye data for the normal (gaze) calibration. The reference needs one readable-eye sample in the
        window. With the head fallback on (product), the gaze calibrator must also have startup_s of readable-eye face time:
        otherwise a short burst of readable eyes (flickering eye flags behind sunglasses or glare) would fix the centres at
        the pose of that burst. Until then the head fallback calibrates."""
        if not self.buf_g:
            return False
        return not self.head_fb_on or self.cal.face_s >= self.c["startup_s"] - EPS_T

    def _fallback(self, t, ev):
        """Start or end head-only mode (face frames, after the feeds)."""
        c = self.c
        if not self.head_fb_on:
            return
        if not self.calibrated:
            if (self.data_time >= c["startup_s"] - EPS_T and not self._eyes_ready() and self.hcal.calibrated
                    and self.hcal.centre is not None):
                self.calibrated = True
                self.head_fb = True
                self.fb_face0 = self.cal.face_s
                self._fb_head_centre()
                ev.append(("calibrated_head", t, t, self.data_time))
            return
        if not self.head_fb:
            return
        # the gaze path takes over once the gaze calibrator has head_fallback_handover_s of readable-eye face time in all
        # (before or after the fallback began: the same amount the normal calibration needs)
        face_s = self.cal.recent_face_s(t) if c.get("head_fallback_handover_recent", False) else self.cal.face_s
        if face_s >= c["head_fallback_handover_s"] - EPS_T and self.cal.centre is not None and self._head_agrees():
            self.head_fb = False
            self._estimate(t)
            ev.append(("head_fallback_end", t, t, self.cal.face_s - self.fb_face0))
        elif self.hcal.t_update == t and self.hcal.centre is not None:
            self._fb_head_centre()

    def _head_agrees(self):
        """Hand-over check: the head direction on the gaze calibrator's samples agrees with the head-only centre."""
        c = self.c
        if not c.get("head_fallback_handover_agree", False):
            return True
        h = self.cal.head_L.dir()
        if h is None or self.hcentre is None:
            return False
        return G.ang_deg(h, self.hcentre) <= c["degraded_thr_deg"] - c["head_hysteresis_deg"] + 1e-9

    # ---- face-lost rule
    def _motion_at_loss(self, t1):
        c = self.c
        if self.t_face is None or not self.motion or t1 - self.t_face > c["lost_pre_s"] + EPS_T:
            return None
        tf = self.t_face
        tl = 0.5 * (tf + t1)
        T = np.array([m[0] for m in self.motion])
        M = np.array([m[1] for m in self.motion])
        sel = T >= tf - c["slope_win_s"] - EPS_T
        if sel.sum() < 2:
            sel = np.zeros(len(T), bool)
            sel[-2:] = True
            if len(T) < 2 or tf - T[-2] > 2.0 * c["slope_win_s"] + EPS_T:
                sel[:] = False
        rate = 0.0
        if sel.sum() >= 2:
            tt, mm = T[sel], M[sel]
            dt = tt - tt.mean()
            den = float((dt * dt).sum())
            rate = float((dt * (mm - mm.mean())).sum() / den) if den > 0 else 0.0
        m_f = float(M[-1])
        m_l = m_f + max(0.0, rate) * min(t1 - tf, c["extrap_max_s"])
        k = T >= tl - c["lost_pre_s"] - EPS_T
        win = M[k]
        lo = float(win.min()) if len(win) else m_f
        # how far the camera-to-face ray moved in the same window (the largest angle from the last ray), against the head's
        # own movement there: a knocked camera moves head, gaze and ray together, a head turn leaves the ray nearly still
        rays = [m[2] for m, kk in zip(self.motion, k) if kk]
        ray_move = 0.0
        if rays and rays[-1] is not None:
            ray_move = max((G.ang_deg(r, rays[-1]) for r in rays if r is not None), default=0.0)
        head_move = max(float(win.max()) if len(win) else m_f, m_l) - min(lo, m_l)
        return m_l - min(lo, m_l), rate, m_l, ray_move, head_move

    def _attribute_loss(self, t1):
        c = self.c
        mo = self._motion_at_loss(t1)
        if not self._attribute_loss_motion(mo):
            return False
        # the ray test (runtime.lost_ray_frac; null = off): no turn when the face moved in the picture as much as the head turned
        if c.get("lost_ray_frac") is not None and mo is not None:
            return mo[3] <= max(c["lost_ray_min_deg"], c["lost_ray_frac"] * mo[4]) + 1e-9
        return True

    def _attribute_loss_motion(self, mo):
        c = self.c
        if c.get("lost_guard_deg") is not None:
            if not (mo is not None and mo[2] >= c["lost_guard_deg"] - 1e-9):
                return False
        if self.off_on is not None and c["lost_continue"]:
            return True
        if mo is None:
            return False
        far = c.get("lost_far_deg")
        if far is not None and mo[2] >= far - 1e-9:
            return True                 # the head was already past the head-zone boundary at the loss (extrapolated)
        return mo[0] >= c["lost_motion_deg"] - 1e-9

    # ---- one frame
    def step(self, t, detected, gaze=None, head_R=None, lid=None, eye_ok=None, resid=None, ray=None, learn=True) -> RuntimeOut:
        c, ev = self.c, []
        self._cal_ev = []
        t = float(t)
        if self.t_last is not None and t <= self.t_last:
            raise ValueError(f"timestamps must increase ({t} after {self.t_last})")
        self.t_last = t
        self._ray = ray if (detected is not None and bool(detected)) else None
        self._gap(t, ev)
        face = detected is not None and bool(detected)
        g = None if gaze is None else np.asarray(gaze, float)
        gfin = g is not None and bool(np.isfinite(g).all())
        R = None if head_R is None else np.asarray(head_R, float).reshape(3, 3)
        if R is not None and not (face and np.isfinite(R).all()):
            R = None
        lid2 = None
        if lid is not None and face:
            lv = np.broadcast_to(np.asarray(lid, float), (2,)).copy()
            lv[~(np.isfinite(lv) & (lv > 0))] = np.nan
            lid2 = lv if np.isfinite(lv).any() else None
        eok = np.ones(2, bool) if eye_ok is None else np.asarray(eye_ok, bool).reshape(2)
        lid_rel_e = np.full(2, np.nan)
        if lid2 is not None and self.lid_level is not None:
            with np.errstate(invalid="ignore", divide="ignore"):
                lid_rel_e = lid2 / np.where(self.lid_level > 0, self.lid_level, np.nan)
        if not face:
            level = "lost"
        elif resid is not None and math.isfinite(float(resid)) and float(resid) > c["resid_max"]:
            level = "lost"
        else:
            open_e = eok & ~(np.isfinite(lid_rel_e) & (lid_rel_e < c["lid_closed_frac"]))
            n_open = int(open_e.sum()) if gfin else 0
            level = "both" if n_open == 2 else "one" if n_open == 1 else ("head" if R is not None else "lost")
        if detected is None:
            level = "none"
        gaze_ok = level == "both" or (level == "one" and c["one_eye_policy"] == "gaze")
        use_g = gaze_ok and not self.head_fb          # head-only mode: the gaze deviation is not used
        lid_rel = float(np.nanmean(lid_rel_e[eok])) if np.isfinite(lid_rel_e[eok]).any() else math.nan
        dy = dp = dt_ = math.nan
        hy = hp = ht = math.nan
        chan = ""
        data = "none" if detected is None else ("face" if level in ("both", "one", "head") else "face_lost")
        if data != "none":
            if data == "face":
                if gaze_ok:
                    g = g / np.linalg.norm(g)
                self._end_lost(t, ev)
                if self.prev_face is not None:
                    self.data_time += t - self.prev_face
                if use_g and self.centre is not None:
                    dy, dp = G.deviation(self.Qc, g, self.phi_g)
                    dt_ = G.ang_deg(g, self.centre)
                if R is not None and self.hcentre is not None:
                    h = R @ FWD
                    hy, hp = G.deviation(self.Qh, h, self.phi_h)
                    ht = G.ang_deg(h, self.hcentre)
                if self.calibrated:
                    open_run = self.off_on is not None
                    chans = []
                    if use_g:
                        chans.append(("g", dt_, c["threshold_deg"], c["threshold_deg"] - c["hysteresis_deg"]))
                    if not use_g and math.isfinite(ht):
                        chans.append(("d", ht, c["degraded_thr_deg"], c["degraded_thr_deg"] - c["head_hysteresis_deg"]))
                    elif math.isfinite(ht) and math.isfinite(c["head_thr_deg"]):
                        chans.append(("h", ht, c["head_thr_deg"], c["head_thr_deg"] - c["head_hysteresis_deg"]))
                    over = [(n, v, en) for (n, v, en, lv) in chans if v > (lv if open_run else en)]
                    chan = "".join(n for n, _, _ in over)
                    if over:
                        if self.off_on is None:
                            on = []
                            for n, v, en in over:
                                p = self.prev.get(n)
                                on.append(_cross(p[0], p[1], t, v, en) if p is not None and p[1] < en else t)
                            self.off_on = min(on)
                    elif open_run:
                        self._end_off(t, ev)
                    self.prev = {n: (t, v) for (n, v, _, _) in chans}
                if learn:
                    self._feed(t, g if gaze_ok else None, R if gaze_ok else None, lid2 if gaze_ok else None)
                    self._feed_head(t, R)
                else:
                    cs = self.cal.step(t, gaze=g if gaze_ok else None, head=None, ray=None, learn=False)
                    self._cal_ev.extend(cs.events)
                if not self.calibrated and self.data_time >= c["startup_s"] - EPS_T and self._eyes_ready():
                    self.calibrated = True
                    self._estimate(t)
                    ev.append(("calibrated", t, t, self.data_time))
                self._fallback(t, ev)
                self.prev_face = t
                m = ht if R is not None else (dt_ if head_R is None and math.isfinite(dt_) else None)
                if m is None or not math.isfinite(m):
                    self.motion.clear()
                else:
                    self.motion.append((t, m, None if self._ray is None else np.asarray(self._ray, float)))
                    while len(self.motion) > 2 and self.motion[1][0] < t - c["lost_pre_s"] - 1.0:
                        self.motion.popleft()
                self.t_face = t
            else:
                if self.lost_on is None:
                    self.lost_on = t
                    if self.calibrated and self._attribute_loss(t):
                        self.lost_off = True
                        tf = self.t_face
                        self.lost_tl = 0.5 * (tf + t) if tf is not None and t - tf <= c["lost_pre_s"] + EPS_T else t
                        if self.off_on is None:
                            self.off_on = self.lost_tl
                self.prev = {}
                self.prev_face = None
                self.motion.clear()
                if self.lost_off and t - self.lost_tl >= c["lost_max_s"] - EPS_T:
                    self.lost_off, self.lost_done = False, True
                    self._end_off(t, ev)
                if not self.lost_off:
                    self._end_off(t, ev)
                if not self.lost_alert and not self.lost_off:
                    due = (self.lost_tl - self.lost_on + c["lost_max_s"]) if self.lost_done else c["face_lost_s"]
                    if t - self.lost_on >= due - EPS_T:
                        self.lost_alert = True
                        ev.append(("face_lost_start", t, self.lost_on, t - self.lost_on))
            self.t_data = t
        centre = self.centre.copy() if self.centre is not None else np.full(3, np.nan)
        return RuntimeOut(t, data, self.calibrated, centre, dy, dp, dt_, self.off_on is not None, level, hy, hp, ht, lid_rel, chan,
                          bool(self.lost_off and data == "face_lost"), math.degrees(self.phi_g), ev, list(self._cal_ev), gaze_ok)


def _cross(t0, v0, t1, v1, level):
    if v1 == v0:
        return t1
    f = min(1.0, max(0.0, (level - v0) / (v1 - v0)))
    return t0 + f * (t1 - t0)
