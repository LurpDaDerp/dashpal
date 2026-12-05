"""Attentive-centre calibrator: learns the driver's usual forward gaze direction from the gaze stream itself.

Ported from the reference calibrator (gaze-deploy dms/calibration.py, the chosen configuration): mode of an exponentially
forgetting 2-D histogram on the azimuthal-equidistant tangent plane around a reference direction that re-centres itself,
long memory tau_s, short memory tau_short_s, mount-shift detector (short estimate away from the centre with face-ray
evidence), young-memory re-check, and the gap check after a long face absence. Only the parts the chosen configuration
uses are ported: estimator 'hist', gate 'none' or 'hard', prior 'none', no admission weights, no persistence.

DashPal adaptations (each behind a config switch so the reference behaviour can be restored):
- refine 'median': the centre is the weighted median of the recent samples within refine_radius_deg (8 deg, the Percent
  Road Centre radius) of the histogram peak, instead of the reference's mass centroid within refine_radius_hist_deg (5 deg).
  Samples are weighted by their sample weight times exp(-age / tau) (tau_s for the long memory, tau_short_s for the short
  one), so the median follows the same memory as the histogram. The median is taken per axis on the tangent plane around
  the peak. refine 'centroid' = the reference.
- still gate: a sample is not taken while the head turns faster than still_max_dps (head speed over about one sample
  interval). The skipped sample slot still counts as face time (face_s), so 'provisional after 30 s of face time' stays
  face time. Off = the reference.
- with refine 'median' the gap check compares the median-refined estimate of the fresh samples (those since the check
  started, no decay) with the centre, so both sides use the same estimator.

- learning gate: step(..., learn=False) notes the face for the gap check (a face back after gap_min_s still starts it) but
  takes no sample and no face time, collects nothing for the gap check, restarts the shift and mount persistence clocks
  and runs no estimate (the engine passes it with a known speed under 20 km/h). The first frame after it counts one
  sample interval, not the time spent unlearning.
- recent face time: recent_face_s(t) is the face time decayed with tau_s (each counted interval weighted by
  exp(-age / tau_s)); the runtime's head-only fallback hands over on it, not on the lifetime face_s.

All times are seconds from the caller's timestamps.
"""
from __future__ import annotations

import copy
import math
from collections import deque
from typing import NamedTuple

import numpy as np

from .geometry import FWD, ang_deg, q_of, unit

EPS_T = 1e-6


class CalibState(NamedTuple):
    centre: np.ndarray | None
    calibrated: bool
    face_s: float
    events: list


class _DecVec:
    """Exponentially decayed vector sum."""

    def __init__(self, tau):
        self.tau, self.s, self.m, self.t = tau, np.zeros(3), 0.0, None

    def add(self, t, v, w):
        if self.t is not None and math.isfinite(self.tau):
            f = math.exp(-max(0.0, t - self.t) / self.tau)
            self.s *= f
            self.m *= f
        self.t = t
        self.s = self.s + w * v
        self.m += w

    def dir(self):
        n = np.linalg.norm(self.s)
        return self.s / n if n > 1e-12 else None


class _Hist:
    """Exponentially forgetting 2-D histogram on the tangent plane around r0 (degrees)."""

    def __init__(self, cfg, tau, r0):
        self.cfg, self.tau = cfg, tau
        self.n = int(round(2 * cfg["half_range_deg"] / cfg["bin_deg"]))
        self.c = np.zeros((self.n, self.n))
        self.scale, self.t = 1.0, None
        self.set_ref(r0)

    def set_ref(self, r0):
        self.r0 = unit(r0)
        self.Q = q_of(self.r0)

    def _adv(self, t):
        if self.t is not None and math.isfinite(self.tau):
            self.scale *= math.exp(-max(0.0, t - self.t) / self.tau)
            if self.scale < 1e-6:
                self.c *= self.scale
                self.scale = 1.0
        self.t = t if self.t is None else max(self.t, t)

    def xy(self, g):
        d = self.Q @ g
        th = math.degrees(math.atan2(math.hypot(d[0], d[1]), -d[2]))
        ph = math.atan2(d[1], d[0])
        return th * math.cos(ph), th * math.sin(ph)

    def vec(self, x, y):
        th = math.radians(math.hypot(x, y))
        ph = math.atan2(y, x)
        d = np.array([math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), -math.cos(th)])
        return self.Q.T @ d

    def _bin(self, x, y):
        """(i, j) of the bin holding (x, y), or None outside the grid. x + h can round up to exactly 2 h for x just under h (a
        60.0 deg head turn did): that is outside too (the reference indexed past the end and raised IndexError)."""
        h, b = self.cfg["half_range_deg"], self.cfg["bin_deg"]
        if abs(x) >= h or abs(y) >= h:
            return None
        i, j = int((x + h) / b), int((y + h) / b)
        if i >= self.n or j >= self.n:
            return None
        return i, j

    def add(self, t, g, w):
        self._adv(t)
        ij = self._bin(*self.xy(g))
        if ij is None:
            return False
        self.c[ij] += w / self.scale
        return True

    def mass(self, t=None):
        if t is not None:
            self._adv(t)
        return float(self.c.sum()) * self.scale

    def peak(self):
        """(i, j) of the maximum of the Gaussian-blurred histogram, or None when empty."""
        if self.c.sum() <= 0:
            return None
        cfg = self.cfg
        sig = cfg["search_sigma_deg"] / cfg["bin_deg"]
        r = max(1, int(math.ceil(2.5 * sig)))
        k = np.exp(-0.5 * (np.arange(-r, r + 1) / sig) ** 2)
        tmp = np.zeros_like(self.c)
        n = self.n
        for d, kv in zip(range(-r, r + 1), k):
            tmp[max(0, d): n - max(0, -d)] += kv * self.c[max(0, -d): n - max(0, d)]
        bl = np.zeros_like(self.c)
        for d, kv in zip(range(-r, r + 1), k):
            bl[:, max(0, d): n - max(0, -d)] += kv * tmp[:, max(0, -d): n - max(0, d)]
        i, j = np.unravel_index(int(np.argmax(bl)), bl.shape)
        return int(i), int(j)

    def mode(self):
        """The reference estimate: blurred peak, then the mass centroid of raw counts within refine_radius_hist_deg."""
        pk = self.peak()
        if pk is None:
            return None
        i, j = pk
        cfg = self.cfg
        n = self.n
        rr = int(math.ceil(cfg["refine_radius_hist_deg"] / cfg["bin_deg"]))
        i0, i1, j0, j1 = max(0, i - rr), min(n, i + rr + 1), max(0, j - rr), min(n, j + rr + 1)
        ii, jj = np.meshgrid(np.arange(i0, i1), np.arange(j0, j1), indexing="ij")
        blk = self.c[i0:i1, j0:j1] * ((((ii - i) ** 2 + (jj - j) ** 2) * cfg["bin_deg"] ** 2) <= cfg["refine_radius_hist_deg"] ** 2)
        ws = blk.sum()
        if ws <= 0:
            return None
        h, b = cfg["half_range_deg"], cfg["bin_deg"]
        x = -h + (float((blk * ii).sum() / ws) + 0.5) * b
        y = -h + (float((blk * jj).sum() / ws) + 0.5) * b
        return self.vec(x, y)

    def peak_vec(self):
        pk = self.peak()
        if pk is None:
            return None
        h, b = self.cfg["half_range_deg"], self.cfg["bin_deg"]
        return self.vec(-h + (pk[0] + 0.5) * b, -h + (pk[1] + 0.5) * b)

    def recentre(self, r_new):
        h, b = self.cfg["half_range_deg"], self.cfg["bin_deg"]
        nz = np.argwhere(self.c > 0)
        vals = self.c[self.c > 0]
        vecs = [self.vec(-h + (i + 0.5) * b, -h + (j + 0.5) * b) for i, j in nz]
        self.c = np.zeros_like(self.c)
        self.set_ref(r_new)
        for v, m in zip(vecs, vals):
            ij = self._bin(*self.xy(v))
            if ij is not None:
                self.c[ij] += m

    def copy_from(self, other):
        src = other
        if not np.allclose(other.r0, self.r0):
            src = copy.deepcopy(other)
            src.recentre(self.r0)
        self.c = src.c * (src.scale / self.scale)
        if src.t is not None:
            self.t = src.t


def weighted_median(x, w):
    """Lower weighted median: the smallest x whose cumulative weight reaches half of the total."""
    o = np.argsort(x, kind="stable")
    xs, ws = x[o], w[o]
    cw = np.cumsum(ws)
    k = int(np.searchsorted(cw, 0.5 * cw[-1]))
    return float(xs[min(k, len(xs) - 1)])


class Calibrator:
    def __init__(self, cfg: dict):
        self.cfg = dict(cfg)
        c = self.cfg
        if c.get("estimator", "hist") != "hist" or c.get("prior", "none") != "none":
            raise ValueError("calibration: only estimator 'hist' with prior 'none' is ported")
        if c["shift"] not in ("off", "gaze", "mount", "both") or c["gate"] not in ("none", "hard"):
            raise ValueError("calibration: bad shift / gate")
        if c["refine"] not in ("centroid", "median"):
            raise ValueError("calibration: refine must be 'centroid' or 'median'")
        self.reset()

    def reset(self):
        c = self.cfg
        self.face_s = 0.0
        self.face_dec, self.t_face_dec = 0.0, None   # face time decayed with tau_s (recent_face_s)
        self.calibrated = False
        self.centre = None
        self.t_sample = self.t_update = -math.inf
        self.t_face_cnt = -math.inf
        self.t_last_face = None
        self.head_hist = deque()
        self.ray_L, self.ray_S = _DecVec(c["tau_s"]), _DecVec(c["tau_short_s"])
        self.head_L, self.head_S = _DecVec(c["tau_s"]), _DecVec(c["tau_short_s"])
        self.gaze_L, self.gaze_S = _DecVec(c["tau_s"]), _DecVec(c["tau_short_s"])
        self.mass_S = _DecVec(c["tau_short_s"])
        self.out_S = _DecVec(c["tau_short_s"])
        self.shift_since = self.mount_since = None
        self.young_from = None
        self.fresh_since = None
        self.fresh_face_s = 0.0
        self.fresh_collect = c["gap_collect_s"]
        self.hL = self.hS = self.hF = None
        self.short_est = None
        self.samples = deque()        # (t, g, w, admitted) for the median refinement
        self.long_since = -math.inf    # long-memory samples start here (after a replacement)
        self.n_still_rejected = 0

    # ---- samples
    def _add_sample(self, t, g, wd):
        c = self.cfg
        admit = not (c["gate"] == "hard" and self.calibrated and self.centre is not None and ang_deg(g, self.centre) > c["gate_deg"])
        if self.hL is None:
            self.hL, self.hS = _Hist(c, c["tau_s"], g), _Hist(c, c["tau_short_s"], g)
        if admit:
            self.hL.add(t, g, wd)
        inside = self.hS.add(t, g, wd)
        self.out_S.add(t, FWD, 0.0 if inside else wd)
        if self.fresh_since is not None:
            if self.hF is None:
                self.hF = _Hist(c, math.inf, self.hL.r0)
            self.hF.add(t, g, wd)
        self.mass_S.add(t, FWD, wd)
        self.gaze_L.add(t, g, 1.0)
        self.gaze_S.add(t, g, 1.0)
        if c["refine"] == "median":
            self.samples.append((t, g, wd, admit))
            while self.samples and self.samples[0][0] < t - c["refine_keep_s"]:
                self.samples.popleft()

    def _refined(self, h, t, tau, long, since=None):
        """Weighted median of the samples within refine_radius_deg of the peak of histogram h (None if no sample there).
        since: only samples from this time on (the fresh histogram of the gap check)."""
        c = self.cfg
        pv = h.peak_vec()
        if pv is None:
            return None
        if not self.samples:
            return h.mode()
        T = np.array([s[0] for s in self.samples])
        Gm = np.array([s[1] for s in self.samples])
        W = np.array([s[2] for s in self.samples])
        if long:
            ok = np.array([s[3] for s in self.samples]) & (T >= self.long_since - EPS_T)
        else:
            ok = np.ones(len(T), bool)
        if since is not None:
            ok = ok & (T >= since - EPS_T)
        W = W * (np.exp(-np.maximum(0.0, t - T) / tau) if math.isfinite(tau) else 1.0) * ok
        Q = q_of(pv)
        D = Gm @ Q.T
        ang = np.degrees(np.arctan2(np.hypot(D[:, 0], D[:, 1]), -D[:, 2]))
        sel = (ang <= c["refine_radius_deg"]) & (W > 0)
        if not sel.any():
            return h.mode()
        ph = np.arctan2(D[sel, 1], D[sel, 0])
        x, y = ang[sel] * np.cos(ph), ang[sel] * np.sin(ph)
        mx, my = weighted_median(x, W[sel]), weighted_median(y, W[sel])
        th = math.radians(math.hypot(mx, my))
        p = math.atan2(my, mx)
        d = np.array([math.sin(th) * math.cos(p), math.sin(th) * math.sin(p), -math.cos(th)])
        return Q.T @ d

    def _est(self, h, t, long):
        if self.cfg["refine"] == "median":
            return self._refined(h, t, self.cfg["tau_s"] if long else self.cfg["tau_short_s"], long)
        return h.mode()

    # ---- estimates
    def _estimate(self, t):
        c = self.cfg
        if self.hL is None:
            return
        gS = self.gaze_S.dir()
        if (self.out_S.m > 0.5 * self.mass_S.m and self.mass_S.m >= c["sample_dt_s"] * 5 and gS is not None
                and ang_deg(gS, self.hL.r0) > c["recentre_deg"]):
            for hh in (self.hL, self.hS, self.hF):
                if hh is not None:
                    hh.recentre(gS)
            self.out_S.s, self.out_S.m = np.zeros(3), 0.0
        self.hL._adv(t)
        self.hS._adv(t)
        est = self._est(self.hL, t, True) if self.hL.mass() > 0 else None
        self.short_est = self._est(self.hS, t, False) if ((c["shift"] != "off" or c["young_s"] > 0) and self.hS.mass() > 0) else None
        if est is not None and ang_deg(est, self.hL.r0) > c["recentre_deg"]:
            self.hL.recentre(est)
            self.hS.recentre(est)
            if self.hF is not None:
                self.hF.recentre(est)
        if est is not None:
            self.centre = est
        self.t_update = t

    def _replace_long(self, t, src, since):
        c = self.cfg
        if src == "short":
            self.hL.copy_from(self.hS)
        elif self.hF is not None:
            new = copy.deepcopy(self.hF)
            new.tau = c["tau_s"]
            self.hL = new
            self.hS.copy_from(self.hF)
        self.long_since = since
        r = self.ray_S.dir()
        if r is not None:
            self.ray_L.s, self.ray_L.m = self.ray_S.s.copy(), self.ray_S.m
        h = self.head_S.dir()
        if h is not None:
            self.head_L.s, self.head_L.m = self.head_S.s.copy(), self.head_S.m
        if self.gaze_S.dir() is not None:
            self.gaze_L.s, self.gaze_L.m = self.gaze_S.s.copy(), self.gaze_S.m
        self.t_update = -math.inf
        self._estimate(t)
        self.shift_since = self.mount_since = None
        self.young_from = self.face_s

    def _shift_check(self, t, ev):
        c = self.cfg
        young = c["young_s"] > 0 and self.young_from is not None and self.face_s - self.young_from < c["young_s"]
        cond = ((c["shift"] != "off" or young) and self.short_est is not None and self.centre is not None and self.calibrated
                and self.mass_S.m >= c["short_min_s"])
        d = ang_deg(self.short_est, self.centre) if cond else 0.0
        if not cond or d <= c["shift_deg"]:
            self.shift_since = self.mount_since = None
            return
        if self.shift_since is None:
            self.shift_since = t
        mount = False
        if c["shift"] in ("mount", "both"):
            rL, rS = self.ray_L.dir(), self.ray_S.dir()
            if rL is None or rS is None:
                rL, rS = self.head_L.dir(), self.head_S.dir()
            gL, gS = self.gaze_L.dir(), self.gaze_S.dir()
            if rL is not None and rS is not None and gL is not None and gS is not None:
                mount = ang_deg(rL, rS) >= max(c["ray_min_deg"], c["ray_frac"] * ang_deg(gL, gS))
        self.mount_since = (self.mount_since if self.mount_since is not None else t) if mount else None
        if c["shift"] in ("mount", "both") and self.mount_since is not None and t - self.mount_since >= c["mount_persist_s"] - EPS_T:
            ev.append(("recalibrated_mount", t, d))
            self._replace_long(t, "short", self.mount_since - 0.5 * c["tau_short_s"])
        elif c["shift"] in ("gaze", "both") and t - self.shift_since >= c["shift_persist_s"] - EPS_T:
            ev.append(("recalibrated_shift", t, d))
            self._replace_long(t, "short", self.shift_since - 0.5 * c["tau_short_s"])
        elif young and t - self.shift_since >= c["young_persist_s"] - EPS_T:
            ev.append(("recalibrated_young", t, d))
            self._replace_long(t, "short", self.shift_since - 0.5 * c["tau_short_s"])

    def _fresh_check(self, t, ev):
        c = self.cfg
        if self.fresh_since is None or self.fresh_face_s < self.fresh_collect - EPS_T:
            return
        f = None
        if self.hF is not None and self.hF.mass() > 0:
            f = (self._refined(self.hF, t, math.inf, False, since=self.fresh_since) if c["refine"] == "median" else self.hF.mode())
        if f is not None and self.centre is not None and ang_deg(f, self.centre) > c["verify_deg"]:
            ev.append(("recalibrated_gap", t, ang_deg(f, self.centre)))
            self._replace_long(t, "fresh", self.fresh_since)
        self.fresh_since = None
        self.hF = None

    def _start_fresh(self, t, collect):
        self.fresh_since = t
        self.fresh_face_s = 0.0
        self.fresh_collect = collect
        self.hF = None

    def _head_fast(self, t, h):
        """Head speed over about one sample interval above still_max_dps."""
        c = self.cfg
        if h is None or not c["still_gate"]:
            return False
        old = None
        for tt, hh in reversed(self.head_hist):
            if t - tt >= c["sample_dt_s"] - EPS_T:
                old = (tt, hh)
                break
        if old is None or t - old[0] > 2.5 * c["sample_dt_s"]:
            return False
        return ang_deg(h, old[1]) / (t - old[0]) > c["still_max_dps"]

    def recent_face_s(self, t):
        """Face time decayed with tau_s, at time t."""
        if self.t_face_dec is None:
            return 0.0
        return self.face_dec * math.exp(-max(0.0, t - self.t_face_dec) / self.cfg["tau_s"])

    # ---- public
    def step(self, t, gaze=None, head=None, ray=None, learn=True) -> CalibState:
        """One frame. gaze: unit vector or None (no usable gaze); head: head-forward unit vector or None; ray: camera -> face
        unit ray or None. learn False: the face is noted for the gap check, nothing is learned."""
        c = self.cfg
        ev = []
        face = gaze is not None and np.isfinite(gaze).all()
        if face:
            g = unit(gaze)
            if c["gap_check"] and self.t_last_face is not None and t - self.t_last_face >= c["gap_min_s"] and self.calibrated:
                self._start_fresh(t, c["gap_collect_s"])
            self.t_last_face = t
            if not learn:
                self.shift_since = self.mount_since = None
                self.t_face_cnt = self.t_sample = -math.inf
                return CalibState(None if not self.calibrated or self.centre is None else self.centre.copy(), self.calibrated, self.face_s, ev)
            h = unit(head) if head is not None and np.isfinite(head).all() else None
            r = unit(ray) if ray is not None and np.isfinite(ray).all() else None
            # face time runs on its own clock, so samples skipped by the still gate still count as face time (without the
            # still gate it advances on exactly the sampled frames, as in the reference)
            if t - self.t_face_cnt >= c["sample_dt_s"] - EPS_T:
                fdt = c["sample_dt_s"]
                if c["sample_weight"] == "elapsed" and math.isfinite(self.t_face_cnt):
                    fdt = min(max(t - self.t_face_cnt, c["sample_dt_s"]), c["max_sample_s"])
                self.face_s += fdt
                self.face_dec = self.recent_face_s(t) + fdt
                self.t_face_dec = t
                if self.fresh_since is not None:
                    self.fresh_face_s += fdt
                self.t_face_cnt = t
            if t - self.t_sample >= c["sample_dt_s"] - EPS_T:
                if self._head_fast(t, h):
                    self.n_still_rejected += 1
                else:
                    dts = c["sample_dt_s"]
                    if c["sample_weight"] == "elapsed" and math.isfinite(self.t_sample):
                        dts = min(max(t - self.t_sample, c["sample_dt_s"]), c["max_sample_s"])
                    self._add_sample(t, g, dts)
                    self.t_sample = t
                    if r is not None:
                        self.ray_L.add(t, r, 1.0)
                        self.ray_S.add(t, r, 1.0)
                    if h is not None:
                        self.head_L.add(t, h, 1.0)
                        self.head_S.add(t, h, 1.0)
            if h is not None:
                self.head_hist.append((t, h))
                while self.head_hist and self.head_hist[0][0] < t - 1.0:
                    self.head_hist.popleft()
            if t - self.t_update >= c["update_dt_s"] - EPS_T:
                self._estimate(t)
                if not self.calibrated and self.face_s >= c["startup_s"] - EPS_T and self.centre is not None:
                    self.calibrated = True
                    self.young_from = self.face_s
                    ev.append(("calibrated", t, self.face_s))
                self._shift_check(t, ev)
                self._fresh_check(t, ev)
        return CalibState(None if not self.calibrated or self.centre is None else self.centre.copy(), self.calibrated, self.face_s, ev)
