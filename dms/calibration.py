"""Forward-gaze calibration: the camera-frame direction of "eyes on the road ahead", found
label-free from the gaze stream (docs/DESIGN.md §3).

Two exponentially forgetting 2-D histograms over the camera-frame gaze angles receive the
frames that pass the admission gates (eyes open, face in frame, head still, eyes neutral
in the head, head near its resting pose).  The long one (τ 300 s) is the reference, the
short one (τ 45 s) is the shift detector.  Every weight is ``w · dt`` seconds, so the
histogram mass is "admitted seconds" and nothing depends on the frame rate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math

import numpy as np

from .alerts import Event, EventType
from .config import DmsConfig
from .util import DecayingHistogram1D, DecayingHistogram2D, angles_to_vector, angular_distance_deg, unit, vector_to_angles


class Confidence(Enum):
    NONE = "NONE"
    PROVISIONAL = "PROVISIONAL"
    CONFIRMED = "CONFIRMED"
    STALE = "STALE"


def _gaussian_kernel(sigma_bins: float) -> np.ndarray:
    r = max(1, int(math.ceil(2.5 * sigma_bins)))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma_bins) ** 2)
    return k / k.sum()


def _separable_blur(c: np.ndarray, k: np.ndarray) -> np.ndarray:
    r = len(k) // 2
    tmp = np.zeros_like(c)
    for d, kv in zip(range(-r, r + 1), k):
        tmp[max(0, d): c.shape[0] - max(0, -d)] += kv * c[max(0, -d): c.shape[0] - max(0, d)]
    out = np.zeros_like(c)
    for d, kv in zip(range(-r, r + 1), k):
        out[:, max(0, d): c.shape[1] - max(0, -d)] += kv * tmp[:, max(0, -d): c.shape[1] - max(0, d)]
    return out


def robust_mode(counts: np.ndarray, x0: float, y0: float, bin_deg: float, search_sigma_deg: float, refine_radius_deg: float):
    """``(x, y, share)``: the centre of the densest region of size ~``search_sigma_deg`` (argmax of
    the histogram blurred with that Gaussian), refined to the mass centroid of the raw counts
    within ``refine_radius_deg``; ``share`` is that neighbourhood's share of the total mass."""

    total = float(counts.sum())
    if total <= 0.0:
        return None
    blurred = _separable_blur(counts, _gaussian_kernel(search_sigma_deg / bin_deg))
    i, j = np.unravel_index(int(np.argmax(blurred)), blurred.shape)
    r = int(math.ceil(refine_radius_deg / bin_deg))
    i0, i1 = max(0, i - r), min(counts.shape[0], i + r + 1)
    j0, j1 = max(0, j - r), min(counts.shape[1], j + r + 1)
    block = counts[i0:i1, j0:j1]
    ii, jj = np.meshgrid(np.arange(i0, i1), np.arange(j0, j1), indexing="ij")
    inside = ((ii - i) ** 2 + (jj - j) ** 2) * bin_deg * bin_deg <= refine_radius_deg ** 2
    w = block * inside
    ws = float(w.sum())
    if ws <= 0.0:
        return None
    ci, cj = float((w * ii).sum() / ws), float((w * jj).sum() / ws)
    return x0 + (ci + 0.5) * bin_deg, y0 + (cj + 0.5) * bin_deg, ws / total


class _DecayingScalar:
    """``sum(dt · exp(-(t_now - t) / tau))``: the decayed seconds of some condition."""

    def __init__(self, tau_s: float) -> None:
        self.tau = float(tau_s)
        self.value = 0.0
        self.t_last: float | None = None

    def reset(self) -> None:
        self.value = 0.0
        self.t_last = None

    def add(self, t: float, amount: float) -> None:
        if self.t_last is not None and self.tau > 0:
            self.value *= math.exp(-max(0.0, t - self.t_last) / self.tau)
        self.t_last = t
        self.value += max(0.0, amount)


@dataclass
class ReferenceState:
    reference: np.ndarray | None
    yaw: float
    pitch: float
    confidence: str
    admitted_s: float
    concentration: float
    short_distance_deg: float | None
    head_mode: tuple[float, float] | None
    head_mode_s: float
    weight: float
    events: list[Event] = field(default_factory=list)


class ForwardReference:
    """See the module docstring and docs/DESIGN.md §3."""

    GAP_CHECK_MIN_S = 5.0          # a face gap at least this long triggers the post-gap driver check
    GAP_CHECK_COLLECT_S = 20.0     # seconds of post-gap frames compared against the pre-gap medians
    GAP_APERTURE_JUMP = 0.04       # eye widths: a different lid geometry
    MODE_INTERVAL_S = 0.5          # how often the histogram modes are recomputed
    SHORT_MIN_MASS_S = 10.0        # short mode needs this much mass before it is trusted
    RECENT_TAU_S = 10.0            # window of the "recently admitted frames agree with the short mode" test

    def __init__(self, config: DmsConfig) -> None:
        self.cfg = config
        self.cc = config.calibration
        self.fe = config.front_end
        self.max_dt = float(self.fe.max_dt_s)  # the monitor raises it to dt_clip_period_factor x the frame period
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        cc, fe = self.cc, self.fe
        self.hist_long = DecayingHistogram2D(cc.yaw_range, cc.pitch_range, cc.bin_deg, cc.tau_long_s)
        self.hist_short = DecayingHistogram2D(cc.yaw_range, cc.pitch_range, cc.bin_deg, cc.tau_short_s)
        self.head_hist = DecayingHistogram2D(cc.yaw_range, cc.pitch_range, cc.bin_deg, cc.tau_head_s)
        self.iris_x_hist = DecayingHistogram1D(-0.3, 0.3, 0.0025, fe.stat_window_s)
        self.iris_y_hist = DecayingHistogram1D(-0.3, 0.3, 0.0025, fe.stat_window_s)
        self.aperture_hist = DecayingHistogram1D(0.0, 0.8, 0.0025, fe.stat_window_s)
        self.iod_hist = DecayingHistogram1D(0.0, 1.0, 0.002, 60.0)
        self.cx_hist = DecayingHistogram1D(-0.5, 1.5, 0.005, 60.0)
        self.cy_hist = DecayingHistogram1D(-0.5, 1.5, 0.005, 60.0)
        self.usable_short = _DecayingScalar(cc.tau_short_s)
        self.recent_admitted = _DecayingScalar(self.RECENT_TAU_S)
        self.recent_agree = _DecayingScalar(self.RECENT_TAU_S)
        self.shift_mass = 0.0
        self.reference: np.ndarray | None = None
        self.confidence = Confidence.NONE
        self.t_last: float | None = None
        self.t_mode: float | None = None
        self.prev_head_dir: np.ndarray | None = None
        self.prev_head_t: float | None = None
        self.absent_since: float | None = None
        self.stale_marked = False
        self.shift_since: float | None = None
        self.geometry_off_since: float | None = None
        self.pre_gap: tuple[float, float] | None = None
        self.post_gap: list | None = None       # [t_start, sum_aperture, sum_iris_y, n]
        self.long_mode: tuple[float, float, float] | None = None
        self.short_mode: tuple[float, float, float] | None = None
        self.head_mode_xy: tuple[float, float] | None = None
        self.head_mode_vec: np.ndarray | None = None
        self.concentration = 0.0
        self.short_concentration = 0.0
        self._t_ref_move: float | None = None
        self.long_jump_since: float | None = None
        self.short_distance: float | None = None
        self.last_weight = 0.0

    # ------------------------------------------------------------------ helpers
    def _state(self, events: list[Event]) -> ReferenceState:
        yaw, pitch = vector_to_angles(self.reference) if self.reference is not None else (math.nan, math.nan)
        return ReferenceState(
            reference=None if self.reference is None else self.reference.copy(), yaw=yaw, pitch=pitch,
            confidence=self.confidence.value, admitted_s=self.hist_long.mass(), concentration=self.concentration,
            short_distance_deg=self.short_distance, head_mode=self.head_mode_xy, head_mode_s=self.head_hist.mass(),
            weight=self.last_weight, events=events,
        )

    def _mode_of(self, hist: DecayingHistogram2D):
        """Densest road-sized region of the histogram (a wide Gaussian search kernel, so a
        concentrated stare cannot out-peak the spread of road scanning) refined by the mass
        centroid inside ``refine_radius_deg``; returns ``((x, y, share), concentration)``."""

        mass = hist.mass()
        if mass <= 0.0:
            return None, 0.0
        m = robust_mode(hist.counts, hist.x0, hist.y0, hist.bin, self.cc.search_sigma_deg, self.cc.refine_radius_deg)
        if m is None:
            return None, 0.0
        conc = hist.mass_within(m[0], m[1], self.cc.concentration_radius_deg) / mass
        return m, conc

    def _replace_with_short(self, t: float, events: list[Event], detail: str) -> None:
        m, conc = self._mode_of(self.hist_short)
        if m is None:
            return
        self.hist_long.copy_from(self.hist_short)
        self.reference = angles_to_vector(m[0], m[1])
        self.long_mode, self.concentration = m, conc
        self.confidence = Confidence.PROVISIONAL
        self.shift_since = None
        self.long_jump_since = None
        self.stale_marked = False
        self._t_ref_move = t
        events.append(Event(EventType.RECALIBRATED, t, t, value=0.0, detail=detail,
                            extra={"yaw": round(m[0], 2), "pitch": round(m[1], 2)}))

    def _enter_revalidation(self, t: float) -> None:
        """Keep the reference but demand that fresh frames agree with it (STALE)."""

        if self.confidence in (Confidence.PROVISIONAL, Confidence.CONFIRMED):
            self.confidence = Confidence.STALE
        self.hist_short.reset()
        self.usable_short.reset()
        self.shift_since = None

    # ------------------------------------------------------------------ update
    def update(self, t: float, gaze_vec: np.ndarray | None, quality, feat) -> ReferenceState:
        events: list[Event] = []
        cc = self.cc
        dt = 0.0 if self.t_last is None else min(max(0.0, t - self.t_last), self.max_dt)
        self.t_last = t
        self.last_weight = 0.0
        face_present = bool(getattr(quality, "face_present", False))

        # --- face gaps: STALE after a long absence, driver check after a short one -------
        if not face_present:
            if self.absent_since is None:
                self.absent_since = t
                mass = self.aperture_hist.mass()
                if mass >= 30.0:
                    ap, iy = self.aperture_hist.median(), self.iris_y_hist.median()
                    self.pre_gap = (ap, iy) if ap is not None and iy is not None else None
            elif (t - self.absent_since) >= cc.absent_stale_s and not self.stale_marked:
                self.stale_marked = True
                if self.confidence in (Confidence.PROVISIONAL, Confidence.CONFIRMED):
                    self._enter_revalidation(t)
                    events.append(Event(EventType.REFERENCE_STALE, t, self.absent_since, value=t - self.absent_since, detail="face absent"))
            return self._state(events)
        if self.absent_since is not None:
            gap = t - self.absent_since
            self.absent_since = None
            if gap >= self.GAP_CHECK_MIN_S and self.pre_gap is not None:
                self.post_gap = [t, 0.0, 0.0, 0]
            if gap >= cc.absent_stale_s:
                # whoever sits down now: new resting head pose, new neutral-eye medians, new face geometry baseline
                self.head_hist.reset()
                self.iris_x_hist.reset()
                self.iris_y_hist.reset()
                self.head_mode_vec, self.head_mode_xy = None, None
                for h in (self.iod_hist, self.cx_hist, self.cy_hist):
                    h.reset()
                self.geometry_off_since = None
            self.prev_head_dir = None
        self.stale_marked = False

        # --- head speed ------------------------------------------------------------
        head_dir = getattr(feat, "head_dir", None)
        head_speed = 0.0
        if head_dir is not None and self.prev_head_dir is not None and self.prev_head_t is not None:
            hdt = t - self.prev_head_t
            if hdt > 1e-3:
                head_speed = angular_distance_deg(head_dir, self.prev_head_dir) / hdt
        if head_dir is not None:
            self.prev_head_dir, self.prev_head_t = np.asarray(head_dir, dtype=np.float64), t

        # --- geometry (camera / seat moved) ------------------------------------------
        iod = float(getattr(feat, "iod", math.nan))
        center = getattr(feat, "eye_center", None)
        head_turned = False
        if head_dir is not None:
            hd = self.head_deviation(head_dir)
            head_turned = hd is not None and math.isfinite(hd[0]) and hd[0] >= 20.0   # the projected IOD shrinks with yaw
        if math.isfinite(iod) and center is not None and np.all(np.isfinite(center)) and not head_turned:
            self.iod_hist.add(iod, t, dt)
            self.cx_hist.add(float(center[0]), t, dt)
            self.cy_hist.add(float(center[1]), t, dt)
            if self.iod_hist.mass() >= 20.0:
                iod_med, cx_med, cy_med = self.iod_hist.median(), self.cx_hist.median(), self.cy_hist.median()
                off = (abs(iod / max(iod_med, 1e-6) - 1.0) > cc.geometry_iod_change
                       or math.hypot(float(center[0]) - cx_med, float(center[1]) - cy_med) > cc.geometry_center_shift)
                if off:
                    if self.geometry_off_since is None:
                        self.geometry_off_since = t
                    elif t - self.geometry_off_since >= cc.geometry_persist_s:
                        events.append(Event(EventType.CAMERA_MOVED, t, self.geometry_off_since, value=t - self.geometry_off_since))
                        self.geometry_off_since = None
                        for h in (self.iod_hist, self.cx_hist, self.cy_hist):
                            h.reset()
                        self.head_hist.reset()
                        self._enter_revalidation(t)
                else:
                    self.geometry_off_since = None

        # --- admission -----------------------------------------------------------------
        usable = bool(getattr(quality, "usable", False)) and bool(getattr(quality, "eyes_open", False))
        in_frame = float(getattr(quality, "in_frame_fraction", 0.0))
        ix = float(getattr(feat, "iris_x_in_eye", math.nan))
        iy = float(getattr(feat, "iris_y_in_aperture", math.nan))
        ap = float(getattr(feat, "aperture", math.nan))
        eyes_open = bool(getattr(quality, "eyes_open", False))
        if eyes_open and math.isfinite(ap):
            self.aperture_hist.add(ap, t, dt)
        # post-gap driver check (a different lid geometry / iris rest position after a face gap)
        if self.post_gap is not None and eyes_open and math.isfinite(ap) and math.isfinite(iy):
            self.post_gap[1] += ap
            self.post_gap[2] += iy
            self.post_gap[3] += 1
            if t - self.post_gap[0] >= self.GAP_CHECK_COLLECT_S and self.post_gap[3] >= 10:
                ap_new, iy_new = self.post_gap[1] / self.post_gap[3], self.post_gap[2] / self.post_gap[3]
                ap_old, iy_old = self.pre_gap
                self.post_gap = None
                if abs(ap_new - ap_old) > self.GAP_APERTURE_JUMP or abs(iy_new - iy_old) > cc.stat_jump_eye_widths:
                    events.append(Event(EventType.DRIVER_CHANGE, t, t - self.GAP_CHECK_COLLECT_S,
                                        value=max(abs(ap_new - ap_old), abs(iy_new - iy_old)), detail="statistics jump"))
                    self._driver_change(t)
        admitted = False
        w = 0.0
        if (gaze_vec is not None and usable and in_frame >= cc.min_in_frame_fraction and head_speed <= cc.max_head_speed_deg_s
                and math.isfinite(ix) and math.isfinite(iy) and dt > 0.0):
            w = 1.0
            if self.iris_x_hist.mass() >= 10.0:
                mx, my = self.iris_x_hist.median(), self.iris_y_hist.median()
                ex = max(0.0, abs(ix - mx) - cc.iris_band_x) / cc.iris_sigma_x
                ey = max(0.0, abs(iy - my) - cc.iris_band_y) / cc.iris_sigma_y
                w = math.exp(-0.5 * (ex * ex + ey * ey))
            # the neutral-eye medians follow every open-eye frame with a floor weight, so a
            # stare cannot lock them (a 90-s stare is 30 % of a 120-s window at most)
            floor = max(w, 0.3) * dt
            self.iris_x_hist.add(ix, t, floor)
            self.iris_y_hist.add(iy, t, floor)
            w3 = w
            if self.head_mode_vec is not None and head_dir is not None and self.head_hist.mass() >= cc.head_mode_min_s:
                d_head = angular_distance_deg(head_dir, self.head_mode_vec)
                w *= max(cc.head_weight_floor, math.exp(-0.5 * (d_head / cc.head_sigma_deg) ** 2))
            if w3 >= cc.min_weight and head_dir is not None:
                hy, hp = vector_to_angles(head_dir)
                self.head_hist.add(hy, hp, t, w3 * dt)
            if w >= cc.min_weight:
                gy, gp = vector_to_angles(gaze_vec)
                self.hist_long.add(gy, gp, t, w * dt)
                self.hist_short.add(gy, gp, t, w * dt)
                admitted = True
                agree = 0.0
                if self.short_mode is not None:
                    at_short = angular_distance_deg(gaze_vec, angles_to_vector(self.short_mode[0], self.short_mode[1])) <= cc.recal_agree_deg
                    agree = w * dt if at_short else 0.0
                self.recent_admitted.add(t, w * dt)
                self.recent_agree.add(t, agree)
                if self.shift_since is not None:
                    self.shift_mass += agree
        elif eyes_open and math.isfinite(ix) and math.isfinite(iy) and dt > 0.0:
            self.iris_x_hist.add(ix, t, 0.3 * dt)
            self.iris_y_hist.add(iy, t, 0.3 * dt)
        if usable and dt > 0.0:
            self.usable_short.add(t, dt)
        if not admitted and dt > 0.0:
            self.recent_admitted.add(t, 0.0)
            self.recent_agree.add(t, 0.0)
        self.last_weight = w if admitted else 0.0

        # --- modes and confidence (rate limited) ----------------------------------------
        if self.t_mode is None or t - self.t_mode >= self.MODE_INTERVAL_S:
            self.t_mode = t
            self._update_modes(t, events)
        return self._state(events)

    def _driver_change(self, t: float) -> None:
        """A different driver: keep only what the new driver's frames produced so far."""

        short = self.hist_short
        self.reset()
        self.t_last = t
        self.hist_short = short
        self.hist_long.copy_from(short)

    def _update_modes(self, t: float, events: list[Event]) -> None:
        cc = self.cc
        hm = self.head_hist.mode(cc.smooth_sigma_bins) if self.head_hist.mass() >= cc.head_mode_min_s else None
        if hm is not None:
            self.head_mode_xy = (hm[0], hm[1])
            self.head_mode_vec = angles_to_vector(hm[0], hm[1])
        long_mode, c_long = self._mode_of(self.hist_long)
        short_mode, c_short = self._mode_of(self.hist_short)
        self.long_mode, self.short_mode = long_mode, short_mode
        self.concentration, self.short_concentration = c_long, c_short
        mass_long, mass_short = self.hist_long.mass(), self.hist_short.mass()
        self.short_distance = None
        if long_mode is None:
            return
        long_vec = angles_to_vector(long_mode[0], long_mode[1])
        short_vec = angles_to_vector(short_mode[0], short_mode[1]) if short_mode is not None else None
        if short_vec is not None and self.reference is not None and mass_short >= self.SHORT_MIN_MASS_S:
            self.short_distance = angular_distance_deg(short_vec, self.reference)
        admitted_fraction = mass_short / max(self.usable_short.value, 1e-6)

        if self.confidence == Confidence.NONE:
            if mass_long >= cc.provisional_min_s and c_long >= cc.provisional_min_concentration:
                self.reference = long_vec
                self.confidence = Confidence.PROVISIONAL
                events.append(Event(EventType.CALIBRATION_PROVISIONAL, t, t, value=mass_long,
                                    extra={"yaw": round(long_mode[0], 2), "pitch": round(long_mode[1], 2)}))
            return

        if self.confidence == Confidence.STALE:
            # fresh frames must agree with the kept reference (no guard: agreeing is safe), else the
            # short mode takes over once it is a real road distribution (concentrated, mostly admitted)
            if short_vec is not None and mass_short >= cc.fast_replace_min_s and c_short >= cc.recal_min_concentration:
                d = angular_distance_deg(short_vec, self.reference)
                if d <= cc.stale_agree_deg:
                    if mass_short >= cc.stale_revalidate_s:
                        self.confidence = Confidence.PROVISIONAL
                        self._t_ref_move = t
                        events.append(Event(EventType.CALIBRATION_PROVISIONAL, t, t, value=mass_short, detail="revalidated"))
                elif admitted_fraction >= cc.recal_min_admitted_fraction:
                    self._replace_with_short(t, events, "stale reference disagreed")
            # the long histogram is the exit when the short mode never concentrates (wide scanning)
            if self.confidence == Confidence.STALE and long_vec is not None and mass_long >= cc.provisional_min_s:
                d_long = angular_distance_deg(long_vec, self.reference)
                if d_long <= cc.stale_agree_deg:
                    self.confidence = Confidence.PROVISIONAL
                    self._t_ref_move = t
                    self.long_jump_since = None
                    events.append(Event(EventType.CALIBRATION_PROVISIONAL, t, t, value=mass_long, detail="revalidated (long mode)"))
                elif d_long > cc.recal_shift_deg:
                    if self.long_jump_since is None:
                        self.long_jump_since = t
                    elif t - self.long_jump_since >= cc.long_jump_persist_s:
                        self.reference = long_vec
                        self.long_jump_since = None
                        self.confidence = Confidence.PROVISIONAL
                        self._t_ref_move = t
                        events.append(Event(EventType.RECALIBRATED, t, t - cc.long_jump_persist_s, value=d_long, detail="stale: long mode moved",
                                            extra={"yaw": round(long_mode[0], 2), "pitch": round(long_mode[1], 2)}))
                else:
                    self.long_jump_since = None
            return

        # PROVISIONAL / CONFIRMED: the reference follows the long mode (slow drift) at a limited rate;
        # a persistent large disagreement (the robust long mode moved for good) makes it jump
        d_long = angular_distance_deg(self.reference, long_vec)
        if d_long > cc.recal_shift_deg:
            if self.long_jump_since is None:
                self.long_jump_since = t
            elif t - self.long_jump_since >= cc.long_jump_persist_s:
                self.reference = long_vec
                self.long_jump_since = None
                self.confidence = Confidence.PROVISIONAL
                events.append(Event(EventType.RECALIBRATED, t, t - cc.long_jump_persist_s, value=d_long, detail="long mode moved",
                                    extra={"yaw": round(long_mode[0], 2), "pitch": round(long_mode[1], 2)}))
        else:
            self.long_jump_since = None
        self.reference = self._toward(self.reference, long_vec, cc.max_reference_rate_deg_s * (t - self._t_ref_move) if self._t_ref_move is not None else None)
        self._t_ref_move = t
        if (self.confidence == Confidence.PROVISIONAL and mass_long >= cc.confirmed_min_s and c_long >= cc.confirmed_min_concentration
                and short_vec is not None and mass_short >= self.SHORT_MIN_MASS_S
                and angular_distance_deg(short_vec, long_vec) <= cc.confirmed_agreement_deg):
            self.confidence = Confidence.CONFIRMED
            events.append(Event(EventType.CALIBRATION_CONFIRMED, t, t, value=mass_long,
                                extra={"yaw": round(long_mode[0], 2), "pitch": round(long_mode[1], 2)}))
        # persistent shift of the short mode -> replace, but only while the driver keeps producing
        # neutral frames AT the new location (a stare admits little; a finished stare stops the clock)
        shifted = (short_vec is not None and mass_short >= cc.fast_replace_min_s and c_short >= cc.recal_min_concentration
                   and admitted_fraction >= cc.recal_min_admitted_fraction
                   and angular_distance_deg(short_vec, self.reference) > cc.recal_shift_deg)
        recent = self.recent_admitted.value
        recent_agree_fraction = self.recent_agree.value / recent if recent > 1e-6 else 0.0
        if shifted:
            if self.shift_since is None:
                self.shift_since = t
                self.shift_mass = 0.0
            elif recent >= 2.0 and recent_agree_fraction < 0.3:
                self.shift_since = None      # the driver is no longer producing neutral frames there
            elif t - self.shift_since >= cc.recal_persist_s and self.shift_mass >= 0.3 * cc.recal_persist_s:
                self._replace_with_short(t, events, "persistent shift")
        else:
            self.shift_since = None

    @staticmethod
    def _toward(current: np.ndarray | None, target: np.ndarray, max_deg: float | None) -> np.ndarray:
        """Rotate ``current`` toward ``target`` by at most ``max_deg`` (None = jump)."""

        if current is None or max_deg is None:
            return target
        d = angular_distance_deg(current, target)
        if d <= max_deg or d < 1e-9:
            return target
        f = max_deg / d
        return unit((1.0 - f) * unit(current) + f * unit(target))

    # ------------------------------------------------------------------ queries
    def relative_angles(self, gaze_vec: np.ndarray) -> tuple[float, float] | None:
        from .util import relative_angles

        if self.reference is None:
            return None
        return relative_angles(gaze_vec, self.reference)

    def head_deviation(self, head_dir: np.ndarray | None) -> tuple[float, float] | None:
        """``(angle_deg, pitch_dev_deg)`` of the head direction against the head mode (None if unknown)."""

        if head_dir is None or self.head_mode_vec is None or self.head_hist.mass() < self.cc.head_mode_min_s:
            return None
        from .util import relative_angles

        dyaw, dpitch = relative_angles(head_dir, self.head_mode_vec)
        return angular_distance_deg(head_dir, self.head_mode_vec), dpitch
