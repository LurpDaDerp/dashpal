"""Road-centre calibration (spec "Calibration").

Stage 1 (every drive): gaze samples taken while the quality is TRACKING and the vehicle drives
straight at >= 20 km/h fill a 1-deg 2-D histogram of camera-frame gaze yaw / pitch; the road
centre is the peak of the histogram smoothed with a sigma = 2 deg Gaussian (the MODE, never the
mean), refined to the sample mean within 4 deg of the peak; the road-centre radius is the 85th
percentile of the sample distances inside the 15-deg main cluster, clamped to 8-15 deg; the
calibration passes after 60 qualifying seconds once >= 70 % of the samples lie within 15 deg of
the mode.  Until then the rules run on a provisional centre (the install seed, or the running
mode after 15 s) with the on-road zones widened by 5 deg; after 3 min without a pass the centre is
used in low-confidence mode and the window slides.  Every drive calibrates afresh: nothing is
carried over from an earlier trip, and there is only ever one calibration - the current driver's.

Staying calibrated (the calibration never stops):
* an EMA (tau 3 min) of straight-driving on-road samples moves the centre at most 0.5 deg per
  minute (slow drift);
* re-anchoring: every 15 qualifying seconds the Stage-1 mode of the last 180 s (at least 30
  samples) is compared with the centre; when it is confident (>= 70 % within 15 deg) and >= 2 deg
  away, it becomes the centre (drift faster than the EMA follows: a slumping posture, a seat moved
  while driving, lighting or head pose that biases the gaze read); the first check after a
  re-anchor runs on a window of post-anchor samples only and refines the centre at 1.5 deg;
* posture changes: the head's distance (IOD) and image position over the last 10 s of on-road
  frames are compared with those at the last (re-)anchor; a change held for 10 s (10 % distance
  or 6 % of the frame width) restarts the re-anchor window on post-change samples only (so the new
  posture is anchored after 45 s instead of waiting for the window to turn over; for 3 min a
  shift larger than the road radius then re-opens Stage 1 from the new mode) and re-learns the
  eye / mouth baselines;
* a camera bump (head pose and face box shift together, as a camera rotation predicts) shifts the
  centre by the measured rotation and restarts Stage 1; a driver change (a face gap at a stop, then
  a different face shape or seat position) restarts everything.

Everything the rules compare against the driver lives here too: the open-eye EAR (90th
percentile), the neutral mouth openness and width (medians), the resting head pose and the
face-shape signature.  The C twin is ``dms_calibration.c``; operation order matters for the
parity test (sums are sequential in sample order; only the histogram smoothing is vectorised,
tap by tap, in the order the C loop uses).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .alerts import Event, EventType
from .config import DmsConfig
from .face_geometry import SIGNATURE_LEN, signature_distance
from .windows import CAP_POST_GAP, capped_append

NONE, PROVISIONAL, CALIBRATED, LOW_CONFIDENCE = "NONE", "PROVISIONAL", "CALIBRATED", "LOW_CONFIDENCE"
STATUSES = (NONE, PROVISIONAL, CALIBRATED, LOW_CONFIDENCE)
SOURCES = ("none", "recentre", "seed", "running", "stage1", "bump")

STAGE1_CAP = 1800            # 180 s at 10 Hz
BASELINE_CAP = 600           # 10 min at 1 Hz
SIGNATURE_CAP = 64
MOTION_CAP = 160             # 80 s at 2 Hz
POSE_CAP = 64                # posture samples (2 Hz, the last ~30 s)


def percentile(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolation percentile of an ascending list (numpy's default definition)."""

    n = len(sorted_vals)
    if n == 0:
        return math.nan
    pos = (n - 1) * q / 100.0
    lo = int(math.floor(pos))
    hi = lo + 1 if lo + 1 < n else n - 1
    frac = pos - lo
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac


def median(vals: list[float]) -> float:
    return percentile(sorted(vals), 50.0)


@dataclass
class ModeResult:
    yaw: float
    pitch: float
    fraction: float         # share of samples within cluster_deg of the mode
    radius: float           # clamped p85 distance inside the cluster
    n: int


def histogram_mode(yaws: list[float], pitches: list[float], cfg: DmsConfig) -> ModeResult | None:
    c = cfg.calibration
    ny = int(math.floor((c.yaw_hi - c.yaw_lo) / c.bin_deg + 0.5))
    npit = int(math.floor((c.pitch_hi - c.pitch_lo) / c.bin_deg + 0.5))
    bins: list[tuple[int, int]] = []
    for y, p in zip(yaws, pitches):
        bx = int(math.floor((y - c.yaw_lo) / c.bin_deg))
        by = int(math.floor((p - c.pitch_lo) / c.bin_deg))
        if 0 <= bx < ny and 0 <= by < npit:
            bins.append((by, bx))
    if not bins:
        return None
    r = int(math.ceil(3.0 * c.smooth_sigma_deg / c.bin_deg))
    y0 = max(0, min(b[1] for b in bins) - r)
    y1 = min(ny - 1, max(b[1] for b in bins) + r)
    p0 = max(0, min(b[0] for b in bins) - r)
    p1 = min(npit - 1, max(b[0] for b in bins) + r)
    h = np.zeros((p1 - p0 + 1, y1 - y0 + 1))
    for by, bx in bins:
        h[by - p0, bx - y0] += 1.0
    w = [math.exp(-0.5 * (k * c.bin_deg / c.smooth_sigma_deg) ** 2) for k in range(-r, r + 1)]
    rows, cols = h.shape
    tmp = np.zeros_like(h)
    for j, k in enumerate(range(-r, r + 1)):
        if k >= 0:
            if k < cols:
                tmp[:, :cols - k] += w[j] * h[:, k:]
        elif -k < cols:
            tmp[:, -k:] += w[j] * h[:, :cols + k]
    sm = np.zeros_like(h)
    for j, k in enumerate(range(-r, r + 1)):
        if k >= 0:
            if k < rows:
                sm[:rows - k, :] += w[j] * tmp[k:, :]
        elif -k < rows:
            sm[-k:, :] += w[j] * tmp[:rows + k, :]
    flat = int(np.argmax(sm))
    row, col = divmod(flat, cols)
    peak_y = c.yaw_lo + (y0 + col + 0.5) * c.bin_deg
    peak_p = c.pitch_lo + (p0 + row + 0.5) * c.bin_deg
    sy = sp = 0.0
    m = 0
    for y, p in zip(yaws, pitches):
        dy, dp = y - peak_y, p - peak_p
        if dy * dy + dp * dp <= c.refine_deg * c.refine_deg:
            sy += y
            sp += p
            m += 1
    my, mp = (sy / m, sp / m) if m else (peak_y, peak_p)
    dists: list[float] = []
    for y, p in zip(yaws, pitches):
        d = math.sqrt((y - my) ** 2 + (p - mp) ** 2)
        if d <= c.cluster_deg:
            dists.append(d)
    n = len(yaws)
    frac = len(dists) / n
    radius = percentile(sorted(dists), c.radius_percentile) if dists else c.default_radius_deg
    radius = min(c.radius_max_deg, max(c.radius_min_deg, radius))
    return ModeResult(my, mp, frac, radius, n)


@dataclass
class CalibFrame:
    """What the calibration sees of one frame (assembled by the engine)."""

    t: float
    dt: float
    face: bool
    tracking: bool
    gaze_valid: bool                 # smoothed gaze, eyes open, not held
    gaze_yaw: float = math.nan       # camera frame
    gaze_pitch: float = math.nan
    head_yaw: float = math.nan       # camera frame
    head_pitch: float = math.nan
    frontal: bool = False            # |head yaw vs the resting pose| small enough for eye / mouth / face-shape baselines
    ear: float = math.nan            # closure read (mean of readable eyes, frontal)
    mar: float = math.nan
    mouth_w: float = math.nan
    signature: list[float] | None = None
    iod: float = math.nan
    box_x: float = math.nan
    box_y: float = math.nan
    calib_ok: bool = False           # context: may learn (speed, steady yaw)
    straight: bool = False
    stationary: bool = False
    speed_known: bool = False
    period: float = 0.0              # typical frame period


@dataclass
class CalibState:
    status: str = NONE
    source: str = "none"
    has_centre: bool = False
    yaw: float = math.nan
    pitch: float = math.nan
    radius: float = 10.0
    qual_s: float = 0.0
    fraction: float = 0.0
    head_yaw: float = math.nan       # resting head pose (camera frame)
    head_pitch: float = math.nan
    ear_open: float = math.nan
    mar_neutral: float = math.nan
    mouth_w_neutral: float = math.nan

    @property
    def calibrated(self) -> bool:
        return self.status == CALIBRATED


class Calibration:
    def __init__(self, cfg: DmsConfig) -> None:
        self.cfg = cfg
        self.reset()

    # ------------------------------------------------------------------ resets
    def reset(self) -> None:
        """New drive / new driver: everything, including the driver baselines."""

        c = self.cfg.calibration
        self.state = CalibState(radius=c.default_radius_deg)
        self.reset_baselines()
        self.reset_signature()
        self.reset_motion()
        self._restart_stage1()
        self.last_ema_t = math.nan
        self.change_pending = False
        self.gap_start_t = math.nan
        self.last_face_t = math.nan
        self.pre_gap: tuple[float, float, float, list[float] | None] | None = None
        self.post_gap_s = 0.0
        self.post_iod: list[float] = []
        self.post_bx: list[float] = []
        self.post_by: list[float] = []
        self.post_sig: list[list[float]] = []
        self.gap_stationary = False
        self.gap_known_stop = False
        self.recent_iod = self.recent_bx = self.recent_by = math.nan
        self._apply_seed()

    def _apply_seed(self) -> None:
        v = self.cfg.vehicle
        if math.isfinite(v.seed_yaw_deg) and math.isfinite(v.seed_pitch_deg) and not self.state.has_centre:
            self._set_centre(v.seed_yaw_deg, v.seed_pitch_deg, self.cfg.calibration.default_radius_deg, PROVISIONAL, "seed")

    def reset_baselines(self) -> None:
        self.base_t = math.nan            # last 1-Hz baseline sample
        self.base_update_t = math.nan
        self.ear_ring: list[float] = []
        self.mar_ring: list[float] = []
        self.mw_ring: list[float] = []
        self.state.ear_open = self.state.mar_neutral = self.state.mouth_w_neutral = math.nan
        self.state.head_yaw = self.state.head_pitch = math.nan

    def reset_signature(self) -> None:
        self.sig_ring: list[tuple[float, list[float]]] = []
        self.sig_t = math.nan

    def reset_motion(self) -> None:
        self.motion: list[tuple[float, float, float, float, float]] = []   # (t, head yaw, head pitch, box x, box y)
        self.motion_t = math.nan
        self.bump_since = math.nan

    def _restart_stage1(self) -> None:
        self.samples: list[tuple[float, float, float, float, float]] = []   # (qual_s, yaw, pitch, head yaw, head pitch)
        self.state.qual_s = 0.0
        self.sample_t = math.nan
        self.last_check_qs = -1e9
        self.low_conf_emitted = False
        self.state.fraction = 0.0
        self._reset_anchor()

    def _reset_anchor(self) -> None:
        """Re-anchoring window and posture reference (fresh after every (re-)calibration)."""

        self.win: list[tuple[float, float, float, float, float]] = []   # (qual_s, yaw, pitch, head yaw, head pitch)
        self.win_start_qs = self.state.qual_s
        self.last_recheck_qs = self.state.qual_s
        self.pose: list[tuple[float, float, float, float]] = []   # (t, iod, box x, box y)
        self.pose_t = math.nan
        self.pose_ref: tuple[float, float, float] | None = None
        self.posture_since = math.nan
        self.posture_t = math.nan
        self.refine = False              # the next check follows a re-anchor: a clean window, a finer threshold

    def force_restart(self) -> None:
        """Manual recalibration (button long press / app): Stage 1 from scratch, baselines kept."""

        self.state.status, self.state.source, self.state.has_centre = NONE, "none", False
        self.state.yaw = self.state.pitch = math.nan
        self.state.radius = self.cfg.calibration.default_radius_deg
        self._restart_stage1()
        self.reset_motion()
        self._apply_seed()

    def _set_centre(self, yaw: float, pitch: float, radius: float, status: str, source: str) -> None:
        s = self.state
        s.yaw, s.pitch, s.radius, s.status, s.source, s.has_centre = yaw, pitch, radius, status, source, True

    # ------------------------------------------------------------------ signature / baselines
    def signature(self) -> list[float] | None:
        c = self.cfg.calibration
        if len(self.sig_ring) < 5 or self.sig_ring[-1][0] - self.sig_ring[0][0] < c.signature_min_s:
            return None
        return [median([s[1][k] for s in self.sig_ring]) for k in range(SIGNATURE_LEN)]

    def _update_baselines(self, f: CalibFrame) -> None:
        c = self.cfg.calibration
        s = self.state
        if f.tracking and f.frontal and f.gaze_valid and (not math.isfinite(self.base_t) or f.t - self.base_t >= self.cfg.drowsiness.ear_open_sample_s):
            on_road = True
            if s.has_centre and math.isfinite(f.gaze_yaw):
                dy, dp = f.gaze_yaw - s.yaw, f.gaze_pitch - s.pitch
                on_road = dy * dy + dp * dp <= s.radius * s.radius
            if on_road:
                self.base_t = f.t
                cap = self.cfg.drowsiness.ear_open_window
                for ring, v in ((self.ear_ring, f.ear), (self.mar_ring, f.mar), (self.mw_ring, f.mouth_w)):
                    if math.isfinite(v):
                        ring.append(v)
                        if len(ring) > cap:
                            del ring[0]
        if len(self.ear_ring) >= 10 and (not math.isfinite(self.base_update_t) or f.t - self.base_update_t >= 10.0):
            self.base_update_t = f.t
            s.ear_open = percentile(sorted(self.ear_ring), c.ear_open_percentile)
            if len(self.mar_ring) >= 10:
                s.mar_neutral = percentile(sorted(self.mar_ring), c.mar_neutral_percentile)
            if len(self.mw_ring) >= 10:
                s.mouth_w_neutral = percentile(sorted(self.mw_ring), 50.0)
        if f.tracking and f.frontal and f.signature is not None and (not math.isfinite(self.sig_t) or f.t - self.sig_t >= 0.5):
            self.sig_t = f.t
            self.sig_ring.append((f.t, list(f.signature)))
            if len(self.sig_ring) > SIGNATURE_CAP:
                del self.sig_ring[0]

    # ------------------------------------------------------------------ the step
    def update(self, f: CalibFrame) -> list[Event]:
        events: list[Event] = []
        c = self.cfg.calibration
        s = self.state
        self._update_baselines(f)
        events.extend(self._driver_change(f))
        if self.change_pending:
            return events
        events.extend(self._bump(f))

        qualifies = f.tracking and f.gaze_valid and f.calib_ok and math.isfinite(f.gaze_yaw)
        if qualifies:
            s.qual_s += f.dt
            if not math.isfinite(self.sample_t) or f.t - self.sample_t >= c.sample_interval_s:
                self.sample_t = f.t
                if s.status != CALIBRATED:
                    self.samples.append((s.qual_s, f.gaze_yaw, f.gaze_pitch, f.head_yaw, f.head_pitch))
                    while self.samples and (self.samples[0][0] < s.qual_s - c.max_collect_s or len(self.samples) > STAGE1_CAP):
                        del self.samples[0]
                else:
                    self._ema(f)
                    if f.straight:
                        self.win.append((s.qual_s, f.gaze_yaw, f.gaze_pitch, f.head_yaw, f.head_pitch))
                        while self.win and ((self.win[0][0] < s.qual_s - c.recentre_window_s and len(self.win) > c.recentre_min_samples)
                                            or len(self.win) > STAGE1_CAP):
                            del self.win[0]
        if s.status != CALIBRATED and qualifies and s.qual_s - self.last_check_qs >= c.check_interval_s:
            self.last_check_qs = s.qual_s
            events.extend(self._check(f.t))
        if s.status == CALIBRATED:
            events.extend(self._posture(f))
            if qualifies and s.qual_s - self.last_recheck_qs >= c.recentre_interval_s:
                self.last_recheck_qs = s.qual_s
                events.extend(self._recheck(f.t))
        # resting head pose before calibration: median of the Stage-1 samples
        if s.status != CALIBRATED and len(self.samples) >= 3 and s.qual_s >= 3.0:
            s.head_yaw = median([x[3] for x in self.samples])
            s.head_pitch = median([x[4] for x in self.samples])
        return events

    def _check(self, t: float) -> list[Event]:
        c = self.cfg.calibration
        s = self.state
        if s.qual_s < c.provisional_min_s or len(self.samples) < 3:
            return []
        m = histogram_mode([x[1] for x in self.samples], [x[2] for x in self.samples], self.cfg)
        if m is None:
            return []
        s.fraction = m.fraction
        events: list[Event] = []
        if s.qual_s >= c.collect_s and m.fraction >= c.confidence_fraction:
            self._set_centre(m.yaw, m.pitch, m.radius, CALIBRATED, "stage1")
            yaws = [x[3] for x in self.samples if (x[1] - m.yaw) ** 2 + (x[2] - m.pitch) ** 2 <= m.radius * m.radius]
            pits = [x[4] for x in self.samples if (x[1] - m.yaw) ** 2 + (x[2] - m.pitch) ** 2 <= m.radius * m.radius]
            if yaws:
                s.head_yaw, s.head_pitch = median(yaws), median(pits)
            self.samples = []
            self.last_ema_t = t
            self._reset_anchor()
            events.append(Event(EventType.CALIBRATED, t, t, value=m.radius, detail=s.source,
                                extra={"yaw": round(m.yaw, 2), "pitch": round(m.pitch, 2), "fraction": round(m.fraction, 3)}))
            return events
        if s.qual_s >= c.max_collect_s:
            if not self.low_conf_emitted:
                self.low_conf_emitted = True
                events.append(Event(EventType.CALIBRATION_LOW_CONFIDENCE, t, t, value=m.fraction))
            if s.source == "seed":
                s.status = LOW_CONFIDENCE
            else:
                self._set_centre(m.yaw, m.pitch, m.radius, LOW_CONFIDENCE, "running")
        elif s.qual_s >= c.provisional_min_s and s.source in ("none", "running"):
            self._set_centre(m.yaw, m.pitch, c.default_radius_deg, PROVISIONAL, "running")
        return events

    def _ema(self, f: CalibFrame) -> None:
        c = self.cfg.calibration
        s = self.state
        if not f.straight:
            return
        dy, dp = f.gaze_yaw - s.yaw, f.gaze_pitch - s.pitch
        if dy * dy + dp * dp > s.radius * s.radius:
            return
        step = 0.0 if not math.isfinite(self.last_ema_t) else min(1.0, max(0.0, f.t - self.last_ema_t))
        self.last_ema_t = f.t
        if step <= 0.0:
            return
        alpha = min(1.0, step / c.ema_tau_s)
        cap = c.max_drift_deg_per_min / 60.0 * step
        for kind in (0, 1):
            if kind == 0:
                ey, ep = alpha * dy, alpha * dp
            else:
                if not (math.isfinite(f.head_yaw) and math.isfinite(s.head_yaw)):
                    continue
                ey, ep = alpha * (f.head_yaw - s.head_yaw), alpha * (f.head_pitch - s.head_pitch)
            norm = math.sqrt(ey * ey + ep * ep)
            if norm > cap:
                ey, ep = ey * cap / norm, ep * cap / norm
            if kind == 0:
                s.yaw += ey
                s.pitch += ep
            else:
                s.head_yaw += ey
                s.head_pitch += ep

    # ------------------------------------------------------------------ re-anchoring
    def _recheck(self, t: float) -> list[Event]:
        """The Stage-1 mode of the recent window against the centre (see the module docstring)."""

        c = self.cfg.calibration
        s = self.state
        if len(self.win) < c.recentre_min_samples or s.qual_s - self.win_start_qs < c.recentre_min_s:
            return []
        m = histogram_mode([x[1] for x in self.win], [x[2] for x in self.win], self.cfg)
        if m is None or m.fraction < c.confidence_fraction:
            return []
        dy, dp = m.yaw - s.yaw, m.pitch - s.pitch
        d = math.sqrt(dy * dy + dp * dp)
        posture = math.isfinite(self.posture_t) and t - self.posture_t <= c.posture_hold_s
        threshold = c.recentre_posture_deg if posture else c.recentre_drift_deg
        if self.refine:
            self.refine = False
            threshold = min(threshold, c.recentre_refine_deg)
        if d < threshold:
            return []
        if d > s.radius and not posture:
            return []      # a big unexplained jump is not drift: the EMA / the bump test / a restart handle it
        large = d > s.radius
        yaws = [x[3] for x in self.win if (x[1] - m.yaw) ** 2 + (x[2] - m.pitch) ** 2 <= m.radius * m.radius]
        pits = [x[4] for x in self.win if (x[1] - m.yaw) ** 2 + (x[2] - m.pitch) ** 2 <= m.radius * m.radius]
        if yaws:
            s.head_yaw, s.head_pitch = median(yaws), median(pits)
        detail = "posture" if posture else "drift"
        if large:
            # the driver moved so much that the old road is off the road: Stage 1 again, from the new mode
            self._set_centre(m.yaw, m.pitch, m.radius, PROVISIONAL, "recentre")
            self._restart_stage1()
            detail = "posture_large"
        else:
            self._set_centre(m.yaw, m.pitch, m.radius, CALIBRATED, "recentre")
            self.last_ema_t = t
            self._reset_anchor()
            self.refine = detail == "drift" or detail == "posture"   # one finer check on the clean window that follows
        return [Event(EventType.RECENTRED, t, t, value=d, detail=detail,
                      extra={"dyaw": round(dy, 2), "dpitch": round(dp, 2), "fraction": round(m.fraction, 3)})]

    def _posture(self, f: CalibFrame) -> list[Event]:
        """Head distance / position / resting pose against the reference of the last anchor."""

        c = self.cfg.calibration
        s = self.state
        if not (f.tracking and f.gaze_valid and math.isfinite(f.gaze_yaw) and math.isfinite(f.iod) and math.isfinite(f.box_x)):
            return []
        dy, dp = f.gaze_yaw - s.yaw, f.gaze_pitch - s.pitch
        if dy * dy + dp * dp > s.radius * s.radius:
            return []      # looking away: the head is not in its driving posture
        if math.isfinite(self.pose_t) and f.t - self.pose_t < 0.5:
            return []
        self.pose_t = f.t
        self.pose.append((f.t, f.iod, f.box_x, f.box_y))
        if len(self.pose) > POSE_CAP:
            del self.pose[0]
        short_s = max(c.posture_short_s, 3.0 * f.period)
        short = [x for x in self.pose if x[0] > f.t - short_s]
        if len(short) < 3:
            return []
        med = tuple(median([x[k] for x in short]) for k in (1, 2, 3))
        if self.pose_ref is None:
            self.pose_ref = med
            return []
        r = self.pose_ref
        bx, by = med[1] - r[1], med[2] - r[2]
        changed = abs(med[0] / r[0] - 1.0) > c.posture_iod_ratio or math.sqrt(bx * bx + by * by) > c.posture_box_shift
        if not changed:
            self.posture_since = math.nan
            return []
        if not math.isfinite(self.posture_since):
            self.posture_since = f.t
        if f.t - self.posture_since < c.posture_persist_s:
            return []
        # a new posture: re-anchor on what comes after it, and re-learn the eye / mouth baselines
        self.pose_ref = med
        self.posture_since = math.nan
        self.posture_t = f.t
        self.win = []
        self.win_start_qs = s.qual_s
        self.ear_ring, self.mar_ring, self.mw_ring = [], [], []
        return [Event(EventType.POSTURE_CHANGE, f.t, f.t - c.posture_persist_s, value=med[0] / r[0],
                      extra={"dbox": round(math.sqrt(bx * bx + by * by), 4)})]

    # ------------------------------------------------------------------ camera bump
    def _bump(self, f: CalibFrame) -> list[Event]:
        c = self.cfg.calibration
        s = self.state
        if not (f.tracking and math.isfinite(f.head_yaw) and math.isfinite(f.box_x)):
            return []
        if math.isfinite(self.motion_t) and f.t - self.motion_t < 0.5:
            return []
        self.motion_t = f.t
        self.motion.append((f.t, f.head_yaw, f.head_pitch, f.box_x, f.box_y))
        while self.motion and (self.motion[0][0] < f.t - c.bump_long_s - c.bump_short_s * 2.0 or len(self.motion) > MOTION_CAP):
            del self.motion[0]
        short_s = max(c.bump_short_s, 3.0 * f.period)
        short = [m for m in self.motion if m[0] > f.t - short_s]
        long_ = [m for m in self.motion if f.t - short_s - c.bump_long_s <= m[0] <= f.t - short_s]
        if len(short) < 3 or len(long_) < 4 or long_[-1][0] - long_[0][0] < c.bump_min_long_s or not s.has_centre:
            self.bump_since = math.nan
            return []
        d = [median([m[k] for m in short]) - median([m[k] for m in long_]) for k in (1, 2, 3, 4)]
        dh = math.sqrt(d[0] * d[0] + d[1] * d[1])
        k = self.cfg.front_end.focal_scale * math.pi / 180.0
        px, py = k * d[0], -k * d[1]
        pred = math.sqrt(px * px + py * py)
        obs = math.sqrt(d[2] * d[2] + d[3] * d[3])
        cos = (px * d[2] + py * d[3]) / (pred * obs) if pred > 0.0 and obs > 0.0 else 0.0
        if dh >= c.bump_head_deg and obs >= c.bump_box_ratio * pred and cos >= c.bump_cos:
            if not math.isfinite(self.bump_since):
                self.bump_since = f.t
            if f.t - self.bump_since >= c.bump_persist_s:
                # a camera rotation moves the gaze read exactly as it moves the head read
                ny, np_ = s.yaw + d[0], s.pitch + d[1]
                if math.isfinite(s.head_yaw):
                    s.head_yaw += d[0]
                    s.head_pitch += d[1]
                self._set_centre(ny, np_, s.radius, PROVISIONAL, "bump")
                self._restart_stage1()
                self.reset_motion()
                return [Event(EventType.CAMERA_BUMP, f.t, f.t - c.bump_persist_s, value=dh,
                              extra={"dyaw": round(d[0], 2), "dpitch": round(d[1], 2)})]
        else:
            self.bump_since = math.nan
        return []

    # ------------------------------------------------------------------ driver change
    def _driver_change(self, f: CalibFrame) -> list[Event]:
        """A face gap of >= change_gap_s at a stop, then a different face or seat position."""

        c = self.cfg.calibration
        events: list[Event] = []
        if not f.face:
            if not math.isfinite(self.gap_start_t) and math.isfinite(self.last_face_t):
                self.gap_start_t = self.last_face_t
                self.pre_gap = (self.recent_iod, self.recent_bx, self.recent_by, self.signature()) if math.isfinite(self.recent_iod) else None
                self.gap_stationary = f.stationary or not f.speed_known
                self.gap_known_stop = f.stationary and f.speed_known
            elif math.isfinite(self.gap_start_t) and (f.stationary or not f.speed_known):
                self.gap_stationary = True
                self.gap_known_stop = self.gap_known_stop or (f.stationary and f.speed_known)
            return events
        # face present
        if math.isfinite(self.gap_start_t):
            gap = f.t - self.gap_start_t
            self.gap_start_t = math.nan
            need = c.change_gap_s if self.gap_known_stop else c.change_gap_unknown_speed_s
            if gap >= need and self.gap_stationary and self.pre_gap is not None:
                self.change_pending = True
                self.post_gap_s = 0.0
                self.post_iod, self.post_bx, self.post_by, self.post_sig = [], [], [], []
        self.last_face_t = f.t
        if f.tracking and math.isfinite(f.iod):
            self._recent_track(f)
        if self.change_pending and f.tracking:
            self.post_gap_s += f.dt
            capped_append(self.post_iod, f.iod, CAP_POST_GAP)
            capped_append(self.post_bx, f.box_x, CAP_POST_GAP)
            capped_append(self.post_by, f.box_y, CAP_POST_GAP)
            if f.frontal and f.signature is not None:
                capped_append(self.post_sig, list(f.signature), CAP_POST_GAP)
            if self.post_gap_s >= c.change_compare_s:
                self.change_pending = False
                iod0, bx0, by0, sig0 = self.pre_gap
                iod1, bx1, by1 = median(self.post_iod), median(self.post_bx), median(self.post_by)
                reasons = []
                if abs(iod1 / iod0 - 1.0) > c.change_iod_ratio:
                    reasons.append("seat")
                if math.hypot(bx1 - bx0, by1 - by0) > c.change_box_shift:
                    reasons.append("position")
                dist = math.nan
                if sig0 is not None and len(self.post_sig) >= 5:
                    sig1 = [median([s[k] for s in self.post_sig]) for k in range(SIGNATURE_LEN)]
                    dist = signature_distance(sig0, sig1)
                    if dist > c.change_signature:
                        reasons.append("face")
                if reasons:
                    events.append(Event(EventType.DRIVER_CHANGE, f.t, f.t - self.post_gap_s, value=dist if math.isfinite(dist) else 0.0,
                                        detail="+".join(reasons)))
        return events

    def _recent_track(self, f: CalibFrame) -> None:
        """Slow EMA (tau 10 s) of the tracked face geometry: the pre-gap reference of the driver-change test."""

        if not math.isfinite(self.recent_iod):
            self.recent_iod, self.recent_bx, self.recent_by = f.iod, f.box_x, f.box_y
            return
        a = min(1.0, f.dt / 10.0)
        self.recent_iod += a * (f.iod - self.recent_iod)
        self.recent_bx += a * (f.box_x - self.recent_bx)
        self.recent_by += a * (f.box_y - self.recent_by)
