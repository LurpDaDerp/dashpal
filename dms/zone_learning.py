"""Zone learning (spec "Zone learning"): DBSCAN on off-road fixations.

A fixation is gaze held within 2 deg of its running centre for >= 200 ms outside the road centre,
at 20 km/h or more with a known speed (at any speed without one; the engine gates the frames).
Fixations (driver-relative yaw / pitch, duration, start time) are kept for the trip (400 at
most; nothing is stored across trips - every drive calibrates afresh).  A DBSCAN cluster whose
fixations recur over >= 5 minutes, whose glances are brief (median < 1 s) and whose centre lies
within 12 deg of a default mirror box replaces that mirror's box with an ellipse fitted to the
cluster.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .alerts import Event, EventType
from .config import DmsConfig
from .zones import ZoneMap


@dataclass
class Fixation:
    yaw: float
    pitch: float
    dur: float
    t: float          # start time (engine clock)


def dbscan(points: list[tuple[float, float]], eps: float, min_pts: int) -> list[int]:
    """Labels (-1 noise, 0.. clusters) in deterministic index order; every point enters the
    expansion queue at most once (the C twin uses an n-sized queue)."""

    n = len(points)
    labels = [-2] * n                   # -2 unvisited, -1 noise
    eps2 = eps * eps

    def neighbours(i: int) -> list[int]:
        xi, yi = points[i]
        out = []
        for j in range(n):
            dx, dy = points[j][0] - xi, points[j][1] - yi
            if dx * dx + dy * dy <= eps2:
                out.append(j)
        return out

    cluster = 0
    for i in range(n):
        if labels[i] != -2:
            continue
        nb = neighbours(i)
        if len(nb) < min_pts:
            labels[i] = -1
            continue
        labels[i] = cluster
        queue: list[int] = []
        for j in nb:
            if labels[j] == -2:
                labels[j] = cluster
                queue.append(j)
            elif labels[j] == -1:
                labels[j] = cluster
        k = 0
        while k < len(queue):
            j = queue[k]
            k += 1
            nb2 = neighbours(j)
            if len(nb2) >= min_pts:
                for m in nb2:
                    if labels[m] == -2:
                        labels[m] = cluster
                        queue.append(m)
                    elif labels[m] == -1:
                        labels[m] = cluster
        cluster += 1
    return labels


class ZoneLearner:
    def __init__(self, cfg: DmsConfig) -> None:
        self.cfg = cfg
        self.fixations: list[Fixation] = []
        self.reset_candidate()
        self.last_run_t = math.nan

    def reset_candidate(self) -> None:
        self.c_n = 0
        self.c_y = self.c_p = 0.0
        self.c_start = 0.0
        self.c_dur = 0.0
        self.c_road = True

    def _close(self, road_centre: bool) -> None:
        z = self.cfg.zone_learning
        if self.c_n > 0 and self.c_dur >= z.fixation_min_s and not road_centre:
            self.fixations.append(Fixation(self.c_y, self.c_p, self.c_dur, self.c_start))
            if len(self.fixations) > z.max_points:
                del self.fixations[0]
        self.reset_candidate()

    def observe(self, t: float, dt: float, yaw: float | None, pitch: float | None, in_road_centre: bool) -> None:
        """One tracked frame (``yaw`` None = no fresh gaze: the running fixation ends)."""

        z = self.cfg.zone_learning
        if not z.enabled:
            return
        if yaw is None:
            self._close(self.c_road)
            return
        if self.c_n > 0:
            dy, dp = yaw - self.c_y, pitch - self.c_p
            if dy * dy + dp * dp <= z.fixation_max_dev_deg * z.fixation_max_dev_deg:
                self.c_n += 1
                self.c_y += dy / self.c_n
                self.c_p += dp / self.c_n
                self.c_dur += dt
                self.c_road = self.c_road and in_road_centre
                return
            self._close(self.c_road)
        self.c_n, self.c_y, self.c_p, self.c_dur, self.c_start = 1, yaw, pitch, 0.0, t
        self.c_road = in_road_centre

    def run(self, t: float, zones: ZoneMap) -> list[Event]:
        """DBSCAN over the stored fixations; reshapes the mirror zones it can confirm."""

        z = self.cfg.zone_learning
        self.last_run_t = t
        events: list[Event] = []
        if not z.enabled or len(self.fixations) < z.min_cluster_points:
            return events
        pts = [(f.yaw, f.pitch) for f in self.fixations]
        labels = dbscan(pts, z.eps_deg, z.min_pts)
        n_clusters = max(labels) + 1 if labels else 0
        for c in range(n_clusters):
            members = [self.fixations[i] for i in range(len(pts)) if labels[i] == c]
            if len(members) < z.min_cluster_points:
                continue
            t0 = t1 = members[0].t
            for m in members:
                t0, t1 = min(t0, m.t), max(t1, m.t)
            if t1 - t0 < z.min_span_s:
                continue
            durs = sorted(m.dur for m in members)
            k = len(durs)
            med = durs[k // 2] if k % 2 else 0.5 * (durs[k // 2 - 1] + durs[k // 2])
            if med >= z.max_median_s:
                continue
            my = mp = 0.0
            for m in members:
                my += m.yaw
                mp += m.pitch
            my /= k
            mp /= k
            vy = vp = 0.0
            for m in members:
                vy += (m.yaw - my) ** 2
                vp += (m.pitch - mp) ** 2
            sy, sp = math.sqrt(vy / k), math.sqrt(vp / k)
            best, best_d = -1, z.anchor_deg
            for i, zone in enumerate(zones.base):
                if not zone.learnable:
                    continue
                ay, ap = zones.anchor(i)
                dd = math.hypot(my - ay, mp - ap)
                if dd <= best_d:
                    best, best_d = i, dd
            if best < 0:
                continue
            ry = max(z.min_axis_deg, z.axis_sd * sy) + z.margin_deg
            rp = max(z.min_axis_deg, z.axis_sd * sp) + z.margin_deg
            old = zones.zones[best]
            moved = old.shape != "ellipse" or math.hypot(old.yaw_c - my, old.pitch_c - mp) > 1.0
            zones.set_learned(best, my, mp, ry, rp)
            if moved:
                events.append(Event(EventType.ZONE_LEARNED, t, t, value=float(k), detail=zones.zones[best].name,
                                    extra={"yaw": round(my, 2), "pitch": round(mp, 2), "yaw_r": round(ry, 2), "pitch_r": round(rp, 2)}))
        return events
