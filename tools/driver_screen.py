"""The driver screen of the gaze demo (gaze-demo/driver_monitor_demo/driver_view.py), drawn from the
board's USB output by `dms_device.py view`.

The camera picture with four elements and nothing else:

* The gaze as a 3-D arrow from between the eyes (green on the road, amber off it, red once an
  alert is critical).
* A gaze target in the side panel: the dot is the gaze relative to the calibrated road centre,
  the green area is the road (ROAD_CENTRE and FORWARD_ROAD of the zone table).
* One drowsiness indicator in the side panel: an eye that follows the eye openness, with a status
  that turns red for a closure longer than a blink or for frequent blinking and amber for a yawn.
* A centred text alert: amber when the eyes have been off the road too long, red when that
  persists or when the eyes stay closed.

The board's engine is dms-core (dms/engine.py), not the demo's rule set, so the display state is
fed from what the firmware prints: the per-frame line (`{"t":...}`, serial_io_print_frame: the
driver-relative gaze, zone, calibration, eye closure, fatigue level, buzzer) and the event lines
(`{"event":...}`).  The road alert shows what the buzzer voices: an audible LONG_GLANCE / VATS /
FACE_LOST / PHONE_PATTERN / LOOK_BACK / REPEATED_DISTRACTION, red while the engine's sound for it is critical;
WAKE UP follows MICROSLEEP / SLEEP / UNRESPONSIVE (eyes closed) / REPEAT_MICROSLEEP; UNRESPONSIVE
"no_return" (still away 3 s after a warning) turns the road alert red.  Without the per-frame line
(device.serial_frames = 0) the frame's own overlay is used and the gaze target has no dot.

Only OpenCV and numpy at run time (plus dms/config.py, standard library only, for the zone table
and the thresholds).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_DUPLEX
WHITE = (240, 244, 246)
GREY = (150, 156, 162)
CYAN = (230, 200, 70)
GREEN = (96, 214, 110)
AMBER = (40, 176, 255)
RED = (58, 58, 235)
INK = (18, 20, 24)
PANEL = (24, 26, 30)
DIAL = (38, 41, 46)
RING = (98, 104, 112)
ROAD_FILL = (48, 92, 56)
SCLERA = (232, 236, 238)

OK, WARNING, CRITICAL = 0, 1, 2
LEVEL_COLOR = {OK: GREEN, WARNING: AMBER, CRITICAL: RED}
LEVEL_TEXT = {WARNING: INK, CRITICAL: WHITE}   # text on a fill of that level's colour

# firmware event names (DMS_EVENT_NAMES)
DISTRACTION = {"LONG_GLANCE", "VATS", "FACE_LOST", "PHONE_PATTERN", "LOOK_BACK", "REPEATED_DISTRACTION"}
CLOSED_EYES = {"MICROSLEEP", "SLEEP", "UNRESPONSIVE", "REPEAT_MICROSLEEP"}

TARGET_MAX_DEG = 45.0                   # the rim of the gaze target
TARGET_RINGS_DEG = (15.0, 30.0, 45.0)
# display-only rule (the engine has none for fast blinking): a resting driver blinks 15-20 times a minute
BLINK_WINDOW_S = 10.0
FREQUENT_BLINKS = 6                     # blinks within the window (36 / min)
HOLD_S = 2.0                            # a closure stays lit this long after it ends (closed eyes cannot read the screen)
YAWN_SHOW_S = 3.0                       # the board reports a yawn once, when it is recognised
ALERT_MIN_S = 1.0                       # the road alert stays at least this long after its last event ...
ALERT_MAX_S = 6.0                       # ... and clears by itself after this long without one
ALERT_Y = 0.68                          # centre of the text alert as a share of the screen height: below the eyes
ARROW_SIDES = 20
FOCAL_SCALE = 0.770                     # fx / image width of the XIAO's OV2640 (app_config.h APP_FOCAL_SCALE)
CANVAS = (1280, 720)                    # the demo's 16:9 screen: the side panel takes the bars of the 4:3 camera first


def unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return v / max(float(np.linalg.norm(v)), 1e-9)


LIGHT = unit([-0.35, -0.55, 0.75])      # from the viewer's upper left


def angles_to_vector(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    """dms/util.py: camera-frame yaw / pitch -> the stored gaze (x image right, y down, z toward the viewer)."""
    y, p = math.radians(yaw_deg), math.radians(pitch_deg)
    return np.asarray([math.cos(p) * math.sin(y), -math.sin(p), math.cos(p) * math.cos(y)], dtype=np.float64)


def points(values) -> np.ndarray:
    return np.rint(np.asarray(values)).astype(np.int32)


def _num(v) -> float:
    return float(v) if isinstance(v, (int, float)) else math.nan


@dataclass(frozen=True)
class Alert:
    text: str
    level: int   # WARNING or CRITICAL


@dataclass
class BoardFrame:
    """What the board said about one pipeline frame (the `{"t"}` line, or the stream frame's "ov")."""

    t: float
    face: bool
    gaze: tuple[float, float] | None    # camera frame, deg (+ image right / up)
    rel: tuple[float, float] | None     # driver-relative: yaw + toward the passenger, pitch + up
    zone: str
    cal: str                            # NONE / PROVISIONAL / CALIBRATED / LOW_CONFIDENCE
    cal_progress: float
    radius: float                       # the calibrated road-centre radius (ROAD_CENTRE), deg
    openness: float                     # NaN = eyes not measurable
    closed: bool
    closure_s: float                    # NaN = unknown (estimated by the screen)
    fatigue: str                        # ALERT / EARLY / DROWSY / SEVERE
    sound: str                          # none / chime / warning / critical


def _pair(v) -> tuple[float, float] | None:
    if isinstance(v, list) and len(v) >= 2 and all(isinstance(x, (int, float)) for x in v[:2]):
        return float(v[0]), float(v[1])
    return None


def from_frame_line(d: dict) -> BoardFrame:
    """serial_io_print_frame's line."""
    fatigue = d.get("fatigue")
    return BoardFrame(t=_num(d.get("t")), face=d.get("q") != "LOST", gaze=_pair(d.get("gaze")), rel=_pair(d.get("rel")),
                      zone=d.get("zone") or "", cal=d.get("cal") or "NONE", cal_progress=_num(d.get("cal_progress")),
                      radius=_num(d.get("r")), openness=_num(d.get("open")), closed=bool(d.get("closed")),
                      closure_s=_num(d.get("closure")),
                      fatigue=fatigue[1] if isinstance(fatigue, list) and len(fatigue) > 1 else "ALERT",
                      sound=d.get("sound") or "none")


def from_overlay(t: float, ov: dict) -> BoardFrame:
    """The stream frame's "ov" (stream.c): no driver-relative gaze, no closure time, no fatigue level."""
    return BoardFrame(t=t, face=bool(ov.get("face")), gaze=_pair(ov.get("gaze")), rel=None, zone=ov.get("zone") or "",
                      cal=ov.get("cal") or "NONE", cal_progress=_num(ov.get("cal_progress")), radius=math.nan,
                      openness=_num(ov.get("open")), closed=bool(ov.get("closed")), closure_s=math.nan, fatigue="ALERT",
                      sound=ov.get("sound") or "none")


def target_point(offset: tuple[float, float], centre: tuple[int, int], radius: int) -> tuple[int, int]:
    """Pixel of an ``(image right, up)`` gaze offset on the target, held at the rim beyond ``TARGET_MAX_DEG``."""
    right, up = offset
    beyond = math.hypot(right, up) / TARGET_MAX_DEG
    if beyond > 1.0:
        right, up = right / beyond, up / beyond
    s = radius / TARGET_MAX_DEG
    return int(round(centre[0] + right * s)), int(round(centre[1] - up * s))


# ------------------------------------------------------------------ primitives
def text_size(text: str, scale: float, thickness: int = 1) -> tuple[int, int]:
    return cv2.getTextSize(text, FONT, scale, thickness)[0]


def fit(text: str, max_width: float, scale: float, thickness: int = 1) -> float:
    width = text_size(text, scale, thickness)[0]
    return scale if width <= max_width else scale * max_width / width


def put_centered(image, text: str, cx: float, cy: float, scale: float, color, thickness: int = 1) -> None:
    w, h = text_size(text, scale, thickness)
    cv2.putText(image, text, (int(round(cx - w / 2)), int(round(cy + h / 2))), FONT, scale, color, thickness, cv2.LINE_AA)


def rounded_rect(image, x0: int, y0: int, x1: int, y1: int, radius: int, color, alpha: float = 1.0) -> None:
    height, width = image.shape[:2]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(width, x1), min(height, y1)
    if x1 <= x0 or y1 <= y0:
        return
    roi = image[y0:y1, x0:x1]
    layer = roi.copy()
    w, h = x1 - x0, y1 - y0
    r = max(0, min(radius, w // 2, h // 2))
    cv2.rectangle(layer, (r, 0), (w - 1 - r, h - 1), color, -1)
    cv2.rectangle(layer, (0, r), (w - 1, h - 1 - r), color, -1)
    for px, py in ((r, r), (w - 1 - r, r), (r, h - 1 - r), (w - 1 - r, h - 1 - r)):
        cv2.circle(layer, (px, py), r, color, -1, cv2.LINE_AA)
    cv2.addWeighted(layer, alpha, roi, 1.0 - alpha, 0.0, dst=roi)


def letterbox(frame: np.ndarray, size: tuple[int, int] = CANVAS) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """The camera picture scaled to the canvas height and centred: ``(canvas, (x, y, w, h) of the picture)``."""
    cw, ch = size
    h, w = frame.shape[:2]
    s = min(cw / w, ch / h)
    pw, ph = int(round(w * s)), int(round(h * s))
    canvas = np.zeros((ch, cw, 3), np.uint8)
    x, y = (cw - pw) // 2, (ch - ph) // 2
    canvas[y:y + ph, x:x + pw] = cv2.resize(frame, (pw, ph), interpolation=cv2.INTER_LINEAR)
    return canvas, (x, y, pw, ph)


# ------------------------------------------------------------------ the 3-D arrow
def arrow_faces(direction, length: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """The arrow as flat faces ``(vertices (n, 3), outward unit normal)`` in a frame centred on its
    tail: x image right, y image down, z toward the viewer (the stored gaze convention)."""

    d = unit(direction)
    helper = np.asarray([0.0, 1.0, 0.0]) if abs(d[1]) < 0.9 else np.asarray([1.0, 0.0, 0.0])
    u = unit(np.cross(d, helper))
    v = np.cross(d, u)
    angle = np.arange(ARROW_SIDES) * (2.0 * math.pi / ARROW_SIDES)
    ring = np.outer(np.cos(angle), u) + np.outer(np.sin(angle), v)
    between = ring + np.roll(ring, -1, axis=0)
    between /= np.linalg.norm(between, axis=1, keepdims=True)
    shaft_r, head_r, head_len = 0.028 * length, 0.075 * length, 0.26 * length
    tail = ring * shaft_r
    neck = tail + d * (length - head_len)
    collar = ring * head_r + d * (length - head_len)
    tip = d * length
    slope = between * head_len + d * head_r
    slope /= np.linalg.norm(slope, axis=1, keepdims=True)
    faces = [(tail, -d), (collar, -d)]
    for i in range(ARROW_SIDES):
        j = (i + 1) % ARROW_SIDES
        faces.append((np.stack([tail[i], tail[j], neck[j], neck[i]]), between[i]))
        faces.append((np.stack([collar[i], collar[j], tip]), slope[i]))
    return faces


def draw_arrow_3d(image, origin, direction, length: float, focal_px: float, color) -> None:
    """A lit solid arrow (cylinder + cone) from ``origin`` along ``direction``, in perspective: it
    foreshortens and its head grows as the gaze turns toward the camera."""

    origin = np.asarray(origin, dtype=np.float64)
    focal_px = max(float(focal_px), 4.0 * length)   # a close camera must not balloon the head over the face
    viewer = np.asarray([0.0, 0.0, focal_px])
    visible = []
    for vertices, normal in arrow_faces(direction, length):
        centre = vertices.mean(axis=0)
        if float(np.dot(normal, viewer - centre)) <= 0.0:
            continue   # faces away from the viewer
        depth = focal_px - vertices[:, 2]   # >= 0.75 focal_px: the arrow is at most a quarter of it long
        visible.append((float(centre[2]), points(origin + vertices[:, :2] * (focal_px / depth)[:, None]), normal))
    visible.sort(key=lambda face: face[0])   # painter's order: the far faces first
    halo = max(3, int(round(0.018 * length)))
    for _, polygon, _ in visible:
        cv2.polylines(image, [polygon], True, INK, halo, cv2.LINE_AA)
    base = np.asarray(color, dtype=np.float64)
    for _, polygon, normal in visible:
        lit = max(0.0, float(np.dot(normal, LIGHT)))
        shade = tuple(int(c) for c in np.clip(base * (0.42 + 0.58 * lit) + 255.0 * 0.30 * lit ** 8, 0, 255))
        cv2.fillConvexPoly(image, polygon, shade, cv2.LINE_AA)
        cv2.polylines(image, [polygon], True, shade, 1, cv2.LINE_AA)   # closes the antialiasing seam to the next face


# ------------------------------------------------------------------ the screen
class DriverScreen:
    def __init__(self, cfg) -> None:
        """``cfg``: the board's dms.config.DmsConfig (zone table, install settings, thresholds)."""
        self.cfg = cfg
        # driver-relative (passenger +) yaw -> image right (zones.py driver_frame_sign; the sign is its own inverse)
        sign = -1.0 if cfg.vehicle.driver_side == "LHD" else 1.0
        self.image_sign = -sign if cfg.vehicle.camera_mirrored else sign
        self.category = {z.name: z.category for z in cfg.zones}
        self.road_rects = [z for z in cfg.zones if z.category == "on_road" and z.shape == "rect"]
        self.long_blink_s = cfg.drowsiness.long_blink_s
        self.default_radius = cfg.calibration.radius_min_deg
        self.reset()

    def reset(self) -> None:
        self.t: float | None = None
        self.last: BoardFrame | None = None
        self.blinks: deque[float] = deque()
        self.closed_since: float | None = None
        self.closure_s = 0.0
        self.closed_until = -math.inf
        self.asleep = False
        self.yawn_until = -math.inf
        self.distraction = 0          # WARNING / CRITICAL while the road alert shows
        self.distraction_t = 0.0

    # ---------------------------------------------------------------- state
    def category_of(self, zone: str) -> str:
        if not zone:
            return ""
        return self.category.get(zone, "non_driving")   # OTHER

    def event(self, ev: dict) -> None:
        """One `{"event":...}` line."""
        name, t = ev.get("event"), _num(ev.get("t"))
        if not math.isfinite(t):
            return
        if name == "YAWN":
            self.yawn_until = t + YAWN_SHOW_S
        elif name == "UNRESPONSIVE" and ev.get("detail") == "no_return" and ev.get("audible"):
            # D4: still off the road (or out of view) after a warning - the road alert turns red
            self.distraction = CRITICAL
            self.distraction_t = t
        elif name in CLOSED_EYES:
            self.asleep = True
            self.closed_until = max(self.closed_until, t + HOLD_S)
        elif name in DISTRACTION and ev.get("audible"):
            self.distraction = max(self.distraction, CRITICAL if int(ev.get("tier") or 0) >= 3 else WARNING)
            self.distraction_t = t

    def update(self, f: BoardFrame) -> None:
        """Advance the display state from one NEW pipeline frame."""
        t = f.t
        if not math.isfinite(t):
            return
        if self.t is not None and t < self.t - 1.0:
            self.reset()   # the clock went backwards: the board restarted
        prev = self.last
        self.t, self.last = t, f
        # closure time: the board's when it prints it, else from the closed flag
        if f.closed:
            if self.closed_since is None:
                self.closed_since = t
            self.closure_s = f.closure_s if math.isfinite(f.closure_s) else t - self.closed_since
        else:
            if prev is not None and prev.closed and self.closure_s < self.long_blink_s:
                self.blinks.append(t)
            self.closed_since, self.closure_s = None, 0.0
        while self.blinks and self.blinks[0] < t - BLINK_WINDOW_S:
            self.blinks.popleft()
        if self.closure_s > self.long_blink_s:
            self.closed_until = max(self.closed_until, t + HOLD_S)
        elif t >= self.closed_until:
            self.asleep = False
        if self.distraction:
            on_road = self.category_of(f.zone) == "on_road"
            if f.sound in ("warning", "critical", "no_face") and not on_road and not self.asleep:
                self.distraction_t = t   # the buzzer still sounds for it
                if f.sound == "critical":
                    self.distraction = CRITICAL
            quiet = t - self.distraction_t
            if quiet >= ALERT_MAX_S or (quiet >= ALERT_MIN_S and on_road):
                self.distraction = 0

    @property
    def eyes_closed(self) -> bool:
        """Closed for longer than a blink (held ``HOLD_S`` after the eyes reopen)."""
        return self.t is not None and self.t < self.closed_until

    @property
    def alert(self) -> Alert | None:
        if self.asleep:
            return Alert("WAKE UP", CRITICAL)
        if self.distraction:
            return Alert("PAY ATTENTION TO THE ROAD", self.distraction)
        return None

    def drowsiness(self) -> tuple[int | None, str]:
        """``(level, label)`` of the drowsiness indicator; level None = nothing to measure."""
        f = self.last
        if f is None or not f.face:
            return None, "NO FACE"
        signs = []
        if self.eyes_closed:
            signs.append((CRITICAL, "EYES CLOSED"))
        if len(self.blinks) >= FREQUENT_BLINKS:
            signs.append((CRITICAL, "FREQUENT BLINKING"))
        if f.fatigue == "SEVERE":
            signs.append((CRITICAL, "DROWSY"))
        if self.t is not None and self.t < self.yawn_until:
            signs.append((WARNING, "YAWNING"))
        if f.fatigue == "DROWSY":
            signs.append((WARNING, "DROWSY"))
        if signs:
            return max(signs, key=lambda sign: sign[0])   # the first of the most severe
        if not math.isfinite(f.openness):
            return None, "EYES NOT VISIBLE"
        return OK, "AWAKE"

    def gaze_offset(self) -> tuple[float, float] | None:
        """The gaze relative to the road centre, ``(image right, up)`` degrees; None without one."""
        f = self.last
        if f is None or f.rel is None or not all(math.isfinite(v) for v in f.rel):
            return None
        return self.image_sign * f.rel[0], f.rel[1]

    def gaze_color(self):
        if self.distraction:
            return LEVEL_COLOR[self.distraction]
        category = self.category_of(self.last.zone) if self.last else ""
        if category == "on_road":
            return GREEN
        return CYAN if not category else AMBER   # no zone: no calibrated reading yet

    # ---------------------------------------------------------------- drawing
    def draw(self, canvas, landmarks, *, rect=None, mirror: bool = False, focal_scale: float = FOCAL_SCALE, t_wall: float = 0.0):
        """Draw the screen on ``canvas`` (BGR, modified in place) and return it.

        ``landmarks``: (478, 2) normalised to the camera picture, or None.  ``rect``: ``(x, y, w, h)``
        of the camera picture inside the canvas.  ``mirror``: the picture was flipped horizontally
        (the landmarks and the gaze are the board's, on the raw frame).  ``t_wall`` drives the pulse."""

        height, width = canvas.shape[:2]
        rect = rect or (0, 0, width, height)
        k = height / 720.0
        color = self.gaze_color()
        self._draw_arrow(canvas, landmarks, rect, mirror, focal_scale, color)

        panel_w, panel_h = int(236 * k), int(457 * k)
        x0, y0 = width - int(24 * k) - panel_w, (height - panel_h) // 2
        rounded_rect(canvas, x0, y0, x0 + panel_w, y0 + panel_h, int(18 * k), PANEL, 0.74)
        cx = x0 + panel_w // 2
        title = max(0.40, 0.50 * k)

        put_centered(canvas, "GAZE", cx, y0 + 30 * k, title, GREY)
        radius = int(92 * k)
        cy = y0 + int(52 * k) + radius
        offset = self.gaze_offset()
        self._draw_target(canvas, offset, (cx, cy), radius, mirror, color, k)
        y = cy + radius
        f = self.last
        if f is None or f.cal == "NONE":
            text, text_color = "look straight ahead", CYAN
        elif offset is None:
            text, text_color = "--", GREY
        else:
            text, text_color = f"{math.hypot(*offset):.0f} deg", color
        put_centered(canvas, text, cx, y + 26 * k, fit(text, panel_w - 28 * k, 0.62 * k), text_color)
        cv2.line(canvas, (x0 + int(22 * k), y + int(52 * k)), (x0 + panel_w - int(22 * k), y + int(52 * k)), RING, 1, cv2.LINE_AA)

        level, label = self.drowsiness()
        put_centered(canvas, "DROWSINESS", cx, y + 78 * k, title, GREY)
        self._draw_eye(canvas, (cx, y + int(128 * k)), int(58 * k), int(28 * k), f.openness if f else math.nan,
                       GREY if level is None else LEVEL_COLOR[level], max(2, int(round(3 * k))))
        self._draw_label(canvas, label, level, cx, y + int(186 * k), panel_w - int(36 * k), int(34 * k), k)

        alert = self.alert
        if alert is not None:
            self._draw_alert(canvas, alert, t_wall, k, 2 * (x0 - int(20 * k) - width // 2))
        return canvas

    def _draw_arrow(self, image, landmarks, rect, mirror: bool, focal_scale: float, color) -> None:
        f = self.last
        # a gaze read through closed lids is not a direction: the arrow goes once the closure outlasts a blink
        if f is None or not f.face or landmarks is None or f.gaze is None or self.closure_s > self.long_blink_s:
            return
        x, y, w, h = rect
        lm = np.asarray(landmarks, dtype=np.float64)[:, :2].copy()
        direction = angles_to_vector(*f.gaze)
        if mirror:
            lm[:, 0] = 1.0 - lm[:, 0]
            direction = direction * np.asarray([-1.0, 1.0, 1.0])
        px = lm * np.asarray([w, h]) + np.asarray([x, y])
        origin = 0.5 * (px[33] + px[263])                      # between the outer eye corners
        face = float(np.linalg.norm(px[10] - px[152]))         # forehead to chin
        length = min(max(face, 0.08 * h), 0.45 * h)
        draw_arrow_3d(image, origin, direction, length, focal_scale * w, color)

    def _draw_target(self, image, offset, centre, radius: int, mirror: bool, color, k: float) -> None:
        cx, cy = centre
        s = radius / TARGET_MAX_DEG
        flip = -1.0 if mirror else 1.0
        cv2.circle(image, centre, radius, DIAL, -1, cv2.LINE_AA)
        f = self.last
        if f is not None and f.cal != "NONE":
            # the road: the on-road rectangles (FORWARD_ROAD) and the calibrated circle (ROAD_CENTRE)
            mask = np.zeros(image.shape[:2], np.uint8)
            for z in self.road_rects:
                xs = sorted(cx + flip * self.image_sign * v * s for v in (max(z.yaw_lo, -TARGET_MAX_DEG), min(z.yaw_hi, TARGET_MAX_DEG)))
                ys = sorted(cy - v * s for v in (max(z.pitch_lo, -TARGET_MAX_DEG), min(z.pitch_hi, TARGET_MAX_DEG)))
                cv2.rectangle(mask, (int(round(xs[0])), int(round(ys[0]))), (int(round(xs[1])), int(round(ys[1]))), 255, -1)
            r = f.radius if math.isfinite(f.radius) and f.radius > 0 else self.default_radius
            cv2.circle(mask, centre, int(round(r * s)), 255, -1, cv2.LINE_AA)
            dial = np.zeros_like(mask)
            cv2.circle(dial, centre, radius, 255, -1, cv2.LINE_AA)
            mask = cv2.bitwise_and(mask, dial)
            alpha = mask[:, :, None].astype(np.float32) / 255.0
            y0, y1, x0, x1 = cy - radius - 1, cy + radius + 2, cx - radius - 1, cx + radius + 2
            roi, a = image[y0:y1, x0:x1], alpha[y0:y1, x0:x1]
            roi[:] = (np.asarray(ROAD_FILL, np.float32) * a + roi * (1.0 - a)).astype(np.uint8)
            contours, _ = cv2.findContours((mask > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(image, contours, -1, GREEN, 1, cv2.LINE_AA)
        cv2.line(image, (cx - radius, cy), (cx + radius, cy), RING, 1, cv2.LINE_AA)
        cv2.line(image, (cx, cy - radius), (cx, cy + radius), RING, 1, cv2.LINE_AA)
        for deg in TARGET_RINGS_DEG:
            cv2.circle(image, centre, int(round(deg * s)), RING, 1, cv2.LINE_AA)
        if f is None or f.cal != "CALIBRATED":
            # the road centre is still being learned: the rim fills with the calibration progress
            done = min(1.0, max(0.0, f.cal_progress if f is not None and math.isfinite(f.cal_progress) else 0.0))
            cv2.ellipse(image, centre, (radius, radius), -90, 0, 360.0 * done, CYAN, max(2, int(round(3 * k))), cv2.LINE_AA)
        if offset is None:
            cv2.circle(image, centre, max(2, int(round(3 * k))), RING, -1, cv2.LINE_AA)
            return
        dot = target_point((flip * offset[0], offset[1]), centre, radius)
        r = max(4, int(round(8 * k)))
        cv2.line(image, centre, dot, color, max(1, int(round(2 * k))), cv2.LINE_AA)
        cv2.circle(image, dot, r + 2, INK, -1, cv2.LINE_AA)
        cv2.circle(image, dot, r, color, -1, cv2.LINE_AA)
        cv2.circle(image, dot, max(1, r // 3), WHITE, -1, cv2.LINE_AA)

    def _draw_eye(self, image, centre, half_w: int, half_h: int, openness: float, color, thickness: int) -> None:
        """An eye whose lids follow ``openness`` (a flat line when closed; an empty outline when unmeasured)."""
        cx, cy = centre
        measured = math.isfinite(openness)
        o = min(max(openness, 0.0), 1.0) if measured else 1.0
        xs = np.linspace(-1.0, 1.0, 25)
        arch = 1.0 - xs * xs
        upper = np.stack([cx + xs * half_w, cy - half_h * o * arch], axis=1)
        lower = np.stack([cx + xs * half_w, cy + 0.75 * half_h * o * arch], axis=1)[::-1]
        outline = points(np.concatenate([upper, lower]))
        x0, y0, x1, y1 = cx - half_w - 2, cy - half_h - 2, cx + half_w + 2, cy + half_h + 2
        inside = x0 >= 0 and y0 >= 0 and x1 <= image.shape[1] and y1 <= image.shape[0]
        if measured and o * half_h >= 2.0 and inside:   # sclera, iris and pupil, clipped by the lids
            roi = image[y0:y1, x0:x1]
            layer = np.full_like(roi, SCLERA)
            iris = (cx - x0, cy - y0)
            cv2.circle(layer, iris, int(0.80 * half_h), color, -1, cv2.LINE_AA)
            cv2.circle(layer, iris, int(0.36 * half_h), INK, -1, cv2.LINE_AA)
            mask = np.zeros(roi.shape[:2], dtype=np.uint8)
            cv2.fillPoly(mask, [outline - np.asarray([x0, y0])], 255, cv2.LINE_AA)
            alpha = mask[:, :, None].astype(np.float32) / 255.0
            roi[:] = (layer * alpha + roi * (1.0 - alpha)).astype(np.uint8)
        cv2.polylines(image, [outline], True, color, thickness, cv2.LINE_AA)

    def _draw_label(self, image, label: str, level: int | None, cx: int, cy: int, width: int, height: int, k: float) -> None:
        scale = fit(label, width - 20 * k, 0.60 * k)
        if level in (WARNING, CRITICAL):   # a filled label only when something is wrong
            rounded_rect(image, cx - width // 2, cy - height // 2, cx + width // 2, cy + height // 2, height // 2, LEVEL_COLOR[level])
            put_centered(image, label, cx, cy, scale, LEVEL_TEXT[level])
        else:
            put_centered(image, label, cx, cy, scale, GREY if level is None else GREEN)

    def _draw_alert(self, image, alert: Alert, t_wall: float, k: float, max_width: int) -> None:
        """The text alert, centred and at most ``max_width`` wide (clear of the side panel), with a
        frame in its colour around the screen."""
        height, width = image.shape[:2]
        color = LEVEL_COLOR[alert.level]
        if alert.level == CRITICAL:   # a critical alert pulses
            pulse = 0.80 + 0.20 * math.sin(2.0 * math.pi * 1.6 * t_wall)
            color = tuple(int(c * pulse) for c in color)
        thickness = max(2, int(round(3 * k)))
        pad_x, pad_y = int(44 * k), int(30 * k)
        scale = fit(alert.text, max_width - 2 * pad_x, 1.7 * k, thickness)
        tw, th = text_size(alert.text, scale, thickness)
        cx, cy = width // 2, int(ALERT_Y * height)
        cv2.rectangle(image, (0, 0), (width - 1, height - 1), color, 2 * max(4, int(round(9 * k))))
        rounded_rect(image, cx - tw // 2 - pad_x, cy - th // 2 - pad_y, cx + tw // 2 + pad_x, cy + th // 2 + pad_y, int(22 * k), color, 0.93)
        put_centered(image, alert.text, cx, cy, scale, LEVEL_TEXT[alert.level], thickness)


def compose(img, screen: DriverScreen, landmarks, *, mirror: bool, t_wall: float, size: tuple[int, int] = CANVAS) -> np.ndarray:
    """The whole driver screen for one camera frame (BGR, any size): letterboxed to ``size``."""
    canvas, rect = letterbox(cv2.flip(img, 1) if mirror else img, size)
    return screen.draw(canvas, landmarks, rect=rect, mirror=mirror, t_wall=t_wall)
