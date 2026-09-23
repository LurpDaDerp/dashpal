"""Event and alert vocabulary shared by every rule module and the alert arbiter."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Severity(Enum):
    INFO = 0        # logged / displayed, never audible
    WARNING = 1     # audible once (short tone)
    CRITICAL = 2    # audible, repeating while it persists


class EventType(Enum):
    # attention (docs/DESIGN.md §5)
    OFF_ROAD_GLANCE = "OFF_ROAD_GLANCE"          # A1: far-off zone or beyond the per-axis limits
    PHONE_PATTERN = "PHONE_PATTERN"              # A1: repeated quick glances toward the lap / centre stack
    LONG_GLANCE = "LONG_GLANCE"                  # A2: single glance off the road >= 3 s (4 s at mirrors / cluster)
    PROLONGED_STARE = "PROLONGED_STARE"          # A2: >= 6 s
    VATS_DISTRACTION = "VATS_DISTRACTION"        # A3: >= 10 s off road within 30 s
    ATTENTION_BUFFER_EMPTY = "ATTENTION_BUFFER_EMPTY"  # A4: AttenD buffer reached 0
    GAZE_CONCENTRATION = "GAZE_CONCENTRATION"    # A5: cognitive-load proxy (info)
    NO_MIRROR_CHECK = "NO_MIRROR_CHECK"          # A5: info
    HEAD_TURNED = "HEAD_TURNED"                  # A6
    HEAD_DOWN = "HEAD_DOWN"                      # A6
    # drowsiness (§6)
    BLINK = "BLINK"                              # info (statistics)
    PROLONGED_CLOSURE = "PROLONGED_CLOSURE"      # 0.5-1.5 s (audible from 1.0 s)
    MICROSLEEP = "MICROSLEEP"                    # >= 1.5 s (Euro NCAP microsleep 1-2 s)
    SLEEP = "SLEEP"                              # >= 3 s (Euro NCAP sleep)
    EYES_CLOSED = "EYES_CLOSED"                  # >= 6 s (Euro NCAP unresponsive)
    SLOW_BLINKS = "SLOW_BLINKS"
    DROWSY = "DROWSY"                            # PERCLOS / score level 1
    SEVERE_DROWSY = "SEVERE_DROWSY"              # level 2
    YAWN = "YAWN"
    FREQUENT_YAWNING = "FREQUENT_YAWNING"
    HEAD_NOD = "HEAD_NOD"
    # system (§7)
    DRIVER_NOT_VISIBLE = "DRIVER_NOT_VISIBLE"
    CALIBRATION_PROVISIONAL = "CALIBRATION_PROVISIONAL"
    CALIBRATION_CONFIRMED = "CALIBRATION_CONFIRMED"
    RECALIBRATED = "RECALIBRATED"
    REFERENCE_STALE = "REFERENCE_STALE"
    DRIVER_CHANGE = "DRIVER_CHANGE"
    CAMERA_MOVED = "CAMERA_MOVED"
    # appended (the C enum mirrors this order; keep <= 32 types: the C active_mask is a uint32)
    EYES_UNREADABLE = "EYES_UNREADABLE"          # face present, eyes not measurable (sunglasses): head-only mode (info)
    DROWSINESS_RECOVERED = "DROWSINESS_RECOVERED"  # the drowsiness level returned to ALERT after sustained recovery (info)


# higher = more urgent; the arbiter voices the highest active audible alert
PRIORITY: dict[EventType, int] = {
    EventType.EYES_CLOSED: 100,
    EventType.SLEEP: 98,
    EventType.MICROSLEEP: 95,
    EventType.SEVERE_DROWSY: 90,
    EventType.PROLONGED_STARE: 85,
    EventType.LONG_GLANCE: 80,
    EventType.PHONE_PATTERN: 75,
    EventType.VATS_DISTRACTION: 70,
    EventType.ATTENTION_BUFFER_EMPTY: 68,
    EventType.OFF_ROAD_GLANCE: 65,
    EventType.HEAD_DOWN: 60,
    EventType.HEAD_TURNED: 55,
    EventType.DROWSY: 50,
    EventType.FREQUENT_YAWNING: 45,
    EventType.PROLONGED_CLOSURE: 40,
    EventType.SLOW_BLINKS: 35,
    EventType.DRIVER_NOT_VISIBLE: 30,
    EventType.HEAD_NOD: 20,
    EventType.YAWN: 15,
    EventType.GAZE_CONCENTRATION: 10,
    EventType.NO_MIRROR_CHECK: 8,
    EventType.RECALIBRATED: 5,
    EventType.CAMERA_MOVED: 5,
    EventType.DRIVER_CHANGE: 5,
    EventType.REFERENCE_STALE: 4,
    EventType.CALIBRATION_CONFIRMED: 3,
    EventType.CALIBRATION_PROVISIONAL: 2,
    EventType.EYES_UNREADABLE: 6,
    EventType.DROWSINESS_RECOVERED: 3,
    EventType.BLINK: 0,
}

SEVERITY: dict[EventType, Severity] = {
    EventType.EYES_CLOSED: Severity.CRITICAL,
    EventType.SLEEP: Severity.CRITICAL,
    EventType.MICROSLEEP: Severity.CRITICAL,
    EventType.SEVERE_DROWSY: Severity.CRITICAL,
    EventType.PROLONGED_STARE: Severity.CRITICAL,
    EventType.LONG_GLANCE: Severity.WARNING,
    EventType.PHONE_PATTERN: Severity.WARNING,
    EventType.VATS_DISTRACTION: Severity.WARNING,
    EventType.ATTENTION_BUFFER_EMPTY: Severity.WARNING,
    EventType.OFF_ROAD_GLANCE: Severity.INFO,      # statistics only: the audible single-glance alert is LONG_GLANCE
    EventType.HEAD_DOWN: Severity.WARNING,
    EventType.HEAD_TURNED: Severity.WARNING,
    EventType.DROWSY: Severity.WARNING,
    EventType.FREQUENT_YAWNING: Severity.WARNING,
    EventType.PROLONGED_CLOSURE: Severity.WARNING,
    EventType.SLOW_BLINKS: Severity.INFO,
    EventType.DRIVER_NOT_VISIBLE: Severity.WARNING,
    EventType.HEAD_NOD: Severity.INFO,
    EventType.YAWN: Severity.INFO,
    EventType.GAZE_CONCENTRATION: Severity.INFO,
    EventType.NO_MIRROR_CHECK: Severity.INFO,
    EventType.RECALIBRATED: Severity.INFO,
    EventType.CAMERA_MOVED: Severity.INFO,
    EventType.DRIVER_CHANGE: Severity.INFO,
    EventType.REFERENCE_STALE: Severity.INFO,
    EventType.CALIBRATION_CONFIRMED: Severity.INFO,
    EventType.CALIBRATION_PROVISIONAL: Severity.INFO,
    EventType.EYES_UNREADABLE: Severity.INFO,
    EventType.DROWSINESS_RECOVERED: Severity.INFO,
    EventType.BLINK: Severity.INFO,
}

MESSAGE: dict[EventType, str] = {
    EventType.OFF_ROAD_GLANCE: "Eyes far off the road",
    EventType.PHONE_PATTERN: "Repeated glances down - phone use?",
    EventType.LONG_GLANCE: "Eyes off the road too long",
    EventType.PROLONGED_STARE: "Look back at the road!",
    EventType.VATS_DISTRACTION: "Too much time looking away",
    EventType.ATTENTION_BUFFER_EMPTY: "Attention buffer empty",
    EventType.GAZE_CONCENTRATION: "Fixed stare - stay engaged",
    EventType.NO_MIRROR_CHECK: "No mirror check for a while",
    EventType.HEAD_TURNED: "Head turned away from the road",
    EventType.HEAD_DOWN: "Head down",
    EventType.BLINK: "blink",
    EventType.PROLONGED_CLOSURE: "Eyes closing",
    EventType.MICROSLEEP: "Microsleep - eyes open!",
    EventType.SLEEP: "Asleep - WAKE UP!",
    EventType.EYES_CLOSED: "EYES CLOSED - WAKE UP!",
    EventType.SLOW_BLINKS: "Slow blinks",
    EventType.DROWSY: "Drowsiness detected - take a break",
    EventType.SEVERE_DROWSY: "Severe drowsiness - stop driving",
    EventType.YAWN: "Yawn",
    EventType.FREQUENT_YAWNING: "Frequent yawning - take a break",
    EventType.HEAD_NOD: "Head nod",
    EventType.DRIVER_NOT_VISIBLE: "Driver not visible",
    EventType.CALIBRATION_PROVISIONAL: "Forward reference provisional",
    EventType.CALIBRATION_CONFIRMED: "Forward reference confirmed",
    EventType.RECALIBRATED: "Forward reference re-calibrated",
    EventType.REFERENCE_STALE: "Forward reference stale",
    EventType.DRIVER_CHANGE: "Driver change suspected",
    EventType.CAMERA_MOVED: "Camera or seat moved",
    EventType.EYES_UNREADABLE: "Eyes not visible - head-only monitoring",
    EventType.DROWSINESS_RECOVERED: "Alertness recovered",
}

# sound pattern names the apps map to tones / buzzer patterns
SOUND: dict[EventType, str] = {
    # four sound classes a driver can learn (Euro NCAP asks only that microsleep / sleep be
    # distinct and more urgent than distraction): critical = siren, distraction = double high,
    # drowsiness = double low, system = single low
    EventType.EYES_CLOSED: "siren",
    EventType.SLEEP: "siren",
    EventType.MICROSLEEP: "siren",
    EventType.SEVERE_DROWSY: "double_low",
    EventType.DROWSY: "double_low",
    EventType.FREQUENT_YAWNING: "double_low",
    EventType.PROLONGED_STARE: "double_high",
    EventType.LONG_GLANCE: "double_high",
    EventType.PHONE_PATTERN: "double_high",
    EventType.VATS_DISTRACTION: "double_high",
    EventType.ATTENTION_BUFFER_EMPTY: "double_high",
    EventType.OFF_ROAD_GLANCE: "double_high",
    EventType.HEAD_DOWN: "double_high",
    EventType.HEAD_TURNED: "double_high",
    EventType.DRIVER_NOT_VISIBLE: "single_low",
}


@dataclass
class Event:
    """One rule outcome.  ``t_start`` is when the condition began, ``t`` when the event was
    emitted (usually when the threshold was crossed), ``value`` a rule-specific number
    (duration in seconds, PERCLOS, count ...), ``detail`` a short label (zone name ...)."""

    type: EventType
    t: float
    t_start: float
    value: float = 0.0
    detail: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def severity(self) -> Severity:
        return SEVERITY.get(self.type, Severity.INFO)

    @property
    def priority(self) -> int:
        return PRIORITY.get(self.type, 0)

    @property
    def message(self) -> str:
        return MESSAGE.get(self.type, self.type.value)

    @property
    def sound(self) -> str | None:
        return SOUND.get(self.type)

    def to_dict(self) -> dict:
        return {"type": self.type.value, "t": round(self.t, 3), "t_start": round(self.t_start, 3),
                "value": round(float(self.value), 4), "detail": self.detail, "severity": self.severity.name, **self.extra}
