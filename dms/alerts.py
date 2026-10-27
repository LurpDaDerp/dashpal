"""Event vocabulary and alert tiers (spec "Alert policy").

Every rule emits ``Event`` records; the alert manager (``dms/alert_manager.py``) decides what
the driver hears.  The order of ``EventType`` is the C enum's order (``dms_config_gen.h`` is
generated from this file by ``tools/gen_config_header.py``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum


class Tier(IntEnum):
    LOG = 0         # trip summary / event log only
    ADVISORY = 1    # one short beep (+ a voice / text line in the app), plays once
    WARNING = 2     # double beep repeating every 1 s
    CRITICAL = 3    # fast continuous beeping, faster every 2 s


class EventType(Enum):
    # Tier 3 (spec F1-F3, D4)
    MICROSLEEP = "MICROSLEEP"                    # F1: both eyes closed >= 1 s (detail "nod": a nod with closed eyes)
    SLEEP = "SLEEP"                              # F2: closed >= 3 s
    UNRESPONSIVE = "UNRESPONSIVE"                # F3 / D4: closed >= 6 s ("eyes_closed"), no on-road gaze 5 s after a LONG_GLANCE /
                                                 # VATS warning (D4, "no_return"; also a slump out of view at 9 s of absence while
                                                 # moving) or 3 s after a critical alert (F3, "no_return_critical")
    # Tier 2
    LONG_GLANCE = "LONG_GLANCE"                  # D1: attention buffer empty (detail = zone)
    VATS = "VATS"                                # D2: >= 10 s non-driving gaze within 30 s
    FACE_LOST = "FACE_LOST"                      # the armed no-face rule: the face out of view quality.face_lost_s (4 s), once per
                                                 # absence (value = s gone); audible only while the phone reports the car moving
    FATIGUE_DROWSY = "FATIGUE_DROWSY"            # fatigue score 60-79 (repeats every 5 min)
    FATIGUE_SEVERE = "FATIGUE_SEVERE"            # fatigue score >= 80 or F4 (repeats every 2 min)
    # Tier 1 (FATIGUE_EARLY, REPEATED_DISTRACTION and MONITORING_LIMITED are logged, never sounded: LOG_ONLY)
    FATIGUE_EARLY = "FATIGUE_EARLY"              # fatigue score 40-59 (once per 20 min)
    PHONE_PATTERN = "PHONE_PATTERN"              # D3: >= 3 lap glances of >= 1 s within 30 s
    REPEATED_DISTRACTION = "REPEATED_DISTRACTION"  # anti-annoyance 8: 3 Tier-2 distraction warnings in 10 min
    MONITORING_LIMITED = "MONITORING_LIMITED"    # quality gate: no usable face for 10 s at speed (Euro NCAP notice)
    # Tier 0 (logged only)
    GLANCE = "GLANCE"                            # an off-road glance longer than 2 s ended (detail = zone, value = s)
    LOOK_BACK = "LOOK_BACK"                      # the face was lost right after a fast head turn: counted as far lateral
    YAWN = "YAWN"                                # value = count added (1, or 0.5 for a covered yawn)
    HEAD_NOD = "HEAD_NOD"
    REPEAT_MICROSLEEP = "REPEAT_MICROSLEEP"      # F4
    GAZE_CONCENTRATION = "GAZE_CONCENTRATION"    # cognitive indicator: PRC high and gaze SD low over 60 s
    NO_SCANNING = "NO_SCANNING"                  # cognitive indicator: no glance off the road centre for 15 s at speed
    FATIGUE_LEVEL = "FATIGUE_LEVEL"              # the fatigue level changed (detail = new level, value = score)
    CALIBRATED = "CALIBRATED"                    # the initial calibration is done: detection is READY (value = radius).  Exactly
                                                 # once per epoch (trip start, driver change, manual recalibration); a Stage 1
                                                 # passed again after a re-anchor / bump is RECENTRED "stage1".  The firmware
                                                 # beeps on it only with alerts.calib_done_beep (default off)
    CALIBRATION_LOW_CONFIDENCE = "CALIBRATION_LOW_CONFIDENCE"  # 3 min without a confident mode
    CALIBRATION_RESET = "CALIBRATION_RESET"      # manual / button recalibration
    CAMERA_BUMP = "CAMERA_BUMP"                  # head pose and face box jumped together: Stage 1 restarts
    DRIVER_CHANGE = "DRIVER_CHANGE"              # a different face / seat position after a gap: fresh calibration
    RECENTRED = "RECENTRED"                      # re-anchoring moved the road centre (value = deg, detail = drift / posture / posture_large)
    POSTURE_CHANGE = "POSTURE_CHANGE"            # the head's driving posture changed (value = IOD ratio): re-anchoring on the new one
    ZONE_LEARNED = "ZONE_LEARNED"                # a mirror zone was reshaped from the driver's fixations
    NUISANCE_TAG = "NUISANCE_TAG"                # the driver tagged the last alert as wrong (detail = its type)
    MONITORING_RESTORED = "MONITORING_RESTORED"
    # Tier 1 (appended: the C enum's order stays stable for the earlier events)
    PHONE_HANDHELD = "PHONE_HANDHELD"            # a handheld phone at the ear: the device's behaviour model, k of n runs
                                                 # (FrameInput.phone_handheld; at most once per distraction.handheld_repeat_s)
    # Tier 0 (appended)
    CRITICAL_STAND_DOWN = "CRITICAL_STAND_DOWN"  # a critical alert stopped because the face was gone alerts.face_gone_stop_s with
                                                 # no known speed >= stationary_kmh meanwhile: the driver left the car (detail
                                                 # "face_gone", value = s gone, t_start = when the face went)
    # Tier 1 (appended)
    CAMERA_AIM = "CAMERA_AIM"                    # the aim watch: the camera's placement stayed bad (or the face out of view at
                                                 # speed) aim.watch_raise_s - the camera needs re-aiming (detail = the part that
                                                 # limited it: frame / size / angle / roll / no_face; value = the bad seconds)


TIER: dict[EventType, Tier] = {
    EventType.MICROSLEEP: Tier.CRITICAL,
    EventType.SLEEP: Tier.CRITICAL,
    EventType.UNRESPONSIVE: Tier.CRITICAL,
    EventType.LONG_GLANCE: Tier.WARNING,
    EventType.VATS: Tier.WARNING,
    EventType.FACE_LOST: Tier.WARNING,
    EventType.FATIGUE_DROWSY: Tier.WARNING,
    EventType.FATIGUE_SEVERE: Tier.WARNING,
    EventType.FATIGUE_EARLY: Tier.ADVISORY,
    EventType.PHONE_PATTERN: Tier.ADVISORY,
    EventType.REPEATED_DISTRACTION: Tier.ADVISORY,
    EventType.MONITORING_LIMITED: Tier.ADVISORY,
    EventType.PHONE_HANDHELD: Tier.ADVISORY,
    EventType.CAMERA_AIM: Tier.ADVISORY,
}

DISTRACTION_WARNINGS = frozenset({EventType.LONG_GLANCE, EventType.VATS})
# Tier-1 events that are logged (and reported) but never sound: informational nags
LOG_ONLY = frozenset({EventType.FATIGUE_EARLY, EventType.REPEATED_DISTRACTION, EventType.MONITORING_LIMITED})
FATIGUE_WARNINGS = frozenset({EventType.FATIGUE_DROWSY, EventType.FATIGUE_SEVERE})

# the voice / text line the app plays after the tone (the ESP32 sounds the tier on its KY-012 buzzer and reports the event over USB)
MESSAGE: dict[EventType, str] = {
    EventType.MICROSLEEP: "Wake up! Your eyes closed.",
    EventType.SLEEP: "Wake up! Eyes closed.",
    EventType.UNRESPONSIVE: "Wake up! Look at the road!",
    EventType.LONG_GLANCE: "Eyes on the road.",
    EventType.VATS: "Too much time looking away from the road.",
    EventType.FACE_LOST: "Driver not visible. Face the road.",
    EventType.FATIGUE_DROWSY: "You seem drowsy. Stop for a break at the next safe place.",
    EventType.FATIGUE_SEVERE: "You are very drowsy. Stop driving as soon as it is safe.",
    EventType.FATIGUE_EARLY: "Signs of tiredness. Consider a break.",
    EventType.PHONE_PATTERN: "Looks like phone use. Keep your eyes on the road.",
    EventType.REPEATED_DISTRACTION: "Several long glances away. Keep your eyes on the road.",
    EventType.MONITORING_LIMITED: "Driver monitoring is blocked. Check the camera view.",
    EventType.PHONE_HANDHELD: "Phone at your ear. Hands on the wheel, eyes on the road.",
    EventType.CAMERA_AIM: "DashPal's camera needs adjusting. Re-aim it when you stop.",
}

# the engine's continuous sound (EngineOutput.sound); SOUND_CHIME is never output there (one-shots: EngineOutput.chime)
SOUND_NONE, SOUND_CHIME, SOUND_WARNING, SOUND_CRITICAL, SOUND_NO_FACE = 0, 1, 2, 3, 4
SOUND_NAMES = ("none", "chime", "warning", "critical", "no_face")


def tier_of(event_type: EventType) -> Tier:
    return TIER.get(event_type, Tier.LOG)


@dataclass
class Event:
    """One rule outcome.  ``t`` is when it was emitted, ``t_start`` when its condition began,
    ``value`` a rule-specific number (seconds, count, score ...), ``detail`` a short label
    (zone name, level ...).  ``audible`` is set by the alert manager; ``clip`` asks the
    device to save an event clip (Warning / Critical)."""

    type: EventType
    t: float
    t_start: float
    value: float = 0.0
    detail: str = ""
    audible: bool = False
    clip: bool = False
    extra: dict = field(default_factory=dict)

    @property
    def tier(self) -> Tier:
        return tier_of(self.type)

    @property
    def message(self) -> str:
        return MESSAGE.get(self.type, "")

    def to_dict(self) -> dict:
        d = {"type": self.type.value, "t": round(self.t, 3), "t_start": round(self.t_start, 3),
             "value": round(float(self.value), 4), "detail": self.detail, "tier": int(self.tier),
             "audible": bool(self.audible)}
        if self.clip:
            d["clip"] = True
        d.update(self.extra)
        return d
