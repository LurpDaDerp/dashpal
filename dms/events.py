"""The frozen BLE event vocabulary (docs/BLE_PROTOCOL.md section 3.1; ids 0-32, append-only; dropped kinds keep their ids),
tiers, detail codes, sound codes and STATUS states that the engine's output adapter produces.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

# event ids (the EVENT frame's `ev` byte) - frozen order
EVENT_NAMES = (
    "MICROSLEEP", "SLEEP", "UNRESPONSIVE", "LONG_GLANCE", "VATS", "FACE_LOST", "FATIGUE_DROWSY", "FATIGUE_SEVERE",
    "FATIGUE_EARLY", "PHONE_PATTERN", "REPEATED_DISTRACTION", "MONITORING_LIMITED", "GLANCE", "LOOK_BACK", "YAWN", "HEAD_NOD",
    "REPEAT_MICROSLEEP", "GAZE_CONCENTRATION", "NO_SCANNING", "FATIGUE_LEVEL", "CALIBRATED", "CALIBRATION_LOW_CONFIDENCE",
    "CALIBRATION_RESET", "CAMERA_BUMP", "DRIVER_CHANGE", "RECENTRED", "POSTURE_CHANGE", "ZONE_LEARNED", "NUISANCE_TAG",
    "MONITORING_RESTORED", "PHONE_HANDHELD", "CRITICAL_STAND_DOWN", "CAMERA_AIM",
)
EV = {n: i for i, n in enumerate(EVENT_NAMES)}
# FACE_LOST (5) is reserved: the engine never raises it (a face out of view is STATUS state 1, no face, not an alert)

# tiers of the kinds this engine emits (architecture section 7); every other kind is reserved (not emitted)
TIER = {
    "MICROSLEEP": 3, "SLEEP": 3, "UNRESPONSIVE": 3,
    "LONG_GLANCE": 2, "VATS": 2,
    "FATIGUE_DROWSY": 1, "CAMERA_AIM": 1, "MONITORING_LIMITED": 1,
    "GLANCE": 0, "YAWN": 0, "CALIBRATED": 0, "CAMERA_BUMP": 0, "RECENTRED": 0, "MONITORING_RESTORED": 0,
    "CRITICAL_STAND_DOWN": 0, "NUISANCE_TAG": 0, "CALIBRATION_RESET": 0,
}
EMITTED = frozenset(TIER)
# tier-1 kinds that are logged and never sound
LOG_ONLY = frozenset({"MONITORING_LIMITED"})
DISTRACTION_WARNINGS = frozenset({"LONG_GLANCE", "VATS"})
# before the attentive centre is provisional only these may be audible (architecture section 7: microsleep / sleep live; the
# unresponsive-eyes-closed escalation is the same closure; CAMERA_AIM keeps today's rule)
PRE_READY_AUDIBLE = frozenset({"MICROSLEEP", "SLEEP", "UNRESPONSIVE", "CAMERA_AIM"})

# BLE detail codes (ble_link.c detail_code): only these texts map to a code; anything else is 0
DETAIL_CODE = {("UNRESPONSIVE", "no_return"): 1, ("UNRESPONSIVE", "eyes_closed"): 2, ("UNRESPONSIVE", "no_return_critical"): 3,
               ("MICROSLEEP", "nod"): 4, ("CRITICAL_STAND_DOWN", "face_gone"): 5}

# the engine's continuous sound (dms_config_gen.h DMS_SOUND_*); chimes are one-shots (EngineOutput.chime). SOUND_NO_FACE (4)
# is reserved: the engine never asks for it, and the number is not reused
SOUND_NONE, SOUND_CHIME, SOUND_WARNING, SOUND_CRITICAL, SOUND_NO_FACE = 0, 1, 2, 3, 4
SOUND_NAMES = ("none", "chime", "warning", "critical", "no_face")

# STATUS states (ble_link.h BLE_STATE_*)
ST_BOOTING, ST_NO_FACE, ST_CALIBRATING, ST_MONITORING, ST_LIMITED, ST_PAUSED, ST_CAMERA_ERROR = range(7)
STATE_NAMES = ("booting", "no_face", "calibrating", "monitoring", "limited", "paused", "camera_error")


@dataclass
class Event:
    type: str
    t: float
    t_start: float
    value: float = 0.0
    detail: str = ""
    audible: bool = False
    extra: dict = field(default_factory=dict)

    @property
    def id(self) -> int:
        return EV[self.type]

    @property
    def tier(self) -> int:
        return TIER.get(self.type, 0)

    @property
    def detail_code(self) -> int:
        return DETAIL_CODE.get((self.type, self.detail), 0)

    def ble_record(self) -> dict:
        """The fields of the BLE EVENT record, exactly as the frozen C encoder ble_link_make_event (ble_link.c) builds them:
        ev, tier_aud, detail, t_ms, dur_ds, value_x10. Non-finite or non-positive times and durations give 0, a non-finite
        value gives 0, rounding is floor(x + 0.5), t_ms wraps like the u32 uptime clock."""
        t, t0, v = float(self.t), float(self.t_start), float(self.value)
        ms = math.floor(t * 1000.0 + 0.5) if (math.isfinite(t) and t > 0.0) else 0.0
        dur = t - t0
        ds = math.floor(dur * 10.0 + 0.5) if (math.isfinite(dur) and dur > 0.0) else 0.0
        vx = math.floor(v * 10.0 + 0.5) if math.isfinite(v) else 0.0
        return dict(ev=self.id, tier_aud=(self.tier & 3) | (0x80 if self.audible else 0), detail=self.detail_code,
                    t_ms=int(math.fmod(ms, 4294967296.0)), dur_ds=int(min(ds, 65535.0)), value_x10=int(max(-32768.0, min(32767.0, vx))))

    def to_dict(self) -> dict:
        return {"type": self.type, "t": round(self.t, 3), "t_start": round(self.t_start, 3), "value": round(float(self.value), 4),
                "detail": self.detail, "tier": self.tier, "audible": bool(self.audible)}
