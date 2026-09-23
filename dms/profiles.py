"""Driver profiles (spec "Staying calibrated": "Save each driver's centre, radius, zone map,
open-eye EAR and neutral MAR as a profile").  A profile warm-starts the calibration of the next
drive; profiles are told apart by the face-shape signature (``face_geometry``).  On the PC a
profile is a JSON file in a directory; the ESP32 keeps a few in its storage."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .face_geometry import SIGNATURE_LEN, signature_distance


@dataclass
class Profile:
    id: int
    signature: list = field(default_factory=lambda: [math.nan] * SIGNATURE_LEN)
    yaw: float = math.nan            # road centre, camera frame
    pitch: float = math.nan
    radius: float = 10.0
    head_yaw: float = math.nan       # resting head pose, camera frame
    head_pitch: float = math.nan
    ear_open: float = math.nan
    mar_neutral: float = math.nan
    mouth_w_neutral: float = math.nan
    zones: dict = field(default_factory=dict)       # learned mirror ellipses: name -> [yaw_c, pitch_c, yaw_r, pitch_r]
    fixations: list = field(default_factory=list)   # [yaw, pitch, dur, drive]
    drives: int = 0
    last_used: float = 0.0           # caller's wall clock (s)

    def distance(self, sig) -> float:
        return signature_distance(self.signature, sig) if sig is not None else math.nan

    def to_dict(self) -> dict:
        d = asdict(self)
        return {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in d.items()} | {
            "signature": [None if not math.isfinite(x) else x for x in self.signature]}

    @classmethod
    def from_dict(cls, d: dict) -> "Profile":
        def f(v):
            return math.nan if v is None else float(v)
        p = cls(id=int(d["id"]))
        for k in ("yaw", "pitch", "radius", "head_yaw", "head_pitch", "ear_open", "mar_neutral", "mouth_w_neutral", "last_used"):
            setattr(p, k, f(d.get(k)))
        p.signature = [f(x) for x in d.get("signature", [None] * SIGNATURE_LEN)]
        p.zones = {k: [float(x) for x in v] for k, v in d.get("zones", {}).items()}
        p.fixations = [[float(x) for x in fx] for fx in d.get("fixations", [])]
        p.drives = int(d.get("drives", 0))
        return p


class ProfileStore:
    """A directory of ``driver_<id>.json`` files."""

    def __init__(self, directory: str | Path) -> None:
        self.dir = Path(directory)

    def load(self) -> list[Profile]:
        if not self.dir.is_dir():
            return []
        out = []
        for p in sorted(self.dir.glob("driver_*.json")):
            try:
                out.append(Profile.from_dict(json.loads(p.read_text(encoding="utf-8"))))
            except (ValueError, KeyError, TypeError):
                continue
        return out

    def save(self, profile: Profile) -> Path:
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self.dir / f"driver_{profile.id}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(profile.to_dict(), indent=1), encoding="utf-8")
        tmp.replace(path)
        return path
