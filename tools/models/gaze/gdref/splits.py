"""Copied from gaze-deploy data/splits.py (norm_id, role, load). The split file itself is read, read-only, from gaze-deploy (paths.GD_SPLITS)."""
from __future__ import annotations

import json
import re
from pathlib import Path

from paths import GD_SPLITS  # tools/models/gaze is the script directory (sys.path[0])

def norm_id(set_name: str, s) -> str:
    """Canonical subject id per set, so every adapter maps its own id spelling to the split file."""
    s = str(s)
    digits = re.sub(r"\D", "", s)
    if set_name == "columbia":
        return f"{int(digits):04d}"
    if set_name in ("mpiifacegaze", "sjtugaze"):
        return f"p{int(digits):02d}"
    if set_name == "mobilepog":
        return f"s{int(digits):02d}"
    if set_name == "rgbdgaze":
        return f"p{int(digits)}"
    if set_name == "gaze4hri":
        return f"subj_{int(digits):04d}"
    if set_name == "lbw":
        return f"{int(digits):02d}"
    if set_name == "100driver":
        return f"P{int(digits):03d}"
    if set_name == "ivgaze":
        return f"{int(digits):04d}"
    return s


def role(splits: dict, set_name: str, subject) -> str:
    """'train', 'open', 'tune', 'sealed' or 'excluded' for one subject of one set."""
    s = norm_id(set_name, subject)
    entry = splits["sets"][set_name]
    for r in ("sealed", "excluded", "train", "tune", "open"):
        v = entry.get(r)
        if isinstance(v, list) and s in v:
            return r
    if entry.get("open") == "all":
        return "open"
    raise KeyError(f"{set_name}: subject {subject!r} ({s}) not in the split file")


def load() -> dict:
    return json.loads(GD_SPLITS.read_text())


