#!/usr/bin/env python3
"""How well the face-shape signature (dms/face_geometry.py) tells drivers apart, on the 75 Look
Both Ways sessions of 28 drivers: per-session medians of frontal frames (|head yaw| <= 20 deg),
pairwise RMS distances within and between drivers, the AUC and the acceptance rates of the
thresholds used by calibration.profile_match (warm start) and calibration.change_signature
(driver change).

    python tools/signature_eval.py        # -> artifacts/signature_eval.json
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dms.config import DmsConfig  # noqa: E402
from dms.face_geometry import SIGNATURE_LEN, signature_distance  # noqa: E402
from dms.replay import lbw_input_cache  # noqa: E402


def main() -> int:
    cfg = DmsConfig()
    per_session = {}
    for s, (sub, xs) in lbw_input_cache().items():
        rows = [x.sig for x in xs if x.face and math.isfinite(x.head_yaw) and abs(x.head_yaw) <= 20.0 and all(math.isfinite(v) for v in x.sig)]
        if len(rows) >= 30:
            per_session[s] = (sub, np.median(np.asarray(rows), axis=0))
    keys = sorted(per_session)
    same, diff = [], []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            d = signature_distance(per_session[keys[i]][1], per_session[keys[j]][1])
            (same if per_session[keys[i]][0] == per_session[keys[j]][0] else diff).append(d)
    same, diff = np.asarray(same), np.asarray(diff)
    auc = float(np.mean(diff[None, :] > same[:, None]))
    out = {
        "sessions": len(keys), "drivers": len({per_session[k][0] for k in keys}), "signature_len": SIGNATURE_LEN,
        "same_driver": {"median": round(float(np.median(same)), 3), "p90": round(float(np.percentile(same, 90)), 3), "max": round(float(same.max()), 3)},
        "other_drivers": {"p1": round(float(np.percentile(diff, 1)), 3), "p5": round(float(np.percentile(diff, 5)), 3),
                          "median": round(float(np.median(diff)), 3)},
        "auc": round(auc, 4),
        "profile_match": {"threshold": cfg.calibration.profile_match, "same_accepted": round(float((same <= cfg.calibration.profile_match).mean()), 3),
                          "other_accepted": round(float((diff <= cfg.calibration.profile_match).mean()), 4)},
        "change_signature": {"threshold": cfg.calibration.change_signature, "same_flagged": round(float((same > cfg.calibration.change_signature).mean()), 3),
                             "other_flagged": round(float((diff > cfg.calibration.change_signature).mean()), 3)},
    }
    path = ROOT / "artifacts" / "signature_eval.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
