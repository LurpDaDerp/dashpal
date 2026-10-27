#!/usr/bin/env python3
"""The eye-centred road mode on Look Both Ways (dms/calibration.py road_mode; calibration.eyes_*).

1. The pupils' place in the head's own frame (FrameInput.iris_x / iris_y) against the labelled gaze: on the frames whose
   label lies within 5 deg of the session's label mode (the road) and on those more than 15 deg away, the share that
   reads eyes-centred around the population reference (eyes_ref_*).  The reference is fitted on the road frames of
   the other subjects (4 folds by subject), so the shares are out of sample; the pooled fit is reported too.
2. The engine replay (tools/lbw_replay_eval.py: time to ready, centre and tracking error, nuisance alerts) with the
   eye cue off (eyes_weight 1, today's calibration) and on, over a small grid of eyes_weight and eyes_centred_x / _y.

    python tools/eyes_centred_eval.py            # -> artifacts/eyes_centred_eval.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from dms.calibration import histogram_mode  # noqa: E402
from dms.config import DmsConfig  # noqa: E402
from dms.replay import lbw_input_cache, load_lbw  # noqa: E402
from dms.util import vector_to_angles  # noqa: E402
from lbw_replay_eval import evaluate  # noqa: E402

KEYS = ("ready_after_face_s", "centre_error_deg", "centre_error_at_60s_deg", "tracking_error_grid_deg",
        "engine_error_alerts_per_hour", "audible_per_hour_total", "calibrated_sessions")


def offsets(sessions, inputs) -> list[tuple[str, np.ndarray]]:
    """Per session: rows (iris_x, iris_y, head yaw, head pitch, label distance from the label mode)."""
    cfg = DmsConfig()
    out = []
    for s in sessions:
        sub, xs = inputs[s.session_id]
        ty, tp = zip(*[vector_to_angles(g) for g in s.gaze_true])
        mode = histogram_mode(list(ty), list(tp), cfg)
        rows = [(x.iris_x, x.iris_y, x.head_yaw, x.head_pitch, math.hypot(ty[k] - mode.yaw, tp[k] - mode.pitch))
                for k, x in enumerate(xs) if x.face and math.isfinite(x.iris_x) and math.isfinite(x.head_yaw)]
        if rows:
            out.append((sub, np.asarray(rows)))
    return out


def fit(rows: np.ndarray) -> tuple[float, float, float, float]:
    """(x0, x per deg of head yaw, y0, y per deg of head pitch) on the road frames (label within 5 deg)."""
    near = rows[rows[:, 4] < 5.0]
    kx = np.linalg.lstsq(np.c_[near[:, 2], np.ones(len(near))], near[:, 0], rcond=None)[0]
    ky = np.linalg.lstsq(np.c_[near[:, 3], np.ones(len(near))], near[:, 1], rcond=None)[0]
    return float(kx[1]), float(kx[0]), float(ky[1]), float(ky[0])


def centred(rows: np.ndarray, ref, tx: float, ty: float) -> np.ndarray:
    x0, kx, y0, ky = ref
    return (np.abs(rows[:, 0] - (x0 + kx * rows[:, 2])) <= tx) & (np.abs(rows[:, 1] - (y0 + ky * rows[:, 3])) <= ty)


def offset_study(per) -> dict:
    subjects = sorted({s for s, _ in per})
    folds = [subjects[k::4] for k in range(4)]
    pooled = fit(np.concatenate([r for _, r in per]))
    out = {"pooled_reference": {"x0": round(pooled[0], 5), "x_per_deg": round(pooled[1], 5), "y0": round(pooled[2], 5),
                                "y_per_deg": round(pooled[3], 5)}, "cross_validated": {}}
    for t in (0.04, 0.05, 0.06):
        near_c = near_n = far_c = far_n = 0
        for fold in folds:
            ref = fit(np.concatenate([r for s, r in per if s not in fold]))
            for s, r in per:
                if s not in fold:
                    continue
                c = centred(r, ref, t, t)
                near, far = r[:, 4] < 5.0, r[:, 4] > 15.0
                near_c += int(c[near].sum())
                near_n += int(near.sum())
                far_c += int(c[far].sum())
                far_n += int(far.sum())
        out["cross_validated"][f"{t:.2f}"] = {"road_centred": round(near_c / near_n, 3), "off_15deg_centred": round(far_c / far_n, 3)}
    return out


def brief(r: dict) -> dict:
    return {k: r.get(k) for k in KEYS}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speeds", type=float, nargs="+", default=[50.0, 30.0])
    ap.add_argument("--weights", type=float, nargs="+", default=[2.0, 3.0])
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.04, 0.05, 0.06])
    ap.add_argument("--shares", type=float, nargs="+", default=[0.25], help="eyes_min_share (1: the eyes-only mode never wins)")
    ap.add_argument("--agrees", type=float, nargs="+", default=[4.0], help="eyes_agree_deg")
    ap.add_argument("--no-off", action="store_true", help="skip the eye cue off (today's) run")
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts" / "eyes_centred_eval.json")
    args = ap.parse_args()
    sessions = load_lbw()
    inputs = lbw_input_cache()
    result = {"offsets": offset_study(offsets(sessions, inputs)), "replay": []}
    print(json.dumps(result["offsets"], indent=1), flush=True)
    variants = [] if args.no_off else [("off", 1.0, None, None, None)]
    variants += [(f"w{w:g}_t{t:.2f}_s{sh:g}_a{ag:g}", w, t, sh, ag) for w in args.weights for t in args.thresholds
                 for sh in args.shares for ag in args.agrees]
    for name, w, t, sh, ag in variants:
        def tweak(cfg: DmsConfig, w=w, t=t, sh=sh, ag=ag) -> None:
            cfg.calibration.eyes_weight = w
            if t is not None:
                cfg.calibration.eyes_centred_x = cfg.calibration.eyes_centred_y = t
                cfg.calibration.eyes_min_share = sh
                cfg.calibration.eyes_agree_deg = ag
        runs = {f"{v:g}": brief(evaluate(v, sessions, inputs, tweak=tweak)) for v in args.speeds}
        result["replay"].append({"variant": name, "eyes_weight": w, "eyes_centred": t, "eyes_min_share": sh,
                                 "eyes_agree_deg": ag, "runs": runs})
        print(json.dumps(result["replay"][-1]), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
