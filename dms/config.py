"""Engine configuration: one JSON file (dms/config_default.json) with units in the key names and a sources block.

  from dms import config
  cfg = config.load()                    # the product defaults
  ref = config.reference_mode(cfg)       # every DashPal adaptation switched back to the reference runtime's values

JSON cannot hold infinity: it is written as the string "inf".
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

DEFAULT_FILE = Path(__file__).resolve().parent / "config_default.json"
SECTIONS = ("guard", "runtime", "calibration", "decision", "drowsy", "advisory", "alerts", "adapter", "aim", "status")


def _dec(v):
    if v in ("inf", "-inf"):
        return math.inf if v == "inf" else -math.inf
    if isinstance(v, list):
        return tuple(_dec(x) for x in v)
    if isinstance(v, dict):
        return {k: _dec(x) for k, x in v.items()}
    return v


def load(path=DEFAULT_FILE) -> dict:
    d = json.loads(Path(path).read_text())
    missing = [s for s in SECTIONS if s not in d]
    if missing:
        raise ValueError(f"config {path}: missing sections {missing}")
    return {k: (_dec(v) if k != "sources" else v) for k, v in d.items()}


def reference_mode(cfg: dict | None = None) -> dict:
    """The configuration under which the engine core reproduces the reference runtime (gaze-deploy DriverMonitor with
    configs/dms_default.json and the EAR drowsiness section, no blendshapes): the centre refinement and the head-motion gate
    off, the reference's category timers (mirror 3.0 s, cabin 2.0 s) instead of the speed tiers, its simple speed gate,
    VATS cleared after 1 s, microsleep at 1.0 s, no closure-timer suspension, closure alerts armed from the start and the open
    level never re-learned, any on-road frame counts as a return, no head-pose calibration fallback, the guard's 0.15 s time
    window, no learning gate, no closure gap bridge, every head-down frame suspends, no off-road hold through a closure, no unreadable-eye
    downward fallback, no head-drop cue, the reference's 30 true-degree zone and 30 degree head zone with one timer per category, every
    off-road frame in VATS, the no-return escalation 3 s after the warning, no fused down channel, no away latch, no ray test or
    far-head rule on a face loss, no low-camera closure compensation, and the samplers spaced by sample_dt_s since the last sample
    (no 0.2 s grid)."""
    c = copy.deepcopy(cfg if cfg is not None else load())
    c["guard"].update(median_window_s=0.15, median_frames=0)
    c["calibration"].update(refine="centroid", still_gate=False)
    c["decision"].update(hyst_frac=0.1, single_glance_by_speed=False, single_mirror_s=3.0, single_cabin_s=2.0, speed_gate="simple",
                         vats_clear_onroad_s=1.0, vats_clear_margin_s=0.0, speed_gate_on_kmh=20.0, closure_holds_offroad=False,
                         gain=[0.692, 0.692, 0.412, 0.454],   # the reference's zone gains (DashPal's down gain is 0.2667)
                         true_deg=[30.0, 30.0, 30.0, 30.0], head_deg=[30.0, 30.0, 30.0, 30.0], glance_curve=False, vats_min_r=None,
                         down_fused=False, away_latch=False)
    c["alerts"].update(return_min_s=0.0, unresponsive_after_s=3.0, no_return_ref_s=None, degraded_reset_on_lost=False,
                         no_return_restart=False)
    c["runtime"].update(head_fallback=False, head_fallback_handover_recent=False, head_fallback_handover_agree=False,
                        learn_gate_on_kmh=None, sample_grid=False, lost_ray_frac=None, lost_far_deg=None)
    c["drowsy"].update(microsleep_s=1.0, close_on=0.45, close_off=0.45 * 0.8, perclos_z=0.45, suspend_look_down=False,
                       suspend_head_down=False, suspend_non_frontal=False, unresponsive_suspended=True, perclos_skip_suspended=False,
                       arm_level_s=None, relearn_gap_s=None, relearn_on_recalibration=False, gap_bridge_s=None,
                       head_down_onset_only=False, look_down_unreadable=False, sample_grid=False, head_drop_deg=None, head_down_deg=None,
                       look_down_deg=None, pitch_comp_slope=0.0)
    return c


def save(cfg: dict, path):
    def enc(v):
        if isinstance(v, float) and math.isinf(v):
            return "inf" if v > 0 else "-inf"
        if isinstance(v, (tuple, list)):
            return [enc(x) for x in v]
        if isinstance(v, dict):
            return {k: enc(x) for k, x in v.items()}
        return v
    Path(path).write_text(json.dumps(enc(cfg), indent=1) + "\n")
