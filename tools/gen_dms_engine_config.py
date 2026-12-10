"""Generate the C engine's configuration struct from dms/config_default.json, so the Python reference (dms) and the C twin
(firmware/components/dms_engine/) use the same numbers.

  .venv/bin/python tools/gen_dms_engine_config.py            # writes include/dms_engine_config.h and src/dms_engine_config.c
  .venv/bin/python tools/gen_dms_engine_config.py --check    # exit 1 if the generated files are out of date

Mapping (one C struct per config section, fields in the JSON's order, named as the JSON keys):
  true / false  -> uint8_t            whole number -> int32_t        number, "inf", "-inf" -> double (INFINITY)
  null          -> double NaN ("switched off")                       list of numbers -> double[n]
  text          -> int32_t enum (DMS_<SECTION>_<KEY>_<VALUE>; the allowed texts are listed in ENUMS below)
The 'units' and 'sources' blocks are documentation and are not generated.

Buffer capacities (DMS_CAP_*) are computed from the same numbers: the engine never allocates memory, so every ring buffer
has a fixed size. Buffers whose length depends on the frame rate are sized for MAX_FPS frames per second. dms_engine_init()
refuses a configuration that would not fit.

The module is also imported by the host tests (tests/dms_engine_c.py): ctypes_config() builds the identical ctypes struct and
encode() fills it from a dms.config dict, so a test can run the C engine with any configuration the Python engine takes.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JSON = ROOT / "dms" / "config_default.json"
COMP = ROOT / "firmware" / "components" / "dms_engine"
HDR = COMP / "include" / "dms_engine_config.h"
SRC = COMP / "src" / "dms_engine_config.c"
SECTIONS = ("guard", "runtime", "calibration", "decision", "drowsy", "advisory", "alerts", "adapter", "aim", "status")
MAX_FPS = 30.0          # frame-rate bound for the per-frame ring buffers (the vision board targets 15 fps)

ENUMS = {
    "runtime.one_eye_policy": ("gaze", "drop"),
    "runtime.lost_motion_mode": ("extrap",),
    "runtime.extrap_to": ("first_lost",),
    "runtime.fusion": ("rule",),
    "calibration.estimator": ("hist",),
    "calibration.sample_weight": ("elapsed", "fixed"),
    "calibration.gate": ("none", "hard"),
    "calibration.refine": ("centroid", "median"),
    "calibration.shift": ("off", "gaze", "mount", "both"),
    "calibration.prior": ("none",),
    "decision.boundary": ("fixed", "true"),
    "decision.drive_side": ("symmetric", "left", "right"),
    "decision.speed_gate": ("simple", "hysteresis"),
    "drowsy.source": ("ear",),
}


def load_raw(path=JSON):
    return json.loads(Path(path).read_text())


def kind_of(sec, key, v):
    if f"{sec}.{key}" in ENUMS:
        return ("enum", 0)
    if isinstance(v, bool):
        return ("u8", 0)
    if isinstance(v, int):
        return ("i32", 0)
    if isinstance(v, float) or v is None or v in ("inf", "-inf"):
        return ("f64", 0)
    if isinstance(v, list):
        return ("f64", len(v))
    raise ValueError(f"{sec}.{key}: unsupported value {v!r}")


def layout(raw=None):
    """[(section, [(key, kind, length)])] in file order."""
    raw = raw if raw is not None else load_raw()
    out = []
    for sec in SECTIONS:
        out.append((sec, [(k, *kind_of(sec, k, v)) for k, v in raw[sec].items()]))
    return out


def _num(v):
    if v is None:
        return math.nan
    if v == "inf":
        return math.inf
    if v == "-inf":
        return -math.inf
    return float(v)


# ---------------------------------------------------------------------------------------------------- capacities
def capacities(raw=None, max_fps=MAX_FPS):
    raw = raw if raw is not None else load_raw()
    r, c, d, a, dec, g = raw["runtime"], raw["calibration"], raw["drowsy"], raw["advisory"], raw["decision"], raw["guard"]
    eps = 1e-6
    n_hist = int(round(2 * c["half_range_deg"] / c["bin_deg"]))
    caps = dict(
        HIST_N=n_hist,
        RT_BUF=int(math.floor(r["window_s"] / (r["sample_dt_s"] - eps))) + 4,
        CAL_SAMPLES=int(math.floor(c["refine_keep_s"] / (c["sample_dt_s"] - eps))) + 4,
        DROWSY_LEVEL=int(math.floor(d["window_s"] / (d["sample_dt_s"] - 1e-9))) + 4,
        GUARD=int(math.floor(g["median_window_s"] * max_fps)) + 4,
        PERCLOS=int(math.ceil(max(d["perclos_windows_s"]) * max_fps)) + 4,
        PERCLOS_WINDOWS=len(d["perclos_windows_s"]),
        BLINKS=int(math.ceil(d["rate_window_s"] * max_fps / 2)) + 4,
        VATS_IV=int(math.ceil(dec["vats_window_s"] * max_fps)) + 8,
        MOTION=int(math.ceil((r["lost_pre_s"] + 1.0) * max_fps)) + 8,
        HEAD_HIST=int(math.ceil(1.0 * max_fps)) + 4,
        HEAD_DROP=int(math.ceil(d.get("head_drop_hist_s", 2.5) / d.get("head_drop_sample_s", 0.1))) + 4,
        YAWNS=int(math.floor(a["yawn_support_window_s"] / a["yawn_min_s"])) + 4,
        EVENTS=24,
        HIST_SLOTS=5,          # gaze calibrator long / short / fresh, head calibrator long, one scratch
    )
    return caps


# ---------------------------------------------------------------------------------------------------- C text
def _cname(sec, key, val):
    return f"DMS_{sec.upper()}_{key.upper()}_{val.upper()}"


def _c_literal(kind, v, sec, key):
    if kind == "u8":
        return "1" if v else "0"
    if kind == "i32":
        return str(int(v))
    if kind == "enum":
        return _cname(sec, key, v)
    x = _num(v)
    if math.isnan(x):
        return "NAN"
    if math.isinf(x):
        return "INFINITY" if x > 0 else "-INFINITY"
    return repr(float(x))


def gen_header(raw, max_fps=MAX_FPS):
    caps = capacities(raw, max_fps)
    L = ["/* Generated by tools/gen_dms_engine_config.py from dms/config_default.json. Do not edit by hand. */",
         "#ifndef DMS_ENGINE_CONFIG_H", "#define DMS_ENGINE_CONFIG_H", "", "#include <stdint.h>", "",
         f"#define DMS_CONFIG_VERSION {int(raw.get('version', 0))}", f"#define DMS_MAX_FPS {max_fps!r}", ""]
    L.append("/* fixed buffer capacities, from the configuration numbers (and DMS_MAX_FPS for per-frame buffers) */")
    for k, v in caps.items():
        L.append(f"#define DMS_CAP_{k} {v}")
    L.append("")
    for name, vals in ENUMS.items():
        sec, key = name.split(".")
        for i, val in enumerate(vals):
            L.append(f"#define {_cname(sec, key, val)} {i}")
    L.append("")
    for sec, fields in layout(raw):
        L.append("typedef struct {")
        for key, kind, n in fields:
            ct = {"u8": "uint8_t", "i32": "int32_t", "enum": "int32_t", "f64": "double"}[kind]
            L.append(f"    {ct} {key}{f'[{n}]' if n else ''};")
        L.append(f"}} dms_cfg_{sec}_t;")
        L.append("")
    L.append("typedef struct {")
    for sec in SECTIONS:
        L.append(f"    dms_cfg_{sec}_t {sec};")
    L.append("} dms_config_t;")
    L += ["", "/* the product defaults (dms/config_default.json) */", "extern const dms_config_t dms_config_default;", "",
          "#endif", ""]
    return "\n".join(L)


def gen_source(raw):
    L = ["/* Generated by tools/gen_dms_engine_config.py from dms/config_default.json. Do not edit by hand. */",
         "#include <math.h>", "#include \"dms_engine_config.h\"", "", "const dms_config_t dms_config_default = {"]
    for sec, fields in layout(raw):
        L.append(f"    .{sec} = {{")
        for key, kind, n in fields:
            v = raw[sec][key]
            if n:
                lit = "{" + ", ".join(_c_literal(kind, x, sec, key) for x in v) + "}"
            else:
                lit = _c_literal(kind, v, sec, key)
            L.append(f"        .{key} = {lit},")
        L.append("    },")
    L += ["};", ""]
    return "\n".join(L)


# ---------------------------------------------------------------------------------------------------- ctypes
_CT = {"u8": ctypes.c_uint8, "i32": ctypes.c_int32, "enum": ctypes.c_int32, "f64": ctypes.c_double}


def ctypes_config(raw=None):
    """The ctypes twin of dms_config_t."""
    secs = []
    for sec, fields in layout(raw):
        cls = type(f"cfg_{sec}", (ctypes.Structure,), {"_fields_": [(k, _CT[kind] * n if n else _CT[kind]) for k, kind, n in fields]})
        secs.append((sec, cls))
    return type("dms_config_t", (ctypes.Structure,), {"_fields_": secs})


def encode(cfg: dict, raw=None, cls=None):
    """Fill a ctypes dms_config_t from a decoded dms.config dict (dms.config.load() / reference_mode())."""
    raw = raw if raw is not None else load_raw()
    cls = cls or ctypes_config(raw)
    out = cls()
    for sec, fields in layout(raw):
        s = getattr(out, sec)
        for key, kind, n in fields:
            v = cfg[sec][key]
            if kind == "enum":
                allowed = ENUMS[f"{sec}.{key}"]
                if v not in allowed:
                    raise ValueError(f"{sec}.{key} = {v!r}: the C engine knows only {allowed}")
                setattr(s, key, allowed.index(v))
            elif kind == "u8":
                setattr(s, key, 1 if v else 0)
            elif kind == "i32":
                setattr(s, key, int(v))
            elif n:
                arr = getattr(s, key)
                if len(v) != n:
                    raise ValueError(f"{sec}.{key}: {len(v)} values, the C struct holds {n}")
                for i, x in enumerate(v):
                    arr[i] = _num(x)
            else:
                setattr(s, key, _num(v))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    raw = load_raw()
    want = {HDR: gen_header(raw), SRC: gen_source(raw)}
    if a.check:
        stale = [str(p) for p, txt in want.items() if not p.exists() or p.read_text() != txt]
        if stale:
            print("out of date:", *stale)
            return 1
        print("up to date")
        return 0
    for p, txt in want.items():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt)
        print("wrote", p.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
