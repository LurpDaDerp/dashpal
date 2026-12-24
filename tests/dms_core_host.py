"""Host access to what firmware 4.0 keeps of the 3.x C core (firmware/components/dms_core): the frozen aim score (dms_aim.c),
the settings struct dms_config_t (dms_config_gen.c), and a ctypes mirror of dms_output_t, the output record the XIAO glue
fills from the 4.0 engine for the frozen paths (alert_sounds.c, ble_link_make_event).

  build_library()        firmware/host/build/libdms_core.so (CMake target dms_core, else plain cc), rebuilt when stale
  config_struct(lib, c)  a dms_config_t filled from a dms.legacy.config.DmsConfig through dms_config_set
  Event, Output          ctypes mirrors of dms_event_t and dms_output_t (dms_core.h)
"""
from __future__ import annotations

import ctypes
import glob
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "firmware/components/dms_core"
HOST = ROOT / "firmware/host"
BUILD = HOST / "build"


def _find_cmake() -> str | None:
    found = shutil.which("cmake")
    if found:
        return found
    candidates = sorted(glob.glob(str(Path.home() / ".espressif/tools/cmake/*/bin/cmake")))
    return candidates[-1] if candidates else None


def build_library() -> Path:
    lib = BUILD / "libdms_core.so"
    sources = sorted((CORE / "src").glob("*.c")) + sorted((CORE / "include").glob("*.h")) + [HOST / "dms_core_sizes.c", HOST / "CMakeLists.txt"]
    if lib.is_file() and lib.stat().st_mtime >= max(s.stat().st_mtime for s in sources):
        return lib
    BUILD.mkdir(parents=True, exist_ok=True)
    cmake = _find_cmake()
    if cmake:
        subprocess.run([cmake, "-S", str(HOST), "-B", str(BUILD), "-DCMAKE_BUILD_TYPE=Release"], check=True, stdout=subprocess.DEVNULL)
        subprocess.run([cmake, "--build", str(BUILD), "--target", "dms_core"], check=True, stdout=subprocess.DEVNULL)
    else:
        cc = shutil.which("cc") or shutil.which("gcc")
        if not cc:
            raise unittest.SkipTest("no cmake and no C compiler: cannot build libdms_core")
        subprocess.run([cc, "-O2", "-std=c99", "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared", f"-I{CORE / 'include'}",
                        *[str(s) for s in (CORE / "src").glob("*.c")], str(HOST / "dms_core_sizes.c"), "-lm", "-o", str(lib)], check=True)
    return lib


def config_struct(lib, cfg):
    buf = ctypes.create_string_buffer(lib.dms_config_sizeof())
    lib.dms_config_defaults(buf)
    for key, value in cfg.numeric_items():
        lib.dms_config_set(buf, key.encode(), ctypes.c_double(value))
    return buf


D, I, UC = ctypes.c_double, ctypes.c_int, ctypes.c_ubyte
MAX_EVENTS = 16          # DMS_MAX_EVENTS


class Event(ctypes.Structure):
    _fields_ = [("type", I), ("t", D), ("t_start", D), ("value", D), ("detail", ctypes.c_char * 24),
                ("tier", UC), ("audible", UC), ("clip", UC)]


class Output(ctypes.Structure):
    _fields_ = [
        ("t", D), ("quality", I), ("gaze_mode", I), ("fps", D), ("gaze_yaw", D), ("gaze_pitch", D),
        ("head_yaw", D), ("head_pitch", D), ("head_roll", D), ("head_rel_yaw", D), ("head_rel_pitch", D),
        ("rel_yaw", D), ("rel_pitch", D), ("zone", I), ("zone_category", I), ("calib_status", I), ("calib_source", I),
        ("calibrated", I), ("ready", I), ("look_down", I), ("eyes_lowered", I), ("other_face", I), ("centre_yaw", D), ("centre_pitch", D),
        ("radius", D), ("calib_progress", D),
        ("warmup", I), ("speed_kmh", D), ("speed_known", I), ("buffer_s", D), ("buffer_max_s", D), ("glance_s", D),
        ("vats_s", D), ("prc", D), ("openness", D), ("eyes_closed", I), ("closure_s", D), ("perclos", D),
        ("blink_rate_pm", D), ("yawns_15min", D), ("fatigue_score", D), ("fatigue_level", I), ("fatigue_active", I),
        ("sound", I), ("chime", I), ("critical_level", I), ("aim_state", I), ("n_events", I), ("events", Event * MAX_EVENTS),
    ]
