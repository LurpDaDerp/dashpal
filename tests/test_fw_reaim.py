"""The camera's re-aim flag on the board (main/aim_flag.c, main/main.cpp, main/ble_gatt.c; spec "Re-aim"): set when the
engine's aim watch turns 2 (CAMERA_AIM), cleared when it turns 1 or when an aiming stream that was on stops, never
moved by engine output that is not monitored (booting, paused), kept in NVS across power cycles (written only on a
change) and sent as STATUS bit 7.  A paired phone's re-aim stream starts with the camera-view sound; any stream's stop
recalibrates.  The state machine runs on the host; the wiring is pinned in the source."""

from __future__ import annotations

import ctypes
import re
import shutil
import subprocess
import unittest
from pathlib import Path

from tests.test_fw_aim import body, strip_comments

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "firmware/xiao_esp32s3_sense/main"
BUILD = ROOT / "firmware/host/build"


class AimFlag(ctypes.Structure):
    _fields_ = [("needed", ctypes.c_uint8), ("last_state", ctypes.c_int8)]


def build_library() -> Path:
    lib = BUILD / "libaim_flag_host.so"
    src = [MAIN / "aim_flag.c", MAIN / "aim_flag.h"]
    if lib.is_file() and lib.stat().st_mtime >= max(s.stat().st_mtime for s in src):
        return lib
    cc = shutil.which("cc") or shutil.which("gcc")
    if not cc:
        raise unittest.SkipTest("no C compiler")
    BUILD.mkdir(parents=True, exist_ok=True)
    subprocess.run([cc, "-O2", "-std=c99", "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared", f"-I{MAIN}", str(src[0]), "-o", str(lib)],
                   check=True)
    return lib


class StateMachine(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        L = ctypes.CDLL(str(build_library()))
        L.aim_flag_init.argtypes = [ctypes.POINTER(AimFlag), ctypes.c_int]
        L.aim_flag_update.argtypes = [ctypes.POINTER(AimFlag), ctypes.c_int, ctypes.c_int]
        L.aim_flag_update.restype = ctypes.c_int
        cls.L = L

    def flag(self, stored: int) -> AimFlag:
        f = AimFlag()
        self.L.aim_flag_init(ctypes.byref(f), stored)
        return f

    def run_states(self, f: AimFlag, states, ended=()) -> list[tuple[int, int]]:
        """(needed, changed) after each frame"""
        out = []
        for k, s in enumerate(states):
            ch = self.L.aim_flag_update(ctypes.byref(f), s, int(k in ended))
            out.append((f.needed, ch))
        return out

    def test_the_watch_sets_and_clears_it_on_its_edges(self):
        f = self.flag(0)
        got = self.run_states(f, [0, 0, 2, 2, 2, 1, 1, 0, 2])
        self.assertEqual(got, [(0, 0), (0, 0), (1, 1), (1, 0), (1, 0), (0, 1), (0, 0), (0, 0), (1, 1)])

    def test_kept_across_a_boot_until_the_watch_or_a_stream_clears_it(self):
        f = self.flag(1)                                                   # stored: a new trip's watch starts undecided
        self.assertEqual(self.run_states(f, [0, 0, 0]), [(1, 0)] * 3)
        self.assertEqual(self.run_states(f, [1]), [(0, 1)])
        f = self.flag(1)
        self.assertEqual(self.run_states(f, [0, 0], ended={1}), [(1, 0), (0, 1)])

    def test_a_stream_ending_clears_it_even_on_the_frame_the_watch_raises(self):
        f = self.flag(0)
        self.assertEqual(self.run_states(f, [2], ended={0}), [(0, 0)])     # set and cleared at once: nothing to store
        self.assertEqual(self.run_states(f, [2, 2]), [(0, 0), (0, 0)])     # no new edge: it stays clear until the watch
        self.assertEqual(self.run_states(f, [0, 2]), [(0, 0), (1, 1)])     # ... restarts and raises again

    def test_frames_the_engine_does_not_monitor_move_nothing(self):
        f = self.flag(0)
        self.assertEqual(self.run_states(f, [-1, -1, 2, -1, 1]), [(0, 0), (0, 0), (1, 1), (1, 0), (0, 1)])
        f = self.flag(1)
        self.assertEqual(self.run_states(f, [-1], ended={0}), [(0, 1)])     # a stream's end counts on any frame


class Wiring(unittest.TestCase):
    def test_the_engine_task_updates_it_from_monitored_frames_only(self):
        src = strip_comments((MAIN / "main.cpp").read_text(encoding="utf-8"))
        fin = body(src, "static void finish_output(")
        self.assertRegex(fin, r"const int view_ended = ble_gatt_take_view_ended\(\);")
        # the aim watch's edges only while the camera path works (a model or NPU fault is no camera to re-aim; audit)
        self.assertRegex(fin, r"const bool aim_watched = monitoring && !st\.camera_err && !st\.mismatch && !st\.stall;")
        self.assertRegex(fin, r"aim_flag_update\(&s_aim, aim_watched \? out\.aim_state : -1, view_ended\)")
        self.assertIn("const bool monitoring = st.hello_seen && !st.overheated && !view_on && s_tracking;", fin)
        self.assertLess(fin.index("ble_gatt_take_view_ended("), fin.index("aim_flag_update("))
        self.assertRegex(fin, r"if \(aim_flag_update\([^;]*\)\) aim_flag_store\(s_aim\.needed\);")   # NVS on a change only
        self.assertRegex(fin, r"s_aim\.needed \? BLE_SF_REAIM : 0")                              # STATUS bit 7
        task = body(src, "static void engine_task(")
        self.assertLess(task.index("app_engine_frame("), task.index("finish_output(&s_eo, true"))   # after the engine step
        self.assertLess(fin.index("aim_flag_update("), fin.index("ble_gatt_set_device("))
        boot = body(src, "extern \"C\" void app_main(")
        self.assertLess(boot.index("nvs_flash_init()"), boot.index("aim_flag_load()"))

    def test_status_carries_the_kept_flag_at_boot_and_while_paused(self):
        """Bit 7 is the kept flag on every STATUS: also before the first frame (booting) and while monitoring is paused or
        the camera fails, so a phone never reads it cleared and drops its reminder."""
        src = strip_comments((MAIN / "main.cpp").read_text(encoding="utf-8"))
        paused = body(src, "static void ble_state_paused(")
        self.assertRegex(paused, r"ble_gatt_set_device\(state, s_aim\.needed \? BLE_SF_REAIM : 0,")
        boot = body(src, "extern \"C\" void app_main(")
        start = boot.index("ble_gatt_start(")
        self.assertLess(boot.index("aim_flag_load()"), start)
        self.assertLess(start, boot.index("ble_state_paused(BLE_STATE_BOOTING)"))
        self.assertLess(boot.index("ble_state_paused(BLE_STATE_BOOTING)"), boot.index("xTaskCreateStaticPinnedToCore(engine_task"))
        self.assertNotRegex(src, r"ble_gatt_set_device\(\w+, 0, ")                # no STATUS path with the flags zeroed

    def test_a_stream_stop_recalibrates_in_the_engine_task(self):
        """The stop's recalibration runs where the flag is cleared (never lost to a full command queue)."""
        src = strip_comments((MAIN / "main.cpp").read_text(encoding="utf-8"))
        fin = body(src, "static void finish_output(")
        self.assertRegex(fin, r"if \(view_ended\) \{\s*app_engine_recalibrate\(t\);")
        task = body(src, "static void engine_task(")
        self.assertIn("finish_output(", task)   # the engine task itself

    def test_the_flag_lives_in_nvs(self):
        src = strip_comments((MAIN / "main.cpp").read_text(encoding="utf-8"))
        store = body(src, "static void aim_flag_store(")
        self.assertIn('nvs_open(AIM_NVS_NS, NVS_READWRITE', store)
        self.assertIn("nvs_set_u8(h, AIM_NVS_KEY", store)
        self.assertIn("nvs_commit(h)", store)
        self.assertIn('#define AIM_NVS_NS "dms_aim"', (MAIN / "main.cpp").read_text(encoding="utf-8"))

    def test_a_re_aim_start_sounds_and_any_stop_recalibrates(self):
        src = strip_comments((MAIN / "ble_gatt.c").read_text(encoding="utf-8"))
        case = src[src.index("case BLE_DO_VIEW:"):]
        case = case[:case.index("break;")]
        self.assertRegex(case, r"if \(arg == BLE_VIEW_KIND_REAIM\) alerts_play_system\(SOUND_VIEW\);")
        self.assertRegex(case, r"if \(!arg\)\s*__atomic_store_n\(&s_view_ended, 1, __ATOMIC_SEQ_CST\);")
        self.assertNotIn("serial_io_inject", case)                                  # the back end recalibrates
        take = body(src, "int ble_gatt_take_view_ended(")
        self.assertIn("__atomic_exchange_n(&s_view_ended, 0", take)


if __name__ == "__main__":
    unittest.main()
