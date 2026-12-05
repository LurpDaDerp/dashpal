"""The engine glue of the XIAO app (docs/rewrite/tracks/T8b.md), checked on the source: dms_engine behind one bridge file,
the value tables the bridge passes through unchanged, the engine task's stack, shadow mode versus the console's mute,
and the T7 glue duties (overflows and lost events reported, summary.json written). The behaviour itself is tested end
to end by tests/test_xiao_sim.py."""
from __future__ import annotations

import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "firmware/xiao_esp32s3_sense/main"
ENG = ROOT / "firmware/components/dms_engine/include/dms_engine.h"
CORE = ROOT / "firmware/components/dms_core/include"


def enum_values(text: str, prefix: str) -> dict:
    """NAME -> value for the enumerators starting with prefix (explicit values or counting up)."""
    out = {}
    for body in re.findall(r"enum\s*(?:\w+\s*)?\{([^}]*)\}", re.sub(r"/\*.*?\*/", "", text, flags=re.S)):
        nxt = 0
        for item in body.split(","):
            item = item.strip()
            if not item:
                continue
            m = re.match(r"(\w+)\s*(?:=\s*(\w+))?", item)
            name, val = m.group(1), m.group(2)
            if val is not None:
                nxt = int(val, 0) if re.match(r"^-?\d|0x", val) else out.get(val, nxt)
            if name.startswith(prefix):
                out[name] = nxt
            nxt += 1
    return out


class EngineGlue(unittest.TestCase):
    def test_only_the_bridge_includes_dms_engine_h(self):
        users = sorted(p.name for p in MAIN.iterdir() if p.suffix in (".c", ".cpp", ".h") and '#include "dms_engine.h"' in p.read_text(errors="ignore"))
        self.assertEqual(users, ["app_engine_dms.c"])

    def test_built_with_the_engine(self):
        cm = (MAIN / "CMakeLists.txt").read_text()
        self.assertIn('"app_engine_dms.c"', cm)
        self.assertRegex(cm, r"REQUIRES[^)]*\bdms_engine\b")

    def test_event_ids_sounds_and_qualities_pass_through_unchanged(self):
        new = ENG.read_text()
        old = (CORE / "dms_config_gen.h").read_text() + (CORE / "dms_core.h").read_text()
        ne, oe = enum_values(new, "DMS_EV_"), enum_values(old, "DMS_EV_")
        for name, v in ne.items():
            if name != "DMS_EV_COUNT":
                self.assertEqual(oe.get(name), v, name)          # the frozen BLE ids (app_engine.c copies the id)
        self.assertEqual(enum_values(new, "DMS_SOUND_"), {k: v for k, v in enum_values(old, "DMS_SOUND_").items() if k != "DMS_SOUND_COUNT"})
        q_new = enum_values(new, "DMS_QUALITY_")
        q_old = enum_values(old, "DMS_Q_")
        self.assertEqual([q_new["DMS_QUALITY_TRACKING"], q_new["DMS_QUALITY_HEAD_ONLY"], q_new["DMS_QUALITY_LOST"]],
                         [q_old["DMS_Q_TRACKING"], q_old["DMS_Q_HEAD_ONLY"], q_old["DMS_Q_LOST"]])

    def test_engine_task_stack_holds_the_engine(self):
        m = re.search(r"#define APP_ENGINE_STACK (\d+)", (MAIN / "app_config.h").read_text())
        self.assertGreaterEqual(int(m.group(1)), 12 * 1024)       # T7: 6.5 KB measured chain, at least 12 KB with the C library

    def test_state_in_psram_allocated_once(self):
        src = (MAIN / "app_engine_dms.c").read_text()
        self.assertIn("MALLOC_CAP_SPIRAM", src)
        self.assertIn("if (!s_eng) s_eng =", src)                  # never reallocated (a new trip only resets it)
        self.assertNotRegex(src, r"\bfree\(")

    def test_shadow_mode_mutes_the_engine_and_the_console_mute_does_not(self):
        src = (MAIN / "app_engine.c").read_text()
        body = src[src.index("static void to_ctx("):src.index("}", src.index("static void to_ctx("))]
        self.assertIn("d->muted = s_shadow;", body)
        self.assertNotIn("c->muted", body)
        self.assertIn("s->engine.alerts.shadow_mode != 0.0", src)

    def test_no_mute_in_the_engine_context(self):
        """The console mute never reached the engine (shadow mode does, read once at boot): the context has no such field."""
        hdr = (MAIN / "app_engine.h").read_text()
        ctx = hdr[hdr.index("typedef struct {"):hdr.index("} app_engine_ctx_t;")]
        self.assertNotRegex(re.sub(r"/\*.*?\*/", "", ctx, flags=re.S), r"\bmuted\b")
        self.assertNotIn("ctx.muted", (MAIN / "main.cpp").read_text())

    def test_dropped_frame_finished_at_the_engine_time(self):
        """A FRAME dropped by the engine's time rule is finished at the engine's held time, never at XIAO now."""
        main = (MAIN / "main.cpp").read_text()
        task = main[main.index("static void engine_task("):]
        self.assertIn("s_eo.dropped ? s_eo.out.t : t", task)
        self.assertNotIn("s_eo.dropped ? now_s()", task)

    def test_engine_alloc_failure_has_its_own_message_and_bluetooth_first(self):
        main = (MAIN / "main.cpp").read_text()
        boot = main[main.index('extern "C" void app_main(void)'):]
        self.assertIn("APP_ENGINE_ERR_NOMEM", boot)
        self.assertNotIn("config.json values?", boot)                   # config.json cannot make the engine fail
        halt = boot.index("status_log_halt(engine_fail)")
        self.assertLess(boot.index("ble_gatt_start(APP_BLE_INTERNAL_BUDGET"), halt)   # the app reads STATUS 6 first
        self.assertLess(boot.index("ble_gatt_set_device(BLE_STATE_CAMERA_ERROR"), halt)
        src = (MAIN / "app_engine_dms.c").read_text()
        self.assertIn("alloc_big(dms_engine_size(), 0)", src)           # the 1.5 MB state: PSRAM only, no internal fallback

    def test_no_empty_features_csv(self):
        """features.csv stays closed: firmware 4.0 writes no feature rows (trip_log_frame is not called)."""
        main = (MAIN / "main.cpp").read_text()
        self.assertIn("trip_log_open(0,", main)
        self.assertNotIn("trip_log_frame(", main)

    def test_events_past_16_are_carried_to_the_next_output(self):
        """main/app_engine.c against a stand-in bridge (firmware/host/xiao_sim/engine_carry_test.c): 24 events in one engine
        output reach the platform as 16 now and 8 in the next output, in order, each counted once; a new trip counts the
        cleared ones as lost."""
        out = ROOT / "firmware/host/build"
        out.mkdir(parents=True, exist_ok=True)
        exe = out / "engine_carry_test"
        cmd = ["cc", "-O1", "-g", "-std=gnu11", "-Wall", "-Wextra", "-Werror", "-Wno-unused-parameter", "-Wno-missing-field-initializers",
               "-I", str(MAIN), "-I", str(CORE), "-I", str(ROOT / "firmware/common/dp_link"),
               str(ROOT / "firmware/host/xiao_sim/engine_carry_test.c"), str(MAIN / "app_engine.c"),
               str(ROOT / "firmware/components/dms_core/src/dms_config_gen.c"), "-lm", "-o", str(exe)]
        b = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(b.returncode, 0, b.stderr)
        r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertTrue(r.stdout.rstrip().endswith("OK"), r.stdout)

    def test_glue_reports_overflows_lost_events_and_writes_the_summary(self):
        main = (MAIN / "main.cpp").read_text()
        fin = main[main.index("static void finish_output("):main.index("/* ---------------------------------------------------------------- the engine task */")]
        self.assertIn("app_engine_get_stats(&es);", fin)
        self.assertIn("ring overflows", fin)
        self.assertIn("write_summary(t);", fin)
        sleep = main[main.index("static void end_trip_and_sleep("):main.index("static const char *const LED_TXT")]
        self.assertLess(sleep.index("write_summary(t);"), sleep.index("storage_flush_all_blocking"))


if __name__ == "__main__":
    unittest.main()
