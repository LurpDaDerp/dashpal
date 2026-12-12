"""The dashcam runs on its own: with no phone and no Bluetooth link it keeps monitoring while its scene moves (the
tracking gate, track_gate.h: the vision board's motion level, or always when the board has none), sounding alerts on
the buzzer and logging to flash (events.jsonl) for as long as it is powered, and it never sleeps unless told to.  A
connected phone decides instead: its drive tracks, its "no drive" stands by; an open pairing window stands by too.
Standing by is a decision of the engine task, never a wait: the loop runs, ticks the engine (paused) and serves the
button and the console.

Most of this lives in main/main.cpp, which no host build runs, so it is checked on the source (as
test_fw_boot_order.py and test_fw_sound_order.py do): which conditions govern the engine loop and the
trip-log writes, how the overheat pause and the STATUS states follow the vision board, and the only way
into deep sleep.  The parts that do run on the host are run: the link core with no phone ever connected
(ble_link.c), and a long stretch without any vehicle context through the 4.0 engine and its C twin
(every warning and critical still sounds, no engine sleep, the open-eye level learned again after the absence)."""

from __future__ import annotations

import math
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # tests/engine4_synth.py, tests/dms_engine_c.py

ROOT = Path(__file__).resolve().parents[1]
MAIN_DIR = ROOT / "firmware/xiao_esp32s3_sense/main"
MAIN = MAIN_DIR / "main.cpp"

# words that would mean a phone, a Bluetooth link or an app drive gates something
LINK_WORDS = re.compile(r"\bble_\w*|\bmonitoring\b|\blive_frame\b|camcheck|\bphone\w*|\blease\b|\bdrive\w*|connected|\blink\w*|usb_serial"
                        r"|\bview_ended\b")


def strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", lambda m: re.sub(r"[^\n]", " ", m.group(0)), src, flags=re.S)
    return re.sub(r"//[^\n]*", lambda m: " " * len(m.group(0)), src)


def function_body(src: str, signature: str) -> str:
    """The text between the braces of the function whose definition starts with signature."""
    start = src.index(signature)
    open_at = src.index("{", start)
    depth = 0
    for i in range(open_at, len(src)):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                return src[open_at + 1:i]
    raise AssertionError(f"unbalanced braces after {signature}")


def balanced(src: str, open_at: int) -> str:
    """The text inside the parentheses that open at src[open_at]."""
    assert src[open_at] == "("
    depth = 0
    for i in range(open_at, len(src)):
        if src[i] == "(":
            depth += 1
        elif src[i] == ")":
            depth -= 1
            if depth == 0:
                return src[open_at + 1:i]
    raise AssertionError("unbalanced parentheses")


STRING = re.compile(r'"(?:\\.|[^"\\\n])*"' + r"|'(?:\\.|[^'\\\n])'")


def blank_strings(src: str) -> str:
    """src with the contents of every string and character literal blanked (same length: positions hold)."""
    return STRING.sub(lambda m: m.group(0)[0] + " " * (len(m.group(0)) - 2) + m.group(0)[-1], src)


def conditions(body: str) -> list[str]:
    """Every if / while / for / switch condition in body, in order."""
    code = blank_strings(body)
    return [balanced(body, m.end() - 1) for m in re.finditer(r"\b(?:if|while|for|switch)\s*\(", code)]


def guards(body: str, pos: int) -> list[str]:
    """What decides whether the statement at body[pos] runs: the header of every block that encloses
    it (an if's condition alone) and the condition of an unbraced if / for before it on its line."""
    code = blank_strings(body)
    stack: list[int] = []
    for i in range(pos):
        if code[i] == "{":
            stack.append(i)
        elif code[i] == "}" and stack:
            stack.pop()
    out = []
    for b in stack:
        depth, i = 0, b - 1
        while i >= 0 and not (depth == 0 and code[i] in ";{}"):   # back to the statement start, past a for (;;) header
            depth += {")": 1, "(": -1}.get(code[i], 0)
            i -= 1
        head = body[i + 1:b].strip()
        m = re.fullmatch(r"(?:else\s+)?if\s*\((.*)\)", head, flags=re.S)
        out.append(m.group(1) if m else head)
    line_from = max(code.rfind("\n", 0, pos), stack[-1] if stack else -1) + 1
    for m in re.finditer(r"\b(?:if|for|while)\s*\(", code[line_from:pos]):   # every one: `if (a) if (b) call()`
        open_at = line_from + m.end() - 1
        cond = balanced(body, open_at)
        if ";" not in code[open_at + len(cond) + 2:pos]:   # still governs pos (not `if (a) x(); call()`)
            out.append(cond)
    return out


def governed(body: str, at: int) -> str:
    """What the if / for / while at body[at] governs: its block's contents or its single statement."""
    code = blank_strings(body)
    open_at = code.index("(", at)
    i = open_at + len(balanced(body, open_at)) + 2
    while code[i].isspace():
        i += 1
    if code[i] == "{":
        return function_body(body[i:], "").strip()
    return body[i:code.index(";", i) + 1].strip()


EXITS = re.compile(r"\b(?:return|continue|break|goto)\b")


class SourceChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.main = strip_comments(MAIN.read_text(encoding="utf-8"))
        cls.ble_gatt = strip_comments((MAIN_DIR / "ble_gatt.c").read_text(encoding="utf-8"))
        cls.ble_link = strip_comments((MAIN_DIR / "ble_link.c").read_text(encoding="utf-8"))
        cls.power = strip_comments((MAIN_DIR / "power.c").read_text(encoding="utf-8"))
        cls.serial = strip_comments((MAIN_DIR / "serial_io.c").read_text(encoding="utf-8"))
        cls.settings = strip_comments((MAIN_DIR / "app_settings.c").read_text(encoding="utf-8"))
        cls.we2 = strip_comments((MAIN_DIR / "we2_link.c").read_text(encoding="utf-8"))
        cls.task = function_body(cls.main, "static void engine_task(")
        cls.finish = function_body(cls.main, "static void finish_output(")

    # ---------------------------------------------------------------- the engine loop
    def test_the_engine_loop_never_waits_on_a_phone_a_link_or_a_drive(self):
        for cond in conditions(self.task):
            self.assertIsNone(LINK_WORDS.search(cond), f"engine_task condition mentions the link: {cond!r}")
        # a vision board reporting a camera-path error (fault) is not stepped: its frames have no front end (audit)
        # the tracking gate (s_tracking) picks between the FRAME and the tick; every non-aiming FRAME is a motion sample
        tick_cond = "engine_clock_tick(&clk, now, APP_ENGINE_TICK_MS * 1e-3, &t)"
        self.assertEqual(conditions(self.task), [";;", "got && !(af.f.flags & DP_FF_AIM)", "s_test_mode", "got && !fault && s_tracking", "s_eo.dropped",
                                                 tick_cond])
        self.assertIn("app_link_take_frame(&af, APP_BACKEND_POLL_MS)", self.task)   # a bounded wait for a FRAME, never for a phone
        self.assertEqual(EXITS.findall(blank_strings(self.task)), [])
        frame = self.task.index("app_engine_frame(&af.f, t, &ctx, &s_eo);")
        self.assertEqual(guards(self.task, frame), ["for (;;)", "got && !fault && s_tracking"])
        tick = self.task.index("app_engine_tick(t, &ctx, &s_eo);")
        self.assertEqual(guards(self.task, tick)[-1], tick_cond)
        # the gate decides every loop, unguarded, before the engine step; standing by, the ticks run paused
        decide = self.task.index("track_decide(&st, now_ms);")
        self.assertEqual(guards(self.task, decide), ["for (;;)"])
        self.assertLess(decide, frame)
        self.assertIn("ctx.paused = st.overheated || ble_gatt_view_on() || !s_tracking;", self.task)
        # its inputs never block: the link core's state under the mutex, NONE / closed while Bluetooth does not run
        gate = function_body(self.main, "static void track_decide(")
        self.assertEqual(EXITS.findall(blank_strings(gate)), [])
        for fn in ("int ble_gatt_drive_state(", "int ble_gatt_pairing("):
            body = function_body(self.ble_gatt, fn)
            self.assertRegex(body, r"if \(!s_L \|\| s_state != ST_RUNNING[^)]*\) return")
        self.assertIn("return BLE_DRIVE_NONE;", function_body(self.ble_gatt, "int ble_gatt_drive_state("))

    def test_every_output_is_finished_to_the_end(self):
        self.assertEqual(EXITS.findall(blank_strings(self.finish)), [])
        self.assertEqual(self.task.count("finish_output("), 2)   # a FRAME's output and a tick's
        # the logs and the console never depend on a phone, a link or a drive
        for call in ("trip_log_event(e, event_unix(e));", "serial_io_print_event(e);"):
            pos = self.finish.index(call)
            self.assertEqual(self.finish.count(call), 1, call)
            for g in guards(self.finish, pos):
                self.assertIsNone(LINK_WORDS.search(g), f"{call} guarded by {g!r}")

    def test_monitoring_gates_the_outputs_not_the_logs(self):
        """monitoring (the vision board up, no overheat, no aiming stream, the tracking gate on) gates the buzzer, the
        phone's alerts and events, the LIVE bit, the tracked-face clock and the aim watch; never the logs."""
        self.assertIn("const bool monitoring = st.hello_seen && !st.overheated && !view_on && s_tracking;", self.finish)
        uses = [line.strip() for line in self.finish.splitlines() if re.search(r"\bmonitoring\b", line) and "const bool monitoring" not in line]
        self.assertEqual(len(uses), 7, uses)
        for line in uses:
            self.assertRegex(line, r"if \(!monitoring\) \{|app_sound_set\(|aim_flag_update\(|ble_live_update\(|ble_gatt_note_face"
                                   r"|if \(monitoring\) ble_event\(e\);"
                                   r"|if \(monitoring && \(f->flags|const bool aim_watched = monitoring && !st\.camera_err")
        self.assertIn("if (monitoring) ble_event(e);", self.finish)
        self.assertIn("if (!monitoring) {\n        app_sound_off();", self.finish)   # not monitored: silent on both outputs

    def test_the_vehicle_context_is_optional_input(self):
        ctx = self.task.index("ble_gatt_context(&ctx.speed_kmh, &ctx.local_min, &ctx.phone_live);")
        self.assertLess(self.task.index("ctx.speed_kmh = NAN;"), ctx)
        self.assertLess(self.task.index("ctx.local_min = NAN;"), ctx)
        self.assertLess(self.task.index("ctx.phone_live = 0.0;"), ctx)
        body = function_body(self.ble_gatt, "void ble_gatt_context(")
        self.assertLess(body.index("*speed_kmh = NAN;"), body.index("if (!s_L) return;"))
        self.assertLess(body.index("*local_min = NAN;"), body.index("if (!s_L) return;"))
        self.assertLess(body.index("*phone_live = 0.0;"), body.index("if (!s_L) return;"))
        self.assertIn("*phone_live = ble_link_phone_live(s_L, now) ? 1.0 : 0.0;", body)
        body = function_body(self.ble_link, "void ble_link_context(")
        self.assertRegex(body, r"\*speed_kmh = NAN;\s*if \(L->primary >= 0\)")
        self.assertIn("k->used && state_fresh(k, now) && (k->st_flags & BLE_ST_SPEED_VALID)", body)

    def test_the_buzzer_is_the_fallback(self):
        """Every engine alert sound and chime plays on the buzzer: with device.ble 0 or a failed Bluetooth start,
        ble_gatt_on_sound returns -1 and the buzzer plays as always (except the no-face alert, which needs a live phone);
        the one-shots go to the buzzer unconditionally, never through the link; a sound is never lost for want of a phone."""
        on_sound = function_body(self.ble_gatt, "int ble_gatt_on_sound(")
        self.assertTrue(on_sound.strip().startswith("if (!s_L) return -1;"))
        body = function_body(self.main, "static void app_sound_set(")
        fallback = re.search(r"if \(gate < 0\) \{(.*?)\}", body, flags=re.S)
        self.assertIsNotNone(fallback)
        self.assertIn("alerts_set_cont_gate(false);", fallback.group(1))
        self.assertIn("for (int i = 0; i < n_once; ++i) alerts_play_engine_once(once[i]);", body)
        self.assertEqual(guards(body, body.index("alerts_play_engine_once(once[i]);")), ["int i = 0; i < n_once; ++i"])
        self.assertNotIn("ALERT", function_body(self.ble_link, "int ble_link_on_sound("))
        last = body.strip().splitlines()[-1].strip()
        self.assertEqual(last, "alerts_set_continuous(cont);")
        self.assertEqual(guards(body, body.rindex("alerts_set_continuous(cont);")), [])
        self.assertIn("case BLE_DO_GATE: alerts_set_cont_gate(arg != 0); break;", self.ble_gatt)
        self.assertRegex(function_body(self.ble_link, "int ble_link_on_sound("), r"update_gate\(L, now\);\s*status_check\(L, now\);\s*return L->gate;")

    def test_the_buzzer_task_honours_the_gate_for_every_tier(self):
        alerts = strip_comments((MAIN_DIR / "alerts.c").read_text(encoding="utf-8"))
        task = function_body(alerts, "static void alerts_task(")
        self.assertIn("const bool gated = s_gate;", task)
        self.assertEqual(len(re.findall(r"\bgated\s*=", task)), 1)
        self.assertIn("const bool crit = alerts_sound_is_critical((sound_t)cont.sound);", task)
        self.assertRegex(task, r"if \(s_muted \|\| gated\) beep = 0;")
        self.assertRegex(task, r"if \(cont\.sound != SOUND_NONE && \(!gated \|\| crit\)\) \{\s*once\.sound = SOUND_NONE;")
        # two readers of the one-shot queue: the critical sound's flush (each dropped one-shot logged, sound_log.h) and
        # the player, which reads it only after the gate check
        self.assertEqual(task.count("xQueueReceive(s_once_q"), 2)
        self.assertRegex(task, r"if \(alerts_sound_is_critical\(want\)\) \{\s*once_req_t r;\s*while \(xQueueReceive\(s_once_q, &r, 0\) == pdTRUE\)")
        self.assertLess(task.index("(!gated || crit)"), task.rindex("xQueueReceive(s_once_q"))
        self.assertLess(task.index("xQueueReceive(s_once_q"), task.index("(!gated || crit)"))

    def test_deep_sleep_only_on_the_sleep_command(self):
        sources = [p for p in (ROOT / "firmware").rglob("*") if p.suffix in (".c", ".cpp", ".h")
                   and "build" not in p.parts and "managed_components" not in p.parts and "third_party" not in p.parts and p.is_file()
                   and p.relative_to(ROOT).parts[:3] != ("firmware", "host", "xiao_sim")]   # the host simulation's stand-in power.c
        hits = {}
        for p in sources:
            text = strip_comments(p.read_text(encoding="utf-8", errors="replace"))
            for fn in ("esp_deep_sleep_start", "esp_light_sleep_start", "esp_deep_sleep(", "power_deep_sleep(", "turn_off(",
                       "esp_pm_configure"):
                n = text.count(fn)
                if n:
                    hits.setdefault(fn, []).append((p.relative_to(ROOT).as_posix(), n))
        main_rel = "firmware/xiao_esp32s3_sense/main/"
        self.assertEqual(hits.get("esp_deep_sleep_start"), [(main_rel + "power.c", 1)])
        self.assertNotIn("esp_light_sleep_start", hits)
        self.assertNotIn("esp_deep_sleep(", hits)
        self.assertNotIn("esp_pm_configure", hits)
        self.assertEqual(sorted(hits["power_deep_sleep("]), [(main_rel + "main.cpp", 1), (main_rel + "power.c", 1), (main_rel + "power.h", 1)])
        # turning off: the definition, the "sleep" command and the button's 3-s hold (released)
        self.assertEqual(hits["turn_off("], [(main_rel + "main.cpp", 3)])
        self.assertIn("esp_deep_sleep_start();", function_body(self.power, "void power_deep_sleep("))
        sleep = function_body(self.main, "static void turn_off(")
        self.assertIn("power_deep_sleep();", sleep)
        # the vision board is paused first (its camera would run all night otherwise) and never held in reset: in reset it
        # pulls the D1 button's line low, the button is left out of the wake and cannot turn the dashcam on (seen on the board)
        self.assertLess(sleep.index("app_link_pause(WE2_PAUSE_SLEEP, 1);"), sleep.index("power_deep_sleep();"))
        for src in (self.main, self.power, (ROOT / "firmware/xiao_esp32s3_sense/main/app_link.c").read_text()):
            self.assertNotIn("hold_we2_reset", src)
            self.assertNotIn("gpio_hold_en((gpio_num_t)APP_WE2_RESETN_GPIO)", src)
            self.assertNotIn("gpio_hold_en(APP_WE2_RESETN_GPIO)", src)
        # D1 is not read while the vision board is in reset (a reset pulse was taken for a single press)
        alerts = (ROOT / "firmware/xiao_esp32s3_sense/main/alerts.c").read_text()
        self.assertEqual(alerts.count("button_shared_update(&d1, "), 2)
        self.assertEqual(alerts.count("gpio_get_level(APP_EXT_BUTTON_GPIO)"), 3)   # the two masked reads and the boot log
        self.assertEqual(re.findall(r"case (\w+): power_set_wake_timer\(serial_io_take_sleep_s\(\)\); turn_off\(t, OFF_BY_CONSOLE\); "
                                    r"break;", self.main), ["CMD_SLEEP"])
        buttons = function_body(self.main, "static void handle_buttons(")
        off = buttons[buttons.index("case BUTTON_OFF:"):buttons.index("case BUTTON_WIPE:")]
        self.assertEqual(off.count("turn_off(t, OFF_BY_BUTTON);"), 1)
        self.assertLess(off.index("ble_gatt_moving()"), off.index("turn_off("))   # never while a phone reports the car moving
        # "sleep" and "sleep <seconds>" (1..3600), both read before console_fs_handle cuts the line: the only way to CMD_SLEEP
        self.assertEqual(self.serial.count("if (sleep_cmd) m.cmd = CMD_SLEEP;"), 1)
        self.assertEqual(self.serial.count("m.cmd = CMD_SLEEP;"), 1)
        self.assertEqual(self.serial.count("sleep_cmd = 1;"), 2)
        self.assertEqual(self.main.count("CMD_SLEEP"), 1)
        for src in (self.ble_gatt, self.ble_link):   # no phone command puts the board to sleep
            self.assertNotIn("CMD_SLEEP", src)
            self.assertNotIn("sleep(", src.replace("vTaskDelay", ""))

    def test_no_power_management_in_the_build(self):
        defaults = (ROOT / "firmware/xiao_esp32s3_sense/sdkconfig.defaults").read_text(encoding="utf-8")
        self.assertIn("CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ_240=y", defaults)
        self.assertIn("# CONFIG_BT_CTRL_MODEM_SLEEP is not set", defaults)
        self.assertNotRegex(defaults, r"(?m)^CONFIG_PM_ENABLE=y")
        sdk = ROOT / "firmware/xiao_esp32s3_sense/sdkconfig"
        if sdk.exists():
            text = sdk.read_text(encoding="utf-8")
            self.assertIn("# CONFIG_PM_ENABLE is not set", text)
            self.assertIn("CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ=240", text)

    def test_the_overheat_pause_uses_the_vision_board_temperature(self):
        """The hot chip is the HX6538: its HEALTH temp_c trips the pause at overheat_c (80 C) and clears it below
        overheat_clear_c (70 C); an unreadable sensor (-128) keeps the state (30 in a row while overheated are a camera error,
        still paused); the pause is a CONTROL PAUSE, STATUS 5, no sound."""
        health = function_body(self.we2, "static void handle_health(")
        self.assertRegex(health, r"if \(h->temp_c == -128\) \{\s*if \(L->overheated && L->temp_lost_n < 255u\) L->temp_lost_n\+\+;\s*\} else \{")
        self.assertIn("if (!L->overheated && t >= L->overheat_c) {", health)
        self.assertIn("} else if (L->overheated && t < L->overheat_clear_c) {", health)
        self.assertIn("we2_link_pause(L, now_us, WE2_PAUSE_OVERHEAT, 1);", health)
        self.assertIn("we2_link_pause(L, now_us, WE2_PAUSE_OVERHEAT, 0);", health)
        self.assertIn("d->overheat_c = APP_OVERHEAT_C;", self.settings)
        self.assertIn("d->overheat_clear_c = APP_OVERHEAT_CLEAR_C;", self.settings)
        cfg = (MAIN_DIR / "app_config.h").read_text(encoding="utf-8")
        self.assertRegex(cfg, r"#define APP_OVERHEAT_C 80\.0\b")
        self.assertRegex(cfg, r"#define APP_OVERHEAT_CLEAR_C 70\.0\b")
        link = strip_comments((MAIN_DIR / "app_link.c").read_text(encoding="utf-8"))
        self.assertIn("d->overheat_c, d->overheat_clear_c);", link)
        self.assertIn("if (!monitoring) {\n        app_sound_off();", self.finish)   # overheated is not monitoring
        state = function_body(self.main, "static uint8_t platform_state(")
        self.assertIn("if (st->overheated || view_on || standby) return BLE_STATE_PAUSED;", state)
        self.assertNotIn("power_overheated(", self.main)   # the XIAO's own die no longer pauses anything

    def test_status_states_from_the_link(self):
        """0 booting until the WE2's hello; 6 for a stall, a camera error in HEALTH or a link version mismatch before 5
        paused (a vision board that dies while paused for heat is a camera error, not paused; a pause itself is not a
        stall, because we2_link measures the stall from any packet while paused); the engine's own state (1-4) otherwise."""
        state = function_body(self.main, "static uint8_t platform_state(")
        order = [state.index(s) for s in ("if (!st->hello_seen) return st->n.resets ? BLE_STATE_CAMERA_ERROR : BLE_STATE_BOOTING;",
                                          "if (st->stall || st->camera_err || st->mismatch) return BLE_STATE_CAMERA_ERROR;",
                                          "if (st->overheated || view_on || standby) return BLE_STATE_PAUSED;",
                                          "if (!eo->camera_ok) return BLE_STATE_CAMERA_ERROR;")]
        self.assertEqual(order, sorted(order))
        # STATUS fps and temperature are not repeated from an old HEALTH
        self.assertIn("st->health_age_us >= WE2_HEALTH_FRESH_US) return 0;", function_body(self.main, "static uint8_t we2_fps_x10("))
        self.assertIn("st->health_age_us < WE2_TEMP_FRESH_US", function_body(self.main, "static int8_t we2_temp_c("))
        self.assertIn("const uint8_t state = platform_state(&st, view_on, !s_tracking, eo);", self.finish)
        self.assertRegex(self.finish, r"ble_gatt_set_device\(state, ")


class LinkWithoutAPhone(unittest.TestCase):
    """ble_link.c with Bluetooth on but no phone ever connected (bonded or not): the gate stays open
    (the buzzer plays), nothing is sent, and the engine gets no speed."""

    def test_no_phone_for_hours(self):
        from tests.test_ble_link import Dashcam, GLANCE, WAKE

        for bonds in (0, 1):
            with self.subTest(bonds=bonds):
                d = Dashcam(bonds=bonds)
                for hour in range(4):
                    d.at(hour * 3_600_000 + 1000)
                    self.assertEqual(d.sound(GLANCE, 2), 0)
                    self.assertEqual(d.gate, 0)
                    self.assertEqual(d.sound(0, 0), 0)
                    self.assertEqual(d.sound(WAKE, 3, level=2), 0)
                    self.assertEqual(d.sound(0, 0), 0)
                    self.assertEqual(d.sent, [])
                    speed, local_min = d.context()
                    self.assertTrue(math.isnan(speed) and math.isnan(local_min))


class EngineWithoutVehicleContext(unittest.TestCase):
    """A drive, half an hour parked with the car empty, and another drive, with no speed and no phone at any moment, through
    the 4.0 engine (dms) and its C twin side by side (tests/dms_engine_c.py DualEngine: identical outputs on every frame)."""

    def test_parked_and_back_without_a_phone(self):
        from tests.dms_engine_c import DualEngine
        from tests.engine4_synth import Seg, calibrated_driver
        from dms import events as E

        d = calibrated_driver(warm_s=75.0, fps=10.0, blink_every_s=1e9, segs=[
            Seg(5.0, yaw=40), Seg(20.0),                    # LONG_GLANCE (warning)
            Seg(1800.0, face=False),                        # the driver leaves; the board stays powered
            Seg(90.0), Seg(5.0, yaw=40), Seg(20.0),         # back: LONG_GLANCE again, half an hour later
            Seg(3.2, closed=True), Seg(20.0)])              # MICROSLEEP, SLEEP (critical)
        frames = d.frames()
        t_left = 75.0 + 25.0
        t_back = t_left + 1800.0
        eng = DualEngine()
        outs, parked_sounds = [], []
        for fr, ctx in frames:
            o = eng.step(fr, ctx)
            self.assertEqual(o.t, fr.t)                     # an output for every frame: the engine never stops
            self.assertNotEqual(o.status, E.ST_CAMERA_ERROR)
            outs.append(o)
            if t_left + 0.5 <= fr.t < t_back:
                parked_sounds.append(o.sound)
        self.assertEqual(eng.mismatches[:3], [])
        events = [e for o in outs for e in o.events]
        by_name = {}
        for e in events:
            by_name.setdefault(e.type, []).append(e)
        glances = by_name["LONG_GLANCE"]
        self.assertEqual(len(glances), 2)
        self.assertTrue(all(e.audible for e in glances))     # no phone: the speed is unknown, warnings still sound
        self.assertLess(glances[0].t, t_left)
        self.assertGreater(glances[1].t, t_back)
        self.assertEqual([e.type for e in events if e.tier == 3][:2], ["MICROSLEEP", "SLEEP"])
        self.assertTrue(all(e.t > t_back + 90.0 and e.audible for e in by_name["MICROSLEEP"] + by_name["SLEEP"]))
        # leaving the car with no phone: a silent FACE_LOST (the no-face alert sounds only while a phone reports the car
        # moving); silence and no other event until the driver is back
        parked = [e.type for e in events if t_left <= e.t < t_back]
        self.assertEqual(parked, ["FACE_LOST"])
        self.assertFalse(by_name["FACE_LOST"][0].audible)
        self.assertNotIn("CRITICAL_STAND_DOWN", by_name)
        self.assertTrue(parked_sounds and set(parked_sounds) == {E.SOUND_NONE})
        # the half-hour absence is a possible driver change: the open-eye level is learned again, so the closure alerts
        # are disarmed when the face comes back and armed again 30 s later
        back = next(o for o in outs if o.t >= t_back and o.eyes_closed != -1)
        self.assertFalse(back.drowsy_armed)
        self.assertTrue(next(o for o in outs if o.t >= t_back + 45.0).drowsy_armed)
        self.assertTrue(next(o for o in outs if o.t >= t_left - 1.0).drowsy_armed)


if __name__ == "__main__":
    unittest.main()
