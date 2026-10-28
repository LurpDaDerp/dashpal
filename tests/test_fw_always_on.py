"""The dashcam runs on its own: with no phone, no drive on the phone and no Bluetooth link it keeps
monitoring, sounding alerts on the buzzer and logging to flash (events.jsonl, summary.json, clips)
for as long as it is powered, and it never sleeps unless told to.

Most of this lives in main/main.cpp, which no host build runs, so it is checked on the source (as
test_fw_boot_order.py and test_fw_sound_order.py do): which conditions govern the frame loop, the
trip-log writes and the clip requests, where the overheat pause sits, and the only way into deep
sleep.  The parts that do run on the host are run: the link core with no phone ever connected
(ble_link.c), and a long stretch without any vehicle context through the Python and C engines
(the camera-only policy: every tier armed, tier-2/3 events flagged for a clip, no engine sleep)."""

from __future__ import annotations

import math
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # tests/parity_streams.py imports scenarios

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
        cls.pipeline = function_body(cls.main, "static void pipeline_task(")
        cls.finish = function_body(cls.main, "static void finish_frame(")
        cls.backend = function_body(cls.main, "static void backend_task(")

    # ---------------------------------------------------------------- 3a: the frame loop
    def test_the_frame_loop_never_waits_on_a_phone_a_link_or_a_drive(self):
        for cond in conditions(self.pipeline):
            self.assertIsNone(LINK_WORDS.search(cond), f"pipeline_task condition mentions the link: {cond!r}")
        # the only Bluetooth calls are the STATUS the phone sees while a pause lasts and the aiming picture's camera gate
        # (no frames reach the engine: no picture); nothing is read back from them
        calls = set(re.findall(r"\b(ble_\w+)\s*\(", self.pipeline))
        self.assertEqual(calls, {"ble_state_paused", "ble_gatt_view_device"})
        process = self.pipeline.index("pipeline_process(f->fb")
        for g in guards(self.pipeline, process):
            self.assertIsNone(LINK_WORDS.search(g), f"pipeline_process guarded by {g!r}")
        # everything that skips pipeline_process: a failed capture, a HIL frame not yet there, the
        # overheat pause and the USB camera preview (each ends in `continue`)
        skips = [g for g in conditions(self.pipeline[:self.pipeline.rindex("if (", 0, process)]) if g != ";;"]
        self.assertEqual(skips, ["!cam", "++cam_fails == APP_CAMERA_FAIL_ALARM", "cam_fails >= APP_CAMERA_FAIL_ALARM",
                                 "frame_index == 0", "hil", "hil_take_frame(cam, &f->hil, 100) != 0", "f->reset_engine",
                                 "!hil && serial_io_replay()", "camera_fb_t *rf = replay_frame()", "s_pipeline_reset_req",
                                 "power_overheated((float)dev->overheat_c, (float)dev->overheat_clear_c)",
                                 "sm != prev_stream", "sm == STREAM_PREVIEW", "prev_stream == STREAM_PREVIEW",
                                 "sm == STREAM_PREVIEW"])

    def test_the_back_end_finishes_every_frame_it_is_handed(self):
        finish = self.backend.index("finish_frame(f, &s_fin)")
        self.assertEqual(guards(self.backend, finish), ["for (;;)"])
        # every condition in the loop, and its one way out: no frame yet (the console poll timed out)
        # (f->res.face twice: the face box of the image statistics, then the whole-frame luma pass with a face)
        self.assertEqual(conditions(self.backend), [";;", "!f", "f->reset_engine", "f->res.face", "f->res.face",
                                                    "s_settings.device.clips && !f->is_hil"])
        self.assertEqual(EXITS.findall(blank_strings(self.backend)), ["continue"])
        self.assertEqual(governed(self.backend, self.backend.index("if (!f)")), "continue;")
        self.assertLess(self.backend.index("if (!f) continue;"), finish)
        push = self.backend.index("clips_push_frame(")
        self.assertEqual(guards(self.backend, push)[-1], "s_settings.device.clips && !f->is_hil")

    # ---------------------------------------------------------------- 3a: the trip log and clips
    def test_trip_logs_and_clips_depend_only_on_hil_and_the_clips_setting(self):
        allowed = {
            "trip_log_event(": ["!f->is_hil"],
            "trip_log_frame(": ["!f->is_hil"],
            "clips_request(": ["e->clip && dev->clips && !f->is_hil"],
            "write_summary(": ["!f->is_hil && t - st->last_summary_t >= cfg->log.fatigue_timeline_s"],
        }
        for call, want in allowed.items():
            positions = [m.start() for m in re.finditer(re.escape(call), self.finish)]
            self.assertEqual(len(positions), 1, call)
            got = [g for g in guards(self.finish, positions[0]) if not g.startswith("for (int i = 0; i < out.n_events")]
            self.assertEqual(got, want, call)
            for g in guards(self.finish, positions[0]):
                self.assertIsNone(LINK_WORDS.search(g), f"{call} guarded by {g!r}")

    def test_finish_frame_runs_to_the_end_and_no_link_condition_reaches_the_logs(self):
        # no early exit anywhere: every frame reaches the trip log, the clip requests and the summary
        self.assertEqual(EXITS.findall(blank_strings(self.finish)), [])
        # the only conditions that name the phone or a link, and what each governs: an aiming stream's end (after the
        # engine step: it recalibrates) and the camera's re-aim flag (that end clears it, stored in NVS), the tracked
        # face's time for the boot pairing window, the aiming picture (after the engine step: it reads the frame's result,
        # never feeds it), the phone's event, and the per-frame JSON line for a USB host
        linked = [(c, governed(self.finish, m.start()))
                  for m in re.finditer(r"\b(?:if|while|for|switch)\s*\(", blank_strings(self.finish))
                  for c in [balanced(self.finish, m.end() - 1)] if LINK_WORDS.search(c)]
        self.assertEqual([c for c, _ in linked],
                         ["view_ended", "aim_flag_update(&s_aim, monitoring ? out.aim_state : -1, view_ended)",
                          "monitoring && r->face && out.quality != DMS_Q_LOST && dt > 0.0 && dt < 1.0", "monitoring && ble_gatt_view_on()",
                          "monitoring", "dev->serial_frames == 2 || (dev->serial_frames == 1 && usb_serial_jtag_is_connected())"])
        self.assertEqual(set(re.findall(r"\b(\w+)\s*\(", linked[0][1])), {"dms_core_force_recalibration", "ESP_LOGI", "printf"})
        self.assertLess(self.finish.index("dms_core_step(s_core, &in, &out);"), self.finish.index("if (view_ended)"))
        self.assertEqual(linked[1][1], "aim_flag_store(s_aim.needed);")
        self.assertLess(self.finish.index("dms_core_step(s_core, &in, &out);"), self.finish.index("aim_flag_update("))
        self.assertEqual(linked[2][1], "ble_gatt_note_face((uint32_t)(dt * 1000.0 + 0.5));")
        self.assertEqual(linked[3][1], "aim_frame(f, &in, cfg);")
        self.assertLess(self.finish.index("dms_core_step(s_core, &in, &out);"), self.finish.index("aim_frame(f, &in, cfg);"))
        self.assertEqual(linked[4][1], "ble_event(e);")
        self.assertEqual(set(re.findall(r"\b(\w+)\s*\(", linked[5][1])), {"power_temperature_c", "serial_io_print_frame"})
        # the four writes, statement for statement
        for stmt in ("if (!f->is_hil) trip_log_event(e, event_unix(e));",
                     "if (!f->is_hil) trip_log_frame(&in);",
                     "if (e->clip && dev->clips && !f->is_hil) clips_request(DMS_EVENT_NAMES[e->type], e->t);",
                     "if (!f->is_hil && t - st->last_summary_t >= cfg->log.fatigue_timeline_s) { write_summary(); st->last_summary_t = t; }"):
            self.assertEqual(self.finish.count(stmt), 1, stmt)

    def test_monitoring_gates_only_the_phone(self):
        self.assertIn("const bool monitoring = live_frame && !camcheck_active();", self.finish)
        uses = [self.finish[self.finish.rfind("\n", 0, m.start()) + 1:self.finish.find("\n", m.start())].strip()
                for m in re.finditer(r"\bmonitoring\b", self.finish)]
        self.assertEqual(len(uses), 9, uses)
        for line in uses[1:]:
            self.assertRegex(line, r"app_sound_set\(|ble_live_update\(|BLE_STATE_PAUSED|ble_gatt_note_face\(|ble_event\(|ble_gatt_view_device\(|"
                                   r"aim_frame\(|aim_flag_update\(")

    def test_the_vehicle_context_is_optional_input(self):
        # finish_frame starts from unknowns and only asks the link to fill them
        ctx = self.finish.index("ble_gatt_context(&ctx.speed_kmh, &ctx.local_min, &ctx.phone_live)")
        for field in ("speed_kmh", "yaw_rate_dps", "local_min", "phone_live"):
            self.assertLess(self.finish.index(f"ctx.{field} = NAN;"), ctx)
        # ble_gatt_context: NaN first (no live phone: 0), then nothing more without the link state (device.ble 0, a
        # failed start)
        body = function_body(self.ble_gatt, "void ble_gatt_context(")
        self.assertLess(body.index("*speed_kmh = NAN;"), body.index("if (!s_L) return;"))
        self.assertLess(body.index("*local_min = NAN;"), body.index("if (!s_L) return;"))
        self.assertLess(body.index("*phone_live = 0.0;"), body.index("if (!s_L) return;"))
        self.assertIn("*phone_live = ble_link_phone_live(s_L, now) ? 1.0 : 0.0;", body)
        # ble_link_context: a speed only from a fresh primary phone state that says SPEED_VALID
        body = function_body(self.ble_link, "void ble_link_context(")
        self.assertRegex(body, r"\*speed_kmh = NAN;\s*if \(L->primary >= 0\)")
        self.assertIn("k->used && state_fresh(k, now) && (k->st_flags & BLE_ST_SPEED_VALID)", body)

    def test_scene_luma_reaches_the_engine_after_the_front_end(self):
        """The no-face rule's whole-frame luma: computed on every frame (the no-face statistic itself, or a second
        step-8 pass over the whole frame with a face), set after the front end (which always leaves it NaN) and before
        the engine step, on the board and in the HIL host twin."""
        fe = self.finish.index("dms_frontend_process(")
        self.assertLess(fe, self.finish.index("in.scene_luma = (double)f->scene_luma;"))
        self.assertLess(self.finish.index("in.scene_luma = (double)f->scene_luma;"), self.finish.index("dms_core_step("))
        self.assertIn("f->scene_luma = f->luma;", self.backend)
        face_pass = re.search(r"if \(f->res\.face\)\s*iq_luma_mean_rgb565\((.*?)\);", self.backend, re.S)
        self.assertIsNotNone(face_pass)
        self.assertIn("0, 0, APP_FRAME_W - 1, APP_FRAME_H - 1, 8,", face_pass.group(1))
        self.assertIn("&f->scene_luma", face_pass.group(1))
        host = strip_comments((ROOT / "firmware/host/hil_host.c").read_text(encoding="utf-8"))
        step = function_body(host, "const char *hil_host_step(")
        self.assertLess(step.index("dms_frontend_process("), step.index("h->in.scene_luma = (double)scene;"))
        self.assertLess(step.index("h->in.scene_luma = (double)scene;"), step.index("dms_core_step("))
        iq = function_body(host, "void hil_host_image_quality(")
        self.assertIn("*scene = *luma;", iq)
        self.assertIn("if (landmarks) iq_luma_mean_rgb565(frame_be, w, hgt, 0, 0, w - 1, hgt - 1, 8, scene);", iq)
        front = strip_comments((ROOT / "firmware/components/dms_core/src/dms_frontend.c").read_text(encoding="utf-8"))
        empty = function_body(front, "static void empty_input(")
        self.assertIn("out->scene_luma = NAN;", empty)
        self.assertNotIn("scene_luma", function_body(empty, "if (!context)"))

    def test_the_buzzer_is_the_fallback(self):
        body = function_body(self.main, "static void app_sound_set(")
        # no link state: ble_gatt_on_sound says -1 before anything else
        on_sound = function_body(self.ble_gatt, "int ble_gatt_on_sound(")
        self.assertTrue(on_sound.strip().startswith("if (!s_L) return -1;"))
        # -1: the continuous gate opens and every one-shot plays on the buzzer
        fallback = re.search(r"if \(gate < 0\) \{(.*?)\}", body, flags=re.S)
        self.assertIsNotNone(fallback)
        self.assertIn("alerts_set_cont_gate(false);", fallback.group(1))
        self.assertIn("alerts_play_once(once[i]);", fallback.group(1))
        # the continuous sound always reaches the buzzer task; the gate alone (0 without a routing target) decides
        last = body.rstrip().splitlines()[-1].strip()
        self.assertEqual(last, "alerts_set_continuous(cont);")
        self.assertEqual(guards(body, body.rindex("alerts_set_continuous(cont);")), [])
        # the link's gate is the value ble_link_on_sound returns, and only its GATE action closes the buzzer
        self.assertIn("case BLE_DO_GATE: alerts_set_cont_gate(arg != 0); break;", self.ble_gatt)
        self.assertRegex(function_body(self.ble_link, "int ble_link_on_sound("), r"update_gate\(L\);\s*status_check\(L, now\);\s*return L->gate;")

    def test_the_buzzer_task_honours_the_gate_for_every_tier(self):
        """alerts.c: the link's gate silences the continuous sound whatever its tier (a critical alert the phone plays is
        not doubled on the buzzer), and no one-shot starts while the continuous sound is critical, gated or not."""
        alerts = strip_comments((MAIN_DIR / "alerts.c").read_text(encoding="utf-8"))
        task = function_body(alerts, "static void alerts_task(")
        self.assertIn("const bool gated = s_gate;", task)
        self.assertEqual(len(re.findall(r"\bgated\s*=", task)), 1)                    # no critical exemption anywhere
        self.assertIn("const bool crit = alerts_sound_is_critical((sound_t)cont.sound);", task)
        self.assertRegex(task, r"if \(s_muted \|\| gated\) beep = 0;")
        self.assertRegex(task, r"if \(cont\.sound != SOUND_NONE && \(!gated \|\| crit\)\) \{\s*once\.sound = SOUND_NONE;")
        # the one-shot queue is read only in the branch that the critical check above closes
        self.assertEqual(task.count("xQueueReceive(s_once_q"), 1)
        self.assertLess(task.index("(!gated || crit)"), task.index("xQueueReceive(s_once_q"))
        self.assertIn("if (alerts_sound_is_critical(want)) xQueueReset(s_once_q);", task)

    # ---------------------------------------------------------------- 3b: sleep and heat
    def test_deep_sleep_only_on_the_sleep_command(self):
        sources = [p for p in (ROOT / "firmware").rglob("*") if p.suffix in (".c", ".cpp", ".h")
                   and "build" not in p.parts and "managed_components" not in p.parts and p.is_file()]
        hits = {}
        for p in sources:
            text = strip_comments(p.read_text(encoding="utf-8", errors="replace"))
            for fn in ("esp_deep_sleep_start", "esp_light_sleep_start", "esp_deep_sleep(", "power_deep_sleep(", "end_trip_and_sleep(",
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
        self.assertEqual(hits["end_trip_and_sleep("], [(main_rel + "main.cpp", 2)])   # the definition and the one call
        self.assertIn("esp_deep_sleep_start();", function_body(self.power, "void power_deep_sleep("))
        self.assertIn("power_deep_sleep(APP_BUTTON_GPIO);", function_body(self.main, "static void end_trip_and_sleep("))
        self.assertEqual(re.findall(r"case (\w+): end_trip_and_sleep\(t\); break;", self.main), ["CMD_SLEEP"])
        self.assertEqual(re.findall(r'"(\w+)"\)\) m\.cmd = CMD_SLEEP;', self.serial), ["sleep"])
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

    def test_the_overheat_pause_precedes_inference(self):
        check = self.pipeline.index("power_overheated((float)dev->overheat_c, (float)dev->overheat_clear_c)")
        self.assertLess(check, self.pipeline.index("pipeline_process(f->fb"))
        self.assertLess(check, self.pipeline.index("backend_submit(f)"))
        branch = function_body(self.pipeline[check:], ")")   # the block the check opens
        for step in ("camera_xiao_release(cam);", "xSemaphoreGive(s_free_slots);", "backend_wait_idle();", "app_sound_off();",
                     "ble_state_paused(BLE_STATE_PAUSED);", "alerts_set_led(LED_OVERHEAT);", "vTaskDelay(pdMS_TO_TICKS(1000));"):
            self.assertIn(step, branch)
        self.assertTrue(branch.rstrip().endswith("continue;"))
        self.assertEqual(self.main.count("power_overheated("), 1)
        # the hysteresis: trip at >= overheat_c, clear below overheat_clear_c; an unreadable sensor keeps the last state
        body = function_body(self.power, "bool power_overheated(")
        self.assertIn("if (isnan(c)) return s_overheated;", body)
        self.assertIn("if (!s_overheated && c >= trip_c)", body)
        self.assertIn("else if (s_overheated && c < clear_c)", body)
        self.assertIn("d->overheat_c = 80.0;", self.settings)
        self.assertIn("d->overheat_clear_c = 70.0;", self.settings)


class LinkWithoutAPhone(unittest.TestCase):
    """ble_link.c with Bluetooth on but no phone ever connected (bonded or not): the gate stays open
    (the buzzer plays), one-shots go to the buzzer at once, and the engine gets no speed."""

    def test_no_phone_for_hours(self):
        from tests.test_ble_link import Dashcam, GLANCE, WAKE, CHIME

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
                    played = len(d.played)
                    self.assertEqual(d.sound(0, 0, once=[(7, CHIME)]), 0)
                    self.assertEqual(d.played[played:], [(d.t, 7)])
                    speed, local_min = d.context()
                    self.assertTrue(math.isnan(speed) and math.isnan(local_min))


class EngineWithoutVehicleContext(unittest.TestCase):
    """A drive, half an hour parked with the car empty, and another drive, with no speed or local time
    at any moment (no phone), through the Python engine and the C engine (event for event)."""

    def test_parked_and_back_without_a_phone(self):
        from dms.engine import DmsCore
        from tests.scenarios import Driver
        from tests.parity_streams import Stream
        from tests.test_c_core_parity import Report, run_stream

        d = Driver(fps=10, seed=41, noise=0.0, blinks=False)
        d.road(75)
        d.glance(30, -25, 4.0)                 # LONG_GLANCE (warning)
        d.road(20)
        t_left = d.t
        d.lost(1800)                           # the driver leaves; the board stays powered
        t_back = d.t
        d.road(90)
        d.glance(30, -25, 4.0)                 # LONG_GLANCE again, half an hour later
        d.road(20)
        d.hold(3.2, openness=0.02)             # MICROSLEEP, SLEEP (critical)
        d.road(20)
        for x in d.frames:
            x.speed_kmh = x.yaw_rate_dps = x.local_min = math.nan

        core = DmsCore()
        events = []
        parked_sounds = []
        for x in d.frames:
            o = core.step(x)
            s = core.context.state
            self.assertEqual(o.t, x.t)                         # an output for every frame: the engine never stops
            self.assertTrue(s.alert_ok and s.critical_ok, x.t)
            self.assertFalse(s.speed_known or s.stopped or s.stationary)
            self.assertEqual(o.speed_kmh, 50.0)
            events += o.events
            if t_left <= x.t < t_back:
                parked_sounds.append(o.sound)

        by_name = {}
        for e in events:
            by_name.setdefault(e.type.value, []).append(e)
        # every warning and critical, sounded, is flagged for a clip; nothing else is.  All sound except FACE_LOST:
        # with no phone (no speed) the no-face alert is logged silent
        for e in events:
            self.assertEqual(bool(e.clip), int(e.tier) >= 2 and bool(e.audible), (e.type.value, e.t))
            if int(e.tier) >= 2:
                self.assertEqual(bool(e.audible), e.type.value != "FACE_LOST", (e.type.value, e.t))
        glances = by_name["LONG_GLANCE"]
        self.assertEqual(len(glances), 2)
        self.assertLess(glances[0].t, t_left)
        self.assertGreater(glances[1].t, t_back)
        self.assertTrue(all(e.t > t_back for e in by_name["MICROSLEEP"] + by_name["SLEEP"]))
        # leaving the car with no phone: a silent FACE_LOST (the no-face alert sounds only while a phone reports the
        # car moving) and the monitoring notice; silence and no other events until the driver is back
        parked = [e.type.value for e in events if t_left <= e.t < t_back]
        self.assertEqual(parked, ["FACE_LOST", "MONITORING_LIMITED"])
        self.assertFalse(by_name["FACE_LOST"][0].audible)
        self.assertNotIn("CRITICAL_STAND_DOWN", by_name)
        self.assertTrue(parked_sounds and set(parked_sounds) == {0})
        self.assertEqual(by_name["MONITORING_RESTORED"][0].t, min(e.t for e in events if e.t >= t_back))
        # with no speed every powered second counts as driving (summary rates, fatigue time on task)
        ctx = core.context.state
        self.assertAlmostEqual(ctx.drive_s, ctx.trip_s, places=6)
        self.assertGreater(ctx.drive_s, 1800.0)

        report = Report()
        run_stream(report, "always_on", Stream(d.frames, None, end_t=d.t))
        self.assertEqual(report.errors, [])


if __name__ == "__main__":
    unittest.main()
