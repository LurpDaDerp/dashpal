"""Pin safety of the XIAO firmware (BRIEF section 2), checked on the preprocessed C sources.

The XIAO sits on the Grove Vision AI V2's headers: GPIO5/6 (I2C), GPIO7/8/9 (SPI) and GPIO43/44 (the UART link) are
wired to the vision board, and GPIO19/20 are the USB D-/D+ of the console.  This test fails when any code
- touches GPIO5, 6, 7, 8 or 9 at all, or GPIO19 / 20 at all;
- uses GPIO43 / 44 for anything but ``uart_set_pin(<uart>, 43, 44, UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE)``;
- drives GPIO4 (D3, the vision board's RESETN) other than open-drain low: ``gpio_set_level(4, 0)`` and
  ``gpio_set_direction(4, GPIO_MODE_INPUT | GPIO_MODE_OUTPUT_OD)`` only (never a level of 1, never a push-pull output);
  its pad may be held (``gpio_hold_en`` / ``gpio_hold_dis``: low while the dashcam is off);
- drives GPIO2 (D1, the button; it also reaches the vision board's PB11) at all: inputs and pull-ups only;
- touches GPIO3 (D2, the status LED; it also reaches the vision board's PB8) outside status_led.c;
- wakes from deep sleep (ext1) on anything but the two buttons, GPIO0 (BOOT) and GPIO2 (D1);
- uses a pin expression the scanner cannot resolve (add it to ``VAR_PINS`` after a review).

How: every ``main/*.c`` / ``*.cpp`` (and the shared firmware components) goes through the C preprocessor with
``app_config.h`` force-included (so pin macros become numbers) and its ``#include`` lines removed (no ESP-IDF headers
needed), once as a normal build and once as a DASHPAL_DEV_SILENT build.  Every call of a GPIO / LEDC / RTC-GPIO / UART
pin function is found, its arguments split at top-level commas, and its pin argument resolved: a literal, a known
variable (``VAR_PINS``), or a ``gpio_config_t`` / ``ledc_channel_config_t`` initializer in the same function.

Also: the ``device.we2_reset_pulse`` setting (0 = never pulse RESETN) is accepted by the firmware's settings loader and
gates both pulse paths in app_link.c."""
from __future__ import annotations

import re
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FW = ROOT / "firmware/xiao_esp32s3_sense"
MAIN = FW / "main"
APP_CONFIG = MAIN / "app_config.h"

PIN_FUNCS = ("gpio_config", "gpio_set_direction", "gpio_reset_pin", "gpio_set_level", "gpio_get_level", "gpio_set_pull_mode",
             "gpio_pullup_en", "gpio_pullup_dis", "gpio_pulldown_en", "gpio_pulldown_dis", "gpio_hold_en", "gpio_hold_dis",
             "gpio_set_drive_capability", "gpio_od_enable", "gpio_od_disable", "gpio_output_enable", "gpio_input_enable",
             "gpio_iomux_out", "gpio_iomux_in", "gpio_matrix_out", "gpio_matrix_in", "esp_rom_gpio_connect_out_signal",
             "esp_rom_gpio_connect_in_signal", "esp_rom_gpio_pad_select_gpio", "gpio_set_intr_type", "gpio_isr_handler_add",
             "gpio_wakeup_enable", "ledc_channel_config", "uart_set_pin", "rtc_gpio_init", "rtc_gpio_deinit",
             "rtc_gpio_set_direction", "rtc_gpio_set_level", "rtc_gpio_pullup_en", "rtc_gpio_pullup_dis", "rtc_gpio_pulldown_en",
             "rtc_gpio_pulldown_dis", "rtc_gpio_hold_en", "rtc_gpio_hold_dis", "rtc_gpio_is_valid_gpio", "rtc_gpio_isolate",
             "esp_sleep_enable_ext0_wakeup", "esp_sleep_enable_ext1_wakeup", "gpio_sleep_set_direction", "gpio_sleep_sel_en")
CALL_RE = re.compile(r"\b(" + "|".join(PIN_FUNCS) + r"|rtc_gpio_\w+)\s*\(")
NO_ARGS_OK = {"gpio_deep_sleep_hold_en", "gpio_deep_sleep_hold_dis"}

NEVER = {5, 6, 7, 8, 9, 19, 20}
UART_ONLY = {43, 44}
RESETN = 4
BUTTON = 2
STATUS_LED = 3
WAKE_OK = {0, BUTTON}
BUZZER_OK = {1}   # buzzer_gpio_ok (buzzer_pattern.c), checked below against the source

# variables that hold a pin, per file (None = any file): reviewed by hand
VAR_PINS = {
    ("alerts.c", "s_buzzer_gpio"): BUZZER_OK, ("alerts.c", "buzzer_gpio"): BUZZER_OK, ("alerts.c", "gpio"): BUZZER_OK,
    ("power.c", "gpio"): WAKE_OK,   # wake_input(): the buttons
}


class Unresolved(Exception):
    pass


def cc() -> str:
    c = shutil.which("cc") or shutil.which("gcc")
    if not c:
        raise unittest.SkipTest("no C compiler")
    return c


def preprocess(path: Path, silent: bool, text: str | None = None) -> str:
    """The source with comments removed and macros expanded (app_config.h force-included, no other headers)."""
    src = path.read_text(encoding="utf-8") if text is None else text
    body = re.sub(r"^\s*#\s*include\b.*$", "", src, flags=re.M)
    lang = "c++" if path.suffix == ".cpp" else "c"
    p = subprocess.run([cc(), "-E", "-P", "-x", lang, f"-DDASHPAL_DEV_SILENT={int(silent)}", "-include", str(APP_CONFIG), "-"],
                       input=body, text=True, capture_output=True)
    if p.returncode != 0:
        raise AssertionError(f"preprocessing {path.name} failed: {p.stderr[-2000:]}")
    return p.stdout


def split_args(text: str, open_idx: int) -> tuple[list[str], int]:
    """The top-level comma-separated arguments of the call whose '(' is at open_idx, and the index after ')'."""
    depth, args, cur, i = 0, [], [], open_idx
    while i < len(text):
        ch = text[i]
        if ch in "([{":
            depth += 1
            if depth > 1:
                cur.append(ch)
        elif ch in ")]}":
            depth -= 1
            if depth == 0:
                args.append("".join(cur).strip())
                return [a for a in args if a != ""] if args != [""] else [], i + 1
            cur.append(ch)
        elif ch == "," and depth == 1:
            args.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
        i += 1
    raise AssertionError("unbalanced call")


def strip_expr(e: str) -> str:
    e = re.sub(r"\(\s*(gpio_num_t|int|unsigned|uint32_t|uint8_t)\s*\)", "", e).strip()
    while e.startswith("(") and e.endswith(")") and split_args(e, 0)[1] == len(e):
        e = e[1:-1].strip()
    return e


def resolve(expr: str, fname: str, ctx: str) -> set[int]:
    """The pins an expression may name; ctx = the text before the call (for struct initializers)."""
    e = strip_expr(expr)
    m = re.fullmatch(r"(?:GPIO_NUM_)?(\d+)", e)
    if m:
        return {int(m.group(1))}
    for key in ((fname, e), (None, e)):
        if key in VAR_PINS:
            return set(VAR_PINS[key])
    m = re.fullmatch(r"&\s*(\w+)", e)
    if m:
        var = m.group(1)
        inits = list(re.finditer(rf"\b{var}\s*=\s*\{{", ctx))
        if not inits:
            raise Unresolved(expr)
        init_open = inits[-1].end() - 1
        fields, _ = split_args(ctx, init_open)
        pins: set[int] = set()
        for f in fields:
            fm = re.fullmatch(r"\.(pin_bit_mask|gpio_num)\s*=\s*(.+)", f.strip(), flags=re.S)
            if not fm:
                continue
            if fm.group(1) == "gpio_num":
                pins |= resolve(fm.group(2), fname, ctx)
            else:
                for part in re.split(r"\|", fm.group(2)):
                    pm = re.fullmatch(r"\(?\s*(?:1ULL|1ull|1UL|1U|1)\s*<<\s*(.+?)\s*\)?", strip_expr(part))
                    bm = re.fullmatch(r"BIT(?:64)?\((.+)\)", strip_expr(part))
                    if pm:
                        pins |= resolve(pm.group(1), fname, ctx)
                    elif bm:
                        pins |= resolve(bm.group(1), fname, ctx)
                    else:
                        raise Unresolved(part)
        if not pins:
            raise Unresolved(expr)
        return pins
    raise Unresolved(expr)


def field(init_ctx: str, var: str, name: str) -> str | None:
    inits = list(re.finditer(rf"\b{var}\s*=\s*\{{", init_ctx))
    if not inits:
        return None
    fields, _ = split_args(init_ctx, inits[-1].end() - 1)
    for f in fields:
        fm = re.fullmatch(rf"\.{name}\s*=\s*(.+)", f.strip(), flags=re.S)
        if fm:
            return fm.group(1).strip()
    return None


def pin_calls(text: str, fname: str):
    """(function, args, pins, problem) for every pin call in preprocessed text."""
    out = []
    for m in CALL_RE.finditer(text):
        fn = m.group(1)
        # skip the declaration-like uses (none in our sources) and function definitions
        args, _ = split_args(text, m.end() - 1)
        ctx = text[:m.start()]
        try:
            if fn == "uart_set_pin":
                pins = set()
                for a in args[1:3]:
                    pins |= resolve(a, fname, ctx)
                for a in args[3:5]:
                    if strip_expr(a) not in ("UART_PIN_NO_CHANGE", "-1"):
                        pins |= resolve(a, fname, ctx)
            elif fn in ("esp_sleep_enable_ext1_wakeup",):
                pins = set()
                for part in strip_expr(args[0]).split("|"):
                    bm = re.fullmatch(r"BIT(?:64)?\((.+)\)", strip_expr(part))
                    pm = re.fullmatch(r"\(?\s*(?:1ULL|1ull)\s*<<\s*(.+?)\s*\)?", strip_expr(part))
                    if not (bm or pm):
                        raise Unresolved("ext1 mask " + part)
                    pins |= resolve((bm or pm).group(1), fname, ctx)
            elif not args:
                raise Unresolved(f"{fn}()")
            else:
                pins = resolve(args[0], fname, ctx)
            out.append((fn, args, pins, None, ctx))
        except Unresolved as u:
            out.append((fn, args, set(), f"unresolved pin expression {u} in {fn}({', '.join(args)})", ctx))
    return out


def violations(text: str, fname: str) -> list[str]:
    bad = []
    for fn, args, pins, problem, ctx in pin_calls(text, fname):
        call = f"{fname}: {fn}({', '.join(args)})"
        if problem:
            bad.append(f"{fname}: {problem}")
            continue
        if pins & NEVER:
            bad.append(f"{call} touches GPIO{sorted(pins & NEVER)}")
        if pins & UART_ONLY:
            ok = (fn == "uart_set_pin" and resolve(args[1], fname, ctx) == {43} and resolve(args[2], fname, ctx) == {44}
                  and all(strip_expr(a) in ("UART_PIN_NO_CHANGE", "-1") for a in args[3:5]))
            if not ok:
                bad.append(f"{call}: GPIO43/44 only as the UART link (uart_set_pin)")
        if RESETN in pins:
            if fn == "gpio_set_level" and strip_expr(args[1]) != "0":
                bad.append(f"{call}: RESETN may only be driven low (level 0)")
            elif fn == "gpio_set_direction" and strip_expr(args[1]) not in ("GPIO_MODE_INPUT", "GPIO_MODE_OUTPUT_OD"):
                bad.append(f"{call}: RESETN only as an input or an open-drain output")
            elif fn == "gpio_config":
                mode = field(ctx, strip_expr(args[0]).lstrip("&").strip(), "mode")
                if mode not in ("GPIO_MODE_INPUT", "GPIO_MODE_OUTPUT_OD"):
                    bad.append(f"{call}: RESETN only as an input or an open-drain output")
            elif fn not in ("gpio_set_level", "gpio_set_direction", "gpio_reset_pin", "gpio_set_pull_mode", "gpio_get_level",
                            "gpio_hold_en", "gpio_hold_dis"):
                bad.append(f"{call}: RESETN: only reset, input, pull mode, open-drain low, hold")
        if BUTTON in pins:
            mode = field(ctx, strip_expr(args[0]).lstrip("&").strip(), "mode") if fn == "gpio_config" else None
            if (fn in ("gpio_set_level", "rtc_gpio_set_level", "gpio_set_drive_capability", "ledc_channel_config",
                       "gpio_output_enable", "gpio_matrix_out", "esp_rom_gpio_connect_out_signal")
                    or (fn == "gpio_set_direction" and strip_expr(args[1]) != "GPIO_MODE_INPUT")
                    or (fn == "rtc_gpio_set_direction" and strip_expr(args[1]) != "RTC_GPIO_MODE_INPUT_ONLY")
                    or (fn == "gpio_config" and mode != "GPIO_MODE_INPUT")):
                bad.append(f"{call}: the button pin GPIO{BUTTON} is an input only")
        if STATUS_LED in pins and fname != "status_led.c":
            bad.append(f"{call}: GPIO{STATUS_LED} (the status LED) belongs to status_led.c")
        if fn == "esp_sleep_enable_ext1_wakeup" and not pins <= WAKE_OK:
            bad.append(f"{call}: wakes only on the buttons GPIO{sorted(WAKE_OK)}")
        if fn == "gpio_config":
            mode = field(ctx, strip_expr(args[0]).lstrip("&").strip(), "mode")
            if mode is None:
                bad.append(f"{call}: gpio_config mode not found")
    return bad


def sources() -> list[Path]:
    files = sorted(MAIN.glob("*.c")) + sorted(MAIN.glob("*.cpp"))
    for comp in ("components/dms_engine/src", "components/dms_core/src", "common/dp_link"):
        files += sorted((ROOT / "firmware" / comp).glob("*.c"))
    return files


class PinScanner(unittest.TestCase):
    """The scanner itself, on synthetic snippets."""

    def scan(self, code: str, fname: str = "x.c") -> list[str]:
        return violations(preprocess(Path(fname), False, code), fname)

    def test_flags_forbidden_pins(self):
        self.assertTrue(self.scan("void f(void){ gpio_config(&(gpio_config_t){.pin_bit_mask=BIT64(6),.mode=GPIO_MODE_OUTPUT}); }"))
        self.assertTrue(self.scan("void f(void){ gpio_config_t io = {.pin_bit_mask = (1ULL << 5) | (1ULL << 21), .mode = GPIO_MODE_OUTPUT}; gpio_config(&io); }"))
        self.assertTrue(self.scan("void f(void){ gpio_set_level(GPIO_NUM_7, 1); }"))
        self.assertTrue(self.scan("void f(void){ gpio_set_direction((gpio_num_t)19, GPIO_MODE_INPUT); }"))
        self.assertTrue(self.scan("void f(void){ gpio_reset_pin(APP_WE2_TX_GPIO); }"))
        self.assertTrue(self.scan("void f(void){ ledc_channel_config_t c = {.gpio_num = 8}; ledc_channel_config(&c); }"))
        self.assertTrue(self.scan("void f(int p){ gpio_set_level(p, 0); }"))   # unresolved
        self.assertTrue(self.scan("void f(void){ rtc_gpio_init(20); }"))

    def test_flags_resetn_driven_high(self):
        self.assertTrue(self.scan("void f(void){ gpio_set_level((gpio_num_t)APP_WE2_RESETN_GPIO, 1); }"))
        self.assertTrue(self.scan("void f(void){ gpio_set_direction((gpio_num_t)APP_WE2_RESETN_GPIO, GPIO_MODE_OUTPUT); }"))
        self.assertTrue(self.scan("void f(void){ gpio_config_t io = {.pin_bit_mask = 1ULL << 4, .mode = GPIO_MODE_OUTPUT}; gpio_config(&io); }"))

    def test_flags_button_and_led_misuse(self):
        self.assertTrue(self.scan("void f(void){ gpio_set_level(APP_EXT_BUTTON_GPIO, 1); }"))
        self.assertTrue(self.scan("void f(void){ gpio_config_t io = {.pin_bit_mask = 1ULL << 2, .mode = GPIO_MODE_OUTPUT}; gpio_config(&io); }"))
        self.assertTrue(self.scan("void f(void){ gpio_set_level(APP_STATUS_LED_GPIO, 1); }"))
        self.assertEqual(self.scan("void f(void){ gpio_set_level(APP_STATUS_LED_GPIO, 1); }", "status_led.c"), [])
        self.assertTrue(self.scan("void f(void){ esp_sleep_enable_ext1_wakeup(BIT64(0) | BIT64(4), 0); }"))
        self.assertEqual(self.scan("void f(void){ esp_sleep_enable_ext1_wakeup(BIT64(APP_BUTTON_GPIO) | BIT64(APP_EXT_BUTTON_GPIO), 0); }"), [])

    def test_accepts_the_allowed_uses(self):
        self.assertEqual(self.scan("void f(void){ uart_set_pin(UART_NUM_1, APP_WE2_TX_GPIO, APP_WE2_RX_GPIO, UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE); }"), [])
        self.assertEqual(self.scan("void f(void){ gpio_set_level((gpio_num_t)APP_WE2_RESETN_GPIO, 0);"
                                   " gpio_set_direction((gpio_num_t)APP_WE2_RESETN_GPIO, GPIO_MODE_OUTPUT_OD); }"), [])
        self.assertEqual(self.scan("void f(void){ gpio_config_t io = {.pin_bit_mask = 1ULL << APP_ONBOARD_LED_GPIO, .mode = GPIO_MODE_OUTPUT};"
                                   " gpio_config(&io); }"), [])
        self.assertTrue(self.scan("void f(void){ uart_set_pin(UART_NUM_1, 44, 43, UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE); }"))


class FirmwarePins(unittest.TestCase):
    def test_pin_macros(self):
        cfg = APP_CONFIG.read_text()
        for name, val in (("APP_WE2_TX_GPIO", 43), ("APP_WE2_RX_GPIO", 44), ("APP_WE2_RESETN_GPIO", 4), ("APP_ONBOARD_LED_GPIO", 21),
                          ("APP_BUTTON_GPIO", 0), ("APP_BUZZER_GPIO", 1), ("APP_EXT_BUTTON_GPIO", 2),
                          ("APP_STATUS_LED_GPIO", 3)):
            self.assertRegex(cfg, rf"#define {name} {val}\b")

    def test_buzzer_pin_is_d0(self):
        from tests.test_fw_pure import build_library
        import ctypes
        lib = ctypes.CDLL(str(build_library()))
        self.assertEqual({g for g in range(-1, 49) if lib.buzzer_gpio_ok(g)}, BUZZER_OK)

    def test_no_code_touches_the_vision_board_or_usb_pins(self):
        seen = 0
        for silent in (False, True):
            for path in sources():
                text = preprocess(path, silent)
                seen += len(pin_calls(text, path.name))
                with self.subTest(file=path.name, silent=silent):
                    self.assertEqual(violations(text, path.name), [])
                    # no raw register or pin-number spelling of the forbidden pins either
                    self.assertNotRegex(text, r"\bGPIO_NUM_(5|6|7|8|9|19|20|43|44)\b")
                    self.assertNotRegex(text, r"\bdriver/(i2c|spi_master)")
        self.assertGreater(seen, 15)   # the scanner did find the LED, button, buzzer, RESETN, UART and RTC calls

    def test_no_i2c_or_spi_driver(self):
        for path in sources():
            src = path.read_text(encoding="utf-8")
            self.assertNotRegex(src, r'#\s*include\s*"(driver/i2c|driver/spi)', path.name)
        reqs = (MAIN / "CMakeLists.txt").read_text()
        self.assertNotIn("esp_driver_i2c", reqs)
        self.assertNotIn("esp_driver_spi", reqs)

    def test_resetn_is_open_drain_and_never_high(self):
        text = preprocess(MAIN / "app_link.c", False)
        calls = [(fn, args) for fn, args, pins, _p, _c in pin_calls(text, "app_link.c") if RESETN in pins]
        self.assertIn(("gpio_set_direction", ["(gpio_num_t)4", "GPIO_MODE_OUTPUT_OD"]), calls)
        self.assertNotIn("GPIO_MODE_OUTPUT)", text.replace("GPIO_MODE_OUTPUT_OD", ""))
        # the latch is set low before the driver is enabled
        body = text[text.index("static void resetn_pulse(void)"):]
        body = body[:body.index("\n}\n")]
        self.assertLess(body.index("gpio_set_level((gpio_num_t)4, 0)"), body.index("GPIO_MODE_OUTPUT_OD"))


class ResetPulseSetting(unittest.TestCase):
    """device.we2_reset_pulse: 1 (default) the XIAO may pulse RESETN; 0 never."""

    def test_both_pulse_paths_are_gated(self):
        src = re.sub(r"/\*.*?\*/", "", (MAIN / "app_link.c").read_text(), flags=re.S)
        body = src[src.index("static int resetn_pulse_if_allowed(void)"):]
        body = body[:body.index("\n}\n")]
        self.assertRegex(body.split("resetn_pulse();")[0], r"if \(s_settings && !s_settings->device\.we2_reset_pulse\) return -1;")
        self.assertEqual(src.count("resetn_pulse();"), 1)   # the pulse only inside the gate
        cb = src[src.index("static void cb_reset("):]
        cb = cb[:cb.index("\n}\n")]
        self.assertLess(cb.index("device.we2_reset_pulse"), cb.index("resetn_pulse_if_allowed()"))
        self.assertEqual(src.count("resetn_pulse_if_allowed()"), 2)   # cb_reset and the console's REQ_RESET
        self.assertIn("if (resetn_pulse_if_allowed() == 0)", src)
        self.assertIn("#define APP_WE2_RESET_PULSE 1", APP_CONFIG.read_text())
        st = (MAIN / "app_settings.c").read_text()
        self.assertIn("d->we2_reset_pulse = APP_WE2_RESET_PULSE;", st)
        unused = st[st.index("unused_device[]"):st.index("};", st.index("unused_device[]"))]
        self.assertNotIn("we2_reset_pulse", unused)   # key_has_effect: it acts

    def test_the_settings_loader_accepts_it(self):
        from tests import test_fw_console as tc
        from tools import dms_device
        exe = tc.build_console_host()
        import shutil as sh
        import tempfile
        tmp = Path(tempfile.mkdtemp(prefix="dms_reset_pulse_"))
        try:
            root = tmp / "data"
            (root / "dms").mkdir(parents=True)
            dev = dms_device.Device(dms_device.PipeTransport([str(exe), str(root), "--noise"]), timeout=10)
            try:
                for v in ("0", "1", "false", "true"):
                    self.assertEqual(dev.set("device.we2_reset_pulse", v)["set"], "device.we2_reset_pulse")
                    r = dev.request("__load", "load")
                    self.assertEqual((r["load"], r["ignored"], r["rejected"]), (1, 0, 0))   # applied and counted as acting
                for bad in ("2", "-1", "0.5", '"off"'):
                    with self.subTest(bad=bad), self.assertRaises(dms_device.DeviceError):
                        dev.set("device.we2_reset_pulse", bad)
            finally:
                dev.t.close()
        finally:
            sh.rmtree(tmp, ignore_errors=True)


class SecurityAudit(unittest.TestCase):
    """No secure boot, flash encryption, NVS encryption or eFuse write anywhere: the sdkconfig inputs (sdkconfig.defaults,
    sdkconfig.dev_silent), every generated build_*/sdkconfig present, the firmware sources and the flash tools."""
    FORBIDDEN_Y = ("CONFIG_SECURE_BOOT", "CONFIG_SECURE_BOOT_V1_ENABLED", "CONFIG_SECURE_BOOT_V2_ENABLED",
                   "CONFIG_SECURE_FLASH_ENC_ENABLED", "CONFIG_FLASH_ENCRYPTION_ENABLED", "CONFIG_NVS_ENCRYPTION",
                   "CONFIG_SECURE_BOOT_BUILD_SIGNED_BINARIES", "CONFIG_SECURE_SIGNED_APPS_NO_SECURE_BOOT",
                   "CONFIG_EFUSE_VIRTUAL", "CONFIG_SECURE_FLASH_ENCRYPTION_MODE_RELEASE",
                   "CONFIG_SECURE_DISABLE_ROM_DL_MODE", "CONFIG_SECURE_ENABLE_SECURE_ROM_DL_MODE")
    CALLS = re.compile(r"\b(esp_efuse_(?:write|burn|set|batch_write)\w*|esp_efuse_utility_(?:burn|write)\w*|"
                       r"esp_flash_encryption_(?:enable|set_release_mode|init_checks)\w*|esp_secure_boot_(?:enable|permanently|init)\w*|"
                       r"esp_flash_encrypt\w*|ets_efuse_\w*write\w*)\s*\(")

    def configs(self) -> list[Path]:
        out = [FW / "sdkconfig.defaults", FW / "sdkconfig.dev_silent"]
        out += sorted(FW.glob("build*/sdkconfig"))
        if (FW / "sdkconfig").is_file():
            out.append(FW / "sdkconfig")
        return [p for p in out if p.is_file()]

    def test_sdkconfig(self):
        cfgs = self.configs()
        self.assertGreaterEqual(len(cfgs), 1)
        for p in cfgs:
            text = p.read_text()
            for key in self.FORBIDDEN_Y:
                with self.subTest(file=str(p.relative_to(ROOT)), key=key):
                    self.assertNotRegex(text, rf"(?m)^{key}=y\s*$")
            if p.parent != FW:   # a generated sdkconfig states the main switches explicitly as off
                for key in ("CONFIG_SECURE_BOOT", "CONFIG_SECURE_FLASH_ENC_ENABLED", "CONFIG_NVS_ENCRYPTION"):
                    with self.subTest(file=str(p.relative_to(ROOT)), off=key):
                        self.assertIn(f"# {key} is not set", text)

    def test_no_efuse_or_security_calls(self):
        files = [p for p in FW.glob("main/**/*") if p.suffix in (".c", ".cpp", ".h")]
        files += [p for p in (ROOT / "firmware/host/xiao_sim").glob("*") if p.suffix in (".c", ".h")]
        files += [p for p in (ROOT / "firmware/we2/app").rglob("*") if p.suffix in (".c", ".h")]
        self.assertGreater(len(files), 20)
        for p in files:
            with self.subTest(file=str(p.relative_to(ROOT))):
                self.assertIsNone(self.CALLS.search(p.read_text(errors="replace")))

    def test_flash_tools_carry_no_security_option(self):
        bad = re.compile(r"(?i)\b(espefuse|burn[-_]efuse|burn[-_]key|--encrypt|secure[-_]boot|flash[-_]encryption|"
                         r"write[-_]flash[-_]status|erase[-_]flash)\b")
        tools = [FW / "flash.sh", FW / "flash.bat", ROOT / "firmware/we2/tools/flash.sh"]
        for p in tools:
            if p.is_file():
                with self.subTest(file=str(p.relative_to(ROOT))):
                    self.assertIsNone(bad.search(p.read_text(errors="replace")))
        code = (ROOT / "tools/hw/xiao_flash.py").read_text()
        cmd_part = code[code.index("def write_command"):code.index("def esptool")]
        self.assertIsNone(re.search(r'"(?:[^"]*efuse[^"]*|--encrypt|erase-flash|--force)"', cmd_part))


if __name__ == "__main__":
    unittest.main()
