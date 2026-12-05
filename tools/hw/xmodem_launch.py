"""Run the Himax SDK's xmodem_send.py unchanged, with a reset of the Grove instead of a person pressing its button.

    python tools/hw/xmodem_launch.py <path to xmodem_send.py> --port=COM4 --baudrate=921600 --protocol=xmodem ...

xmodem_send.py prints "Please press reset button!!" and then, in a loop, reads a line and sends '1', until the WE2
bootloader says "Send data using the xmodem protocol". The bootloader takes a key only in the 100 ms after a reset, so the
reset must happen while that loop runs. On this board a 100 ms RTS pulse resets the WE2 (serial_capture.py --pulse rts,
2026-12-05 02:42 and 04:1x). This launcher patches pyserial inside the SDK script's own process:
  - the port opens with DTR and RTS released (pyserial's default asserts both);
  - on the SDK's first readline() of the prompt loop, and again every PULSE_EVERY_S while no bootloader line has been read,
    RTS is asserted and DTR released for 100 ms, then both released: the same calls in the same order as
    serial_capture.py --pulse rts;
  - after MAX_PULSES pulses without a bootloader line the launcher stops (exit 3) instead of waiting at the prompt.
Nothing else changes: the SDK script, its arguments, its transfer and its output are its own. Used by grove_flash.py.
"""
from __future__ import annotations

import runpy
import sys
import time

import serial

PULSE_S = 0.1
PULSE_EVERY_S = 6.0
MAX_PULSES = 4
BOOT_MARK = b"1st BL Modem"
_open = serial.Serial.open
_readline = serial.Serial.readline
_state = {"opened": False, "pulses": 0, "last": 0.0, "seen_boot": False}


def _open_released(self, *a, **kw):
    if not _state["opened"]:
        _state["opened"] = True
        self.dtr = False
        self.rts = False
    return _open(self, *a, **kw)


def _pulse(self) -> None:
    self.rts = True
    self.dtr = False
    time.sleep(PULSE_S)
    self.rts = False
    self.dtr = False
    _state["pulses"] += 1
    _state["last"] = time.monotonic()
    print(f"xmodem_launch: reset pulse {_state['pulses']} on RTS ({PULSE_S * 1000:.0f} ms) on {self.port}", flush=True)


def _readline_with_reset(self, *a, **kw):
    if not _state["seen_boot"]:
        due = _state["pulses"] == 0 or time.monotonic() - _state["last"] >= PULSE_EVERY_S
        if due:
            if _state["pulses"] >= MAX_PULSES:
                print(f"xmodem_launch: no bootloader line after {MAX_PULSES} reset pulses; stopping", flush=True)
                self.close()
                sys.exit(3)
            _pulse(self)
    line = _readline(self, *a, **kw)
    if BOOT_MARK in line:
        _state["seen_boot"] = True
    return line


def main() -> None:
    if len(sys.argv) < 2 or not sys.argv[1].endswith("xmodem_send.py"):
        sys.exit("usage: xmodem_launch.py <xmodem_send.py> [its arguments]")
    script = sys.argv[1]
    serial.Serial.open = _open_released
    serial.Serial.readline = _readline_with_reset
    sys.argv = [script] + sys.argv[2:]
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
