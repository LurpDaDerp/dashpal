"""Run the Himax SDK's xmodem_send.py unchanged, with a reset of the Grove instead of a person pressing its button.

    python tools/hw/xmodem_launch.py <path to xmodem_send.py> --port=COM4 --baudrate=921600 --protocol=xmodem ...

xmodem_send.py prints "Please press reset button!!" and then sends '1' after every line it reads, until the WE2 bootloader
says "Send data using the xmodem protocol". The bootloader offers its X-Modem menu for 100 ms after a reset. On this board
a 100 ms RTS pulse on the CH343 resets the WE2 (seen at 2026-12-05 02:43, build_orch/hw/grove_l0_rts.log), and opening the
port does not always do so. This launcher therefore patches pyserial inside the SDK script's own process:
  - the port opens with DTR and RTS released, then RTS is asserted for 100 ms and released (the reset);
  - the SDK's first flushInput() right after opening is skipped, so the bootloader's first lines are not thrown away.
Nothing else changes: the SDK script, its arguments, its transfer and its output are its own. Used by grove_flash.py.
"""
from __future__ import annotations

import runpy
import sys
import time

import serial

PULSE_S = 0.1
_open = serial.Serial.open
_flush = serial.Serial.flushInput
_state = {"pulsed": False, "flush_skipped": False}


def _open_and_reset(self, *a, **kw):
    if not _state["pulsed"]:
        # Open with both lines released (as serial_capture.py --pulse does): pyserial's default opens with DTR and RTS
        # asserted, and with both asserted the board's reset circuit does not reset the WE2 (seen 2026-12-05 03:36).
        self.dtr = False
        self.rts = False
    _open(self, *a, **kw)
    if not _state["pulsed"]:
        _state["pulsed"] = True
        self.rts = True
        time.sleep(PULSE_S)
        self.rts = False
        print(f"xmodem_launch: reset pulse on RTS ({PULSE_S * 1000:.0f} ms) after opening {self.port}", flush=True)


def _flush_once(self, *a, **kw):
    if not _state["flush_skipped"]:
        _state["flush_skipped"] = True
        return None
    return _flush(self, *a, **kw)


def main() -> None:
    if len(sys.argv) < 2 or not sys.argv[1].endswith("xmodem_send.py"):
        sys.exit("usage: xmodem_launch.py <xmodem_send.py> [its arguments]")
    script = sys.argv[1]
    serial.Serial.open = _open_and_reset
    serial.Serial.flushInput = _flush_once
    sys.argv = [script] + sys.argv[2:]
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
