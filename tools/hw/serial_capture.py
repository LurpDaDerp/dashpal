"""Capture a board's serial console to a file (Windows venv, repo over \\\\wsl$), with the safety rules of BRIEF section 2.

    python tools/hw/serial_capture.py --board grove --seconds 60 --out build_orch/hw/l0_console.log --reset
    python tools/hw/serial_capture.py --board xiao  --seconds 30 --out build_orch/hw/xiao_boot.log --send "stats" --send-at 5

- The port is chosen by USB VID:PID *and* USB serial number (refused unless exactly one port matches; tools/hw/hwcommon.py).
- Grove (CH343): opened with DTR/RTS released, unless --reset, which opens it the plain pyserial way (DTR/RTS asserted);
  on this board that resets the WE2 so the capture starts at its boot log. Never used while a flash is running.
- XIAO (USB-Serial/JTAG): DTR/RTS are always released (their sequences can reset the chip into the ROM bootloader);
  --reset is refused. Use only after a DEV-SILENT build is on it (BRIEF: the first contact is esptool, never a monitor).
- --pulse rts|dtr|both (Grove only): opens with both lines released, asserts the chosen line(s) for --pulse-ms, releases.
- --send writes console lines; the XIAO console commands `beep` and `sleep` are refused (BRIEF section 2).
- One row per run goes to build_orch/HARDWARE_LOG.md (a read-only action: nothing is written to flash).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hwcommon as hc  # noqa: E402

BOARDS = {
    "grove": ("1A86:55D3", "5C85060175", 921600, "Grove Vision AI V2 (CH343)"),
    "xiao": ("303A:1001", "68:EE:8F:4F:4D:5C", 115200, "XIAO ESP32-S3 (USB-Serial/JTAG)"),
}
FORBIDDEN_XIAO = ("beep", "sleep")


def check_sends(board: str, sends: list[str], reset: bool) -> None:
    """Refuses the forbidden XIAO console commands and a line reset of the XIAO."""
    if board == "xiao":
        if reset:
            raise hc.Refused("--reset is refused on the XIAO (DTR/RTS can put it in the ROM bootloader)")
        for s in sends:
            first = s.strip().split(" ", 1)[0].lower() if s.strip() else ""
            if first in FORBIDDEN_XIAO:
                raise hc.Refused(f"console command {first!r} is refused on the XIAO (BRIEF section 2)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--board", choices=sorted(BOARDS), required=True)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reset", action="store_true", help="Grove only: open with DTR/RTS asserted (resets the WE2)")
    ap.add_argument("--pulse", choices=("rts", "dtr", "both"),
                    help="Grove only: open with DTR/RTS released, then assert this line for --pulse-ms and release it")
    ap.add_argument("--pulse-ms", type=int, default=100)
    ap.add_argument("--send", action="append", default=[], help="console line to send (repeatable)")
    ap.add_argument("--send-at", type=float, action="append", default=[], help="seconds after open for each --send")
    ap.add_argument("--baud", type=int)
    ap.add_argument("--usb-serial")
    a = ap.parse_args(argv)

    vidpid, serial_no, baud, name = BOARDS[a.board]
    serial_no = a.usb_serial or serial_no
    baud = a.baud or baud
    try:
        check_sends(a.board, a.send, a.reset or bool(a.pulse))
        vid, pid = hc.parse_vid_pid(vidpid)
        port = hc.select_port(hc.list_ports(), vid, pid, serial_no)
    except hc.Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2

    import serial  # pyserial, Windows venv

    at = list(a.send_at) + [1.0 + i for i in range(len(a.send_at), len(a.send))]
    pending = sorted(zip(at, a.send))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    s = serial.Serial()
    s.port, s.baudrate, s.timeout = port.device, baud, 0.1
    if not a.reset:
        s.dtr = False
        s.rts = False
    print(f"{name} on {port.device} ({vidpid}, {serial_no}), {baud} baud, {a.seconds:.0f} s"
          f"{', reset by opening' if a.reset else ''} -> {out}")
    n = 0
    t0 = time.monotonic()
    s.open()
    if a.pulse:
        s.rts = a.pulse in ("rts", "both")
        s.dtr = a.pulse in ("dtr", "both")
        time.sleep(a.pulse_ms / 1000.0)
        s.rts = False
        s.dtr = False
    try:
        with open(out, "wb") as f:
            while (el := time.monotonic() - t0) < a.seconds:
                while pending and pending[0][0] <= el:
                    _, line = pending.pop(0)
                    s.write((line + "\r\n").encode("ascii"))
                    f.write(f"\n>>> [{el:.1f} s] {line}\n".encode())
                chunk = s.read(4096)
                if chunk:
                    f.write(chunk)
                    n += len(chunk)
    finally:
        s.close()
    hc.log_row(port.device, f"{vidpid}, {serial_no}", name,
               f"console capture `serial_capture.py` {a.seconds:.0f} s{' (reset by opening)' if a.reset else ''}{f' (pulse {a.pulse} {a.pulse_ms} ms)' if a.pulse else ''}"
               + (f", sent {a.send}" if a.send else ""), "none written", "–", "–", f"{n} bytes -> {out.name}")
    print(f"{n} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
