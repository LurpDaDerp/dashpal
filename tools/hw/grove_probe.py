"""Read-only probe of the Grove Vision AI V2 (WE2) on its own USB-C (WCH CH343, USB 1A86:55D3).

Run with the Windows venv (pyserial):
    C:\\Users\\lurpd\\.venvs\\dashpal-win\\Scripts\\python.exe grove_probe.py [--serial SN] [--listen S]

What it does, and nothing more:
  1. lists serial ports and refuses unless exactly one port has VID:PID 1A86:55D3 (the Grove's CH343),
     optionally also matching the USB serial number;
  2. opens it at 921600 8N1 with DTR and RTS held false (opening still resets the board: expected);
  3. records the boot text for --listen seconds;
  4. sends the stock SSCMA queries AT+ID?, AT+NAME?, AT+VER?, AT+INFO? and prints the replies.
It never sends anything to the bootloader and never writes flash. Output is one JSON object on stdout.
"""
import argparse
import json
import sys
import time

import serial
from serial.tools import list_ports

GROVE_VID, GROVE_PID = 0x1A86, 0x55D3
QUERIES = ["AT+ID?", "AT+NAME?", "AT+VER?", "AT+INFO?"]


def find_port(want_serial):
    ports = list(list_ports.comports())
    seen = [{"device": p.device, "vid": p.vid, "pid": p.pid, "serial": p.serial_number,
             "desc": p.description} for p in ports]
    grove = [p for p in ports if p.vid == GROVE_VID and p.pid == GROVE_PID]
    if want_serial:
        grove = [p for p in grove if (p.serial_number or "").upper().startswith(want_serial.upper())]
    return seen, grove


def read_for(ser, seconds):
    end, buf = time.time() + seconds, bytearray()
    while time.time() < end:
        chunk = ser.read(4096)
        if chunk:
            buf += chunk
    return buf.decode("utf-8", errors="replace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--serial", help="USB serial number prefix of the Grove's CH343")
    ap.add_argument("--listen", type=float, default=4.0)
    ap.add_argument("--reply-wait", type=float, default=1.5)
    a = ap.parse_args()
    seen, grove = find_port(a.serial)
    out = {"ports": seen}
    if len(grove) != 1:
        out["error"] = "refused: need exactly one port with VID:PID 1A86:55D3 (Grove CH343)"
        print(json.dumps(out, indent=1))
        return 2
    port = grove[0]
    out["port"] = port.device
    out["vid_pid"] = f"{port.vid:04X}:{port.pid:04X}"
    out["usb_serial"] = port.serial_number
    ser = serial.Serial()
    ser.port, ser.baudrate, ser.timeout = port.device, 921600, 0.05
    ser.dtr, ser.rts = False, False
    ser.open()
    try:
        out["boot_text"] = read_for(ser, a.listen)
        replies = {}
        for q in QUERIES:
            ser.reset_input_buffer()
            ser.write((q + "\r\n").encode())
            replies[q] = read_for(ser, a.reply_wait)
        out["replies"] = replies
    finally:
        ser.close()
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
