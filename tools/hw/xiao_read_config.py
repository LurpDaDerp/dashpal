"""Read the XIAO's stored settings (config.json) WITHOUT booting it: read-only, from the ROM loader.

Two steps, because esptool runs on Windows and the LittleFS reader is built in WSL:
  1. Windows venv:  python \\\\wsl$\\...\\tools\\hw\\xiao_read_config.py read [--go]
     The same port and chip checks as xiao_flash.py (exactly one 303A:1001 port with USB serial 68:EE:8F:4F:4D:5C;
     chip-id ESP32-S3 with MAC 68:ee:8f:4f:4d:5c). Then it reads the board's partition table (read-only) and finds the
     "storage" partition in it, and read-flashes that partition to build_hw/xiao_storage_<time>.bin. Every esptool call
     is --before default-reset --after no-reset: the chip stays in (or enters) the ROM download mode and the app never
     runs. Nothing is written or erased (asserted). Without --go it is a dry run: the checks and the commands only.
     One row goes to build_orch/HARDWARE_LOG.md.
  2. WSL .venv:     python tools/hw/xiao_read_config.py show build_hw/xiao_storage_<time>.bin
     Builds tools/hw/lfs_cat (the firmware's own littlefs source, the firmware's geometry; read-only block device),
     prints the files and config.json, and the two buzzer facts: device.buzzer_gpio and alerts.shadow_mode. A key that
     is absent means the firmware default (buzzer_gpio 1 = D0, shadow_mode 0), and is reported as such.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hwcommon as hw  # noqa: E402

DEF_VID_PID = "303A:1001"
DEF_SERIAL = "68:EE:8F:4F:4D:5C"
DEF_MAC = "68:ee:8f:4f:4d:5c"
BOARD = "XIAO ESP32-S3 (USB-Serial/JTAG)"
PT_OFF, PT_LEN = 0x8000, 0xC00
ALLOWED = {"chip-id", "read-flash"}
FORBIDDEN = re.compile(r"(?i)efuse|secure|encrypt|erase|write|burn|--force|hard-reset|soft-reset")
FW_DEFAULT = {"buzzer_gpio": 1, "shadow_mode": 0}   # app_config.h APP_BUZZER_GPIO 1; shadow mode off unless set


def parse_partitions(pt: bytes) -> dict[str, tuple[int, int]]:
    """ESP-IDF partition table binary: 32-byte entries (magic 0xAA50, type, subtype, offset, size, label[16], flags)."""
    out = {}
    for i in range(0, len(pt) - 31, 32):
        magic, _t, _st, off, size = struct.unpack_from("<HBBII", pt, i)
        if magic != 0x50AA:
            break
        out[pt[i + 12:i + 28].split(b"\0")[0].decode("ascii", "replace")] = (off, size)
    return out


ALIASES = {"shadow_mode": "alerts.shadow_mode"}   # app_settings.c app_settings_canonical (the keys that matter here)


def flatten(obj, prefix: str = "") -> dict:
    """config.json as the firmware applies it: nested objects give dotted keys, in document order, the later value wins;
    the spec's short names are mapped to their canonical key (app_settings_canonical)."""
    out = {}
    for k, v in obj.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[ALIASES.get(key, key)] = v
    return out


def esptool_cmd(port: str, *args: str) -> list[str]:
    cmd = ["--chip", "esp32s3", "--port", port, "--before", "default-reset", "--after", "no-reset", *args]
    assert args[0] in ALLOWED and not any(FORBIDDEN.search(a) for a in cmd), f"refusing esptool command {cmd}"
    return cmd


def run_esptool(args: list[str], timeout: int) -> tuple[int, str]:
    p = subprocess.run([sys.executable, "-m", "esptool", *args], capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=timeout)
    return p.returncode, p.stdout + p.stderr


def cmd_read(a) -> int:
    from xiao_flash import check_chip   # same chip / MAC rule as the flasher
    port_name, ids, chip_txt, result = "–", f"{a.vid_pid}, {a.usb_serial}", "–", ""
    try:
        vid, pid = hw.parse_vid_pid(a.vid_pid)
        port = hw.select_port(hw.list_ports(), vid, pid, a.usb_serial)
        port_name, ids = port.device, f"{vid:04X}:{pid:04X}, {port.serial_number}"
        print(f"board: {BOARD}; port {port.device} ({ids})")
        if not a.go:
            print("dry run: esptool " + " ".join(esptool_cmd(port.device, "chip-id")))
            print("dry run: esptool " + " ".join(esptool_cmd(port.device, "read-flash", f"0x{PT_OFF:X}", f"0x{PT_LEN:X}", "pt.bin")))
            print("dry run: esptool " + " ".join(esptool_cmd(port.device, "read-flash", "<storage offset>", "<size>", "<out>")))
            result = "dry run"
            return 0
        rc, out = run_esptool(esptool_cmd(port.device, "chip-id"), 90)
        if rc != 0:
            raise hw.Refused(f"chip-id failed (exit {rc}): {out[-400:]}")
        chip_txt = check_chip(out, a.mac)
        print(f"chip: {chip_txt}")
        with tempfile.TemporaryDirectory() as td:
            pt = Path(td) / "pt.bin"
            rc, out = run_esptool(esptool_cmd(port.device, "read-flash", f"0x{PT_OFF:X}", f"0x{PT_LEN:X}", str(pt)), 90)
            if rc != 0 or not pt.is_file():
                raise hw.Refused(f"reading the partition table failed (exit {rc})")
            parts = parse_partitions(pt.read_bytes())
        if "storage" not in parts:
            raise hw.Refused(f"no 'storage' partition in the board's table: {sorted(parts)}")
        off, size = parts["storage"]
        dest = a.out or hw.REPO / f"build_hw/xiao_storage_{dt.datetime.now():%Y%m%d_%H%M%S}.bin"
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"storage partition 0x{off:X} + 0x{size:X} -> {dest}")
        rc, out = run_esptool(esptool_cmd(port.device, "read-flash", f"0x{off:X}", f"0x{size:X}", str(dest)), 600)
        if rc != 0 or not dest.is_file() or dest.stat().st_size != size:
            raise hw.Refused(f"read-flash of the storage partition failed (exit {rc}): {out[-400:]}")
        result = f"read OK, {size:,d} B, sha256 {hw.sha256(dest)[:16]}…, {dest.name}"
        print(result)
        return 0
    except hw.Refused as e:
        result = f"REFUSED: {e}"
        print(result, file=sys.stderr)
        return 1
    finally:
        hw.log_row(port_name, ids, BOARD, f"{'READ' if a.go else 'dry run'} storage partition (config.json, no boot)",
                   "–", "–", chip_txt, result or "error")


def cmd_show(a) -> int:
    lfs = hw.REPO / "firmware/xiao_esp32s3_sense/managed_components/joltwallet__littlefs/src/littlefs"
    src = Path(__file__).resolve().parent / "lfs_cat/lfs_cat.c"
    with tempfile.TemporaryDirectory() as td:
        exe = Path(td) / "lfs_cat"
        subprocess.run(["gcc", "-O1", "-std=gnu11", "-DLFS_NO_DEBUG", "-DLFS_NO_WARN", f"-I{lfs}", "-o", str(exe), str(src),
                        str(lfs / "lfs.c"), str(lfs / "lfs_util.c")], check=True)
        print(f"dump {a.dump} ({a.dump.stat().st_size:,d} B, sha256 {hw.sha256(a.dump)[:16]}…)")
        ls = subprocess.run([str(exe), str(a.dump), "ls"], capture_output=True, text=True)
        if ls.returncode:
            print(ls.stderr.strip()); return 1
        print("files:\n" + ls.stdout.rstrip())
        r = subprocess.run([str(exe), str(a.dump), "cat", "config.json"], capture_output=True, text=True)
    if r.returncode:
        print(f"config.json: {r.stderr.strip()} -> the firmware defaults apply: buzzer_gpio {FW_DEFAULT['buzzer_gpio']}, "
              f"shadow_mode {FW_DEFAULT['shadow_mode']}  ** BUZZER PIN CONFIGURED **")
        return 2
    print("config.json:\n" + r.stdout)
    flat = flatten(json.loads(r.stdout))
    got = {"buzzer_gpio": flat.get("device.buzzer_gpio"), "shadow_mode": flat.get("alerts.shadow_mode")}
    for k, v in got.items():
        print(f"{k}: {v if v is not None else f'absent (firmware default {FW_DEFAULT[k]})'}")
    silent = got["buzzer_gpio"] == -1 and got["shadow_mode"] in (1, True)
    print("VERDICT: buzzer_gpio -1 and shadow_mode 1 stored (silent at the next boot)" if silent else "VERDICT: NOT silent-stored")
    return 0 if silent else 2


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("read")
    p.add_argument("--go", action="store_true")
    p.add_argument("--out", type=Path)
    p.add_argument("--vid-pid", default=DEF_VID_PID)
    p.add_argument("--usb-serial", default=DEF_SERIAL)
    p.add_argument("--mac", default=DEF_MAC)
    p = sp.add_parser("show")
    p.add_argument("dump", type=Path)
    a = ap.parse_args(argv)
    return cmd_read(a) if a.cmd == "read" else cmd_show(a)


if __name__ == "__main__":
    sys.exit(main())
