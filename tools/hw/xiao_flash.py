"""Flash the XIAO ESP32-S3 from Windows (esptool), with the board checks of build_orch/BRIEF.md section 2 built in.

Run with the Windows venv, the repo reached over \\\\wsl$:
    C:\\Users\\lurpd\\.venvs\\dashpal-win\\Scripts\\python.exe \\\\wsl$\\Ubuntu\\home\\lurpd\\dev\\dashpal\\.claude\\worktrees\\firmware-4.0-gaze\\tools\\hw\\xiao_flash.py
        [--build firmware/xiao_esp32s3_sense/build_devsilent] [--mode app|full] [--go] [--reset] [--erase-nvs]

Default is a dry run: every check runs (port, chip id and MAC, backup, images, partition table) and the esptool command is
printed, nothing is written. --go writes.

Checks, any failure refuses (and is logged):
  - exactly one port with USB 303A:1001 *and* USB serial 68:EE:8F:4F:4D:5C (--vid-pid / --usb-serial to override);
  - esptool chip-id on that port says ESP32-S3 with MAC 68:ee:8f:4f:4d:5c (--mac); read-only, --after no-reset;
  - a full 8 MB backup exists: build_orch/restore/xiao_full_8MB_*.bin of exactly 8,388,608 bytes;
  - the images come from the build's flasher_args.json; app-only = the app at 0x10000; full = bootloader 0x0, partition
    table 0x8000, app 0x10000. NVS (0x9000-0xEFFF) is never written or erased unless --erase-nvs (then erase-region
    0x9000 0x6000). The app must fit the factory partition (partitions.csv), and no image may reach the storage partition;
  - app-only: the board's partition table (read-only read-flash 0x8000 0xC00) must equal the build's, or use --mode full;
  - the app must be a DASHPAL_DEV_SILENT build (marker DASHPAL-BUILD:DEV-SILENT) unless --allow-buzzer;
  - the esptool command never carries an eFuse, secure-boot, encryption, erase-flash or --force option (asserted).
Always --after no-reset unless --reset. One row per run goes to build_orch/HARDWARE_LOG.md.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hwcommon as hw  # noqa: E402

DEF_VID_PID = "303A:1001"
DEF_SERIAL = "68:EE:8F:4F:4D:5C"
DEF_MAC = "68:ee:8f:4f:4d:5c"
DEF_BUILD = hw.REPO / "firmware/xiao_esp32s3_sense/build_devsilent"
PARTITIONS = hw.REPO / "firmware/xiao_esp32s3_sense/partitions.csv"
RESTORE = hw.REPO / "build_orch/restore"
FULL_FLASH = 8 * 1024 * 1024
NVS_OFF, NVS_SIZE = 0x9000, 0x6000
PT_OFF, PT_LEN = 0x8000, 0xC00
MARKER = b"DASHPAL-BUILD:DEV-SILENT"
BOARD = "XIAO ESP32-S3 (USB-Serial/JTAG)"
FORBIDDEN = re.compile(r"(?i)efuse|secure|encrypt|erase[-_]flash|--force|burn|write[-_]flash[-_]status|--no-stub-flash-enc")


def partitions(path: Path = PARTITIONS) -> dict[str, tuple[int, int]]:
    out = {}
    for row in csv.reader(line for line in path.read_text().splitlines() if line.strip() and not line.lstrip().startswith("#")):
        row = [c.strip() for c in row]
        if len(row) >= 5 and row[3] and row[4]:
            out[row[0]] = (int(row[3], 0), int(row[4], 0))
    return out


def plan_images(build: Path, mode: str) -> list[tuple[int, Path]]:
    fa = json.loads((build / "flasher_args.json").read_text())
    files = {int(off, 16): build / f for off, f in fa["flash_files"].items()}
    want = {0x10000} if mode == "app" else {0x0, 0x8000, 0x10000}
    if not want <= set(files):
        raise hw.Refused(f"flasher_args.json lacks offsets {sorted(want - set(files))}")
    for off in want:
        if not files[off].is_file():
            raise hw.Refused(f"missing image {files[off]}")
    return [(off, files[off]) for off in sorted(want)]


def check_layout(images: list[tuple[int, Path]], parts: dict[str, tuple[int, int]]) -> None:
    fac_off, fac_size = parts["factory"]
    sto_off, _ = parts["storage"]
    nvs_off, nvs_size = parts["nvs"]
    spans = sorted((off, off + p.stat().st_size, p.name) for off, p in images)
    for (a0, a1, an), (b0, _b1, bn) in zip(spans, spans[1:]):
        if a1 > b0:
            raise hw.Refused(f"{an} (to 0x{a1:X}) overlaps {bn} (from 0x{b0:X})")
    for off, p in images:
        size = p.stat().st_size
        end = off + size
        if off == fac_off and size > fac_size:
            raise hw.Refused(f"app {size} B is larger than the factory partition ({fac_size} B)")
        if end > sto_off:
            raise hw.Refused(f"{p.name} at 0x{off:X} would reach the storage partition at 0x{sto_off:X}")
        if off < nvs_off + nvs_size and end > nvs_off:
            raise hw.Refused(f"{p.name} at 0x{off:X}-0x{end:X} overlaps NVS 0x{nvs_off:X}-0x{nvs_off + nvs_size:X}")


def find_backup(restore: Path = RESTORE) -> Path:
    full = [p for p in sorted(restore.glob("xiao_full_8MB_*.bin")) if p.stat().st_size == FULL_FLASH]
    if not full:
        raise hw.Refused(f"no full 8 MB backup (xiao_full_8MB_*.bin, {FULL_FLASH} B) in {restore}")
    return full[-1]


def parse_chip_id(out: str) -> tuple[str | None, str | None]:
    chip = re.search(r"(?:Chip is|Chip type:)\s*(ESP32[^\r\n(]*)", out)
    mac = re.search(r"MAC:\s*([0-9A-Fa-f]{2}(?::[0-9A-Fa-f]{2}){5})", out)
    return (chip.group(1).strip() if chip else None), (mac.group(1).lower() if mac else None)


def check_chip(out: str, want_mac: str) -> str:
    chip, mac = parse_chip_id(out)
    if not chip or not chip.upper().startswith("ESP32-S3"):
        raise hw.Refused(f"chip-id does not say ESP32-S3 (got {chip!r})")
    if mac != want_mac.lower():
        raise hw.Refused(f"MAC {mac} is not the expected {want_mac.lower()}")
    return f"{chip}, MAC {mac}"


def write_command(port: str, baud: int, images, flash_args: dict, reset: bool, erase_nvs: bool) -> list[list[str]]:
    """The esptool invocations (esptool 5 spelling). Asserted free of eFuse / security / erase-flash options."""
    after = "hard-reset" if reset else "no-reset"
    base = ["--chip", "esp32s3", "--port", port, "--baud", str(baud), "--before", "default-reset"]
    cmds = []
    if erase_nvs:
        cmds.append(base + ["--after", "no-reset", "erase-region", f"0x{NVS_OFF:X}", f"0x{NVS_SIZE:X}"])
    w = base + ["--after", after, "write-flash", "--flash-mode", flash_args["flash_mode"], "--flash-freq", flash_args["flash_freq"],
                "--flash-size", flash_args["flash_size"]]
    for off, p in images:
        w += [f"0x{off:X}", str(p)]
    cmds.append(w)
    for c in cmds:
        bad = [a for a in c if FORBIDDEN.search(a) and not a.endswith((".bin",))]
        assert not bad, f"refusing a forbidden esptool option: {bad}"
    return cmds


def esptool(args: list[str], timeout: int) -> tuple[int, str]:
    p = subprocess.run([sys.executable, "-m", "esptool", *args], capture_output=True, text=True, encoding="utf-8", errors="replace",
                       timeout=timeout)
    return p.returncode, p.stdout + p.stderr


def main(argv: list[str] | None = None, ports: list[hw.PortInfo] | None = None, run=esptool, log=hw.HARDWARE_LOG) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", type=Path, default=DEF_BUILD)
    ap.add_argument("--mode", choices=("app", "full"), default="app")
    ap.add_argument("--go", action="store_true", help="write (default: dry run)")
    ap.add_argument("--reset", action="store_true", help="reset the board after writing (default --after no-reset)")
    ap.add_argument("--erase-nvs", action="store_true", help="also erase NVS (paired phones, orientation): never by default")
    ap.add_argument("--allow-buzzer", action="store_true", help="allow a build that is not DASHPAL_DEV_SILENT")
    ap.add_argument("--vid-pid", default=DEF_VID_PID)
    ap.add_argument("--usb-serial", default=DEF_SERIAL)
    ap.add_argument("--mac", default=DEF_MAC)
    ap.add_argument("--baud", type=int, default=921600)
    a = ap.parse_args(argv)
    port_name, ids, chip_txt, rows = "–", f"{a.vid_pid}, {a.usb_serial}", "–", []
    action = f"{'WRITE' if a.go else 'dry run'} {a.mode}" + (" + erase NVS" if a.erase_nvs else "")
    try:
        vid, pid = hw.parse_vid_pid(a.vid_pid)
        port = hw.select_port(ports if ports is not None else hw.list_ports(), vid, pid, a.usb_serial)
        port_name, ids = port.device, f"{vid:04X}:{pid:04X}, {port.serial_number}"
        print(f"board: {BOARD}; port {port.device} ({ids})")
        images = plan_images(a.build, a.mode)
        check_layout(images, partitions())
        rows = hw.image_list(images)
        print(f"images ({a.mode}):")
        hw.print_images(rows)
        app = dict(images)[0x10000]
        silent = MARKER in app.read_bytes()
        print(f"app build: {'DASHPAL_DEV_SILENT' if silent else 'NORMAL (buzzer driven)'}")
        if not silent and not a.allow_buzzer:
            raise hw.Refused("the app is not a DASHPAL_DEV_SILENT build (use --allow-buzzer to flash a normal build)")
        backup = find_backup()
        print(f"backup: {backup} ({backup.stat().st_size:,d} B)")
        rc, out = run(["--chip", "esp32s3", "--port", port.device, "--before", "default-reset", "--after", "no-reset", "chip-id"], 90)
        if rc != 0:
            raise hw.Refused(f"chip-id failed (exit {rc}): {out[-400:]}")
        chip_txt = check_chip(out, a.mac)
        print(f"chip: {chip_txt}")
        if a.mode == "app":
            with tempfile.TemporaryDirectory() as td:
                pt = Path(td) / "pt.bin"
                rc, out = run(["--chip", "esp32s3", "--port", port.device, "--before", "default-reset", "--after", "no-reset",
                               "read-flash", f"0x{PT_OFF:X}", f"0x{PT_LEN:X}", str(pt)], 90)
                if rc != 0 or not pt.is_file():
                    raise hw.Refused(f"reading the board's partition table failed (exit {rc})")
                board_pt = pt.read_bytes()
            build_pt = (a.build / "partition_table/partition-table.bin").read_bytes()
            if board_pt[:len(build_pt)] != build_pt:
                raise hw.Refused("the board's partition table differs from the build's: flash with --mode full first")
            print("partition table: the board's equals the build's")
        fa = json.loads((a.build / "flasher_args.json").read_text())["flash_settings"]
        cmds = write_command(port.device, a.baud, images, fa, a.reset, a.erase_nvs)
        for c in cmds:
            print("esptool " + " ".join(c))
        if not a.go:
            hw.log_row(port_name, ids, BOARD, action, hw.images_cell(rows), hw.offsets_cell(rows), chip_txt, "dry run: nothing written", log)
            print("dry run: nothing written (add --go to write)")
            return 0
        for c in cmds:
            rc, out = run(c, 900)
            print(out[-3000:])
            if rc != 0:
                hw.log_row(port_name, ids, BOARD, action, hw.images_cell(rows), hw.offsets_cell(rows), chip_txt, f"FAILED (esptool exit {rc})", log)
                return 1
        hw.log_row(port_name, ids, BOARD, action, hw.images_cell(rows), hw.offsets_cell(rows), chip_txt,
                   "OK" + ("" if a.reset else "; left in the ROM bootloader (--after no-reset)"), log)
        return 0
    except hw.Refused as r:
        print(f"REFUSED: {r}", file=sys.stderr)
        hw.log_row(port_name, ids, BOARD, action, hw.images_cell(rows) if rows else "–", hw.offsets_cell(rows) if rows else "–", chip_txt,
                   f"REFUSED: {r}", log)
        return 2


if __name__ == "__main__":
    sys.exit(main())
