"""Shared helpers of the Windows flash wrappers (tools/hw/xiao_flash.py, tools/hw/grove_flash.py).

Port choice by USB VID:PID *and* USB serial number (refused unless exactly one port matches), SHA-256 of images, and one
markdown table row per run in build_orch/HARDWARE_LOG.md. Pure Python: the selection and refusal logic is unit-tested
with fake port lists in tests/test_hw_flash.py."""
from __future__ import annotations

import datetime as dt
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HARDWARE_LOG = REPO / "build_orch" / "HARDWARE_LOG.md"
LOG_HEADER = ("| time | port | VID:PID, serial | board | action | image, size, SHA-256 | offsets | chip check | result |\n"
              "|---|---|---|---|---|---|---|---|---|\n")


class Refused(Exception):
    """A check failed: nothing is written to the board."""


@dataclass
class PortInfo:
    device: str
    vid: int | None
    pid: int | None
    serial_number: str | None
    description: str = ""


def parse_vid_pid(text: str) -> tuple[int, int]:
    m = re.fullmatch(r"\s*([0-9A-Fa-f]{4}):([0-9A-Fa-f]{4})\s*", text)
    if not m:
        raise Refused(f"bad VID:PID {text!r} (want e.g. 303A:1001)")
    return int(m.group(1), 16), int(m.group(2), 16)


def norm_serial(s: str | None) -> str:
    return re.sub(r"[^0-9A-Z]", "", (s or "").upper())


def list_ports() -> list[PortInfo]:
    from serial.tools import list_ports as lp   # only on the machine with the boards
    return [PortInfo(p.device, p.vid, p.pid, p.serial_number, p.description or "") for p in lp.comports()]


def describe(ports: list[PortInfo]) -> str:
    return ", ".join(f"{p.device} ({p.vid or 0:04X}:{p.pid or 0:04X} {p.serial_number or '-'})" for p in ports) or "none"


def select_port(ports: list[PortInfo], vid: int, pid: int, serial: str) -> PortInfo:
    """The one port with this VID:PID and this USB serial number (compared without separators, case-insensitive).
    Refused when no port or more than one port matches, or when serial is empty."""
    if not norm_serial(serial):
        raise Refused("a USB serial number is required (never choose a board by VID:PID alone)")
    same_id = [p for p in ports if p.vid == vid and p.pid == pid]
    match = [p for p in same_id if norm_serial(p.serial_number) == norm_serial(serial)]
    if len(match) != 1:
        raise Refused(f"need exactly one port with {vid:04X}:{pid:04X} serial {serial}, found {len(match)} "
                      f"({len(same_id)} with that VID:PID); ports: {describe(ports)}")
    return match[0]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def cell(text: str) -> str:
    return str(text).replace("|", "/").replace("\n", " ").strip() or "–"


def log_row(port: str, ids: str, board: str, action: str, images: str, offsets: str, chip: str, result: str,
            log: Path = HARDWARE_LOG, now: dt.datetime | None = None) -> str:
    """Appends one table row to the hardware log (creating it with its header when missing); returns the row."""
    t = (now or dt.datetime.now()).strftime("%Y-%m-%d %H:%M")
    row = "| " + " | ".join(cell(x) for x in (t, port, ids, board, action, images, offsets, chip, result)) + " |\n"
    log.parent.mkdir(parents=True, exist_ok=True)
    if not log.exists():
        log.write_text("# Hardware log\n\n" + LOG_HEADER, encoding="utf-8")
    with open(log, "a", encoding="utf-8", newline="\n") as f:
        f.write(row)
    return row


def image_list(items: list[tuple[int, Path]]) -> list[tuple[int, Path, int, str]]:
    """(offset, path, size, sha256) for each image, sorted by offset."""
    return [(off, p, p.stat().st_size, sha256(p)) for off, p in sorted(items)]


def print_images(rows) -> None:
    for off, p, size, digest in rows:
        print(f"  0x{off:06X}  {size:>9,d} B  sha256 {digest}  {p}")


def images_cell(rows) -> str:
    return "; ".join(f"{p.name} {size:,d} B {digest}" for _off, p, size, digest in rows)


def offsets_cell(rows) -> str:
    return ", ".join(f"0x{off:X}" for off, *_ in rows)
