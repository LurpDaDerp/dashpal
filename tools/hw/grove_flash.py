"""Flash the Grove Vision AI V2 (WE2) from Windows with the Himax SDK's xmodem tool, with the checks of BRIEF section 2.

Run with the Windows venv (pyserial + xmodem 0.4.7), the repo reached over \\\\wsl$:
    C:\\Users\\lurpd\\.venvs\\dashpal-win\\Scripts\\python.exe \\\\wsl$\\Ubuntu\\home\\lurpd\\dev\\dashpal\\.claude\\worktrees\\firmware-4.0-gaze\\tools\\hw\\grove_flash.py
        [--mode all|image|models] [--image firmware/we2/build/output.img] [--go]

Default is a dry run: the checks run and the xmodem command is printed; nothing is sent. --go sends (the tool then asks
for the board's reset button).

Checks, any failure refuses (and is logged):
  - exactly one port with USB 1A86:55D3 *and* USB serial 5C85060175 (--vid-pid / --usb-serial to override);
  - the image is at most 1 MiB (1,048,576 B), the Grove's firmware limit;
  - every model file's size and SHA-256 equal firmware/we2/build/flash_plan.json, each starts on a 4 KiB boundary at or
    above 0x200000, fits its slot, and no two slots overlap;
  - no path contains a space (xmodem_send.py splits --model on spaces);
  - --go only: the XIAO (303A:1001, 68:EE:8F:4F:4D:5C) is parked in its ROM bootloader, i.e. silent to `status`. Its
    application would pulse the Grove's RESETN 5 s into the transfer (docs/BRINGUP.md). --no-xiao skips this only when
    the XIAO is unstacked or unpowered.
A candidate plan (one with a "_meta" entry, e.g. build_l2/flash_plan_l2.json from tools/we2/l2_candidates.py plan) holds
any number of parts instead of the four roles; every part must lie in 0x600000..0x1000000 (above gaze B's slot, inside the
16 MiB flash), so the shipped models stay as they are. --only PREFIX (repeatable) sends just the parts whose role starts
with PREFIX. Candidate plans go with --mode models only.
The command is xmodem/xmodem_send.py --port=<COM> --baudrate=921600 --protocol=xmodem --file=<image>
--model="<file> <offset> 0x00000" x4. Models are sent from a temporary copy (the tool writes a preamble file beside each).
The SDK tool always exits 0: the result is read from its "xmodem_send bin file result = True" line. One row per run goes to
build_orch/HARDWARE_LOG.md. The Grove has no read-back path: a backup before writing is not possible; the restore image
is Seeed's stock release (build_orch/restore/grove_vision_ai_v2_20250102.img, docs/BRINGUP.md).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hwcommon as hw  # noqa: E402

DEF_VID_PID = "1A86:55D3"
DEF_SERIAL = "5C85060175"
WE2 = hw.REPO / "firmware/we2"
DEF_IMAGE = WE2 / "build/output.img"
DEF_PLAN = WE2 / "build/flash_plan.json"
XMODEM = WE2 / "third_party/Seeed_Grove_Vision_AI_Module_V2/xmodem/xmodem_send.py"
LAUNCH = Path(__file__).resolve().parent / "xmodem_launch.py"
IMAGE_MAX = 1024 * 1024
MODEL_BASE = 0x200000
ROLES = ("detector", "landmarks", "gaze_a", "gaze_b")
CAND_BASE = 0x600000      # candidate parts: above gaze B's slot (0x500000 + 1 MiB)
FLASH_END = 0x1000000     # 16 MiB QSPI flash
BOARD = "Grove Vision AI V2 (CH343)"
XIAO_VID, XIAO_PID, XIAO_SERIAL = 0x303A, 0x1001, "68:EE:8F:4F:4D:5C"


def probe_xiao(device: str, seconds: float = 2.0) -> str:
    """Sends `status` to the XIAO's console with DTR/RTS released (never resets it) and returns what came back: the
    application answers within a second; a XIAO parked in its ROM bootloader says nothing."""
    import serial  # pyserial, Windows venv
    s = serial.Serial()
    s.port, s.baudrate, s.timeout = device, 115200, 0.1
    s.dtr = False
    s.rts = False
    s.open()
    try:
        s.write(b"status\r\n")
        buf, t0 = b"", time.monotonic()
        while time.monotonic() - t0 < seconds:
            buf += s.read(4096)
        return buf.decode("utf-8", errors="replace")
    finally:
        s.close()


def xiao_guard(ports: list[hw.PortInfo], probe, no_xiao: bool) -> str:
    """Refuses a WRITE while the XIAO application runs. Its vision-board stall rule pulses the Grove's RESETN 5 s after
    the last FRAME (then 10, 20, 40, 60 s), and a Grove in its bootloader sends no FRAME: the pulse lands about 5 s into
    the transfer and kills it near 45 % (docs/BRINGUP.md). Park the XIAO first: xiao_flash.py's dry run ends with
    esptool chip-id --after no-reset, which leaves it in the ROM bootloader."""
    try:
        x = hw.select_port(ports, XIAO_VID, XIAO_PID, XIAO_SERIAL)
    except hw.Refused as r:
        if no_xiao:
            return "XIAO not on USB (--no-xiao: stated unstacked or unpowered)"
        raise hw.Refused(f"XIAO port not found ({r}); a stacked XIAO powered from the Grove can still pulse RESETN. "
                         "Plug it in and park it, or pass --no-xiao only if it is unstacked") from None
    reply = probe(x.device)
    if reply.strip():
        raise hw.Refused(f"the XIAO application is running on {x.device} (it answered its console): its stall rule would "
                         "pulse the Grove's RESETN about 5 s into the transfer. Park it first with the xiao_flash.py dry run "
                         "(chip-id --after no-reset leaves it in the ROM bootloader)")
    return f"XIAO on {x.device} parked (no console reply)"


def check_image(img: Path) -> None:
    if not img.is_file():
        raise hw.Refused(f"no image {img}")
    if img.stat().st_size > IMAGE_MAX:
        raise hw.Refused(f"image {img.stat().st_size:,d} B is over the 1 MiB limit")


def is_candidate_plan(plan: dict) -> bool:
    return "_meta" in plan


def check_plan(plan: dict, repo: Path = hw.REPO, only: list[str] | None = None) -> list[tuple[int, Path, str]]:
    """(offset, file, role) for the four models (or a candidate plan's parts), checked against the plan's sizes, hashes
    and slots."""
    out, spans = [], []
    cand = is_candidate_plan(plan)
    roles = [r for r in plan if r != "_meta"] if cand else list(ROLES)
    if only:
        roles = [r for r in roles if any(r.startswith(o) for o in only)]
        if not roles:
            raise hw.Refused(f"--only {only} matches no part of the plan")
    for role in roles:
        if role not in plan or not plan[role].get("file"):
            raise hw.Refused(f"flash plan has no {role}")
        e = plan[role]
        f = repo / e["file"]
        if not f.is_file():
            raise hw.Refused(f"{role}: missing {f}")
        if f.stat().st_size != e["bytes"]:
            raise hw.Refused(f"{role}: {f.name} is {f.stat().st_size} B, the plan says {e['bytes']} B")
        if hw.sha256(f) != e["sha256"]:
            raise hw.Refused(f"{role}: {f.name} SHA-256 differs from the flash plan")
        off, slot = int(e["flash_off"]), int(e["flash_slot"])
        if off < MODEL_BASE or off % 0x1000 or e["bytes"] > slot:
            raise hw.Refused(f"{role}: bad slot 0x{off:X} (+0x{slot:X}) for {e['bytes']} B")
        if cand and (off < CAND_BASE or off + slot > FLASH_END):
            raise hw.Refused(f"{role}: candidate slot 0x{off:X}..0x{off + slot:X} is outside 0x{CAND_BASE:X}..0x{FLASH_END:X}")
        spans.append((off, off + slot, role))
        out.append((off, f, role))
    spans.sort()
    for (a0, a1, ra), (b0, _b1, rb) in zip(spans, spans[1:]):
        if a1 > b0:
            raise hw.Refused(f"slots overlap: {ra} ends 0x{a1:X}, {rb} starts 0x{b0:X}")
    return out


def xmodem_command(python: str, port: str, image: Path | None, models: list[tuple[int, Path]]) -> list[str]:
    # xmodem_launch.py runs the SDK script unchanged, resetting the Grove with a 100 ms RTS pulse after the port opens
    cmd = [python, str(LAUNCH), str(XMODEM), f"--port={port}", "--baudrate=921600", "--protocol=xmodem"]
    if image is not None:
        cmd.append(f"--file={image}")
    for off, f in models:
        if " " in str(f):
            raise hw.Refused(f"path with a space: {f}")
        cmd.append(f"--model={f} 0x{off:X} 0x00000")
    if image is not None and " " in str(image):
        raise hw.Refused(f"path with a space: {image}")
    return cmd


def run_xmodem(cmd: list[str], timeout: int = 600) -> tuple[int, str]:
    """Runs the tool; on timeout the whole process tree is killed (a venv python.exe starts a child that would otherwise
    keep the COM port open) and the run counts as failed."""
    env = dict(os.environ, PYTHONIOENCODING="utf-8")   # its progress bar prints U+2588
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                         env=env)
    try:
        out, _ = p.communicate(timeout=timeout)
        return p.returncode, out
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
        else:
            p.kill()
        out, _ = p.communicate()
        return 124, (out or "") + f"\ngrove_flash: TIMEOUT after {timeout} s, process tree killed\n"


def xmodem_ok(out: str) -> bool:
    return re.search(r"xmodem_send bin file result =\s*True", out) is not None


def main(argv: list[str] | None = None, ports: list[hw.PortInfo] | None = None, run=run_xmodem, log=hw.HARDWARE_LOG,
         xiao_probe=probe_xiao) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("all", "image", "models"), default="all")
    ap.add_argument("--image", type=Path, default=DEF_IMAGE)
    ap.add_argument("--plan", type=Path, default=DEF_PLAN)
    ap.add_argument("--only", action="append", help="candidate plan: send only the parts whose role starts with this")
    ap.add_argument("--go", action="store_true", help="send (default: dry run)")
    ap.add_argument("--vid-pid", default=DEF_VID_PID)
    ap.add_argument("--usb-serial", default=DEF_SERIAL)
    ap.add_argument("--no-xiao", action="store_true", help="the XIAO is unstacked or unpowered: skip the parked check")
    a = ap.parse_args(argv)
    port_name, ids, rows = "–", f"{a.vid_pid}, {a.usb_serial}", []
    action = f"{'WRITE' if a.go else 'dry run'} xmodem {a.mode}"
    try:
        vid, pid = hw.parse_vid_pid(a.vid_pid)
        port = hw.select_port(ports if ports is not None else hw.list_ports(), vid, pid, a.usb_serial)
        port_name, ids = port.device, f"{vid:04X}:{pid:04X}, {port.serial_number}"
        print(f"board: {BOARD}; port {port.device} ({ids})")
        all_ports = ports if ports is not None else hw.list_ports()
        if a.go:
            print(xiao_guard(all_ports, xiao_probe, a.no_xiao))
        items: list[tuple[int, Path]] = []
        image = None
        if a.mode in ("all", "image"):
            check_image(a.image)
            image = a.image
            items.append((0x0, a.image))
        models = []
        if a.mode in ("all", "models"):
            plan = json.loads(a.plan.read_text())
            if is_candidate_plan(plan) and a.mode != "models":
                raise hw.Refused("a candidate plan goes with --mode models only")
            models = check_plan(plan, only=a.only)
            items += [(off, f) for off, f, _r in models]
        rows = hw.image_list(items)
        print("images:")
        hw.print_images(rows)
        with tempfile.TemporaryDirectory(prefix="dashpal_we2_") as td:
            # The image is sent from a PRIVATE copy whose hash must equal the one listed and logged above (rows),
            # checked before and after the send: a build that rewrites the source file during a transfer (2026-12-06
            # 00:53 incident) can no longer change what the board receives.
            want = {p.resolve(): digest for _off, p, _size, digest in rows}
            if image is not None:
                img_copy = Path(td) / image.name
                shutil.copyfile(image, img_copy)
                if hw.sha256(img_copy) != want[image.resolve()]:
                    raise hw.Refused(f"private copy of {image.name} differs from the hash checked above: source changed")
                image = img_copy
            send = []
            for off, f, _role in models:   # the tool writes _temp_model_N_preamble_data.bin beside each model
                dst = Path(td) / f.name
                shutil.copyfile(f, dst)
                if hw.sha256(dst) != hw.sha256(f):
                    raise hw.Refused(f"copy of {f.name} differs")
                send.append((off, dst))
            cmd = xmodem_command(sys.executable, port.device, image, send)
            print(" ".join(cmd))
            if not a.go:
                hw.log_row(port_name, ids, BOARD, action, hw.images_cell(rows), hw.offsets_cell(rows), "USB ID and serial", "dry run: nothing sent", log)
                print("dry run: nothing sent (add --go to send)")
                return 0
            print("press the Grove's reset button when the tool asks")
            rc, out = run(cmd)
            if image is not None and hw.sha256(image) != want[a.image.resolve()]:
                out += "\nPRIVATE COPY CHANGED DURING THE SEND: result not trusted\n"
                rc, out = 1, out.replace("result =  True", "result = UNTRUSTED")
        ok = xmodem_ok(out)
        # the result is logged and the full tool output saved before anything is printed: a console that cannot
        # encode the tool's bytes (cp1252) must never lose the result again
        full = log.parent / "hw" / f"grove_xmodem_{time.strftime('%Y%m%d_%H%M%S')}.log"
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text(out, encoding="utf-8", errors="replace")
        hw.log_row(port_name, ids, BOARD, action, hw.images_cell(rows), hw.offsets_cell(rows), "USB ID and serial; bootloader prompt",
                   ("OK" if ok else f"FAILED (no 'result = True' line; exit {rc})") + f"; tool output {full.name}", log)
        tail = out[-4000:]
        enc = getattr(sys.stdout, "encoding", None) or "utf-8"
        print(tail.encode(enc, errors="replace").decode(enc, errors="replace"))
        return 0 if ok else 1
    except hw.Refused as r:
        print(f"REFUSED: {r}", file=sys.stderr)
        hw.log_row(port_name, ids, BOARD, action, hw.images_cell(rows) if rows else "–", hw.offsets_cell(rows) if rows else "–", "–",
                   f"REFUSED: {r}", log)
        return 2


if __name__ == "__main__":
    sys.exit(main())
