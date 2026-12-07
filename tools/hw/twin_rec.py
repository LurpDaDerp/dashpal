"""Host side of the camera console twin (DPV_TWIN_CAM image; firmware/we2/app/dashpal_vision/dpv_console.h "Camera twin").
Windows venv, repo over \\\\wsl$, Grove port chosen by USB VID:PID and serial (hwcommon), DTR / RTS released (no reset).

    python tools/hw/twin_rec.py cmd  "cam" "cam lock"                       console lines, prints the replies
    python tools/hw/twin_rec.py snap --kind y   [--roi X Y W H] --out build_orch/hw/a4/psf_y_m1.npz
    python tools/hw/twin_rec.py snap --kind raw [--roi X Y W H] --out build_orch/hw/a4/dark_raw_m2.npz
    python tools/hw/twin_rec.py lrun --seconds 4 --k 1 --label "d=0.50 t=3" --out build_orch/hw/a4/glance_d050_t3.npz

lrun rows: "lr <row> <frame> <t_ms> <per_us> <flags> <why> <eye_ok> g=.. ypr=.. iod=.. lid=.. pres=.. [lm=..] c=<crc32>".
A run is refused (exit 3, nothing written) when a row fails its CRC, a row number is missing (a line lost on the wire), the
camera frame number does not rise by exactly 1 per row (a frame the pipeline did not process: not expected, so not
accounted), or the "lrun off rows=<n>" count disagrees. Snaps are refused on a chunk CRC, an offset gap, or the total CRC.
Every run adds one row to build_orch/HARDWARE_LOG.md (read-only: nothing is written to flash).
"""
from __future__ import annotations

import argparse
import base64
import struct
import sys
import time
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

GROVE = ("1A86:55D3", "5C85060175", 921600, "Grove Vision AI V2 (CH343)")
N_LM = 478


class Refused(Exception):
    pass


def hexf(h: str) -> float:
    return struct.unpack("<f", struct.pack("<I", int(h, 16)))[0]


def hexfs(s: str) -> list[float]:
    return [hexf(h) for h in s.split(",")]


def parse_lr(line: str) -> dict:
    """One lrun row -> dict; Refused on a CRC or format error."""
    line = line.strip()
    k = line.rfind(" c=")
    if not line.startswith("lr ") or k < 0:
        raise Refused(f"not an lrun row: {line[:60]}")
    body, crc = line[:k], line[k + 3:]
    if f"{zlib.crc32(body.encode('ascii')) & 0xFFFFFFFF:08x}" != crc:
        raise Refused(f"crc: {line[:40]}")
    t = body.split(" ")
    r = dict(row=int(t[1]), frame=int(t[2]), t_ms=int(t[3]), per_us=int(t[4]), flags=int(t[5], 16), why=int(t[6]),
             eye_ok=int(t[7]), lm=None)
    for f in t[8:]:
        key, _, val = f.partition("=")
        if key == "lm":
            raw = base64.b64decode(val)
            if len(raw) != N_LM * 4:
                raise Refused(f"lm bytes {len(raw)}")
            r["lm"] = np.frombuffer(raw, "<i2").reshape(N_LM, 2).astype(np.float32) / 16.0
        else:
            r[key] = hexfs(val)
    for key, n in (("g", 3), ("ypr", 3), ("iod", 1), ("lid", 2), ("pres", 1)):
        if len(r.get(key, ())) != n:
            raise Refused(f"field {key}")
    return r


def check_run(rows: list[dict], off_rows: int | None) -> None:
    """Refused unless rows are numbered 0..n-1 without a gap, frames rise by 1 per row, and the off line counts n."""
    if off_rows is None:
        raise Refused("no 'lrun off' line")
    if len(rows) != off_rows:
        raise Refused(f"{len(rows)} rows received, the board sent {off_rows}")
    for i, r in enumerate(rows):
        if r["row"] != i:
            raise Refused(f"row {i} missing (got {r['row']})")
        if i and r["frame"] != rows[i - 1]["frame"] + 1:
            raise Refused(f"camera frame {rows[i - 1]['frame']} -> {r['frame']} at row {i}: unprocessed frame(s)")


def rows_to_arrays(rows: list[dict]) -> dict:
    n = len(rows)
    lm = np.full((n, N_LM, 2), np.nan, np.float32)
    for i, r in enumerate(rows):
        if r["lm"] is not None:
            lm[i] = r["lm"]
    out = {k: np.array([r[k] for r in rows]) for k in ("row", "frame", "t_ms", "per_us", "flags", "why", "eye_ok")}
    out.update(gaze=np.array([r["g"] for r in rows], np.float32), ypr=np.array([r["ypr"] for r in rows], np.float32),
               iod=np.array([r["iod"][0] for r in rows], np.float32), lid=np.array([r["lid"] for r in rows], np.float32),
               pres=np.array([r["pres"][0] for r in rows], np.float32), lm=lm)
    return out


def parse_snap(lines: list[str]) -> tuple[dict, np.ndarray]:
    """'snap y|raw ...' header, 'inj sy|sr <off> <hex> <crc>' chunks, 'snap end bytes= crc=' -> (header, image h x w)."""
    head = next((ln for ln in lines if ln.startswith("snap y ") or ln.startswith("snap raw ")), None)
    end = next((ln for ln in lines if ln.startswith("snap end ")), None)
    if head is None or end is None:
        err = next((ln for ln in lines if ln.startswith("snap err")), "no snap header / end")
        raise Refused(err)
    h = dict(kind=head.split()[1])
    for f in head.split()[2:]:
        k, _, v = f.partition("=")
        h[k] = int(v)
    tag = "sy" if h["kind"] == "y" else "sr"
    buf = bytearray()
    for ln in lines:
        if not ln.startswith(f"inj {tag} "):
            continue
        _, _, off, hx, crc = ln.split()
        data = bytes.fromhex(hx)
        if int(off) != len(buf):
            raise Refused(f"chunk offset {off}, expected {len(buf)}")
        if f"{zlib.crc32(data) & 0xFFFFFFFF:08x}" != crc:
            raise Refused(f"chunk crc at {off}")
        buf += data
    e = dict(f.split("=") for f in end.split()[2:])
    if int(e["bytes"]) != len(buf) or len(buf) != h["w"] * h["h"]:
        raise Refused(f"bytes {len(buf)} of {e['bytes']} ({h['w']} x {h['h']})")
    if f"{zlib.crc32(bytes(buf)) & 0xFFFFFFFF:08x}" != e["crc"]:
        raise Refused("total crc")
    return h, np.frombuffer(bytes(buf), np.uint8).reshape(h["h"], h["w"])


# ------------------------------------------------------------------------------------------------ serial
def open_grove():
    import hwcommon as hc
    import serial  # pyserial, Windows venv
    vid, pid = hc.parse_vid_pid(GROVE[0])
    port = hc.select_port(hc.list_ports(), vid, pid, GROVE[1])
    s = serial.Serial()
    s.port, s.baudrate, s.timeout = port.device, GROVE[2], 0.05
    s.dtr = False
    s.rts = False
    s.open()
    return s, port


def read_lines(s, until, timeout_s: float) -> list[str]:
    """Lines until `until(line)` is true or the timeout; partial lines kept across reads."""
    out, pend, t0 = [], b"", time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        pend += s.read(65536)
        *done, pend = pend.split(b"\n")
        for ln in done:
            ln = ln.decode("ascii", "replace").rstrip("\r")
            out.append(ln)
            if until(ln):
                return out
    raise Refused(f"timeout after {timeout_s:.0f} s ({len(out)} lines)")


def send(s, line: str) -> None:
    s.write((line + "\r\n").encode("ascii"))


def log(port, what: str, result: str) -> None:
    import hwcommon as hc
    hc.log_row(port.device, f"{GROVE[0]}, {GROVE[1]}", GROVE[3], what, "none written", "–", "–", result)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cmd")
    c.add_argument("lines", nargs="+")
    c.add_argument("--wait", type=float, default=1.5)
    sn = sub.add_parser("snap")
    sn.add_argument("--kind", choices=("y", "raw"), required=True)
    sn.add_argument("--roi", type=int, nargs=4)
    sn.add_argument("--out", required=True)
    lr = sub.add_parser("lrun")
    lr.add_argument("--seconds", type=int, required=True)
    lr.add_argument("--k", type=int, default=1)
    lr.add_argument("--label", default="")
    lr.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        s, port = open_grove()
    except Exception as e:  # noqa: BLE001 (hwcommon.Refused or a serial error)
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    try:
        if a.cmd == "cmd":
            for ln in a.lines:
                if ln.split()[0] in ("fl", "fstill", "frun", "fclk"):
                    raise Refused(f"'{ln}' is not a camera-session command")
                send(s, ln)
                t0 = time.monotonic()
                while time.monotonic() - t0 < a.wait:
                    got = s.read(65536)
                    if got:
                        sys.stdout.write(got.decode("ascii", "replace"))
            log(port, f"twin_rec cmd {a.lines}", "replies printed")
            return 0
        out = Path(a.out)
        if out.exists():
            raise Refused(f"{out} exists")
        out.parent.mkdir(parents=True, exist_ok=True)
        if a.cmd == "snap":
            send(s, f"snap {a.kind}" + ("" if not a.roi else " " + " ".join(map(str, a.roi))))
            lines = read_lines(s, lambda ln: ln.startswith("snap end") or ln.startswith("snap err"), 120.0)
            h, img = parse_snap(lines)
            np.savez(out, img=img, stamp=time.strftime("%Y%m%d_%H%M%S"), **{k: v for k, v in h.items() if k != "kind"},
                     kind=h["kind"])
            log(port, f"twin_rec snap {a.kind} {h['w']}x{h['h']} mode {h['mode']}", f"-> {out.name}")
            print(f"snap {h} -> {out}")
            return 0
        send(s, f"lrun {a.seconds} {a.k}")
        lines = read_lines(s, lambda ln: ln.startswith("lrun off"), a.seconds + 30.0)
        on = next((ln for ln in lines if ln.startswith("lrun on ")), None)
        if on is None:
            raise Refused(next((ln for ln in lines if ln.startswith("lrun err")), "no 'lrun on' line"))
        rows = [parse_lr(ln) for ln in lines if ln.startswith("lr ")]
        off = int(lines[-1].split("rows=")[1])
        check_run(rows, off)
        hdr = dict(f.split("=", 1) for f in on.split()[2:])
        arr = rows_to_arrays(rows)
        np.savez(out, **arr, label=a.label, lens=np.array(hexfs(hdr["lens"]), np.float32), mode=int(hdr["mode"]),
                 k=int(hdr["k"]), stamp=time.strftime("%Y%m%d_%H%M%S"))
        per = arr["per_us"][1:]
        face = (arr["flags"] & 1).astype(bool)
        print(f"lrun {len(rows)} rows, face {face.mean():.2f}, period median {np.median(per) / 1000 if len(per) else 0:.1f} ms -> {out}")
        log(port, f"twin_rec lrun {a.seconds} s k {a.k} '{a.label}'", f"{len(rows)} rows -> {out.name}")
        return 0
    except Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 3
    finally:
        s.close()


if __name__ == "__main__":
    sys.exit(main())
